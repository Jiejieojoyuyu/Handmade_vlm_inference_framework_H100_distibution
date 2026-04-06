from __future__ import annotations

import math
from dataclasses import dataclass

import torch


class BlockAllocator:
    def __init__(self, num_blocks: int):
        self._free: list[int] = list(range(num_blocks))

    def allocate(self) -> int:
        if not self._free:
            raise RuntimeError("KV cache OOM：无可用物理块")
        return self._free.pop()

    def free(self, block_ids: list[int]) -> None:
        self._free.extend(block_ids)

    @property
    def num_free(self) -> int:
        return len(self._free)


@dataclass(slots=True)
class SequenceSlot:
    slot_id: int
    block_size: int
    block_table: list[int]
    seq_len: int = 0
    active: bool = False

    def reset(self) -> None:
        self.block_table.clear()
        self.seq_len = 0
        self.active = False


@dataclass(slots=True)
class DecodeMetadata:
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    phys_blocks: torch.Tensor
    slot_offsets: torch.Tensor


class PagedKVCache:
    def __init__(
        self,
        *,
        num_layers: int,
        num_blocks: int,
        local_num_kv_heads: int,
        head_dim: int,
        block_size: int,
        max_slots: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.local_num_kv_heads = local_num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.max_slots = max_slots
        self.dtype = dtype
        self.device = device
        self.allocator = BlockAllocator(num_blocks)
        self.data = torch.zeros(
            num_layers,
            num_blocks,
            2,
            local_num_kv_heads,
            block_size,
            head_dim,
            dtype=dtype,
            device=device,
        )
        self.slots = [
            SequenceSlot(slot_id=i, block_size=block_size, block_table=[])
            for i in range(max_slots)
        ]
        self._decode_block_table = torch.zeros(
            max_slots,
            max(num_blocks, 1),
            dtype=torch.int32,
            device=device,
        )
        self._decode_seq_lens = torch.zeros(max_slots, dtype=torch.int32, device=device)
        self._decode_phys_blocks = torch.zeros(max_slots, dtype=torch.int32, device=device)
        self._decode_slot_offsets = torch.zeros(max_slots, dtype=torch.int32, device=device)

    def acquire_slot(self) -> int:
        for slot in self.slots:
            if not slot.active:
                slot.active = True
                slot.seq_len = 0
                slot.block_table.clear()
                return slot.slot_id
        raise RuntimeError("无空闲 slot 可分配")

    def release_slot(self, slot_id: int) -> None:
        slot = self.slots[slot_id]
        self.allocator.free(slot.block_table)
        slot.reset()

    def ensure_blocks_for(self, slot_id: int, total_tokens: int) -> None:
        slot = self.slots[slot_id]
        needed = math.ceil(total_tokens / self.block_size)
        while len(slot.block_table) < needed:
            slot.block_table.append(self.allocator.allocate())

    def write_prefill_tokens(
        self,
        layer_idx: int,
        slot_id: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> None:
        slot = self.slots[slot_id]
        seq_len = k.shape[0]
        cursor = 0
        pos = start_pos
        while cursor < seq_len:
            blk_idx = pos // self.block_size
            blk_off = pos % self.block_size
            take = min(self.block_size - blk_off, seq_len - cursor)
            phys = slot.block_table[blk_idx]
            chunk_k = k[cursor : cursor + take].transpose(0, 1).contiguous()
            chunk_v = v[cursor : cursor + take].transpose(0, 1).contiguous()
            self.data[layer_idx, phys, 0, :, blk_off : blk_off + take, :] = chunk_k
            self.data[layer_idx, phys, 1, :, blk_off : blk_off + take, :] = chunk_v
            cursor += take
            pos += take

    def write_decode_batch(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        phys_blocks: torch.Tensor,
        slot_offsets: torch.Tensor,
    ) -> None:
        view = self.data[layer_idx]
        phys_blocks = phys_blocks.to(dtype=torch.long)
        slot_offsets = slot_offsets.to(dtype=torch.long)
        view[phys_blocks, 0, :, slot_offsets, :] = k
        view[phys_blocks, 1, :, slot_offsets, :] = v

    def gather_kv(
        self,
        layer_idx: int,
        slot_id: int,
        *,
        max_window: int | None = None,
        seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        slot = self.slots[slot_id]
        actual_seq_len = slot.seq_len if seq_len is None else seq_len
        if actual_seq_len == 0:
            empty = torch.empty(
                self.local_num_kv_heads,
                0,
                self.head_dim,
                dtype=self.dtype,
                device=self.device,
            )
            return empty, empty, 0
        start_pos = 0
        if max_window is not None:
            start_pos = max(actual_seq_len - max_window, 0)
        positions = list(range(start_pos, actual_seq_len))
        phys = torch.tensor(
            [slot.block_table[p // self.block_size] for p in positions],
            dtype=torch.long,
            device=self.device,
        )
        offs = torch.tensor(
            [p % self.block_size for p in positions],
            dtype=torch.long,
            device=self.device,
        )
        src = self.data[layer_idx, phys]
        offs = offs.view(-1, 1, 1, 1).expand(-1, 2, self.local_num_kv_heads, self.head_dim)
        gathered = src.gather(3, offs.unsqueeze(3)).squeeze(3)
        return (
            gathered[:, 0].transpose(0, 1).contiguous(),
            gathered[:, 1].transpose(0, 1).contiguous(),
            start_pos,
        )

    def build_decode_metadata(self, slot_ids: list[int]) -> DecodeMetadata:
        batch_size = len(slot_ids)
        max_blocks = max(max(len(self.slots[slot_id].block_table), 1) for slot_id in slot_ids)
        block_table = self._decode_block_table[:batch_size, :max_blocks]
        seq_lens = self._decode_seq_lens[:batch_size]
        phys_blocks = self._decode_phys_blocks[:batch_size]
        slot_offsets = self._decode_slot_offsets[:batch_size]
        block_table.zero_()
        for row, slot_id in enumerate(slot_ids):
            slot = self.slots[slot_id]
            if slot.block_table:
                block_table[row, : len(slot.block_table)] = torch.tensor(
                    slot.block_table,
                    dtype=torch.int32,
                    device=self.device,
                )
            seq_lens[row] = slot.seq_len + 1
            pos = slot.seq_len
            phys_blocks[row] = slot.block_table[pos // self.block_size]
            slot_offsets[row] = pos % self.block_size
        return DecodeMetadata(
            block_table=block_table,
            seq_lens=seq_lens,
            phys_blocks=phys_blocks,
            slot_offsets=slot_offsets,
        )

    @property
    def bytes_per_block(self) -> int:
        return (
            self.num_layers
            * 2
            * self.local_num_kv_heads
            * self.block_size
            * self.head_dim
            * torch.tensor([], dtype=self.dtype).element_size()
        )


def estimate_num_blocks(
    *,
    device: torch.device,
    num_layers: int,
    local_num_kv_heads: int,
    head_dim: int,
    block_size: int,
    dtype: torch.dtype,
    gpu_memory_utilization: float,
    reserve_workspace_gb: float,
) -> int:
    if device.type != "cuda":
        return 512
    free_bytes, _ = torch.cuda.mem_get_info(device)
    dtype_size = torch.tensor([], dtype=dtype).element_size()
    reserve_bytes = int(reserve_workspace_gb * (1024 ** 3))
    usable = max(int(free_bytes * gpu_memory_utilization) - reserve_bytes, 0)
    block_bytes = num_layers * 2 * local_num_kv_heads * block_size * head_dim * dtype_size
    return max(usable // max(block_bytes, 1), 1)
