from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from .config import DistributedConfig


@dataclass(slots=True)
class ParallelContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    backend: str = "gloo"
    tp_size: int = 1
    ep_size: int = 1
    tp_rank: int = 0
    ep_rank: int = 0
    tp_group: dist.ProcessGroup | None = None
    ep_group: dist.ProcessGroup | None = None
    _extra_groups: tuple[dist.ProcessGroup, ...] = field(default_factory=tuple)

    @classmethod
    def from_config(cls, cfg: DistributedConfig) -> "ParallelContext":
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        expected_world_size = cfg.tp_size * cfg.ep_size
        world_size = int(os.environ.get("WORLD_SIZE", str(expected_world_size)))
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")

        if expected_world_size != world_size:
            raise ValueError(
                f"配置 tp_size={cfg.tp_size} * ep_size={cfg.ep_size} 与 WORLD_SIZE={world_size} 不一致"
            )

        tp_rank = rank % cfg.tp_size
        ep_rank = rank // cfg.tp_size
        tp_group = None
        ep_group = None
        extra_groups: list[dist.ProcessGroup] = []

        if world_size > 1 and not dist.is_initialized():
            os.environ.setdefault("MASTER_ADDR", cfg.master_addr)
            os.environ.setdefault("MASTER_PORT", str(cfg.master_port))
            dist.init_process_group(
                backend=cfg.backend,
                rank=rank,
                world_size=world_size,
            )

        if world_size > 1 and dist.is_initialized():
            for group_ep_rank in range(cfg.ep_size):
                ranks = [group_ep_rank * cfg.tp_size + i for i in range(cfg.tp_size)]
                group = dist.new_group(ranks=ranks, backend=cfg.backend)
                extra_groups.append(group)
                if group_ep_rank == ep_rank:
                    tp_group = group

            for group_tp_rank in range(cfg.tp_size):
                ranks = [group_tp_rank + i * cfg.tp_size for i in range(cfg.ep_size)]
                group = dist.new_group(ranks=ranks, backend=cfg.backend)
                extra_groups.append(group)
                if group_tp_rank == tp_rank:
                    ep_group = group

        return cls(
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            tp_size=cfg.tp_size,
            ep_size=cfg.ep_size,
            tp_rank=tp_rank,
            ep_rank=ep_rank,
            device=device,
            backend=cfg.backend,
            tp_group=tp_group,
            ep_group=ep_group,
            _extra_groups=tuple(extra_groups),
        )

    @property
    def is_rank0(self) -> bool:
        return self.rank == 0

    @property
    def distributed(self) -> bool:
        return self.world_size > 1 and dist.is_initialized()

    @property
    def tp_distributed(self) -> bool:
        return self.distributed and self.tp_size > 1

    @property
    def ep_distributed(self) -> bool:
        return self.distributed and self.ep_size > 1

    def barrier(self) -> None:
        if self.distributed:
            dist.barrier()

    def all_reduce_sum_(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.tp_all_reduce_sum_(tensor)

    def all_reduce_max_(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.tp_all_reduce_max_(tensor)

    def tp_all_reduce_sum_(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.tp_distributed:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self.tp_group)
        return tensor

    def tp_all_reduce_max_(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.tp_distributed:
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=self.tp_group)
        return tensor

    def ep_all_reduce_sum_(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.ep_distributed:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self.ep_group)
        return tensor

    def tp_all_gather(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        if not self.tp_distributed:
            return [tensor]
        gathered = [torch.empty_like(tensor) for _ in range(self.tp_size)]
        dist.all_gather(gathered, tensor, group=self.tp_group)
        return gathered

    def ep_all_gather(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        if not self.ep_distributed:
            return [tensor]
        gathered = [torch.empty_like(tensor) for _ in range(self.ep_size)]
        dist.all_gather(gathered, tensor, group=self.ep_group)
        return gathered

    def ep_all_to_all_single(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        *,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
    ) -> torch.Tensor:
        if self.ep_distributed:
            dist.all_to_all_single(
                output,
                input,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=self.ep_group,
            )
        else:
            output.copy_(input)
        return output

    def broadcast_tensor_(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        if self.distributed:
            dist.broadcast(tensor, src=src)
        return tensor

    def destroy(self) -> None:
        if not self.distributed:
            return
        for group in self._extra_groups:
            try:
                dist.destroy_process_group(group)
            except Exception:
                continue
        dist.destroy_process_group()
