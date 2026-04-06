from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open


def split_even(total: int, rank: int, world_size: int) -> tuple[int, int]:
    base = total // world_size
    remainder = total % world_size
    start = rank * base + min(rank, remainder)
    end = start + base + (1 if rank < remainder else 0)
    return start, end


@dataclass(slots=True)
class TensorShard:
    dim: int
    start: int
    end: int

    @property
    def size(self) -> int:
        return self.end - self.start


class SafetensorIndex:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir).expanduser().resolve()
        index_file = self.model_dir / "model.safetensors.index.json"
        if index_file.exists():
            index = json.loads(index_file.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = index["weight_map"]
        else:
            shards = sorted(self.model_dir.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"{self.model_dir} 下未找到 safetensors 文件")
            shard_name = shards[0].name
            with safe_open(str(shards[0]), framework="pt", device="cpu") as handle:
                self.weight_map = {name: shard_name for name in handle.keys()}

    def keys(self) -> list[str]:
        return list(self.weight_map.keys())

    def _open(self, tensor_name: str):
        file_name = self.weight_map[tensor_name]
        return safe_open(str(self.model_dir / file_name), framework="pt", device="cpu")

    def get_shape(self, tensor_name: str) -> list[int]:
        with self._open(tensor_name) as handle:
            return list(handle.get_slice(tensor_name).get_shape())

    def load_full(
        self,
        tensor_name: str,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        with self._open(tensor_name) as handle:
            tensor = handle.get_tensor(tensor_name)
        if dtype is not None:
            tensor = tensor.to(dtype=dtype)
        if device is not None:
            tensor = tensor.to(device=device)
        return tensor

    def load_slice(
        self,
        tensor_name: str,
        *,
        slices: tuple[slice | int, ...],
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        shape = self.get_shape(tensor_name)
        normalized: list[slice | int] = list(slices)
        if len(normalized) != len(shape):
            raise ValueError(
                f"{tensor_name} 期望 {len(shape)} 个维度切片，但收到 {len(normalized)} 个"
            )
        with self._open(tensor_name) as handle:
            view = handle.get_slice(tensor_name)
            tensor = view[tuple(normalized)]
        if dtype is not None:
            tensor = tensor.to(dtype=dtype)
        if device is not None:
            tensor = tensor.to(device=device)
        return tensor

    def load_sharded(
        self,
        tensor_name: str,
        *,
        dim: int,
        rank: int,
        world_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, TensorShard]:
        shape = self.get_shape(tensor_name)
        start, end = split_even(shape[dim], rank, world_size)
        with self._open(tensor_name) as handle:
            view = handle.get_slice(tensor_name)
            slices = [slice(None)] * len(shape)
            slices[dim] = slice(start, end)
            tensor = view[tuple(slices)]
        if dtype is not None:
            tensor = tensor.to(dtype=dtype)
        if device is not None:
            tensor = tensor.to(device=device)
        return tensor, TensorShard(dim=dim, start=start, end=end)
