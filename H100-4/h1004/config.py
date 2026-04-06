from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_model_path(path_str: str) -> str:
    return str(Path(path_str).expanduser().resolve())


@dataclass(slots=True)
class ModelConfig:
    path: str
    dtype: str = "bfloat16"
    max_position_embeddings_override: int | None = None

    def normalize(self) -> None:
        self.path = _resolve_model_path(self.path)


@dataclass(slots=True)
class DistributedConfig:
    tp_size: int = 1
    ep_size: int = 1
    backend: str = "nccl"
    master_addr: str = "127.0.0.1"
    master_port: int = 29500


@dataclass(slots=True)
class KVCompressionConfig:
    enable: bool = True
    max_seq_len: int = 4096
    budget: int = 2048
    sink_size: int = 8
    recent_size: int = 128
    decode_check_interval: int = 32


@dataclass(slots=True)
class KVCacheConfig:
    block_size: int = 16
    num_blocks: int | None = None
    gpu_memory_utilization: float = 0.82
    reserve_workspace_gb: float = 6.0
    compression: KVCompressionConfig = field(default_factory=KVCompressionConfig)


@dataclass(slots=True)
class SchedulerConfig:
    max_batch_size: int = 8
    max_batch_prefill_tokens: int = 4096
    prefill_chunk_size: int = 256
    max_new_tokens_default: int = 256
    queue_max_size: int = 128
    mixed_prefill_decode: bool = True
    continuous_batching: bool = True
    scheduler_sleep_ms: int = 2
    request_timeout_sec: float = 600.0


@dataclass(slots=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8010
    log_level: str = "info"
    metrics_path: str = "/metrics"
    health_path: str = "/healthz"


@dataclass(slots=True)
class LoggingConfig:
    level: str = "INFO"
    json_logs: bool = False


@dataclass(slots=True)
class AppConfig:
    model: ModelConfig
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    kv_cache: KVCacheConfig = field(default_factory=KVCacheConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def normalize(self) -> None:
        self.model.normalize()
        if self.distributed.tp_size < 1:
            raise ValueError("distributed.tp_size 必须 >= 1")
        if self.distributed.ep_size < 1:
            raise ValueError("distributed.ep_size 必须 >= 1")
        if self.kv_cache.block_size <= 0:
            raise ValueError("kv_cache.block_size 必须 > 0")
        if self.scheduler.max_batch_size <= 0:
            raise ValueError("scheduler.max_batch_size 必须 > 0")
        if self.scheduler.prefill_chunk_size < 0:
            raise ValueError("scheduler.prefill_chunk_size 不能为负数")
        if self.kv_cache.compression.enable:
            c = self.kv_cache.compression
            if c.budget <= c.sink_size + c.recent_size:
                raise ValueError("kv 压缩 budget 必须大于 sink_size + recent_size")
            if c.max_seq_len <= c.budget:
                raise ValueError("kv 压缩 max_seq_len 必须大于 budget")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_app_config(payload: dict[str, Any]) -> AppConfig:
    model = ModelConfig(**payload["model"])
    distributed = DistributedConfig(**payload.get("distributed", {}))
    kv_cache_payload = payload.get("kv_cache", {})
    compression = KVCompressionConfig(**kv_cache_payload.get("compression", {}))
    kv_cache = KVCacheConfig(
        block_size=kv_cache_payload.get("block_size", 16),
        num_blocks=kv_cache_payload.get("num_blocks"),
        gpu_memory_utilization=kv_cache_payload.get("gpu_memory_utilization", 0.82),
        reserve_workspace_gb=kv_cache_payload.get("reserve_workspace_gb", 6.0),
        compression=compression,
    )
    scheduler = SchedulerConfig(**payload.get("scheduler", {}))
    server = ServerConfig(**payload.get("server", {}))
    logging = LoggingConfig(**payload.get("logging", {}))
    cfg = AppConfig(
        model=model,
        distributed=distributed,
        kv_cache=kv_cache,
        scheduler=scheduler,
        server=server,
        logging=logging,
    )
    cfg.normalize()
    return cfg


def load_app_config(path: str | Path, overrides: dict[str, Any] | None = None) -> AppConfig:
    cfg_path = Path(path).expanduser().resolve()
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if "model" not in data:
        raise ValueError("配置文件缺少 model 段")
    if overrides:
        data = _merge_dict(data, overrides)
    return _build_app_config(data)
