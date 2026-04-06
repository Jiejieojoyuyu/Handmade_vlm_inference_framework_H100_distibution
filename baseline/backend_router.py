#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型路径自动识别与后端路由。"""

from dataclasses import dataclass
from pathlib import Path


HF_CKPT_EXTENSIONS = {".bin", ".ckpt", ".pt", ".pth", ".safetensors"}
TOKENIZER_MARKERS = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
)


@dataclass(frozen=True)
class ModelRoute:
    backend: str
    model_format: str
    original_path: Path
    model_dir: Path | None = None
    checkpoint_path: Path | None = None
    gguf_path: Path | None = None

    @property
    def loader_path(self) -> str:
        if self.model_format == "gguf":
            assert self.gguf_path is not None
            return str(self.gguf_path)
        assert self.model_dir is not None
        return str(self.model_dir)


def detect_model_route(model_path: str) -> ModelRoute:
    path = Path(model_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"模型路径不存在: {path}")

    if path.is_file():
        return _detect_file_route(path)
    if path.is_dir():
        return _detect_dir_route(path)
    raise ValueError(f"不支持的模型路径类型: {path}")


def _detect_file_route(path: Path) -> ModelRoute:
    suffix = path.suffix.lower()
    if suffix == ".gguf":
        return ModelRoute(
            backend="llama_cpp",
            model_format="gguf",
            original_path=path,
            gguf_path=path,
        )

    if suffix not in HF_CKPT_EXTENSIONS:
        raise ValueError(f"不支持的模型文件类型: {path}")

    model_dir = path.parent
    _validate_hf_sidecar_assets(model_dir, checkpoint_path=path)
    return ModelRoute(
        backend="hf",
        model_format="hf_ckpt_file",
        original_path=path,
        model_dir=model_dir,
        checkpoint_path=path,
    )


def _detect_dir_route(path: Path) -> ModelRoute:
    gguf_files = _find_gguf_files(path)
    hf_weight_files = _find_hf_weight_files(path)
    has_hf_config = (path / "config.json").is_file()

    if gguf_files and has_hf_config:
        raise ValueError(
            f"模型目录同时包含 HF 配置和 GGUF 文件，无法自动判定，请传入具体模型文件路径: {path}"
        )

    if len(gguf_files) > 1:
        raise ValueError(
            f"模型目录包含多个 GGUF 文件，无法自动判定，请传入具体模型文件路径: {path}"
        )

    if gguf_files:
        if hf_weight_files:
            raise ValueError(
                f"模型目录同时包含 HF 权重和 GGUF 文件，无法自动判定，请传入具体模型文件路径: {path}"
            )
        return ModelRoute(
            backend="llama_cpp",
            model_format="gguf",
            original_path=path,
            gguf_path=gguf_files[0],
        )

    if has_hf_config and hf_weight_files:
        return ModelRoute(
            backend="hf",
            model_format="hf_dir",
            original_path=path,
            model_dir=path,
        )

    if has_hf_config:
        raise ValueError(
            f"模型目录包含 config.json 但未发现权重文件（*.safetensors/*.bin/*.ckpt/*.pt/*.pth）: {path}"
        )

    raise ValueError(f"无法识别模型目录格式: {path}")


def _find_gguf_files(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".gguf")


def _find_hf_weight_files(path: Path) -> list[Path]:
    return sorted(
        p
        for p in path.iterdir()
        if p.is_file()
        and p.suffix.lower() in HF_CKPT_EXTENSIONS
        and p.suffix.lower() != ".gguf"
    )


def _validate_hf_sidecar_assets(model_dir: Path, checkpoint_path: Path) -> None:
    if not (model_dir / "config.json").is_file():
        raise ValueError(
            f"单文件 checkpoint 需要同目录提供 config.json，当前未找到: {checkpoint_path}"
        )
    if not any((model_dir / marker).exists() for marker in TOKENIZER_MARKERS):
        raise ValueError(
            f"单文件 checkpoint 需要同目录提供 tokenizer 相关文件，当前未找到: {checkpoint_path}"
        )
