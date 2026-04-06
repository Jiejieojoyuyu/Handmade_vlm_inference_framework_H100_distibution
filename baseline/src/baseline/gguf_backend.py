#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GGUF / llama.cpp 推理适配层。"""

import time
from dataclasses import dataclass

from .backend_router import detect_model_route
from .config import MAX_NEW_TOKENS, SEED
from .token_cache import GGUFTokenCache


try:
    from llama_cpp import Llama
except ImportError:  # pragma: no cover - 仅在运行时环境缺依赖时触发
    Llama = None


try:
    import pynvml
except ImportError:  # pragma: no cover - 仅在运行时环境缺依赖时触发
    pynvml = None


@dataclass
class GGUFServiceMetrics:
    prompt: str
    output: str
    input_tokens: int
    output_tokens: int
    service_latency_ms: float
    service_ttft_ms: float


class _PeakMemoryTracker:
    def __init__(self, device_index: int = 0):
        self._handle = None
        self._peak_bytes = 0

        if pynvml is None:
            return

        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self.sample()
        except Exception:
            self._handle = None

    def sample(self):
        if self._handle is None:
            return
        try:
            used = pynvml.nvmlDeviceGetMemoryInfo(self._handle).used
        except Exception:
            return
        self._peak_bytes = max(self._peak_bytes, used)

    def peak_gb(self):
        if self._handle is None:
            return None
        return round(self._peak_bytes / 1e9, 3)


class GGUFBackend:
    backend = "llama_cpp"
    model_format = "gguf"

    def __init__(self, model_path: str, token_cache_size: int = 2048):
        if Llama is None:
            raise ImportError(
                "未安装 llama_cpp_python，无法加载 GGUF 模型。请先安装 llama-cpp-python。"
            )

        route = detect_model_route(model_path)
        if route.model_format != "gguf" or route.gguf_path is None:
            raise ValueError(f"GGUFBackend 仅支持 GGUF 模型路径，收到: {model_path}")

        self.route = route
        self.model_path = str(route.gguf_path)
        self.memory_tracker = _PeakMemoryTracker()
        self.token_cache_size = token_cache_size

        print(f"[INFO] 加载 GGUF 模型: {self.model_path}")
        self.model = Llama(
            model_path=self.model_path,
            n_ctx=0,
            n_gpu_layers=0,
            seed=SEED,
            verbose=False,
        )
        self.token_cache = GGUFTokenCache(self.model, max_entries=token_cache_size)
        self.memory_tracker.sample()
        print(f"[INFO] GGUF 加载完成 | n_ctx={self.model.n_ctx()} | backend=llama_cpp")

    def close(self):
        model = getattr(self, "model", None)
        if model is None:
            return
        try:
            model.close()
        except Exception:
            pass
        self.model = None

    def __del__(self):  # pragma: no cover - 解释器退出时兜底
        try:
            self.close()
        except Exception:
            pass

    def infer_single(
        self,
        prompt: str,
        max_new_tokens: int = MAX_NEW_TOKENS,
        enable_stream: bool = False,
        stream_label: str | None = None,
    ) -> dict:
        metrics = self.generate_service_metrics(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            enable_stream=enable_stream,
            stream_label=stream_label,
        )
        total_latency_ms = metrics.service_latency_ms
        ttft_ms = metrics.service_ttft_ms
        decode_tokens = max(metrics.output_tokens - 1, 0)
        decode_latency_ms = max(total_latency_ms - ttft_ms, 0.0)
        throughput_tps = metrics.output_tokens / (total_latency_ms / 1000) if total_latency_ms > 0 else 0.0
        prefill_tps = metrics.input_tokens / (ttft_ms / 1000) if ttft_ms > 0 else 0.0
        decode_tps = decode_tokens / (decode_latency_ms / 1000) if decode_latency_ms > 0 and decode_tokens > 0 else 0.0
        return {
            "prompt": prompt,
            "output": metrics.output,
            "input_tokens": metrics.input_tokens,
            "output_tokens": metrics.output_tokens,
            "total_latency_ms": round(total_latency_ms, 2),
            "ttft_ms": round(ttft_ms, 2),
            "throughput_tps": round(throughput_tps, 2),
            "prefill_latency_ms": round(ttft_ms, 2),
            "decode_latency_ms": round(decode_latency_ms, 2),
            "prefill_tokens": metrics.input_tokens,
            "decode_tokens": decode_tokens,
            "prefill_tps": round(prefill_tps, 2),
            "decode_tps": round(decode_tps, 2),
            "backend": self.backend,
            "model_format": self.model_format,
        }

    def infer_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = MAX_NEW_TOKENS,
        enable_stream: bool = False,
        label_prefix: str = "seq",
    ) -> list[dict]:
        results = []
        for idx, prompt in enumerate(prompts):
            results.append(
                self.infer_single(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    enable_stream=enable_stream,
                    stream_label=f"[{label_prefix}{idx}]",
                )
            )
        return results

    def generate_service_metrics(
        self,
        prompt: str,
        max_new_tokens: int = MAX_NEW_TOKENS,
        enable_stream: bool = False,
        stream_label: str | None = None,
    ) -> GGUFServiceMetrics:
        token_cache_entry = self.token_cache.tokenize_prompt(prompt)
        prompt_tokens = list(token_cache_entry.token_ids)

        generated_ids: list[int] = []
        prev_text = ""
        first_token_time = None
        eos_token_id = self.model.token_eos()

        self.memory_tracker.sample()
        t_start = time.perf_counter()
        generator = self.model.generate(
            prompt_tokens,
            temp=0.0,
            repeat_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            reset=True,
        )

        for token in generator:
            now = time.perf_counter()
            token_id = int(token)
            generated_ids.append(token_id)
            self.memory_tracker.sample()

            if first_token_time is None:
                first_token_time = now

            if enable_stream:
                current_text = self._decode_tokens(generated_ids)
                delta = current_text[len(prev_text):] if current_text.startswith(prev_text) else current_text
                prev_text = current_text
                print(f"  {stream_label or '[seq]'} {delta}", end="", flush=True)

            if len(generated_ids) >= max_new_tokens or token_id == eos_token_id:
                break

        t_end = time.perf_counter()
        if first_token_time is None:
            first_token_time = t_end

        output_text = self._decode_tokens(generated_ids)
        return GGUFServiceMetrics(
            prompt=prompt,
            output=output_text,
            input_tokens=token_cache_entry.prompt_tokens,
            output_tokens=len(generated_ids),
            service_latency_ms=(t_end - t_start) * 1000,
            service_ttft_ms=(first_token_time - t_start) * 1000,
        )

    def token_cache_stats(self):
        return self.token_cache.stats()

    def peak_gpu_mem_gb(self):
        self.memory_tracker.sample()
        return self.memory_tracker.peak_gb()

    def _decode_tokens(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        return self.model.detokenize(token_ids, special=False).decode("utf-8", errors="ignore")
