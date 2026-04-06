#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Optional


REPO_ROOT = Path(__file__).resolve().parent
CURRENT_DIR = REPO_ROOT / "sii_project" / "baseline"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmark_compare_results"
DEFAULT_RUNNER_PYTHON = (
    REPO_ROOT / "baseline" / ".venv" / "bin" / "python"
    if (REPO_ROOT / "baseline" / ".venv" / "bin" / "python").exists()
    else Path(sys.executable)
)
TARGETS = ("baseline", "current", "current_dynamic")
HIGHER_IS_BETTER = {"overall_throughput_tps"}
LOWER_IS_BETTER = {
    "wall_time_sec",
    "avg_latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "p99_latency_ms",
    "avg_ttft_ms",
    "p95_ttft_ms",
    "peak_gpu_mem_gb",
    "avg_queue_wait_ms",
    "avg_service_latency_ms",
    "p95_service_latency_ms",
    "avg_service_ttft_ms",
    "p95_service_ttft_ms",
}
COMMON_METRICS = (
    "overall_throughput_tps",
    "wall_time_sec",
    "avg_latency_ms",
    "p95_latency_ms",
    "avg_ttft_ms",
    "p95_ttft_ms",
    "peak_gpu_mem_gb",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="统一对比原始 baseline、当前实现普通 benchmark 和当前 dynamic benchmark"
    )
    parser.add_argument("--model_path", type=str, required=True, help="模型本地路径")
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=None,
        help="统一使用的 prompt 文件路径；不传则自动探测常见位置",
    )
    parser.add_argument(
        "--num_prompts",
        type=int,
        default=None,
        help="仅取前 N 条 prompt 做对比，便于快速实验",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=TARGETS,
        default=list(TARGETS),
        help="需要运行的目标实现",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="对比结果输出目录",
    )
    parser.add_argument(
        "--python_executable",
        type=str,
        default=str(DEFAULT_RUNNER_PYTHON),
        help="运行子 benchmark 的 Python 解释器",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="三套实现统一使用的最大生成 token 数",
    )
    parser.add_argument(
        "--baseline_device",
        type=str,
        default="cuda:0",
        choices=["auto", "cpu", "mps", "cuda:0"],
        help="原始 baseline 使用的 device 参数",
    )
    parser.add_argument(
        "--baseline_dtype",
        type=str,
        default="float16",
        choices=["auto", "float16", "float32", "bfloat16"],
        help="原始 baseline 使用的 dtype 参数",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default=None,
        choices=["fp16", "int8", "int4", "gptq", "awq"],
        help="当前实现使用的量化方式",
    )
    parser.add_argument("--num_blocks", type=int, default=4096, help="当前实现 KV 物理块总数")
    parser.add_argument("--token_cache_size", type=int, default=2048, help="当前实现 Token 缓存大小")
    parser.add_argument("--max_batch_size", type=int, default=8, help="dynamic benchmark 的最大 batch 大小")
    parser.add_argument(
        "--max_batch_prefill_tokens",
        type=int,
        default=4096,
        help="dynamic benchmark 的单轮准入 prompt token 上限",
    )
    parser.add_argument(
        "--baseline_dir",
        type=str,
        default=None,
        help="可选：显式指定原始 baseline 所在目录；若不传则自动从 baseline/ 或 base.zip 推断",
    )
    parser.add_argument(
        "--baseline_zip",
        type=str,
        default=None,
        help="可选：显式指定原始 baseline zip；若 baseline_dir 不存在则尝试解压",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_model_path(model_path: str) -> str:
    expanded = Path(model_path).expanduser()
    looks_like_path = expanded.exists() or "/" in model_path or model_path.startswith(".") or model_path.startswith("~")
    return str(expanded.resolve()) if looks_like_path else model_path


def resolve_prompt_file(
    prompt_file: Optional[str],
    num_prompts: Optional[int],
    output_dir: Path,
    baseline_dir: Path,
) -> tuple[Path, int]:
    if prompt_file:
        candidate = Path(prompt_file).expanduser().resolve()
    else:
        candidates = [
            CURRENT_DIR / "prompts.jsonl",
            REPO_ROOT / "sii_project" / "prompts.jsonl",
            baseline_dir / "prompts.jsonl",
            REPO_ROOT / "baseline" / "prompts.jsonl",
        ]
        candidate = next((path.resolve() for path in candidates if path.exists()), None)
        if candidate is None:
            searched = "\n".join(str(path) for path in candidates)
            raise FileNotFoundError(
                "未找到 prompts.jsonl。已检查这些位置：\n"
                f"{searched}\n"
                "可以显式传入 --prompt_file /path/to/prompts.jsonl"
            )

    prompt_file = candidate
    if not prompt_file.exists():
        raise FileNotFoundError(f"prompt 文件不存在: {prompt_file}")

    lines = [line for line in prompt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"prompt 文件为空: {prompt_file}")

    if num_prompts is None or num_prompts >= len(lines):
        return prompt_file, len(lines)

    if num_prompts <= 0:
        raise ValueError("--num_prompts 必须大于 0")

    subset_path = output_dir / f"prompt_subset_{num_prompts}.jsonl"
    subset_path.write_text("\n".join(lines[:num_prompts]) + "\n", encoding="utf-8")
    return subset_path, num_prompts


def locate_baseline_dir(search_root: Path) -> Optional[Path]:
    if not search_root.exists():
        return None

    if search_root.is_dir():
        benchmark_path = search_root / "benchmark.py"
        inference_path = search_root / "baseline_inference.py"
        if benchmark_path.exists() and inference_path.exists():
            return search_root

        for benchmark_path in search_root.rglob("benchmark.py"):
            candidate = benchmark_path.parent
            if (candidate / "baseline_inference.py").exists():
                return candidate
    return None


def extract_baseline_zip(zip_path: Path, output_dir: Path) -> Path:
    extract_root = output_dir / "_baseline_from_zip"
    marker = extract_root / ".extracted_from"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == str(zip_path):
        baseline_dir = locate_baseline_dir(extract_root)
        if baseline_dir is not None:
            return baseline_dir

    ensure_dir(extract_root)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_root)

    marker.write_text(str(zip_path), encoding="utf-8")
    baseline_dir = locate_baseline_dir(extract_root)
    if baseline_dir is None:
        raise FileNotFoundError(f"已解压 {zip_path}，但未找到原始 baseline 目录")
    return baseline_dir


def resolve_baseline_dir(args, output_dir: Path) -> Path:
    explicit_dir = Path(args.baseline_dir).resolve() if args.baseline_dir else None
    if explicit_dir is not None:
        baseline_dir = locate_baseline_dir(explicit_dir)
        if baseline_dir is None:
            raise FileNotFoundError(f"--baseline_dir 中未找到 benchmark.py 与 baseline_inference.py: {explicit_dir}")
        return baseline_dir

    zip_candidates = []
    if args.baseline_zip:
        zip_candidates.append(Path(args.baseline_zip).resolve())
    zip_candidates.extend([
        REPO_ROOT / "base.zip",
        REPO_ROOT / "baseline.zip",
        REPO_ROOT / "sii_project" / "base.zip",
        REPO_ROOT / "sii_project" / "baseline.zip",
    ])

    for zip_path in zip_candidates:
        if zip_path.exists():
            return extract_baseline_zip(zip_path, output_dir)

    local_dir = locate_baseline_dir(REPO_ROOT / "baseline")
    if local_dir is not None:
        return local_dir

    raise FileNotFoundError("未找到原始 baseline 目录，也未找到可解压的 base.zip / baseline.zip")


def build_command(
    target: str,
    args,
    prompt_file: Path,
    output_file: Path,
    baseline_dir: Path,
) -> tuple[list[str], Path]:
    model_path = normalize_model_path(args.model_path)
    prompt_file_str = str(prompt_file)
    output_file_str = str(output_file)

    if target == "baseline":
        script = baseline_dir / "benchmark.py"
        baseline_cli = inspect_baseline_cli(baseline_dir)
        cmd = [
            args.python_executable,
            str(script),
            "--model_path", model_path,
            "--prompt_file", prompt_file_str,
            "--output", output_file_str,
        ]
        if baseline_cli["supports_device"]:
            cmd.extend(["--device", args.baseline_device])
        if baseline_cli["supports_dtype"]:
            cmd.extend(["--dtype", args.baseline_dtype])
        if baseline_cli["supports_max_new_tokens"]:
            cmd.extend(["--max_new_tokens", str(args.max_new_tokens)])
        else:
            hardcoded = baseline_cli["hardcoded_max_new_tokens"]
            if hardcoded is not None and args.max_new_tokens != hardcoded:
                raise ValueError(
                    "原始 baseline 不支持 --max_new_tokens 参数，且其内部写死的 "
                    f"MAX_NEW_TOKENS={hardcoded}，与你请求的 {args.max_new_tokens} 不一致。"
                )
        return cmd, script.parent

    if target == "current":
        script = CURRENT_DIR / "benchmark.py"
        cmd = [
            args.python_executable,
            str(script),
            "--model_path", model_path,
            "--prompt_file", prompt_file_str,
            "--output", output_file_str,
            "--num_blocks", str(args.num_blocks),
            "--token_cache_size", str(args.token_cache_size),
            "--max_new_tokens", str(args.max_new_tokens),
        ]
        if args.quantization is not None:
            cmd.extend(["--quantization", args.quantization])
        return cmd, script.parent

    if target == "current_dynamic":
        script = CURRENT_DIR / "dynamic_batch_benchmark.py"
        cmd = [
            args.python_executable,
            str(script),
            "--model_path", model_path,
            "--prompt_file", prompt_file_str,
            "--output", output_file_str,
            "--max_new_tokens", str(args.max_new_tokens),
            "--max_batch_size", str(args.max_batch_size),
            "--max_batch_prefill_tokens", str(args.max_batch_prefill_tokens),
            "--num_blocks", str(args.num_blocks),
            "--token_cache_size", str(args.token_cache_size),
        ]
        if args.quantization is not None:
            cmd.extend(["--quantization", args.quantization])
        return cmd, script.parent

    raise ValueError(f"未知 target: {target}")


def load_summary(output_file: Path) -> tuple[dict, dict]:
    payload = json.loads(output_file.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "summary" in payload and "results" in payload:
        return payload["summary"], payload
    if isinstance(payload, dict):
        return payload, payload
    raise ValueError(f"无法解析 benchmark 输出: {output_file}")


def inspect_baseline_cli(baseline_dir: Path) -> dict:
    benchmark_path = baseline_dir / "benchmark.py"
    inference_path = baseline_dir / "baseline_inference.py"
    benchmark_src = benchmark_path.read_text(encoding="utf-8")
    inference_src = inference_path.read_text(encoding="utf-8") if inference_path.exists() else ""

    hardcoded_max_new_tokens = None
    match = re.search(r"MAX_NEW_TOKENS\s*=\s*(\d+)", benchmark_src)
    if match is None:
        match = re.search(r"MAX_NEW_TOKENS\s*=\s*(\d+)", inference_src)
    if match is not None:
        hardcoded_max_new_tokens = int(match.group(1))

    return {
        "supports_device": '"--device"' in benchmark_src,
        "supports_dtype": '"--dtype"' in benchmark_src,
        "supports_max_new_tokens": '"--max_new_tokens"' in benchmark_src,
        "hardcoded_max_new_tokens": hardcoded_max_new_tokens,
    }


def compare_metric(metric: str, baseline_value, current_value):
    if not isinstance(baseline_value, (int, float)) or not isinstance(current_value, (int, float)):
        return None

    delta = current_value - baseline_value
    ratio = None if baseline_value == 0 else current_value / baseline_value

    improvement_pct = None
    if baseline_value != 0:
        if metric in HIGHER_IS_BETTER:
            improvement_pct = (current_value - baseline_value) / baseline_value * 100
        elif metric in LOWER_IS_BETTER:
            improvement_pct = (baseline_value - current_value) / baseline_value * 100

    return {
        "baseline": round(baseline_value, 4),
        "current": round(current_value, 4),
        "delta": round(delta, 4),
        "ratio": round(ratio, 4) if ratio is not None else None,
        "improvement_pct": round(improvement_pct, 2) if improvement_pct is not None else None,
    }


def build_comparison(summaries: dict[str, dict]) -> dict[str, dict]:
    baseline_summary = summaries.get("baseline")
    if baseline_summary is None:
        return {}

    comparison = {}
    for target, summary in summaries.items():
        if target == "baseline":
            continue

        target_cmp = {}
        for metric in COMMON_METRICS:
            if metric in baseline_summary and metric in summary:
                metric_cmp = compare_metric(metric, baseline_summary[metric], summary[metric])
                if metric_cmp is not None:
                    target_cmp[metric] = metric_cmp

        for metric in (
            "avg_queue_wait_ms",
            "avg_service_latency_ms",
            "p95_service_latency_ms",
            "avg_service_ttft_ms",
            "p95_service_ttft_ms",
        ):
            if metric in summary:
                target_cmp[metric] = {"current": summary[metric]}

        comparison[target] = target_cmp
    return comparison


def print_summary(summaries: dict[str, dict], comparison: dict[str, dict], baseline_dir: Path, prompt_file: Path, prompt_count: int):
    title = {
        "baseline": "原始 baseline",
        "current": "当前实现 benchmark",
        "current_dynamic": "当前实现 dynamic benchmark",
    }
    print("\n" + "=" * 80)
    print(" Benchmark 对比汇总")
    print("=" * 80)
    print(f"  原始 baseline 目录 : {baseline_dir}")
    print(f"  当前实现目录       : {CURRENT_DIR}")
    print(f"  prompt 文件        : {prompt_file}")
    print(f"  prompt 数量        : {prompt_count}")
    print("=" * 80)

    for target in TARGETS:
        summary = summaries.get(target)
        if summary is None:
            continue
        print(f"\n[{title[target]}]")
        for metric in COMMON_METRICS:
            if metric in summary:
                print(f"  {metric}: {summary[metric]}")

    if comparison:
        print("\n" + "-" * 80)
        print(" 相对原始 baseline 的变化")
        print("-" * 80)
        for target in ("current", "current_dynamic"):
            target_cmp = comparison.get(target)
            if not target_cmp:
                continue
            print(f"\n[{title[target]}]")
            for metric in COMMON_METRICS:
                metric_cmp = target_cmp.get(metric)
                if not metric_cmp:
                    continue
                improvement = metric_cmp.get("improvement_pct")
                improvement_text = f"{improvement:+.2f}%" if improvement is not None else "N/A"
                print(
                    f"  {metric}: current={metric_cmp['current']} | "
                    f"baseline={metric_cmp['baseline']} | improve={improvement_text}"
                )
            for metric in (
                "avg_queue_wait_ms",
                "avg_service_latency_ms",
                "p95_service_latency_ms",
                "avg_service_ttft_ms",
                "p95_service_ttft_ms",
            ):
                if metric in target_cmp:
                    print(f"  {metric}: {target_cmp[metric]['current']}")
    print("=" * 80)


def main():
    args = parse_args()
    output_dir = ensure_dir(Path(args.output_dir).resolve())
    baseline_dir = resolve_baseline_dir(args, output_dir)
    prompt_file, prompt_count = resolve_prompt_file(
        args.prompt_file,
        args.num_prompts,
        output_dir,
        baseline_dir,
    )

    summaries = {}
    raw_outputs = {}
    commands = {}

    for target in args.targets:
        output_file = output_dir / f"{target}.json"
        cmd, run_cwd = build_command(target, args, prompt_file, output_file, baseline_dir)
        commands[target] = {
            "cmd": cmd,
            "cwd": str(run_cwd),
            "output_file": str(output_file),
        }

        print(f"\n[RUN] {target}")
        print("      " + " ".join(cmd))
        subprocess.run(cmd, cwd=run_cwd, check=True)

        summary, raw_output = load_summary(output_file)
        summaries[target] = summary
        raw_outputs[target] = raw_output

    comparison = build_comparison(summaries)
    print_summary(summaries, comparison, baseline_dir, prompt_file, prompt_count)

    compare_payload = {
        "meta": {
            "model_path": normalize_model_path(args.model_path),
            "prompt_file": str(prompt_file),
            "prompt_count": prompt_count,
            "targets": list(args.targets),
            "baseline_dir": str(baseline_dir),
            "current_dir": str(CURRENT_DIR),
            "output_dir": str(output_dir),
            "max_new_tokens": args.max_new_tokens,
            "quantization": args.quantization,
            "num_blocks": args.num_blocks,
            "token_cache_size": args.token_cache_size,
            "max_batch_size": args.max_batch_size,
            "max_batch_prefill_tokens": args.max_batch_prefill_tokens,
            "python": args.python_executable,
        },
        "commands": commands,
        "summaries": summaries,
        "comparison_vs_baseline": comparison,
    }

    compare_file = output_dir / "compare_summary.json"
    compare_file.write_text(
        json.dumps(compare_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[INFO] 对比汇总已保存至: {compare_file}")


if __name__ == "__main__":
    main()
