#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_accuracy.py
====================
精度评测脚本

使用方式：
  # 评测基线
  python evaluate_accuracy.py --model_path /path/to/model --eval_file ceval_subset.jsonl
"""

import argparse
import json
import time
from pathlib import Path

from _bootstrap import setup_path

setup_path()

from baseline.attention import install_paged_attention
from baseline.backend_router import detect_model_route
from baseline.config import NUM_BLOCKS
from baseline.gguf_backend import GGUFBackend
from baseline.inference import infer_single
from baseline.model_utils import build_paged_context, install_torch_compile_ffn, load_model
from baseline.token_cache import HFTokenCache

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_FILE = PROJECT_ROOT / "data" / "datasets" / "ceval_subset.jsonl"
ACCURACY_DROP_LIMIT = 0.05


def load_eval_data(eval_file: str) -> list:
    """加载 C-Eval 格式数据集"""
    data = []
    with open(eval_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    print(f"[INFO] 已加载 {len(data)} 道评测题（来自 {eval_file}）")
    return data


def build_prompt(item: dict) -> str:
    return (
        "以下是一道单选题，请直接回答选项字母（A/B/C/D），不要有任何解释。\n\n"
        f"题目：{item['question']}\n"
        f"A. {item['A']}\n"
        f"B. {item['B']}\n"
        f"C. {item['C']}\n"
        f"D. {item['D']}\n"
        "答案："
    )


def extract_answer(output: str) -> str:
    for ch in output.strip():
        if ch.upper() in ("A", "B", "C", "D"):
            return ch.upper()
    return "X"


def run_accuracy_eval(
    tokenizer,
    model,
    ctx,
    eval_data: list,
    *,
    token_cache: HFTokenCache | None = None,
) -> dict:
    print(f"\n[Accuracy] 开始精度评测，共 {len(eval_data)} 道题...")
    print("-" * 60)

    token_cache = token_cache or HFTokenCache(tokenizer)
    correct = 0
    wrong_cases = []
    t_start = time.perf_counter()

    for i, item in enumerate(eval_data):
        prompt = build_prompt(item)
        res = infer_single(
            tokenizer,
            model,
            prompt,
            ctx,
            token_cache=token_cache,
        )
        pred = extract_answer(res["output"])
        gold = item["answer"].upper()
        is_correct = pred == gold

        if is_correct:
            correct += 1
        else:
            wrong_cases.append({
                "id": item.get("id", i),
                "question": item["question"][:60] + "...",
                "pred": pred,
                "gold": gold,
            })

        if (i + 1) % 20 == 0 or (i + 1) == len(eval_data):
            acc_so_far = correct / (i + 1)
            print(
                f"  [{i+1:4d}/{len(eval_data)}]  "
                f"当前准确率: {acc_so_far*100:.1f}%  "
                f"正确: {correct}  错误: {i+1-correct}"
            )

    accuracy = correct / len(eval_data)
    result = {
        "total": len(eval_data),
        "correct": correct,
        "wrong": len(eval_data) - correct,
        "accuracy": round(accuracy, 4),
        "accuracy_pct": round(accuracy * 100, 2),
        "eval_time_sec": round(time.perf_counter() - t_start, 2),
        "wrong_cases": wrong_cases[:10],
    }
    result.update(token_cache.stats())
    return result


def run_accuracy_eval_backend(backend: GGUFBackend, eval_data: list) -> dict:
    print(f"\n[Accuracy] 开始精度评测，共 {len(eval_data)} 道题...")
    print("-" * 60)

    correct = 0
    wrong_cases = []
    t_start = time.perf_counter()

    for i, item in enumerate(eval_data):
        prompt = build_prompt(item)
        res = backend.infer_single(prompt)
        pred = extract_answer(res["output"])
        gold = item["answer"].upper()

        if pred == gold:
            correct += 1
        else:
            wrong_cases.append({
                "id": item.get("id", i),
                "question": item["question"][:60] + "...",
                "pred": pred,
                "gold": gold,
            })

        if (i + 1) % 20 == 0 or (i + 1) == len(eval_data):
            acc_so_far = correct / (i + 1)
            print(
                f"  [{i+1:4d}/{len(eval_data)}]  "
                f"当前准确率: {acc_so_far*100:.1f}%  "
                f"正确: {correct}  错误: {i+1-correct}"
            )

    accuracy = correct / len(eval_data)
    result = {
        "total": len(eval_data),
        "correct": correct,
        "wrong": len(eval_data) - correct,
        "accuracy": round(accuracy, 4),
        "accuracy_pct": round(accuracy * 100, 2),
        "eval_time_sec": round(time.perf_counter() - t_start, 2),
        "wrong_cases": wrong_cases[:10],
        "backend": backend.backend,
        "model_format": backend.model_format,
    }
    result.update(backend.token_cache_stats())
    return result


def print_accuracy_result(result: dict, baseline_acc: float = None):
    """格式化打印精度评测结果"""
    print("\n" + "=" * 60)
    print(" 精度评测结果")
    print("=" * 60)
    print(f"  总题数       : {result['total']}")
    print(f"  答对题数     : {result['correct']}")
    print(f"  答错题数     : {result['wrong']}")
    print(f"  准确率       : {result['accuracy_pct']:.2f}%")
    print(f"  评测耗时     : {result['eval_time_sec']} sec")
    if "backend" in result:
        print(f"  推理后端     : {result['backend']}")
    if "model_format" in result:
        print(f"  模型格式     : {result['model_format']}")
    if "token_cache_hits" in result:
        print(f"  Token缓存命中: {result['token_cache_hits']}")
        print(f"  Token缓存未命中: {result['token_cache_misses']}")
        print(f"  Token缓存命中率: {result['token_cache_hit_rate']}")

    if baseline_acc is not None:
        drop = baseline_acc - result["accuracy"]
        status = "达标" if drop <= ACCURACY_DROP_LIMIT else "超标（扣分）"
        print("-" * 60)
        print(f"  基线准确率   : {baseline_acc*100:.2f}%")
        print(f"  精度下降     : {drop*100:.2f}% （上限 {ACCURACY_DROP_LIMIT*100:.0f}%）")
        print(f"  精度约束状态 : {status}")
        if drop > ACCURACY_DROP_LIMIT:
            print("  [警告] 精度损失超过阈值，「优化效果」评分将扣 50%！")

    print("=" * 60)


def parse_args():
    parser = argparse.ArgumentParser(description="C-Eval 精度评测")
    parser.add_argument("--model_path", type=str, required=True, help="模型本地路径")
    parser.add_argument(
        "--eval_file",
        type=str,
        default=str(DEFAULT_EVAL_FILE),
        help="评测数据集路径（默认：ceval_subset.jsonl）",
    )
    parser.add_argument(
        "--baseline_acc",
        type=float,
        default=None,
        help="基线准确率（0~1），用于判断精度是否达标，例如 --baseline_acc 0.72",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="结果保存路径（JSON），例如 accuracy_baseline.json",
    )
    parser.add_argument(
        "--num_blocks",
        type=int,
        default=NUM_BLOCKS,
        help="Paged KV 物理块总数",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default=None,
        choices=["fp16", "int8", "int4", "gptq", "awq"],
        help="量化方式：fp16（默认）/ int8 / int4 / gptq / awq",
    )
    parser.add_argument(
        "--compile_ffn",
        action="store_true",
        help="启用 torch.compile 编译每层 FFN/MLP（默认关闭）",
    )
    parser.add_argument(
        "--token_cache_size",
        type=int,
        default=2048,
        help="Token 缓存最大条目数",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    route = detect_model_route(args.model_path)
    eval_data = load_eval_data(args.eval_file)
    backend = None

    if route.backend == "hf":
        tokenizer, model = load_model(args.model_path, quantization=args.quantization)
        token_cache = HFTokenCache(tokenizer, max_entries=args.token_cache_size)
        ctx = build_paged_context(model, num_blocks=args.num_blocks)
        install_paged_attention(model, ctx)
        install_torch_compile_ffn(
            model,
            ctx=ctx,
            enabled=args.compile_ffn,
            decode_only=True,
        )
        result = run_accuracy_eval(
            tokenizer,
            model,
            ctx,
            eval_data,
            token_cache=token_cache,
        )
        result["backend"] = "hf"
        result["model_format"] = route.model_format
    else:
        backend = GGUFBackend(args.model_path, token_cache_size=args.token_cache_size)
        result = run_accuracy_eval_backend(backend, eval_data)

    print_accuracy_result(result, args.baseline_acc)

    if args.output:
        out = {k: v for k, v in result.items() if k != "wrong_cases"}
        out["wrong_cases_count"] = result["wrong"]
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\n[INFO] 结果已保存至: {args.output}")

    if backend is not None:
        backend.close()
