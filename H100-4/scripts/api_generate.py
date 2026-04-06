#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


DEFAULT_SYSTEM_PROMPT = (
    "你是一个严谨的推理框架助手。"
    "请直接用中文回答用户问题，不要复述题目，不要输出 Thinking Process、Reasoning、分析过程、草稿、自检、步骤、<think>、</think>、用户：、assistant: 或其他角色模板标记。"
    "只输出最终回答，必要时分点。"
)
DEFAULT_STOP_STRINGS = [
    "用户：",
    "用户:",
    "assistant:",
    "Assistant:",
    "user:",
    "User:",
    "<think>",
    "</think>",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Call H100-4 HTTP API and pretty-print the result")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8010/v1/generate")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--prompt-file", type=str, default=None)
    parser.add_argument("--system-prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--stop-token-id", type=int, action="append", default=[])
    parser.add_argument("--stop-string", type=str, action="append", default=[])
    parser.add_argument("--no-default-stop-strings", action="store_true")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--show-raw", action="store_true")
    parser.add_argument("--raw-output", type=str, default=None)
    return parser.parse_args()


def load_prompt(args: argparse.Namespace) -> str:
    if args.prompt is not None:
        return args.prompt
    if args.prompt_file:
        return Path(args.prompt_file).read_text(encoding="utf-8").strip()
    data = sys.stdin.read().strip()
    if data:
        return data
    raise ValueError("请通过 --prompt、--prompt-file 或 stdin 提供 prompt")


def build_payload(args: argparse.Namespace, prompt: str) -> dict:
    stop_strings = [] if args.no_default_stop_strings else list(DEFAULT_STOP_STRINGS)
    for item in args.stop_string:
        value = item.strip()
        if value and value not in stop_strings:
            stop_strings.append(value)
    return {
        "prompt": prompt,
        "system_prompt": args.system_prompt,
        "max_new_tokens": args.max_new_tokens,
        "stream": args.stream,
        "use_chat_template": not args.no_chat_template,
        "stop_token_ids": args.stop_token_id,
        "stop_strings": stop_strings,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
    }


def post_json(url: str, payload: dict, timeout: float):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout)


def print_non_stream_result(result: dict, *, show_raw: bool) -> None:
    print("=== Output ===")
    print(result.get("output_text", ""))
    print()
    print("=== Usage ===")
    print(json.dumps(result.get("usage", {}), ensure_ascii=False, indent=2))
    print()
    print("=== Metrics ===")
    print(json.dumps(result.get("metrics", {}), ensure_ascii=False, indent=2))
    if show_raw:
        print()
        print("=== Raw JSON ===")
        print(json.dumps(result, ensure_ascii=False, indent=2))


def _parse_sse_event(event_name: str, data_lines: list[str]) -> tuple[str, dict]:
    payload_text = "\n".join(data_lines).strip()
    payload = json.loads(payload_text) if payload_text else {}
    return event_name or "message", payload


def print_stream_result(response, *, show_raw: bool) -> None:
    current_event = ""
    current_data: list[str] = []
    saw_output_header = False
    done_payload: dict | None = None

    for raw_line in response:
        line = raw_line.decode("utf-8")
        stripped = line.rstrip("\r\n")
        if not stripped:
            if current_event or current_data:
                event_name, payload = _parse_sse_event(current_event, current_data)
                if event_name == "token":
                    if not saw_output_header:
                        print("=== Output ===")
                        saw_output_header = True
                    text = payload.get("text", "")
                    if text:
                        print(text, end="", flush=True)
                elif event_name == "done":
                    done_payload = payload.get("data", payload)
                elif event_name == "error":
                    raise RuntimeError(payload.get("message", "stream error"))
            current_event = ""
            current_data = []
            continue
        if stripped.startswith("event:"):
            current_event = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("data:"):
            current_data.append(stripped.split(":", 1)[1].lstrip())

    if saw_output_header:
        print()
        print()
    if done_payload is not None:
        print("=== Usage ===")
        print(json.dumps(done_payload.get("usage", {}), ensure_ascii=False, indent=2))
        print()
        print("=== Metrics ===")
        print(json.dumps(done_payload.get("metrics", {}), ensure_ascii=False, indent=2))
        if show_raw:
            print()
            print("=== Raw JSON ===")
            print(json.dumps(done_payload, ensure_ascii=False, indent=2))


def main() -> int:
    args = parse_args()
    try:
        prompt = load_prompt(args)
        payload = build_payload(args, prompt)
        with post_json(args.url, payload, args.timeout) as response:
            if args.stream:
                print_stream_result(response, show_raw=args.show_raw)
                return 0

            body = response.read().decode("utf-8")
            if args.raw_output:
                Path(args.raw_output).write_text(body, encoding="utf-8")
            result = json.loads(body)
            print_non_stream_result(result, show_raw=args.show_raw)
            return 0
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"[HTTP {exc.code}] {detail}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"[ERROR] JSON decode failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
