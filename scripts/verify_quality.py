#!/usr/bin/env python3
"""Reproducible quality & parity verification harness for oxil.

Supports:
  1. Official OpenAI HumanEval (164 Python problems) pass@1 + live decode tok/s
     against a running oxil-server (OpenAI-compatible /v1/chat/completions).
  2. Exact FP32 KL-divergence & greedy bit-exact parity checks via oxil-bench
     (TQ4 vs BF16, DFlash2 L=8 vs L=1, and HYPIC mid-context edit).

Zero third-party Python dependencies (stdlib only).
"""

import argparse
import gzip
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HUMANEVAL_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
DEFAULT_CACHE = Path.home() / ".cache" / "oxil-eval" / "HumanEval.jsonl.gz"


def load_humaneval(path: Path) -> list[dict]:
    """Loads official HumanEval problems, downloading once into cache if needed."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading HumanEval dataset -> {path}")
        urllib.request.urlretrieve(HUMANEVAL_URL, path)
    opener = gzip.open if path.suffix == ".gz" else open
    tasks = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def chat_complete(
    host: str,
    port: int,
    prompt_text: str,
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    reasoning_effort: str | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
) -> dict:
    """Sends one streaming chat request to oxil-server (bypassing HTTP_PROXY)."""
    payload: dict = {
        "model": "qwen4",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert Python programmer. Complete the given Python "
                    "function accurately. Return only valid Python code inside a single "
                    "```python code block with no explanation."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Complete the following Python function. Keep the exact signature "
                    "and all imports.\n\n```python\n" + prompt_text + "\n```"
                ),
            },
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
        payload["enable_thinking"] = reasoning_effort.lower() not in ("off", "none")
    else:
        payload["enable_thinking"] = enable_thinking
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    if seed is not None:
        payload["seed"] = seed
    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=600)
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=body,
        headers={"Content-Type": "application/json"},
    )
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err}")
    ttft_ms = None
    chunks: list[str] = []
    usage: dict = {}
    while True:
        raw = resp.readline()
        if not raw:
            break
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        ev = json.loads(data)
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices", []):
            delta = ch.get("delta") or {}
            if delta.get("reasoning_content") and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if delta.get("content"):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(delta["content"])
    total_ms = (time.perf_counter() - t0) * 1000.0
    conn.close()
    comp_toks = int(usage.get("completion_tokens", 0))
    gen_ms = max(1.0, total_ms - (ttft_ms or total_ms))
    tok_s = (comp_toks - 1) / (gen_ms / 1000.0) if comp_toks > 1 else 0.0
    return {
        "text": "".join(chunks),
        "ttft_ms": ttft_ms or total_ms,
        "total_ms": total_ms,
        "completion_tokens": comp_toks,
        "tok_s": tok_s,
    }


def extract_python_program(prompt: str, entry_point: str, reply: str) -> str:
    """Builds an executable Python program from the model reply and canonical prompt."""
    fence = re.search(r"```(?:python)?\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        code = fence.group(1)
    else:
        open_fence = re.search(r"```(?:python)?\s*\n(.*)", reply, flags=re.DOTALL | re.IGNORECASE)
        code = open_fence.group(1) if open_fence else reply.strip()
    code = code.strip("\n")
    # If the model repeated the full signature, prepend prompt's imports/helpers and use reply def.
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE):
        prefix_lines = []
        for line in prompt.splitlines():
            if re.match(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", line):
                break
            prefix_lines.append(line)
        prefix = "\n".join(prefix_lines)
        return f"{prefix}\n\n{code}\n" if prefix.strip() else f"{code}\n"
    # Otherwise, treat the reply as the indented function body for the prompt signature.
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + ln if ln.strip() else "" for ln in lines]
    return prompt + "\n".join(lines) + "\n"


def check_humaneval_solution(program: str, test_code: str, entry_point: str, timeout_s: float) -> tuple[bool, str]:
    """Executes one HumanEval candidate against official unit tests in an isolated subprocess."""
    full_script = f"{program}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(full_script)
        tmp_path = tmp.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1] if err else f"exit={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, "TimeoutError"
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def run_humaneval(args: argparse.Namespace) -> dict:
    """Runs HumanEval pass@1 against oxil-server and prints live progress."""
    tasks = load_humaneval(Path(args.humaneval_path))
    if args.limit > 0:
        tasks = tasks[: args.limit]
    passed = 0
    total_toks = 0
    tok_s_list: list[float] = []
    ttft_list: list[float] = []
    failures: list[dict] = []
    t_all = time.perf_counter()

    for idx, task in enumerate(tasks, 1):
        res = chat_complete(
            args.host,
            args.port,
            task["prompt"],
            args.max_tokens,
            args.temperature,
            args.enable_thinking,
            reasoning_effort=args.reasoning_effort or None,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
        )
        prog = extract_python_program(task["prompt"], task["entry_point"], res["text"])
        ok, reason = check_humaneval_solution(
            prog, task["test"], task["entry_point"], args.exec_timeout
        )
        if ok:
            passed += 1
        else:
            failures.append({"task_id": task["task_id"], "reason": reason})
        total_toks += res["completion_tokens"]
        if res["tok_s"] > 0:
            tok_s_list.append(res["tok_s"])
        ttft_list.append(res["ttft_ms"])
        if idx % 10 == 0 or idx == len(tasks):
            pct = 100.0 * passed / idx
            avg_tps = sum(tok_s_list) / max(1, len(tok_s_list))
            print(
                f"  [{idx:3d}/{len(tasks)}] pass@1={passed}/{idx} ({pct:5.2f}%) "
                f"| avg={avg_tps:5.1f} tok/s | last={res['tok_s']:5.1f} tok/s "
                f"| ttft={res['ttft_ms']:5.1f} ms"
            )

    wall_s = time.perf_counter() - t_all
    tok_s_sorted = sorted(tok_s_list)
    med_tps = tok_s_sorted[len(tok_s_sorted) // 2] if tok_s_sorted else 0.0
    summary = {
        "benchmark": "HumanEval",
        "reasoning_effort": args.reasoning_effort or ("high" if args.enable_thinking else "off"),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "tasks": len(tasks),
        "passed": passed,
        "pass_at_1_pct": round(100.0 * passed / max(1, len(tasks)), 2),
        "total_completion_tokens": total_toks,
        "mean_decode_tok_s": round(sum(tok_s_list) / max(1, len(tok_s_list)), 2),
        "median_decode_tok_s": round(med_tps, 2),
        "median_ttft_ms": round(sorted(ttft_list)[len(ttft_list) // 2], 1) if ttft_list else 0.0,
        "wall_secs": round(wall_s, 1),
        "failures": failures,
    }
    print("\n=== HumanEval Summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=2))
    if failures:
        print(f"Failures ({len(failures)}):")
        for f in failures[:20]:
            print(f"  - {f['task_id']}: {f['reason']}")
    return summary


def run_kld_parity(args: argparse.Namespace) -> dict:
    """Runs oxil-bench exact FP32 KL (TQ4 vs BF16) + DFlash2 bit-exact greedy parity."""
    cmd = [
        args.bench_bin,
        "qwen4",
        "--model-dir", args.model_dir,
        "--kv-quant", "tq4",
        "--compare-bf16",
        "--warmup",
        "--decode-steps", "128",
    ]
    if args.dflash_dir:
        cmd.extend(["--dflash-dir", args.dflash_dir, "--dflash-q8"])
    if args.tokens_file:
        cmd.extend(["--tokens-file", args.tokens_file])
    print("Running oxil-bench KLD + parity:", " ".join(cmd))
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    df = data.get("dflash_stats") or {}
    summary = {
        "kl_tq4_vs_bf16": data.get("compare_bf16_kl"),
        "bf16_exact_match": data.get("compare_bf16_match"),
        "dflash_exact_match": data.get("dflash_exact_match_count"),
        "dflash_speedup": data.get("dflash_speedup"),
        "dflash_tok_s": df.get("decode_tok_s"),
        "dflash_al": df.get("mean_tokens_per_step"),
        "decode_steps": len(data.get("generated_token_ids", [])),
        "phys_gb": round(data.get("phys_footprint_bytes", 0) / (1024**3), 2),
    }
    print("\n=== KLD & Parity Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="oxil quality, KLD, and HumanEval verification harness")
    p.add_argument("--humaneval", action="store_true", help="Run official HumanEval pass@1")
    p.add_argument("--kld", action="store_true", help="Run oxil-bench TQ4-vs-BF16 KLD & parity")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--humaneval-path", default=str(DEFAULT_CACHE))
    p.add_argument("--limit", type=int, default=0, help="0 = all 164 HumanEval problems")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument(
        "--reasoning-effort",
        default="",
        help="Optional Qwen4 reasoning effort: off, low, high, xhigh",
    )
    p.add_argument("--exec-timeout", type=float, default=5.0)
    p.add_argument("--bench-bin", default="./target/release/oxil-bench")
    p.add_argument("--model-dir", default="")
    p.add_argument("--dflash-dir", default="")
    p.add_argument("--tokens-file", default="")
    p.add_argument("--out-json", default="", help="Optional path to save JSON report")
    args = p.parse_args()

    if not args.humaneval and not args.kld:
        p.error("specify at least one of --humaneval or --kld")

    report: dict = {}
    if args.kld:
        if not args.model_dir:
            p.error("--model-dir is required with --kld")
        report["kld_parity"] = run_kld_parity(args)
    if args.humaneval:
        report["humaneval"] = run_humaneval(args)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.out_json}")


if __name__ == "__main__":
    main()
