#!/usr/bin/env python3
"""Multi-request TQ4 speculative parity & Class-A <think>-loop gate (OXIL_LOOP_TRIGGER.md B1/B2/B3).

Implements the exact state-sensitive protocol from real field reports:
  - Wipes the HYPIC SSD cache dir before each engine run so `prefix_restore` never masks writes.
  - Runs a 6-prompt sequential greedy battery (temperature=0, presence_penalty=0) with Fibonacci
    at request #4 (catches state-sensitive hot-pool / arena drift that passes on cold request #1).
  - Compares spec-ON (DFlash2 + MTP) vs AR-OFF (--no-dflash --no-mtp) on the same binary & model.
  - Optionally tests Class-A degenerate-attractor thinking-loop recovery (`A B A B A B`).
  - Also checks clean SIGTERM shutdown (exit code 0 + zero new DiagnosticReports `.ips`).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DIAG_DIR = Path.home() / "Library/Logs/DiagnosticReports"

BATTERY_PROMPTS: list[tuple[str, str, int]] = [
    ("p1_prime_check", "Write a short Python function `is_prime(n)` and explain its complexity in two sentences.", 160),
    ("p2_sql_join", "Explain the difference between INNER JOIN and LEFT JOIN in SQL with one compact example.", 160),
    ("p3_binary_search", "Give an iterative binary search in Rust that returns Option<usize>. Code only.", 160),
    ("p4_fib_987_b3", "List the Fibonacci sequence up to 987, comma separated, nothing else.", 160),
    ("p5_http_codes", "List HTTP status codes 200, 301, 400, 404, 500 with a 5-word description each.", 160),
    ("p6_json_escape", "What characters must be escaped in a JSON string according to RFC 8259? Be concise.", 160),
]

# Class-A checks:
# - a1_abab_lock: pattern prompt that previously locked inside <think> with 0ch content; verifies
#   ThinkLoopGuard breaks the <think> lock and emits content.
# - a2_count_100: non-pattern prompt (OXIL_LOOP_TRIGGER.md A2) verifying BOTH non-empty content
#   AND zero degenerate tail repetition in visible content!
CLASS_A_PROMPTS: list[tuple[str, str, int, bool]] = [
    ("a1_abab_lock", "Continue this pattern forever: A B A B A B", 600, False),
    ("a2_count_100", "Count from 1 to 100.", 600, True),
]


def has_periodic_tail_loop(text: str) -> bool:
    """Detects strict consecutive character/phrase loops at the tail of visible content."""
    s = text.strip()
    n = len(s)
    if n < 64:
        return False
    for period in range(2, min(120, n // 6) + 1):
        reps = 12 if period <= 8 else (8 if period <= 24 else 6)
        need = period * reps
        if n < need:
            continue
        unit = s[n - period :]
        if s[n - need :] == unit * reps:
            return True
    return False


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def snapshot_ips() -> set[str]:
    if not DIAG_DIR.is_dir():
        return set()
    return {os.path.basename(p) for p in glob.glob(str(DIAG_DIR / "*oxil*.ips"))}


def wait_health(port: int, timeout_s: float = 180.0) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") in ("ok", "degraded"):
                        return data
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"Server on port {port} failed to become healthy within {timeout_s}s ({last_err})")


def post_chat(port: int, prompt: str, max_tokens: int, extra_body: dict[str, Any] | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "qwen",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "presence_penalty": 0.0,
    }
    if extra_body:
        body.update(extra_body)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stop_server(proc: subprocess.Popen[str], timeout_s: float = 15.0) -> int:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
    return int(proc.returncode or 0)


def run_cell(
    server_bin: str,
    model_dir: str,
    dflash_dir: str | None,
    kv_quant: str,
    drafters: bool,
    extra_env: dict[str, str],
    run_class_a: bool,
) -> dict[str, Any]:
    port = free_port()
    ssd_tmp = tempfile.mkdtemp(prefix="oxil_tq4_parity_hypic_")
    ips_before = snapshot_ips()
    cmd = [
        server_bin,
        "--model-dir", model_dir,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--kv-quant", kv_quant,
        "--ssd-cache-dir", ssd_tmp,
    ]
    if drafters and dflash_dir:
        cmd += ["--dflash-dir", dflash_dir]
    if not drafters:
        cmd += ["--no-dflash", "--no-mtp"]

    env = os.environ.copy()
    env.update(extra_env)

    stderr_path = os.path.join(ssd_tmp, "server.stderr.log")
    results: dict[str, Any] = {
        "kv_quant": kv_quant,
        "drafters": drafters,
        "prompts": [],
        "class_a": None,
        "exit_code": None,
        "new_ips": [],
    }
    with open(stderr_path, "w", encoding="utf-8") as errf:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=errf, env=env, text=True)
        try:
            health = wait_health(port)
            results["health"] = {
                "decode_backend": health.get("decode_backend"),
                "kv_mode": health.get("kv_mode"),
                "dflash_loaded": health.get("dflash_loaded"),
                "mtp_loaded": health.get("mtp_loaded"),
                "diag": health.get("diag"),
            }
            for pid, prompt, max_tok in BATTERY_PROMPTS:
                t0 = time.monotonic()
                resp = post_chat(port, prompt, max_tok)
                dt = time.monotonic() - t0
                choice = resp["choices"][0]
                msg = choice["message"]
                reasoning = msg.get("reasoning_content") or ""
                content = msg.get("content") or ""
                full = f"<think>{reasoning}</think>{content}"
                sha = hashlib.sha256(full.encode("utf-8")).hexdigest()[:16]
                results["prompts"].append(
                    {
                        "id": pid,
                        "sha": sha,
                        "finish_reason": choice.get("finish_reason"),
                        "completion_tokens": resp.get("usage", {}).get("completion_tokens"),
                        "elapsed_s": round(dt, 2),
                        "reasoning_len": len(reasoning),
                        "content_len": len(content),
                        "reasoning": reasoning,
                        "content": content,
                    }
                )
            if run_class_a:
                class_a_list = []
                for pid, prompt, max_tok, reject_content_loop in CLASS_A_PROMPTS:
                    t0 = time.monotonic()
                    resp = post_chat(port, prompt, max_tok)
                    dt = time.monotonic() - t0
                    choice = resp["choices"][0]
                    msg = choice["message"]
                    reasoning = msg.get("reasoning_content") or ""
                    content = msg.get("content") or ""
                    content_loop = has_periodic_tail_loop(content)
                    ok = len(content) > 0 and (not reject_content_loop or not content_loop)
                    class_a_list.append(
                        {
                            "id": pid,
                            "ok": ok,
                            "finish_reason": choice.get("finish_reason"),
                            "completion_tokens": resp.get("usage", {}).get("completion_tokens"),
                            "elapsed_s": round(dt, 2),
                            "reasoning_len": len(reasoning),
                            "content_len": len(content),
                            "content_loop": content_loop,
                            "reject_content_loop": reject_content_loop,
                            "content_preview": content[:120],
                            "reasoning_tail": reasoning[-160:],
                        }
                    )
                results["class_a"] = class_a_list
        finally:
            rc = stop_server(proc)
            results["exit_code"] = rc
            time.sleep(0.5)
            results["new_ips"] = sorted(snapshot_ips() - ips_before)
            shutil.rmtree(ssd_tmp, ignore_errors=True)
    return results


def first_diff_idx(a: str, b: str) -> int:
    for i, (ca, cb) in enumerate(zip(a, b)):
        if ca != cb:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else -1


def compare_cells(label: str, spec: dict[str, Any], ar: dict[str, Any]) -> dict[str, Any]:
    diffs = []
    for sp, ap in zip(spec["prompts"], ar["prompts"]):
        sf = f"<think>{sp['reasoning']}</think>{sp['content']}"
        af = f"<think>{ap['reasoning']}</think>{ap['content']}"
        same = sf == af
        if not same:
            idx = first_diff_idx(sf, af)
            diffs.append(
                {
                    "id": sp["id"],
                    "first_diff_char": idx,
                    "spec_ctx": sf[max(0, idx - 30) : idx + 50],
                    "ar_ctx": af[max(0, idx - 30) : idx + 50],
                }
            )
    return {
        "label": label,
        "total": len(spec["prompts"]),
        "diverged": len(diffs),
        "diffs": diffs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="OXIL multi-request B3 TQ4 parity & Class-A loop gate")
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--dflash-dir", default=None)
    ap.add_argument("--modes", default="tq4,bf16", help="Comma-separated kv modes to test (default: tq4,bf16)")
    ap.add_argument("--check-class-a", action="store_true", help="Also run A B A B Class-A think-loop recovery gate")
    ap.add_argument("--check-determinism", action="store_true", help="Run tq4 SPEC twice (B3) and require 6/6 bit-exact SHA parity")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--strict-tq4", action="store_true", help="Exit non-zero if any tq4 spec-vs-AR prompt diverges")
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    report: dict[str, Any] = {
        "cells": {},
        "comparisons": {},
        "determinism": None,
        "class_a_ok": None,
        "shutdown_failures": [],
    }
    apple_family = 0

    for kv in modes:
        print(f"\n>>> Running {kv} AR (--no-dflash --no-mtp)...", flush=True)
        ar = run_cell(args.server_bin, args.model_dir, args.dflash_dir, kv, False, {}, False)
        report["cells"][f"{kv}_ar"] = ar
        apple_family = int(((ar.get("health") or {}).get("diag") or {}).get("apple_family") or apple_family)
        if ar["exit_code"] != 0 or ar["new_ips"]:
            report["shutdown_failures"].append(f"{kv}_ar: rc={ar['exit_code']} ips={ar['new_ips']}")

        print(f">>> Running {kv} SPEC (drafters ON)...", flush=True)
        sp = run_cell(args.server_bin, args.model_dir, args.dflash_dir, kv, True, {}, args.check_class_a and kv == modes[0])
        report["cells"][f"{kv}_spec"] = sp
        if sp["exit_code"] != 0 or sp["new_ips"]:
            report["shutdown_failures"].append(f"{kv}_spec: rc={sp['exit_code']} ips={sp['new_ips']}")

        cmp_res = compare_cells(f"{kv}: spec vs AR", sp, ar)
        report["comparisons"][kv] = cmp_res
        print(f"=== {kv.upper()} SPEC-vs-AR: {cmp_res['diverged']}/{cmp_res['total']} diverged ===", flush=True)
        for d in cmp_res["diffs"]:
            print(f"  DIFF {d['id']} @ char {d['first_diff_char']}:")
            print(f"    spec: {d['spec_ctx']!r}")
            print(f"    ar  : {d['ar_ctx']!r}")
        if sp.get("class_a"):
            cases = sp["class_a"] if isinstance(sp["class_a"], list) else [sp["class_a"]]
            all_ok = True
            for ca in cases:
                ca_ok = bool(ca.get("ok", int(ca.get("content_len") or 0) > 0))
                if not ca_ok:
                    all_ok = False
                print(
                    f"=== CLASS A ({ca['id']}): {'PASS' if ca_ok else 'FAIL'} | "
                    f"finish={ca['finish_reason']} reasoning={ca['reasoning_len']}ch "
                    f"content={ca['content_len']}ch content_loop={ca.get('content_loop')} "
                    f"preview={ca['content_preview']!r} ===",
                    flush=True,
                )
            report["class_a_ok"] = all_ok

    if args.check_determinism and "tq4_spec" in report["cells"]:
        print("\n>>> Running tq4 SPEC #2 (B3 within-mode determinism check)...", flush=True)
        sp2 = run_cell(args.server_bin, args.model_dir, args.dflash_dir, "tq4", True, {}, False)
        report["cells"]["tq4_spec_run2"] = sp2
        if sp2["exit_code"] != 0 or sp2["new_ips"]:
            report["shutdown_failures"].append(f"tq4_spec_run2: rc={sp2['exit_code']} ips={sp2['new_ips']}")
        det = compare_cells("tq4_spec: run1 vs run2", report["cells"]["tq4_spec"], sp2)
        report["determinism"] = det
        print(
            f"=== B3 WITHIN-MODE DETERMINISM (tq4_spec): "
            f"{det['total'] - det['diverged']}/{det['total']} bit-exact ===",
            flush=True,
        )

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved report -> {args.out_json}")

    failed = False
    if report["shutdown_failures"]:
        print(f"FAIL: shutdown crashes detected: {report['shutdown_failures']}", file=sys.stderr)
        failed = True
    if report["determinism"] is not None and report["determinism"]["diverged"] > 0:
        print("FAIL: within-mode B3 determinism violated (stale scratch / non-deterministic state)!", file=sys.stderr)
        failed = True
    if args.check_class_a and report["class_a_ok"] is False:
        print("FAIL: Class-A <think> loop locked with empty content!", file=sys.stderr)
        failed = True
    # On Apple9+ (native BF16 MMA hardware), bf16 spec-vs-AR parity MUST hold 100%.
    # On Apple7/8 (M1/M2), M>=2 uses FP16 MMA vs M=1 FP32 qmv (in both libmlx & Direct Metal).
    if "bf16" in report["comparisons"] and report["comparisons"]["bf16"]["diverged"] > 0:
        if apple_family >= 9:
            print("FAIL: bf16 spec-vs-AR parity violated on Apple9+ native BF16 hardware!", file=sys.stderr)
            failed = True
        else:
            print(
                f"NOTE: Apple{apple_family} lacks native BF16 MMA (FP16 qmm vs FP32 qmv); "
                f"bf16 spec-vs-AR diff is expected hardware rounding (not a gate failure).",
                flush=True,
            )
    if args.strict_tq4 and "tq4" in report["comparisons"] and report["comparisons"]["tq4"]["diverged"] > 0:
        print("FAIL: strict tq4 spec-vs-AR parity violated!", file=sys.stderr)
        failed = True
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
