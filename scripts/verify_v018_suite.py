#!/usr/bin/env python3
"""Swap- and thermal-aware quality + multi-context verification suite for OXIL v0.1.8."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from v018_coding_tasks import CODING_TASKS


def _run_cmd(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=5)
        return out.strip()
    except Exception:
        return ""


class HostHealthMonitor:
    """Samples macOS swap, thermal state, and oxil-server footprint before/after every test."""

    def __init__(self, base_url: str, log_path: Path) -> None:
        self.base_url = base_url.rstrip("/")
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_swap_mb = self._read_swap_mb()

    @staticmethod
    def _read_swap_mb() -> float:
        raw = _run_cmd(["sysctl", "-n", "vm.swapusage"])
        m = re.search(r"used\s*=\s*([0-9.]+)([MG])", raw)
        if not m:
            return 0.0
        val = float(m.group(1))
        return val * 1024.0 if m.group(2) == "G" else val

    @staticmethod
    def _read_thermal() -> str:
        raw = _run_cmd(["pmset", "-g", "therm"])
        if "CPU_Speed_Limit" in raw:
            m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", raw)
            if m:
                return f"limit={m.group(1)}%"
        return "nominal"

    def _read_health(self) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=5) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            return {}

    def sample(self, tag: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        swap_mb = self._read_swap_mb()
        health = self._read_health()
        phys_gb = health.get("phys_gb")
        if phys_gb is None and health.get("phys_footprint_bytes"):
            phys_gb = round(health["phys_footprint_bytes"] / (1024**3), 2)
        entry = {
            "ts": round(time.time(), 2),
            "tag": tag,
            "swap_used_mb": round(swap_mb, 1),
            "swap_delta_mb": round(swap_mb - self.baseline_swap_mb, 1),
            "thermal": self._read_thermal(),
            "phys_gb": phys_gb,
            "kv_mode": health.get("kv_mode"),
            "ple_offload": health.get("ple_offload"),
            "gpu_tier": health.get("gpu_tier"),
        }
        if extra:
            entry.update(extra)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry

    def cooldown_if_needed(self, sample: dict[str, Any], max_pause_s: float = 15.0) -> None:
        if sample.get("thermal", "nominal") != "nominal" or sample.get("swap_delta_mb", 0.0) > 256.0:
            print(
                f"  [health] pause {max_pause_s:.0f}s: thermal={sample.get('thermal')} "
                f"swap_delta={sample.get('swap_delta_mb')} MB",
                flush=True,
            )
            time.sleep(max_pause_s)


def post_chat(
    base_url: str,
    payload: dict[str, Any],
    timeout_s: float = 300.0,
) -> tuple[dict[str, Any], float]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return data, elapsed_ms


def build_context_text(target_tokens: int, needle_a: str, needle_b: str) -> str:
    """Builds realistic unique-section technical text scaled to approximately `target_tokens`."""
    # Dense hex/timestamp telemetry archives tokenize at ~1.82 chars/token on Qwen4 BPE.
    approx_chars = int(target_tokens * 1.82)
    chunks: list[str] = [
        "Below is an engineering telemetry archive. Read every section carefully.\n\n"
    ]
    total = len(chunks[0])
    idx = 0
    inserted_a = False
    inserted_b = False
    while total < approx_chars:
        if not inserted_a and total >= approx_chars * 0.23:
            sec = f"### Record {idx} [METADATA]\nARCHIVE_BUILD_ID = {needle_a}\n\n"
            inserted_a = True
        elif not inserted_b and total >= approx_chars * 0.78:
            sec = f"### Record {idx} [METADATA]\nARCHIVE_CHECKSUM_TAG = {needle_b}\n\n"
            inserted_b = True
        else:
            h = (idx * 2654435761) & 0xFFFFFFFF
            sec = (
                f"### Record {idx} (shard_{idx % 64})\n"
                f"fn check_window_{idx}(v: u64) -> u64 {{ (v ^ 0x{h:08x}u64).rotate_left({idx % 31 + 1}) }}\n"
                f"Metric snapshot: p50={12 + (idx % 40)}ms, qdepth={idx % 16}, crc=0x{h:08x}.\n\n"
            )
        chunks.append(sec)
        total += len(sec)
        idx += 1
    if not inserted_a:
        chunks.append(f"ARCHIVE_BUILD_ID = {needle_a}\n")
    if not inserted_b:
        chunks.append(f"ARCHIVE_CHECKSUM_TAG = {needle_b}\n")
    return "".join(chunks)


def run_multicontext(
    base_url: str,
    model_id: str,
    mon: HostHealthMonitor,
    ctx_sizes: list[int],
) -> dict[str, Any]:
    results = []
    for ctx in ctx_sizes:
        needle_a = f"OXIL-BUILD-{ctx}-7391"
        needle_b = f"OXIL-TAG-{ctx}-4826"
        doc = build_context_text(ctx, needle_a, needle_b)
        q1 = (
            f"{doc}\nReply ONLY with the exact values of ARCHIVE_BUILD_ID and ARCHIVE_CHECKSUM_TAG, "
            "separated by a single space."
        )
        t_pre = mon.sample(f"ctx_{ctx}_before")
        mon.cooldown_if_needed(t_pre)
        cold_timeout = max(600.0, ctx / 120.0)
        resp1, wall1_ms = post_chat(
            base_url,
            {
                "model": model_id,
                "messages": [{"role": "user", "content": q1}],
                "temperature": 0.0,
                "max_tokens": 64,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout_s=cold_timeout,
        )
        msg1 = resp1["choices"][0]["message"]["content"]
        usage1 = resp1.get("usage", {})
        hit_a = needle_a in msg1
        hit_b = needle_b in msg1

        # Warm Turn 2 follow-up on the exact same session to measure HotSession TTFT + decode speed!
        resp2, wall2_ms = post_chat(
            base_url,
            {
                "model": model_id,
                "messages": [
                    {"role": "user", "content": q1},
                    {"role": "assistant", "content": msg1},
                    {
                        "role": "user",
                        "content": "Now write a concise 80-word summary of what the archive contains and include both ARCHIVE_BUILD_ID and ARCHIVE_CHECKSUM_TAG.",
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 160,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout_s=300.0,
        )
        msg2 = resp2["choices"][0]["message"]["content"]
        usage2 = resp2.get("usage", {})
        t_post = mon.sample(f"ctx_{ctx}_after")
        ptok = usage1.get("prompt_tokens") or 0
        prompt_range_ok = (ctx < 1024) or (0.65 * ctx <= ptok <= 1.50 * ctx)
        row = {
            "target_ctx": ctx,
            "prompt_tokens": ptok,
            "prompt_range_ok": prompt_range_ok,
            "cold_wall_ms": round(wall1_ms, 1),
            "needles_ok": int(hit_a) + int(hit_b),
            "warm_prompt_tokens": usage2.get("prompt_tokens"),
            "warm_completion_tokens": usage2.get("completion_tokens"),
            "warm_wall_ms": round(wall2_ms, 1),
            "warm_tok_s": round(
                (usage2.get("completion_tokens", 0) / max(wall2_ms / 1000.0, 1e-6)), 1
            ),
            "warm_needles_ok": int(needle_a in msg2) + int(needle_b in msg2),
            "phys_gb": t_post.get("phys_gb"),
            "swap_delta_mb": t_post.get("swap_delta_mb"),
        }
        if row["needles_ok"] < 2:
            row["cold_reply_preview"] = msg1[:240]
        if row["warm_needles_ok"] < 2:
            row["warm_reply_preview"] = msg2[:240]
        results.append(row)
        print(
            f"  [ctx={ctx:>5}] tok={row['prompt_tokens']} cold={row['cold_wall_ms']}ms "
            f"needles={row['needles_ok']}/2 warm={row['warm_wall_ms']}ms "
            f"({row['warm_tok_s']} tok/s, {row['warm_needles_ok']}/2) "
            f"phys={row['phys_gb']}G swap_d={row['swap_delta_mb']}M",
            flush=True,
        )
    return {"suite": "multicontext", "results": results}


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return "\n\n".join(blocks)
    return text


def run_coding(
    base_url: str,
    model_id: str,
    mon: HostHealthMonitor,
    limit: int,
    thinking: bool,
) -> dict[str, Any]:
    tasks = CODING_TASKS[:limit]
    passed = 0
    details = []
    speeds = []
    for name, prompt, tests in tasks:
        resp, wall_ms = post_chat(
            base_url,
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "system",
                        "content": "Return clean, bug-free Python 3 code inside a ```python block. No external packages.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 2048 if thinking else 768,
                "chat_template_kwargs": {"enable_thinking": thinking},
            },
            timeout_s=240.0,
        )
        content = resp["choices"][0]["message"].get("content") or ""
        usage = resp.get("usage", {})
        comp = usage.get("completion_tokens", 0)
        tps = comp / max(wall_ms / 1000.0, 1e-6)
        speeds.append(tps)
        code = extract_python_code(content)
        script = f"{code}\n\n{tests}\nprint('__OXIL_TEST_OK__')\n"
        ok = False
        err = ""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(script)
            tmp_path = tf.name
        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                timeout=8,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            ok = proc.returncode == 0 and bool(lines) and lines[-1] == "__OXIL_TEST_OK__"
            if not ok:
                err = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["failed"]
                err = err[0][:160]
        except Exception as exc:
            err = str(exc)[:160]
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        if ok:
            passed += 1
        details.append(
            {
                "name": name,
                "pass": ok,
                "tokens": comp,
                "tok_s": round(tps, 1),
                "err": err,
            }
        )
        print(
            f"  [code {len(details):>2}/{len(tasks)}] {name:<26} {'PASS' if ok else 'FAIL'} "
            f"({comp} tok, {tps:.1f} tok/s){(' :: ' + err) if err else ''}",
            flush=True,
        )
    s = mon.sample("coding_done", {"pass": passed, "total": len(tasks)})
    return {
        "suite": "coding",
        "thinking": thinking,
        "passed": passed,
        "total": len(tasks),
        "pass_rate": round(passed / max(len(tasks), 1), 4),
        "median_tok_s": round(statistics.median(speeds), 1) if speeds else 0.0,
        "swap_delta_mb": s.get("swap_delta_mb"),
        "details": details,
    }


def run_agentic(base_url: str, model_id: str, mon: HostHealthMonitor) -> dict[str, Any]:
    """5-turn coding agent session with 12 JSON-schema tools, bool coercion, and hot_rewind."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "set_config_flag",
                "description": "Sets a boolean feature flag and a string label on a module.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "module": {"type": "string"},
                        "enabled": {"type": "boolean"},
                        "literal_label": {
                            "type": "string",
                            "description": "Exact raw text tag (must remain a string even if 'True').",
                        },
                    },
                    "required": ["module", "enabled", "literal_label"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Reads a repository file by path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
    ]
    for i in range(10):
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": f"repo_tool_{i}",
                    "description": f"Auxiliary repository analysis helper #{i}.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string"},
                            "verbose": {"type": "boolean"},
                        },
                        "required": ["target"],
                    },
                },
            }
        )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a precise coding agent. Use the declared tools when asked."},
        {
            "role": "user",
            "content": (
                "Call `set_config_flag` with module='scheduler', enabled=true, and literal_label='True'."
            ),
        },
    ]
    r1, ms1 = post_chat(
        base_url,
        {
            "model": model_id,
            "messages": messages,
            "tools": tools,
            "temperature": 0.0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    msg1 = r1["choices"][0]["message"]
    tcalls = msg1.get("tool_calls") or []
    schema_bool_ok = False
    schema_str_ok = False
    call_id = "call_1"
    if tcalls:
        call_id = tcalls[0].get("id", "call_1")
        try:
            args = json.loads(tcalls[0]["function"]["arguments"])
        except (KeyError, TypeError, json.JSONDecodeError):
            args = {}
        if isinstance(args, dict):
            schema_bool_ok = isinstance(args.get("enabled"), bool) and args.get("enabled") is True
            schema_str_ok = (
                isinstance(args.get("literal_label"), str) and args.get("literal_label") == "True"
            )

    # Multi-turn replay (Turn 2..5) exercising hot_live & hot_rewind.
    messages.append(msg1)
    if tcalls:
        messages.append(
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"status": "ok"})}
        )
    turn_ms = [round(ms1, 1)]
    for turn in range(2, 6):
        messages.append(
            {"role": "user", "content": f"Turn {turn}: acknowledge module='scheduler' status in one sentence."}
        )
        rt, mst = post_chat(
            base_url,
            {
                "model": model_id,
                "messages": messages,
                "tools": tools,
                "temperature": 0.0,
                "max_tokens": 64,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        messages.append(rt["choices"][0]["message"])
        turn_ms.append(round(mst, 1))

    # Explicit hot_rewind check: edit Turn 5 user prompt (prefix Turns 1..4 stays intact!).
    messages[-2] = {"role": "user", "content": "Turn 5 (edited): state only the module name."}
    messages.pop()
    r_rw, ms_rw = post_chat(
        base_url,
        {
            "model": model_id,
            "messages": messages,
            "tools": tools,
            "temperature": 0.0,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    rewind_ok = "scheduler" in (r_rw["choices"][0]["message"].get("content") or "").lower()
    mon.sample("agentic_done")
    out = {
        "suite": "agentic",
        "tool_calls_emitted": len(tcalls),
        "schema_bool_ok": schema_bool_ok,
        "schema_str_ok": schema_str_ok,
        "turn_wall_ms": turn_ms,
        "hot_rewind_ms": round(ms_rw, 1),
        "hot_rewind_ok": rewind_ok,
    }
    print(f"  [agentic] {json.dumps(out)}", flush=True)
    return out


def run_length_flush(base_url: str, model_id: str, mon: HostHealthMonitor) -> dict[str, Any]:
    """Verifies FinishReason::Length across speculative boundaries (max_tokens = 1, 2, 5, 7, 8, 17)."""
    checks = []
    all_ok = True
    for budget in [1, 2, 5, 7, 8, 17]:
        resp, _ = post_chat(
            base_url,
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "Count sequentially from 1 to 200 separated by commas without stopping.",
                    }
                ],
                "temperature": 0.0,
                "max_tokens": budget,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        fr = resp["choices"][0].get("finish_reason")
        ct = resp.get("usage", {}).get("completion_tokens", 0)
        ok = fr == "length" and ct == budget
        all_ok = all_ok and ok
        checks.append({"budget": budget, "completion_tokens": ct, "finish_reason": fr, "ok": ok})
    mon.sample("length_flush_done")
    print(f"  [length-flush] all_ok={all_ok} checks={checks}", flush=True)
    return {"suite": "length-flush", "all_ok": all_ok, "checks": checks}


def run_stochastic(base_url: str, model_id: str, mon: HostHealthMonitor) -> dict[str, Any]:
    """5-seed stochastic test (temp=1.0, presence_penalty=1.5) measuring thinking & coherence."""
    seeds = []
    for seed in range(101, 106):
        resp, wall_ms = post_chat(
            base_url,
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain why a lock-free ring buffer requires acquire/release memory ordering in 4 crisp bullet points.",
                    }
                ],
                "temperature": 1.0,
                "presence_penalty": 1.5,
                "seed": seed,
                "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            timeout_s=240.0,
        )
        msg = resp["choices"][0]["message"]
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        ct = resp.get("usage", {}).get("completion_tokens", 0)
        seeds.append(
            {
                "seed": seed,
                "reasoning_chars": len(reasoning),
                "content_chars": len(content),
                "tokens": ct,
                "tok_s": round(ct / max(wall_ms / 1000.0, 1e-6), 1),
            }
        )
    zero_think = sum(1 for s in seeds if s["reasoning_chars"] == 0)
    mon.sample("stochastic_done")
    out = {"suite": "stochastic", "zero_think": zero_think, "seeds": seeds}
    print(f"  [stochastic] zero_think={zero_think}/5 seeds={seeds}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="OXIL v0.1.8 quality & multi-context verification suite")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="")
    ap.add_argument(
        "--suite",
        default="multicontext,agentic,length-flush",
        help="Comma-separated: multicontext,coding,agentic,length-flush,stochastic,all",
    )
    ap.add_argument("--ctx", default="256,1024,4096,22300,64000")
    ap.add_argument("--coding-limit", type=int, default=30)
    ap.add_argument("--coding-think", action="store_true")
    ap.add_argument("--out-dir", default="/tmp/oxil_v018_audit")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mon = HostHealthMonitor(args.url, out_dir / "telemetry.jsonl")

    health = mon._read_health()
    if not health:
        print(f"ERROR: cannot reach {args.url}/health", file=sys.stderr)
        return 2
    model_id = args.model or health.get("model_id") or "default"
    print(
        f"Connected to {args.url} | model={model_id} kv={health.get('kv_mode')} "
        f"ple={health.get('ple_offload')} tier={health.get('gpu_tier')} phys={health.get('phys_gb')}G",
        flush=True,
    )

    suites = (
        ["multicontext", "coding", "agentic", "length-flush", "stochastic"]
        if args.suite.strip() == "all"
        else [s.strip() for s in args.suite.split(",") if s.strip()]
    )
    report: dict[str, Any] = {"health": health, "suites": {}}
    if "multicontext" in suites:
        ctx_list = [int(x) for x in args.ctx.split(",") if x.strip()]
        report["suites"]["multicontext"] = run_multicontext(args.url, model_id, mon, ctx_list)
    if "coding" in suites:
        report["suites"]["coding"] = run_coding(
            args.url, model_id, mon, args.coding_limit, args.coding_think
        )
    if "agentic" in suites:
        report["suites"]["agentic"] = run_agentic(args.url, model_id, mon)
    if "length-flush" in suites:
        report["suites"]["length-flush"] = run_length_flush(args.url, model_id, mon)
    if "stochastic" in suites:
        report["suites"]["stochastic"] = run_stochastic(args.url, model_id, mon)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote audit summary to {summary_path}", flush=True)

    failures: list[str] = []
    if "multicontext" in report["suites"]:
        for r in report["suites"]["multicontext"].get("results", []):
            if r.get("needles_ok", 0) < 2 or r.get("warm_needles_ok", 0) < 2:
                failures.append(
                    f"multicontext ctx={r.get('target_ctx')} needles cold={r.get('needles_ok')}/2 warm={r.get('warm_needles_ok')}/2"
                )
            if not r.get("prompt_range_ok", True):
                failures.append(
                    f"multicontext ctx={r.get('target_ctx')} prompt_tokens={r.get('prompt_tokens')} out of range"
                )
    if "coding" in report["suites"]:
        cr = report["suites"]["coding"]
        if cr.get("passed", 0) < cr.get("total", 0):
            failures.append(f"coding {cr.get('passed')}/{cr.get('total')}")
    if "agentic" in report["suites"]:
        ag = report["suites"]["agentic"]
        if not (ag.get("schema_bool_ok") and ag.get("schema_str_ok") and ag.get("hot_rewind_ok")):
            failures.append(f"agentic failed: {ag}")
    if "length-flush" in report["suites"]:
        if not report["suites"]["length-flush"].get("all_ok"):
            failures.append("length-flush failed")
    if "stochastic" in report["suites"]:
        st = report["suites"]["stochastic"]
        if st.get("zero_think", 0) > 1:
            failures.append(f"stochastic zero_think={st.get('zero_think')}/5")
    if failures:
        print(f"AUDIT FAILED: {'; '.join(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
