#!/usr/bin/env python3
"""Formal thermal soak benchmark for oxil-server on Apple Silicon.

Runs sustained coding decode turns with periodic 8K prefills for N minutes,
sampling Darwin kernel thermal pressure (`com.apple.system.thermalpressurelevel`),
`pmset -g therm`, per-turn decode tok/s, TTFT, and GPU/RAM telemetry.

Zero third-party Python dependencies (stdlib only).
"""

import argparse
import ctypes
import http.client
import json
import os
import subprocess
import time
from pathlib import Path

THERMAL_LABELS = {0: "Nominal", 1: "Moderate", 2: "Heavy", 3: "Trapping", 4: "Sleeping"}

PROMPTS = [
    "Write a complete Python LRU cache class using a doubly linked list and dict with type hints and tests.",
    "Write a clean Rust ring buffer struct with push, pop, len, is_empty, and unit tests.",
    "Write a Python async rate limiter using a token bucket algorithm with type hints and examples.",
    "Write a Rust thread-safe concurrent bounded work queue with clean error handling and tests.",
]


def read_thermal_pressure() -> tuple[int, str]:
    """Reads Darwin kernel thermal pressure level without sudo."""
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        tok = ctypes.c_int(0)
        state = ctypes.c_uint64(0)
        if lib.notify_register_check(b"com.apple.system.thermalpressurelevel", ctypes.byref(tok)) == 0:
            if lib.notify_get_state(tok, ctypes.byref(state)) == 0:
                lvl = int(state.value)
                return lvl, THERMAL_LABELS.get(lvl, f"Level-{lvl}")
    except Exception:
        pass
    return -1, "Unknown"


def read_machine_info() -> dict:
    """Collects Apple Silicon chip, RAM, model, and macOS version."""
    def sysctl(key: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except Exception:
            return "unknown"

    mem_bytes = int(sysctl("hw.memsize") or "0")
    try:
        macos = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    except Exception:
        macos = "unknown"
    return {
        "chip": sysctl("machdep.cpu.brand_string"),
        "model": sysctl("hw.model"),
        "ram_gb": round(mem_bytes / (1024**3)),
        "macos": macos,
    }


def read_health(host: str, port: int) -> dict:
    """Fetches /health telemetry (phys_footprint, gpu_active, memory_pressure)."""
    try:
        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", "replace")
        conn.close()
        if resp.status == 200:
            return json.loads(body)
    except Exception:
        pass
    return {}


def read_pmset_therm() -> str:
    """Captures `pmset -g therm` summary lines."""
    try:
        out = subprocess.check_output(["pmset", "-g", "therm"], text=True, stderr=subprocess.STDOUT)
        return " | ".join(ln.strip() for ln in out.splitlines() if ln.strip())
    except Exception:
        return "unavailable"


def stream_chat(host: str, port: int, prompt: str, max_tokens: int, temperature: float) -> dict:
    """Streams one chat completion and measures TTFT + decode tok/s."""
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "enable_thinking": False,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=300)
    conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err}")
    ttft_ms = None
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
            if (delta.get("content") or delta.get("reasoning_content")) and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    conn.close()
    comp = int(usage.get("completion_tokens", 0))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    gen_ms = max(1.0, total_ms - (ttft_ms or total_ms))
    tok_s = (comp - 1) / (gen_ms / 1000.0) if comp > 1 else 0.0
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp,
        "ttft_ms": ttft_ms or total_ms,
        "total_ms": total_ms,
        "tok_s": tok_s,
    }


def make_8k_prefill_prompt(turn: int) -> str:
    """Creates a fresh ~8K-token code context so prefill hits GPU compute every N turns."""
    blocks = [
        f"pub fn worker_stage_{turn}_{i}(xs: &[f64]) -> f64 {{ xs.iter().map(|v| v * {i + 1}.0).sum() }}\n"
        for i in range(190)
    ]
    return "".join(blocks) + "\nSummarize what these functions compute in one short sentence."


def main() -> None:
    p = argparse.ArgumentParser(description="Formal thermal soak benchmark for oxil-server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--duration-mins", type=float, default=10.0)
    p.add_argument("--max-tokens", type=int, default=450)
    p.add_argument("--prefill-every", type=int, default=12, help="Inject ~8K prefill every N turns")
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    machine = read_machine_info()
    t_start = time.perf_counter()
    deadline = t_start + args.duration_mins * 60.0
    samples: list[dict] = []
    prefills: list[dict] = []

    print(
        f"Thermal Soak ({args.duration_mins:.1f} min) on {machine['chip']} "
        f"{machine['ram_gb']}GB ({machine['model']}, macOS {machine['macos']})"
    )
    print(f"Start pmset therm: {read_pmset_therm()}")
    h0 = read_health(args.host, args.port)
    if h0:
        print(
            f"Start memory: phys={h0.get('phys_footprint_bytes', 0) / (1024**3):.2f} GiB "
            f"gpu={h0.get('gpu_active_bytes', 0) / (1024**3):.2f} GiB "
            f"pressure={h0.get('memory_pressure', 'unknown')}"
        )

    turn = 0
    while time.perf_counter() < deadline:
        turn += 1
        elapsed_s = time.perf_counter() - t_start
        therm_lvl, therm_lbl = read_thermal_pressure()
        if args.prefill_every > 0 and turn % args.prefill_every == 0:
            res = stream_chat(args.host, args.port, make_8k_prefill_prompt(turn), 32, 0.0)
            prefill_tps = res["prompt_tokens"] / (res["ttft_ms"] / 1000.0)
            entry = {
                "turn": turn,
                "elapsed_s": round(elapsed_s, 1),
                "kind": "prefill_8k",
                "prompt_tokens": res["prompt_tokens"],
                "ttft_ms": round(res["ttft_ms"], 1),
                "prefill_tok_s": round(prefill_tps, 1),
                "thermal_level": therm_lvl,
                "thermal_label": therm_lbl,
            }
            prefills.append(entry)
            print(
                f"  [t={elapsed_s:5.0f}s] turn={turn:3d} 8K prefill: {prefill_tps:5.0f} tok/s "
                f"({res['ttft_ms']:.0f} ms) | therm={therm_lbl}({therm_lvl})"
            )
            continue

        prompt = PROMPTS[(turn - 1) % len(PROMPTS)]
        temp = 0.0 if turn % 2 == 1 else 0.6
        res = stream_chat(args.host, args.port, prompt, args.max_tokens, temp)
        entry = {
            "turn": turn,
            "elapsed_s": round(elapsed_s, 1),
            "kind": "decode",
            "temp": temp,
            "completion_tokens": res["completion_tokens"],
            "ttft_ms": round(res["ttft_ms"], 1),
            "tok_s": round(res["tok_s"], 2),
            "thermal_level": therm_lvl,
            "thermal_label": therm_lbl,
        }
        samples.append(entry)
        if turn <= 4 or turn % 4 == 0:
            print(
                f"  [t={elapsed_s:5.0f}s] turn={turn:3d} temp={temp:.1f} "
                f"toks={res['completion_tokens']:3d} | {res['tok_s']:5.1f} tok/s "
                f"| ttft={res['ttft_ms']:5.1f} ms | therm={therm_lbl}({therm_lvl})"
            )

    end_pmset = read_pmset_therm()
    h_end = read_health(args.host, args.port)
    # Bucket decode throughput by minute to quantify sustained thermal drift.
    by_min: dict[int, list[float]] = {}
    max_therm = 0
    for s in samples:
        m = int(s["elapsed_s"] // 60)
        by_min.setdefault(m, []).append(s["tok_s"])
        max_therm = max(max_therm, int(s["thermal_level"]))
    minute_curve = [
        {"minute": m + 1, "turns": len(v), "mean_tok_s": round(sum(v) / len(v), 2)}
        for m, v in sorted(by_min.items())
    ]
    greedy_all = [s["tok_s"] for s in samples if s["temp"] == 0.0]
    first_q = greedy_all[: max(1, len(greedy_all) // 4)]
    last_q = greedy_all[-max(1, len(greedy_all) // 4) :]
    start_tps = sum(first_q) / len(first_q) if first_q else 0.0
    end_tps = sum(last_q) / len(last_q) if last_q else 0.0
    drift_pct = ((end_tps - start_tps) / start_tps * 100.0) if start_tps > 0 else 0.0

    report = {
        "machine": machine,
        "duration_mins": round((time.perf_counter() - t_start) / 60.0, 2),
        "decode_turns": len(samples),
        "prefill_8k_bursts": len(prefills),
        "total_tokens_generated": sum(s["completion_tokens"] for s in samples),
        "greedy_start_tok_s": round(start_tps, 2),
        "greedy_end_tok_s": round(end_tps, 2),
        "thermal_drift_pct": round(drift_pct, 2),
        "max_thermal_level": max_therm,
        "max_thermal_label": THERMAL_LABELS.get(max_therm, str(max_therm)),
        "end_phys_gb": round(h_end.get("phys_footprint_bytes", 0) / (1024**3), 2),
        "end_gpu_gb": round(h_end.get("gpu_active_bytes", 0) / (1024**3), 2),
        "end_memory_pressure": h_end.get("memory_pressure", "unknown"),
        "end_pmset_therm": end_pmset,
        "minute_curve": minute_curve,
        "prefill_8k_samples": prefills,
    }
    print("\n=== Thermal Soak Summary ===")
    print(json.dumps({k: v for k, v in report.items() if k != "prefill_8k_samples"}, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.out_json}")


if __name__ == "__main__":
    main()
