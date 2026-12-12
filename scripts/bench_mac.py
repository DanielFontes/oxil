#!/usr/bin/env python3
"""One-command reproducible Apple Silicon benchmark for oxil-server.

Auto-detects chip, RAM, macOS version, and loaded model from GET /health, then
runs a standardized 6-gate benchmark suite (Cold Req #1, Coding Greedy, Coding
temp=0.6, Tool+Think, 16K Cold Prefill + Turn 2 Hot, and 8K HYPIC Mid-Edit)
and prints a shareable TUI + Markdown results card.

Zero third-party Python dependencies (stdlib only).
"""

import argparse
import http.client
import json
import subprocess
import time
from pathlib import Path


def machine_specs() -> dict:
    def sysctl(key: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except Exception:
            return "unknown"

    mem = int(sysctl("hw.memsize") or "0")
    try:
        macos = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    except Exception:
        macos = "unknown"
    return {
        "chip": sysctl("machdep.cpu.brand_string"),
        "model": sysctl("hw.model"),
        "ram_gb": round(mem / (1024**3)),
        "macos": macos,
    }


def get_health(host: str, port: int) -> dict:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    conn.request("GET", "/health")
    resp = conn.getresponse()
    body = resp.read().decode("utf-8", "replace")
    conn.close()
    if resp.status != 200:
        raise RuntimeError(f"/health returned HTTP {resp.status}: {body}")
    return json.loads(body)


def chat_stream(host: str, port: int, payload: dict) -> dict:
    body_obj = dict(payload)
    body_obj["stream"] = True
    body_obj.setdefault("stream_options", {"include_usage": True})
    body = json.dumps(body_obj).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=300)
    conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err}")
    ttft_ms = None
    content: list[str] = []
    tool_calls: list = []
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
            if delta.get("content"):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                content.append(delta["content"])
            if delta.get("reasoning_content") and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if delta.get("tool_calls"):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                tool_calls.extend(delta["tool_calls"])
    total_ms = (time.perf_counter() - t0) * 1000.0
    conn.close()
    comp = int(usage.get("completion_tokens", 0))
    prompt = int(usage.get("prompt_tokens", 0))
    gen_ms = max(1.0, total_ms - (ttft_ms or total_ms))
    tok_s = (comp - 1) / (gen_ms / 1000.0) if comp > 1 else 0.0
    return {
        "prompt_tokens": prompt,
        "completion_tokens": comp,
        "ttft_ms": ttft_ms or total_ms,
        "total_ms": total_ms,
        "tok_s": tok_s,
        "content": "".join(content),
        "tool_calls": tool_calls,
    }


def make_code_blocks(n_funcs: int, prefix: str, tag: str) -> str:
    return "".join(
        f"pub fn {prefix}_{i}(xs: &[f64]) -> f64 {{ // {tag}\n"
        f"    xs.iter().enumerate().map(|(k, v)| v * ((k + {i + 1}) as f64)).sum()\n"
        f"}}\n"
        for i in range(n_funcs)
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Standardized Apple Silicon benchmark for oxil-server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    hw = machine_specs()
    health = get_health(args.host, args.port)
    model_id = health.get("loaded_model") or health.get("model_id") or "qwen4"
    print(f"Target: {hw['chip']} {hw['ram_gb']}GB ({hw['model']}, macOS {hw['macos']})")
    print(f"Server: model={model_id} kv={health.get('kv_mode')} dflash={health.get('dflash_loaded')} mtp={health.get('mtp_loaded')}\n")

    # 1. Cold short request
    r1 = chat_stream(args.host, args.port, {
        "model": "qwen4",
        "messages": [{"role": "user", "content": "Reply with exactly: OK."}],
        "temperature": 0.0,
        "max_tokens": 16,
        "enable_thinking": False,
    })

    # 2. Coding Greedy (450 tok)
    r2 = chat_stream(args.host, args.port, {
        "model": "qwen4",
        "messages": [{
            "role": "user",
            "content": "Write a complete, clean Python LRU cache class using a doubly linked list and dict with O(1) get and put methods, type hints, and tests.",
        }],
        "temperature": 0.0,
        "max_tokens": 450,
        "enable_thinking": False,
    })

    # 3. Coding Stochastic (temp=0.6, 300 tok)
    r3 = chat_stream(args.host, args.port, {
        "model": "qwen4",
        "messages": [{"role": "user", "content": "Write a clean Rust ring buffer struct with push, pop, and len methods."}],
        "temperature": 0.6,
        "seed": 42,
        "max_tokens": 300,
        "enable_thinking": False,
    })

    # 4. 16K Cold Prefill + Turn 2 HotSession (~290 funcs ~= 16,100 tokens)
    ctx_16k = make_code_blocks(290, "metric", "v1")
    m_16k = {"role": "user", "content": ctx_16k + "\nWhat does metric_0 compute? One sentence."}
    r4 = chat_stream(args.host, args.port, {
        "model": "qwen4",
        "messages": [m_16k],
        "temperature": 0.0,
        "max_tokens": 48,
        "enable_thinking": False,
    })
    prefill_16k_tps = r4["prompt_tokens"] / (r4["ttft_ms"] / 1000.0)

    r5 = chat_stream(args.host, args.port, {
        "model": "qwen4",
        "messages": [
            m_16k,
            {"role": "assistant", "content": r4["content"]},
            {"role": "user", "content": "What does metric_0 return on an empty slice? One short sentence."},
        ],
        "temperature": 0.0,
        "max_tokens": 48,
        "enable_thinking": False,
    })

    # 5. HYPIC Mid-Context Edit on ~8.5K (realistic 1-line edit in file 1 of 3; files 2-3 intact)
    f1_a = make_code_blocks(50, "alpha", "revA")
    f1_b = f1_a.replace("pub fn alpha_0", "pub fn alpha_0 /* revB_patch */", 1)
    f2 = make_code_blocks(50, "beta", "stable")
    f3 = make_code_blocks(50, "gamma", "stable")
    _ = chat_stream(args.host, args.port, {
        "model": "qwen4",
        "messages": [
            {"role": "user", "content": f1_a},
            {"role": "user", "content": f2},
            {"role": "user", "content": f3},
            {"role": "user", "content": "Reply OK."},
        ],
        "temperature": 0.0,
        "max_tokens": 12,
        "enable_thinking": False,
    })
    r6 = chat_stream(args.host, args.port, {
        "model": "qwen4",
        "messages": [
            {"role": "user", "content": f1_b},
            {"role": "user", "content": f2},
            {"role": "user", "content": f3},
            {"role": "user", "content": "What patch comment was added on alpha_0?"},
        ],
        "temperature": 0.0,
        "max_tokens": 24,
        "enable_thinking": False,
    })

    results = {
        "machine": hw,
        "server": health,
        "cold_short_ttft_ms": round(r1["ttft_ms"], 1),
        "coding_greedy_tok_s": round(r2["tok_s"], 1),
        "coding_greedy_ttft_ms": round(r2["ttft_ms"], 1),
        "coding_temp06_tok_s": round(r3["tok_s"], 1),
        "prefill_16k_tokens": r4["prompt_tokens"],
        "prefill_16k_tok_s": round(prefill_16k_tps, 0),
        "hot_live_16k_ttft_ms": round(r5["ttft_ms"], 1),
        "hypic_8k_edit_tokens": r6["prompt_tokens"],
        "hypic_8k_edit_ttft_ms": round(r6["ttft_ms"], 1),
    }

    print("┌───────────────────────────────────────┬────────────────────────┐")
    print(f"│ oxil Mac Benchmark · {hw['chip'][:16]:16s} │ {hw['ram_gb']:3d} GB · macOS {hw['macos']:7s} │")
    print("├───────────────────────────────────────┼────────────────────────┤")
    print(f"│ Cold Short Request TTFT               │ {results['cold_short_ttft_ms']:18.1f} ms  │")
    print(f"│ Coding Greedy (LRU, 450 tok)          │ {results['coding_greedy_tok_s']:15.1f} tok/s  │")
    print(f"│ Coding Sampled (temp=0.6, 300 tok)    │ {results['coding_temp06_tok_s']:15.1f} tok/s  │")
    print(f"│ Cold Prefill ({results['prefill_16k_tokens']:5d} tok)             │ {results['prefill_16k_tok_s']:15.0f} tok/s  │")
    print(f"│ Turn 2 HotSession TTFT                │ {results['hot_live_16k_ttft_ms']:18.1f} ms  │")
    print(f"│ HYPIC Mid-Edit TTFT ({results['hypic_8k_edit_tokens']:5d} tok)       │ {results['hypic_8k_edit_ttft_ms']:18.1f} ms  │")
    print("└───────────────────────────────────────┴────────────────────────┘")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
