#!/usr/bin/env python3
"""OXIL Pre-Release Gate (ABBA speed + greedy parity + multi-Mac simulation + agent PTY smoke).

Directly inspired by `incoai/splash`'s `release-check`:
1. ABBA 4-round comparison (`R1=base, R2=cand, R3=cand, R4=base`) cancels linear thermal drift.
2. Enforces strict greedy output SHA-256 parity unless `--expect-output-change` is set.
3. Enforces HotSession KV prefix reuse (`cached_tokens > 0`) on multi-turn prompts.
4. Exercises constrained Mac profiles (`24G`, `32G`, `36G`) on a 64 GB host via
   `OXIL_MAX_WORKING_SET_MB` and verifies truthful `/health.decode_backend` + clean Python output.
5. Exercises `oxil vibe` in a real macOS PTY to catch forced OIDC login modals.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pty
import re
import select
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abba  # noqa: E402


HOME = Path.home()
DIAG_REPORTS_DIR = HOME / "Library/Logs/DiagnosticReports"


def snapshot_oxil_ips() -> set[str]:
    if not DIAG_REPORTS_DIR.is_dir():
        return set()
    return {os.path.basename(p) for p in glob.glob(str(DIAG_REPORTS_DIR / "*oxil*.ips"))}

SHORT_CODING_PROMPT = (
    "Write a concise Python function `merge_intervals(intervals)` that merges overlapping "
    "[start, end] intervals and returns them sorted. Output ONLY a single ```python``` code block."
)

MERGE_INTERVALS_ASSERT = """
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[5,7],[1,2],[2,4]]) == [[1,4],[5,7]]
assert merge_intervals([]) == []
"""


def build_long_context_prefix() -> str:
    blocks = []
    for i in range(42):
        blocks.append(
            f"# Module {i:02d}: order_processor_{i:02d}.py\n"
            f"def compute_tier_{i:02d}(amount_cents: int, region: str) -> int:\n"
            f"    base = amount_cents + ({i} * 17)\n"
            f"    if region == 'EU':\n"
            f"        return (base * 120) // 100\n"
            f"    if region == 'US':\n"
            f"        return (base * 108) // 100\n"
            f"    return base\n"
        )
    return "\n".join(blocks)


LONG_PREFIX = build_long_context_prefix()


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def read_swap_mb() -> float:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
        m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
        if not m:
            return 0.0
        val = float(m.group(1))
        return val * 1024.0 if m.group(2) == "G" else val
    except Exception:
        return 0.0


def find_model_paths() -> dict[str, dict[str, Path | None]]:
    def first_existing(cands: list[Path]) -> Path | None:
        for p in cands:
            if p.is_dir():
                return p
        return None

    return {
        "swift-qwen4": {
            "model": first_existing([
                HOME / ".lmstudio/models/ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
                HOME / "models/ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
            ]),
            "dflash": first_existing([
                HOME / ".lmstudio/models/RadixArk/Qwen4-35B-A3B-Dflash2",
                HOME / "models/RadixArk/Qwen4-35B-A3B-Dflash2",
            ]),
        },
        "mistral5-lite": {
            "model": first_existing([
                HOME / "models/oxil-engine/Mistral-5-OXIL-Lite",
                HOME / ".lmstudio/models/oxil-engine/Mistral-5-OXIL-Lite",
            ]),
            "dflash": None,
        },
        "muse-glimmer": {
            "model": first_existing([
                HOME / "models/Duckets/Muse-Glimmer-1.5-30B-MLX-4bit",
                HOME / ".lmstudio/models/Duckets/Muse-Glimmer-1.5-30B-MLX-4bit",
            ]),
            "dflash": first_existing([
                HOME / "models/kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit",
                HOME / ".lmstudio/models/kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit",
            ]),
        },
    }


def http_get_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_chat(
    base_url: str,
    model_id: str,
    messages: list[dict[str, str]],
    max_tokens: int = 128,
    timeout: float = 180.0,
) -> dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    x_oxil: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("x_oxil"):
                x_oxil = obj["x_oxil"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks.append(txt)
    t_end = time.perf_counter()
    text = "".join(chunks)
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else ((t_end - t0) * 1000.0)
    decode_s = max(1e-6, (t_end - first_tok_t)) if first_tok_t else max(1e-6, t_end - t0)
    comp_toks = int(usage.get("completion_tokens") or max(1, len(chunks)))
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    ptd = usage.get("prompt_tokens_details") or {}
    cached_toks = int(
        ptd.get("cached_tokens")
        or x_oxil.get("hypic_prefix_reused_tokens")
        or 0
    )
    decode_tok_s = float(x_oxil.get("decode_tok_s") or 0.0)
    if decode_tok_s <= 0.0 and comp_toks > 1:
        decode_tok_s = (comp_toks - 1) / decode_s
    x_ttft = float(x_oxil.get("ttft_ms") or 0.0)
    if x_ttft > 0.0:
        ttft_ms = x_ttft
    prefill_tok_s = (prompt_toks / (ttft_ms / 1000.0)) if (prompt_toks > 0 and ttft_ms > 0) else 0.0
    return {
        "text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "ttft_ms": ttft_ms,
        "decode_tok_s": decode_tok_s,
        "prefill_tok_s": prefill_tok_s,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
    }


def verify_merge_intervals_python(text: str) -> tuple[bool, str]:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    code = m.group(1) if m else text
    if "def merge_intervals" not in code:
        return False, f"missing def merge_intervals in output ({text[:120]!r})"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code + "\n" + MERGE_INTERVALS_ASSERT)
        tmp_path = tf.name
    try:
        res = subprocess.run([sys.executable, tmp_path], capture_output=True, text=True, timeout=10)
        if res.returncode != 0:
            return False, f"python eval failed: {res.stderr.strip()[:200]}"
        return True, "ok"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


class ManagedServer:
    def __init__(
        self,
        server_bin: Path,
        model_dir: Path,
        *,
        dflash_dir: Path | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.server_bin = server_bin
        self.model_dir = model_dir
        self.dflash_dir = dflash_dir
        self.extra_args = extra_args or []
        self.extra_env = extra_env or {}
        self.port = pick_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.log_path = log_path or Path(tempfile.mkstemp(prefix="oxil-gate-", suffix=".log")[1])
        self.proc: subprocess.Popen[str] | None = None
        self.log_fh = None
        self.ips_before: set[str] = set()
        self.exit_code: int = 0
        self.new_ips: list[str] = []

    def __enter__(self) -> tuple[str, dict[str, Any]]:
        self.ips_before = snapshot_oxil_ips()
        cmd = [
            str(self.server_bin),
            "--model-dir",
            str(self.model_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--no-ssd-cache",
        ]
        if self.dflash_dir is not None:
            cmd += ["--dflash-dir", str(self.dflash_dir)]
        cmd += self.extra_args
        env = os.environ.copy()
        for k in list(env):
            if k.startswith("OXIL_"):
                env.pop(k, None)
        env.update(self.extra_env)
        self.log_fh = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + 240.0
        last_err = ""
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-1200:]
                raise RuntimeError(f"server exited early ({self.proc.returncode}):\n{tail}")
            try:
                health = http_get_json(f"{self.base_url}/health", timeout=2.0)
                if health.get("loaded_model"):
                    return self.base_url, health
            except Exception as e:
                last_err = str(e)
            time.sleep(0.5)
        raise TimeoutError(f"server did not become healthy in 240s ({last_err})")

    def __exit__(self, *exc: object) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        if self.proc is not None:
            self.exit_code = int(self.proc.returncode or 0)
        if self.log_fh is not None:
            self.log_fh.close()
        time.sleep(1.5)  # allow macOS VM / GPU residency & DiagnosticReports to flush cleanly
        self.new_ips = sorted(snapshot_oxil_ips() - self.ips_before)


def run_single_round(
    server_bin: Path,
    model_dir: Path,
    dflash_dir: Path | None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    swap_before = read_swap_mb()
    srv = ManagedServer(server_bin, model_dir, dflash_dir=dflash_dir, extra_args=extra_args)
    with srv as (url, health0):
        model_id = str(health0["loaded_model"])
        # Warmup 2 short turns to hydrate OS mmap pages & Metal caches equally for base and cand.
        for _ in range(2):
            _ = stream_chat(
                url, model_id, [{"role": "user", "content": "Reply with OK only."}], max_tokens=16
            )
        # Turn 1: Short deterministic coding prompt (greedy parity + decode speed).
        short_out = stream_chat(
            url,
            model_id,
            [{"role": "user", "content": SHORT_CODING_PROMPT}],
            max_tokens=160,
        )
        py_ok, py_msg = verify_merge_intervals_python(short_out["text"])
        # Turn 2: Medium ~2.5K token prompt (cold prefill throughput).
        turn2_msgs = [
            {
                "role": "system",
                "content": "You are a concise code reviewer. Keep answers to 2 short sentences.\n\n"
                + LONG_PREFIX,
            },
            {
                "role": "user",
                "content": "Which region multiplier does compute_tier_17 apply for EU? Reply briefly.",
            },
        ]
        long_cold = stream_chat(url, model_id, turn2_msgs, max_tokens=64)
        # Turn 3: HotSession reuse over the exact same prefix (hot TTFT + hot decode + KV reuse > 0).
        turn3_msgs = turn2_msgs + [
            {"role": "assistant", "content": long_cold["text"]},
            {
                "role": "user",
                "content": "Now write a concise 6-line Python helper checking compute_tier_00 and compute_tier_41.",
            },
        ]
        long_hot = stream_chat(url, model_id, turn3_msgs, max_tokens=128)
        health_end = http_get_json(f"{url}/health", timeout=5.0)
    swap_delta = max(0.0, read_swap_mb() - swap_before)
    return {
        "model_id": model_id,
        "health": health_end,
        "swap_delta_mb": round(swap_delta, 1),
        "short_sha256": short_out["sha256"],
        "short_eval_ok": py_ok,
        "short_eval_msg": py_msg,
        "decode_tok_s": short_out["decode_tok_s"],
        "cold_ttft_ms": short_out["ttft_ms"],
        "prefill_tok_s": long_cold["prefill_tok_s"],
        "hot_ttft_ms": long_hot["ttft_ms"],
        "hot_decode_tok_s": long_hot["decode_tok_s"],
        "hot_prompt_tokens": long_hot["prompt_tokens"],
        "hot_cached_tokens": long_hot["cached_tokens"],
        "shutdown_exit_code": srv.exit_code,
        "shutdown_new_ips": srv.new_ips,
    }


def run_abba_model(
    name: str,
    baseline_srv: Path,
    candidate_srv: Path,
    model_dir: Path,
    dflash_dir: Path | None,
    *,
    expect_output_change: bool,
    floor: float,
    noise_limit: float,
) -> dict[str, Any]:
    print(f"\n=== ABBA RELEASE GATE: {name} ===")
    order = [
        ("R1_base", baseline_srv),
        ("R2_cand", candidate_srv),
        ("R3_cand", candidate_srv),
        ("R4_base", baseline_srv),
    ]
    rounds = []
    for label, srv in order:
        print(f"  -> {label} ({srv.name}) ...", flush=True)
        r = run_single_round(srv, model_dir, dflash_dir)
        rounds.append(r)
        print(
            f"     dec={r['decode_tok_s']:.1f} t/s  pre={r['prefill_tok_s']:.0f} t/s  "
            f"hTTFT={r['hot_ttft_ms']:.1f} ms  hDec={r['hot_decode_tok_s']:.1f} t/s  "
            f"reuse={r['hot_cached_tokens']}/{r['hot_prompt_tokens']}  "
            f"eval={'PASS' if r['short_eval_ok'] else 'FAIL'}  sha={r['short_sha256']}  "
            f"swap=+{r['swap_delta_mb']:.0f}MB",
            flush=True,
        )

    metrics = {
        "decode_tok_s": abba.compare(
            *(r["decode_tok_s"] for r in rounds),
            higher_is_better=True,
            regression_floor=floor,
            noise_limit=noise_limit,
        ),
        "prefill_tok_s": abba.compare(
            *(r["prefill_tok_s"] for r in rounds),
            higher_is_better=True,
            regression_floor=max(floor, 0.04),
            noise_limit=max(noise_limit, 0.08),
        ),
        "hot_decode_tok_s": abba.compare(
            *(r["hot_decode_tok_s"] for r in rounds),
            higher_is_better=True,
            regression_floor=max(floor, 0.04),
            noise_limit=max(noise_limit, 0.08),
        ),
        "hot_ttft_ms": abba.compare(
            *(r["hot_ttft_ms"] for r in rounds),
            higher_is_better=False,
            regression_floor=max(floor, 0.05),
            noise_limit=max(noise_limit, 0.10),
        ),
    }
    for k, res in metrics.items():
        unit = "ms" if k.endswith("_ms") else "tok/s"
        print("    " + abba.describe(k, res, unit))

    base_shas = {rounds[0]["short_sha256"], rounds[3]["short_sha256"]}
    cand_shas = {rounds[1]["short_sha256"], rounds[2]["short_sha256"]}
    parity_ok = expect_output_change or bool(base_shas & cand_shas)
    eval_ok = all(r["short_eval_ok"] for r in rounds[1:3])
    reuse_ok = all(r["hot_cached_tokens"] > 0 for r in rounds[1:3])
    # Zero-Crash Shutdown Gate on candidate rounds (R2 & R3): must exit 0 and emit zero .ips!
    shutdown_ok = all(
        r["shutdown_exit_code"] == 0 and not r["shutdown_new_ips"] for r in rounds[1:3]
    )
    cand_diag = (rounds[2]["health"] or {}).get("diag") or {}
    if not shutdown_ok:
        for idx, r in enumerate(rounds[1:3], 2):
            if r["shutdown_exit_code"] != 0 or r["shutdown_new_ips"]:
                print(
                    f"    FAIL [ZERO-CRASH GATE] R{idx} exit_code={r['shutdown_exit_code']} "
                    f"new_ips={r['shutdown_new_ips']}"
                )
    if cand_diag:
        print(
            f"    /health.diag: backend={rounds[2]['health'].get('decode_backend')} "
            f"fb={cand_diag.get('metal4_fallback_reason')} "
            f"cb={cand_diag.get('cb_commits')} wait={cand_diag.get('cb_mean_wait_ms')}ms "
            f"gpu={cand_diag.get('cb_mean_gpu_ms')}ms ovh={cand_diag.get('cb_overhead_ms')}ms "
            f"al={cand_diag.get('spec_mean_accept_len')} therm={cand_diag.get('thermal_state')} "
            f"lpm={cand_diag.get('low_power_mode')}"
        )

    passed = (
        all(m["pass"] for m in metrics.values())
        and parity_ok
        and eval_ok
        and reuse_ok
        and shutdown_ok
    )
    print(
        f"  => {name}: {'PASS' if passed else 'FAIL'} "
        f"(parity={'OK' if parity_ok else 'DRIFT'}, eval={'OK' if eval_ok else 'FAIL'}, "
        f"kv_reuse={'OK' if reuse_ok else 'MISS'}, shutdown={'OK' if shutdown_ok else 'CRASH'})"
    )
    return {
        "model": name,
        "pass": passed,
        "parity_ok": parity_ok,
        "eval_ok": eval_ok,
        "reuse_ok": reuse_ok,
        "shutdown_ok": shutdown_ok,
        "base_shas": sorted(base_shas),
        "cand_shas": sorted(cand_shas),
        "metrics": metrics,
        "cand_diag": cand_diag,
    }


def run_sim_profile(
    profile_key: str, candidate_srv: Path, model_paths: dict[str, dict[str, Path | None]]
) -> dict[str, Any]:
    specs: dict[str, dict[str, Any]] = {
        "24g-glimmer": {
            "model_key": "muse-glimmer",
            "use_dflash": True,
            "ws_mb": "16384",
            "extra_args": [],
            "expect_backend": "direct-metal3",
            "expect_fallback_nonempty": True,
        },
        "24g-glimmer-nodf": {
            "model_key": "muse-glimmer",
            "use_dflash": False,
            "ws_mb": "16384",
            "extra_args": ["--no-dflash"],
            "expect_backend": "direct-metal4",
            "expect_fallback_nonempty": False,
        },
        "32g-qwen4": {
            "model_key": "swift-qwen4",
            "use_dflash": True,
            "ws_mb": "21845",
            "extra_args": ["--ple-offload", "mmap"],
            "expect_backend": "direct-metal4",
            "expect_fallback_nonempty": False,
        },
        "36g-m5lite": {
            "model_key": "mistral5-lite",
            "use_dflash": False,
            "ws_mb": "27648",
            "extra_args": [],
            "expect_backend": "direct-metal4",
            "expect_fallback_nonempty": False,
        },
    }
    spec = specs[profile_key]
    mp = model_paths[spec["model_key"]]
    model_dir = mp["model"]
    if model_dir is None:
        return {"profile": profile_key, "pass": False, "error": "model not cached locally"}
    dflash_dir = mp["dflash"] if spec["use_dflash"] else None
    print(f"\n=== CONSTRAINED MAC SIMULATION: {profile_key} (OXIL_MAX_WORKING_SET_MB={spec['ws_mb']}) ===")
    srv = ManagedServer(
        candidate_srv,
        model_dir,
        dflash_dir=dflash_dir,
        extra_args=spec["extra_args"],
        extra_env={"OXIL_MAX_WORKING_SET_MB": spec["ws_mb"]},
    )
    with srv as (url, health0):
        model_id = str(health0["loaded_model"])
        out = stream_chat(
            url, model_id, [{"role": "user", "content": SHORT_CODING_PROMPT}], max_tokens=160
        )
        py_ok, py_msg = verify_merge_intervals_python(out["text"])
        health = http_get_json(f"{url}/health", timeout=5.0)

    backend = str(health.get("decode_backend") or "")
    diag = health.get("diag") or {}
    fb = str(diag.get("metal4_fallback_reason") or "")
    backend_ok = spec["expect_backend"] in backend
    fb_ok = (fb != "none" and fb != "") if spec["expect_fallback_nonempty"] else (fb == "none")
    shutdown_ok = srv.exit_code == 0 and not srv.new_ips
    passed = backend_ok and fb_ok and py_ok and shutdown_ok
    print(
        f"  => {profile_key}: {'PASS' if passed else 'FAIL'} | "
        f"backend={backend} (want {spec['expect_backend']}) | fb={fb} | "
        f"ws={diag.get('working_set_bytes', 0) / (1024**3):.2f}GiB | "
        f"eval={'PASS' if py_ok else 'FAIL'} ({py_msg}) | "
        f"shutdown={'OK' if shutdown_ok else f'CRASH(rc={srv.exit_code},ips={srv.new_ips})'} | "
        f"dec={out['decode_tok_s']:.1f} t/s"
    )
    return {
        "profile": profile_key,
        "pass": passed,
        "backend": backend,
        "fallback_reason": fb,
        "eval_ok": py_ok,
        "eval_msg": py_msg,
        "shutdown_ok": shutdown_ok,
        "shutdown_exit_code": srv.exit_code,
        "shutdown_new_ips": srv.new_ips,
        "decode_tok_s": out["decode_tok_s"],
        "diag": diag,
    }


def run_vibe_pty_smoke(candidate_cli: Path, candidate_srv: Path, model_paths: dict[str, dict[str, Path | None]]) -> dict[str, Any]:
    print("\n=== AGENT PTY SMOKE: oxil vibe (OIDC login modal regression check) ===")
    vibe_bin = shutil.which("vibe")
    if not vibe_bin:
        print("  SKIP: `vibe` not found on PATH")
        return {"check": "vibe-pty", "pass": True, "skipped": True}
    m5_dir = model_paths["mistral5-lite"]["model"]
    if m5_dir is None:
        return {"check": "vibe-pty", "pass": False, "error": "mistral5-lite model not cached"}

    with ManagedServer(candidate_srv, m5_dir) as (url, _health):
        port = url.rsplit(":", 1)[1]
        master_fd, slave_fd = pty.openpty()
        env = os.environ.copy()
        env["TERM"] = "xterm-256color"
        env["OXIL_PORT"] = port
        proc = subprocess.Popen(
            [str(candidate_cli), "--port", port, "vibe"],
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            env=env,
            close_fds=True,
        )
        os.close(slave_fd)
        captured = bytearray()
        deadline = time.monotonic() + 5.0
        try:
            while time.monotonic() < deadline:
                rlist, _, _ = select.select([master_fd], [], [], 0.2)
                if rlist:
                    try:
                        chunk = os.read(master_fd, 4096)
                        if not chunk:
                            break
                        captured.extend(chunk)
                    except OSError:
                        break
                if proc.poll() is not None:
                    break
        finally:
            if proc.poll() is None:
                try:
                    os.write(master_fd, b"\x03\x03")
                except OSError:
                    pass
                time.sleep(0.3)
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            os.close(master_fd)

    plain = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", captured.decode("utf-8", errors="replace"))
    lower = plain.lower()
    modal_markers = [
        "sign in with mistral",
        "authenticate with mistral",
        "log in to mistral",
        "mistral login",
        "oidc migration",
        "press enter to open browser",
    ]
    hit = [m for m in modal_markers if m in lower]
    passed = len(hit) == 0
    print(
        f"  => vibe-pty: {'PASS' if passed else 'FAIL'} "
        f"(captured {len(plain)} chars, modal_hits={hit})"
    )
    return {"check": "vibe-pty", "pass": passed, "captured_chars": len(plain), "modal_hits": hit}


def main() -> int:
    ap = argparse.ArgumentParser(description="OXIL Splash-grade pre-release ABBA & simulation gate")
    ap.add_argument("--baseline-server", type=Path, default=Path("/opt/homebrew/bin/oxil-server"))
    ap.add_argument("--candidate-server", type=Path, default=Path("./target/release/oxil-server"))
    ap.add_argument("--candidate-cli", type=Path, default=Path("./target/release/oxil"))
    ap.add_argument("--models", default="swift-qwen4,mistral5-lite,muse-glimmer")
    ap.add_argument("--sim-profiles", default="24g-glimmer,24g-glimmer-nodf,32g-qwen4,36g-m5lite")
    ap.add_argument("--vibe-pty", action="store_true")
    ap.add_argument("--tq4-parity", action="store_true", help="Run B3 multi-request TQ4/BF16 parity & Class-A loop gate")
    ap.add_argument("--expect-output-change", action="store_true")
    ap.add_argument("--floor", type=float, default=0.03)
    ap.add_argument("--noise-limit", type=float, default=0.05)
    ap.add_argument("--out-json", type=Path, default=Path(f"/tmp/oxil_release_gate_{int(time.time())}.json"))
    args = ap.parse_args()

    model_paths = find_model_paths()
    report: dict[str, Any] = {
        "baseline_server": str(args.baseline_server),
        "candidate_server": str(args.candidate_server),
        "abba": [],
        "simulations": [],
        "agent_checks": [],
    }
    all_ok = True

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        mp = model_paths.get(m)
        if not mp or mp["model"] is None:
            print(f"FAIL: model `{m}` not found in local cache", file=sys.stderr)
            all_ok = False
            continue
        res = run_abba_model(
            m,
            args.baseline_server,
            args.candidate_server,
            mp["model"],
            mp["dflash"],
            expect_output_change=args.expect_output_change,
            floor=args.floor,
            noise_limit=args.noise_limit,
        )
        report["abba"].append(res)
        if not res["pass"]:
            all_ok = False

    sims = [s.strip() for s in args.sim_profiles.split(",") if s.strip()]
    for s in sims:
        res = run_sim_profile(s, args.candidate_server, model_paths)
        report["simulations"].append(res)
        if not res["pass"]:
            all_ok = False

    if args.vibe_pty:
        res = run_vibe_pty_smoke(args.candidate_cli, args.candidate_server, model_paths)
        report["agent_checks"].append(res)
        if not res["pass"]:
            all_ok = False

    if args.tq4_parity:
        qw = model_paths.get("swift-qwen4") or {}
        if qw.get("model") is not None:
            print("\n=== B3 MULTI-REQUEST TQ4/BF16 PARITY & CLASS-A LOOP GATE ===")
            parity_cmd = [
                sys.executable,
                str(Path(__file__).resolve().parent / "tq4_parity_gate.py"),
                "--server-bin", str(args.candidate_server),
                "--model-dir", str(qw["model"]),
                "--modes", "tq4,bf16",
                "--check-class-a",
                "--check-determinism",
            ]
            if qw.get("dflash") is not None:
                parity_cmd += ["--dflash-dir", str(qw["dflash"])]
            p_res = subprocess.run(parity_cmd, check=False)
            p_ok = p_res.returncode == 0
            report["agent_checks"].append({"check": "tq4-parity-b3", "pass": p_ok})
            if not p_ok:
                all_ok = False

    # Optional local Private Field KB cross-check (never committed to repo; runs only if installed locally).
    field_kb = HOME / ".oxil-field-kb/kb.py"
    if field_kb.is_file():
        print("\n=== LOCAL FIELD KB PRE-RELEASE CROSS-CHECK ===")
        repo_root = Path(__file__).resolve().parent.parent
        subprocess.run([sys.executable, str(field_kb), "check-diff", str(repo_root), "HEAD~1"], check=False)

    report["overall_pass"] = all_ok
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== RELEASE GATE OVERALL: {'PASS' if all_ok else 'FAIL'} ===")
    print(f"Report written to {args.out_json}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
