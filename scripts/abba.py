#!/usr/bin/env python3
"""Thermal-drift-cancelling ABBA regression comparator for OXIL pre-release gates.

Inspired by `incoai/splash`'s `dev/benchmarks/abba.py`:
- Executes 4 rounds in ABBA order on an idle Mac:
    R1 = baseline, R2 = candidate, R3 = candidate, R4 = baseline.
- Linear thermal drift cancels out between `b = (R1 + R4) / 2` and `c = (R2 + R3) / 2`.
- Higher-is-better throughput metrics (`tok/s`) are converted to `ms/tok = 1000 / tok_s` so
  regression ratios are symmetric with lower-is-better latency metrics (`ttft_ms`).
- Spread `noise = max(|R1 - R4| / b, |R2 - R3| / c)`:
    * `noise > noise_limit` (default 5%) -> INCONCLUSIVE (FAIL: rerun idle; noisy runs never pass!)
    * `regression > max(floor, 2 * noise)` (default floor 3%) -> FAIL
    * otherwise -> PASS
"""

from __future__ import annotations

import math
import statistics
from typing import Iterable

DEFAULT_REGRESSION_FLOOR = 0.03
DEFAULT_NOISE_LIMIT = 0.05

PASS = "pass"
FAIL = "fail"
INCONCLUSIVE = "inconclusive"


def _positive(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def compare(
    r1: float,
    r2: float,
    r3: float,
    r4: float,
    *,
    higher_is_better: bool = False,
    regression_floor: float = DEFAULT_REGRESSION_FLOOR,
    noise_limit: float = DEFAULT_NOISE_LIMIT,
) -> dict:
    """Computes the ABBA verdict on four round medians (A, B, B, A)."""
    raw = (r1, r2, r3, r4)
    if not all(_positive(v) for v in raw):
        raise ValueError(f"ABBA round values must be positive finite numbers: {raw!r}")

    # Convert higher-is-better throughput (`tok/s`) to lower-is-better (`ms/tok`) for exact symmetry.
    vals = tuple(1000.0 / float(v) if higher_is_better else float(v) for v in raw)
    v1, v2, v3, v4 = vals

    baseline_cost = (v1 + v4) / 2.0
    candidate_cost = (v2 + v3) / 2.0
    noise = max(abs(v1 - v4) / baseline_cost, abs(v2 - v3) / candidate_cost)
    regression = (candidate_cost - baseline_cost) / baseline_cost
    bound = max(regression_floor, 2.0 * noise)

    if noise > noise_limit:
        verdict = INCONCLUSIVE
    elif regression <= bound:
        verdict = PASS
    else:
        verdict = FAIL

    baseline_display = (float(r1) + float(r4)) / 2.0
    candidate_display = (float(r2) + float(r3)) / 2.0
    return {
        "rounds": [float(v) for v in raw],
        "higher_is_better": higher_is_better,
        "baseline": baseline_display,
        "candidate": candidate_display,
        "noise": noise,
        "regression": regression,
        "bound": bound,
        "verdict": verdict,
        "pass": verdict == PASS,
    }


def compare_samples(
    rounds: Iterable[Iterable[float]],
    *,
    higher_is_better: bool = False,
    regression_floor: float = DEFAULT_REGRESSION_FLOOR,
    noise_limit: float = DEFAULT_NOISE_LIMIT,
) -> dict:
    """Runs `compare()` on the medians of 4 sample sequences in ABBA order."""
    seq = [list(s) for s in rounds]
    if len(seq) != 4 or not all(seq):
        raise ValueError("ABBA requires 4 non-empty sample lists")
    if not all(_positive(x) for s in seq for x in s):
        raise ValueError(f"ABBA samples must be positive finite numbers: {seq!r}")
    medians = [statistics.median(float(x) for x in s) for s in seq]
    return compare(
        medians[0],
        medians[1],
        medians[2],
        medians[3],
        higher_is_better=higher_is_better,
        regression_floor=regression_floor,
        noise_limit=noise_limit,
    )


def describe(name: str, result: dict, unit: str = "") -> str:
    """Formats a concise single-line ABBA summary for terminal logs."""
    note = " (rerun idle)" if result["verdict"] == INCONCLUSIVE else ""
    u = f" {unit}" if unit else ""
    return (
        f"{name:22s} | {result['verdict'].upper():12s}{note} | "
        f"base={result['baseline']:8.2f}{u} cand={result['candidate']:8.2f}{u} | "
        f"reg={result['regression']:+6.2%} (bound {result['bound']:5.2%}, noise {result['noise']:5.2%})"
    )
