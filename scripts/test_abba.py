#!/usr/bin/env python3
"""Unit tests for `scripts/abba.py` (executed in CI on every PR)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abba  # noqa: E402


class AbbaTests(unittest.TestCase):
    def test_pass_identical_lower_is_better(self) -> None:
        r = abba.compare(100.0, 100.5, 100.2, 100.0)
        self.assertEqual(r["verdict"], abba.PASS)
        self.assertTrue(r["pass"])
        self.assertLess(r["noise"], 0.01)

    def test_fail_clear_latency_regression(self) -> None:
        r = abba.compare(100.0, 108.0, 107.5, 100.5)
        self.assertEqual(r["verdict"], abba.FAIL)
        self.assertFalse(r["pass"])
        self.assertGreater(r["regression"], 0.07)

    def test_higher_is_better_throughput_regression_fails(self) -> None:
        # 100 tok/s -> 90 tok/s is +11.1% slower in ms/tok -> must FAIL.
        r = abba.compare(100.0, 90.0, 90.2, 99.8, higher_is_better=True)
        self.assertEqual(r["verdict"], abba.FAIL)
        self.assertFalse(r["pass"])
        self.assertGreater(r["regression"], 0.10)

    def test_higher_is_better_speedup_passes(self) -> None:
        r = abba.compare(100.0, 112.0, 111.5, 100.2, higher_is_better=True)
        self.assertEqual(r["verdict"], abba.PASS)
        self.assertTrue(r["pass"])
        self.assertLess(r["regression"], -0.09)

    def test_linear_thermal_drift_cancels_out(self) -> None:
        # Linear drift +1% per round: R1=100, R2=101, R3=102, R4=103 => b=101.5, c=101.5 => 0% reg!
        r = abba.compare(100.0, 101.0, 102.0, 103.0)
        self.assertEqual(r["verdict"], abba.PASS)
        self.assertAlmostEqual(r["regression"], 0.0, places=6)

    def test_noisy_run_is_inconclusive_and_fails(self) -> None:
        # Baseline swings 100 -> 112 (~11.3% spread > 5% noise limit) => INCONCLUSIVE (pass=False).
        r = abba.compare(100.0, 105.0, 106.0, 112.0)
        self.assertEqual(r["verdict"], abba.INCONCLUSIVE)
        self.assertFalse(r["pass"])

    def test_compare_samples_uses_medians(self) -> None:
        r = abba.compare_samples(
            [[99.0, 100.0, 140.0], [100.5, 101.0, 100.8], [100.2, 101.2, 100.6], [99.5, 100.2, 100.4]]
        )
        self.assertEqual(r["verdict"], abba.PASS)

    def test_rejects_nan_or_non_positive(self) -> None:
        with self.assertRaises(ValueError):
            abba.compare(100.0, math.nan, 100.0, 100.0)
        with self.assertRaises(ValueError):
            abba.compare(0.0, 100.0, 100.0, 100.0)
        with self.assertRaises(ValueError):
            abba.compare_samples([[1.0], [1.0], [1.0]])


if __name__ == "__main__":
    unittest.main()
