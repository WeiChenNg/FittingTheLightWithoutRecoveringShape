"""Self-checks for the pre-registered K-curve decision rule (scripts/analyze_kcurve.py)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_kcurve as ak


class TestKCurveVerdict(unittest.TestCase):
    def test_clear_gain_is_A(self):
        g = np.random.default_rng(0).normal(0.15, 0.07, 30)
        self.assertEqual(ak.split_verdict(g)["verdict"], "A")

    def test_no_gain_is_B(self):
        # n=23 and SD 0.10 = the worst-powered split seen at K=2: "flat" must still be provable
        g = np.random.default_rng(1).normal(0.0, 0.10, 23)
        self.assertEqual(ak.split_verdict(g)["verdict"], "B")

    def test_gain_at_threshold_is_C(self):
        g = ak.DELTA_MIN + np.random.default_rng(2).normal(0.0, 0.08, 30)
        self.assertEqual(ak.split_verdict(g)["verdict"], "C")

    def test_A_and_B_never_both(self):
        rng = np.random.default_rng(3)
        for _ in range(300):
            v = ak.split_verdict(rng.normal(rng.uniform(-0.05, 0.2), 0.08, 25))
            self.assertFalse(v["p_gain_above_delta"] < ak.ALPHA and v["p_gain_below_delta"] < ak.ALPHA)

    def test_overall_and_holm(self):
        self.assertEqual(ak.overall(["A", "A", "A"]), "A")
        self.assertEqual(ak.overall(["B", "B", "B"]), "B")
        self.assertEqual(ak.overall(["A", "C", "B"]), "mixed")
        self.assertEqual(ak.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


if __name__ == "__main__":
    unittest.main()
