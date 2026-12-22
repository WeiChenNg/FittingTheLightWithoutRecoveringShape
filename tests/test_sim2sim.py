"""Unit tests for Open #4c sim-to-sim control (LEDGER.md v6.7)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_sim2sim as a4c
import pca_prior as pp
import run_sim2sim_val as r4c


class TestSim2Sim(unittest.TestCase):
    def test_three_seeds_pairwise_distinct(self):
        seeds = {r4c.OPT_SEED, r4c.SYNTH_SEED, r4c.DIAG_SEED}
        self.assertEqual(len(seeds), 3)

    def test_overall_4c_four_cases(self):
        self.assertEqual(a4c.overall_4c(["A", "A", "A"]), "A")
        self.assertEqual(a4c.overall_4c(["B", "B", "B"]), "B")
        self.assertEqual(a4c.overall_4c(["C", "C", "C"]), "all_C")
        self.assertEqual(a4c.overall_4c(["A", "C", "C"]), "mixed")
        self.assertEqual(a4c.overall_4c(["B", "C", "B"]), "mixed")
        self.assertEqual(a4c.overall_4c(["A", "B", "C"]), "mixed")

    def test_b_interpretation_strictly_over_half_threshold(self):
        self.assertIsNone(a4c.b_interpretation_for_split("A", 30, 32))
        self.assertIsNone(a4c.b_interpretation_for_split("C", 30, 32))
        self.assertEqual(a4c.b_interpretation_for_split("B", 16, 32), "identifiability_limited_under_config")
        self.assertEqual(a4c.b_interpretation_for_split("B", 17, 32), "optimizer_limited")
        self.assertEqual(a4c.b_interpretation_for_split("B", 11, 23), "identifiability_limited_under_config")
        self.assertEqual(a4c.b_interpretation_for_split("B", 12, 23), "optimizer_limited")

    def test_map_objective_matches_prior_quadratic_and_pca_roundtrip(self):
        cache = torch.load(ROOT / "data/clean_pool/nurbs_8x8_deg3_cache.pt", map_location="cpu", weights_only=False)
        prior = pp.fit_pca_prior("id_random", cache, latent_dim=8, mode="pca")
        theta = torch.tensor([0.5, -1.2, 0.3, 0.0, 2.0, -0.7, 0.1, 0.4], dtype=torch.float32)
        z = prior.decode(theta)
        theta_rec = prior.encode(z)
        self.assertLess(float((theta_rec - theta).abs().max().item()), 1e-5)

        kl_sum, beta = 0.25, 10.0
        expected = beta * kl_sum + 0.5 * float((theta.double() ** 2).sum().item())
        self.assertAlmostEqual(r4c.map_objective_value(kl_sum, theta, beta), expected, places=7)

    def test_low_warp_median_split(self):
        pm = np.array([0.4, 0.6, 0.8, 1.2])
        gain = np.array([-0.02, 0.01, 0.10, 0.30])
        sub = a4c.summarize_low_warp_subgroup(pm, gain)
        self.assertAlmostEqual(sub["pm_median_mrad"], 0.7)
        self.assertEqual(sub["low_warp"]["n"], 2)
        self.assertEqual(sub["high_warp"]["n"], 2)
        self.assertAlmostEqual(sub["low_warp"]["mean_gain"], -0.005)
        self.assertAlmostEqual(sub["low_warp"]["frac_worse"], 0.5)

    def test_k_draw_frame_ids_match_open4b_exactly(self):
        import json

        real = json.loads((ROOT / "results/kcurve_id_random_H6_deg3_map300.json").read_text())
        val_ids = real["val_ids"][:4]
        dummy_pools = {}
        for hid in val_ids:
            tr_ids = list(real["by_k"]["10"]["frame_ids"][hid][0])
            n = len(tr_ids)
            dummy_pools[hid] = {
                "frames": [{"id": fid} for fid in tr_ids],
                "id_to_idx": {fid: i for i, fid in enumerate(tr_ids)},
                "gt": torch.zeros((n, 2, 2)),
                "inc": torch.zeros((n, 4)),
                "tidx": torch.zeros((n,), dtype=torch.int32),
                "tc": torch.zeros((n, 4)),
            }
        for k in (1, 2, 5, 10):
            _, fids = r4c.build_synthetic_k_tensors(val_ids, dummy_pools, real, k, torch.device("cpu"))
            for hid in val_ids:
                self.assertEqual(fids[hid], real["by_k"][str(k)]["frame_ids"][hid], (k, hid))


if __name__ == "__main__":
    unittest.main()
