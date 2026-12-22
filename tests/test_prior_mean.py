"""Unit tests for Prior-Mean Mirror zero-image baseline leakage isolation and control-point construction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_prior_mean_val as pmv
import split_loader as sl


class TestPriorMeanVal(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cache = torch.load(ROOT / "data/clean_pool/nurbs_8x8_cache.pt", map_location="cpu", weights_only=False)

    def test_prior_mean_uses_only_split_train_and_is_distinct_across_splits(self) -> None:
        means = {}
        expected_counts = {"id_random": 148, "near_far": 139, "east_west": 76}
        for s in ("id_random", "near_far", "east_west"):
            train_ids, z_mean = pmv.compute_split_prior_mean_z(s, self.cache)
            val_ids = sl.get_split_ids(s, ("val",))
            self.assertEqual(len(train_ids), expected_counts[s])
            self.assertFalse(set(train_ids) & set(val_ids))
            self.assertFalse(set(train_ids) & sl.PILOT_MIRRORS)
            self.assertEqual(tuple(z_mean.shape), (4, 8, 8))
            self.assertTrue(torch.isfinite(z_mean).all())
            means[s] = z_mean

        # Each split has a distinct Train set, so prior means must differ
        self.assertGreater(float((means["id_random"] - means["near_far"]).abs().max()), 1e-6)
        self.assertGreater(float((means["id_random"] - means["east_west"]).abs().max()), 1e-6)
        self.assertGreater(float((means["near_far"] - means["east_west"]).abs().max()), 1e-6)

    def test_build_prior_mean_control_points_preserves_xy_replaces_z(self) -> None:
        _, z_mean = pmv.compute_split_prior_mean_z("id_random", self.cache)
        val_ids = sl.get_split_ids("id_random", ("val",))[:3]
        cps = pmv.build_prior_mean_control_points(val_ids, z_mean, self.cache, torch.device("cpu"))
        self.assertEqual(tuple(cps.shape), (3, 4, 8, 8, 3))
        for i, hid in enumerate(val_ids):
            ideal = self.cache["mirrors"][hid]["ideal_cp"]
            self.assertTrue(torch.equal(cps[i, ..., :2], ideal[..., :2]))
            self.assertTrue(torch.equal(cps[i, ..., 2], z_mean))


if __name__ == "__main__":
    unittest.main()
