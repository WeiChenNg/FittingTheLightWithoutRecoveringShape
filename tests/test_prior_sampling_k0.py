"""Unit tests for zero-image (K=0) PCA prior sampling baseline (scripts/run_prior_sampling_k0.py)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import forward_models as fm  # noqa: F401  (import before artist.nurbs.surfaces)
import pca_prior as pp
import run_prior_sampling_k0 as pk0
import split_loader as sl


class TestPriorSamplingK0(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cache = torch.load(ROOT / "data/clean_pool/nurbs_8x8_cache.pt", map_location="cpu", weights_only=False)

    def test_sample_mean_converges_to_prior_mean_as_particles_grow(self) -> None:
        val_ids = sl.get_split_ids("id_random", ("val",))[:4]
        prior = pp.fit_pca_prior("id_random", self.cache, latent_dim=8, mode="pca")
        pm_z = prior.mean_z.reshape(4, 8, 8)

        cp_small = pk0.sample_prior_particles_cp(prior, val_ids, self.cache, n_draws=1, n_particles=12, seed=42)
        cp_large = pk0.sample_prior_particles_cp(prior, val_ids, self.cache, n_draws=1, n_particles=2000, seed=42)

        err_small = float((cp_small[:, 0, :, ..., 2].mean(dim=1) - pm_z[None]).abs().max())
        err_large = float((cp_large[:, 0, :, ..., 2].mean(dim=1) - pm_z[None]).abs().max())
        self.assertLess(err_large, err_small)
        self.assertLess(err_large, 5e-5)  # < 0.05 mm on meters-scale control points

    def test_sampling_is_deterministic_and_preserves_ideal_xy(self) -> None:
        val_ids = sl.get_split_ids("east_west", ("val",))[:2]
        prior = pp.fit_pca_prior("east_west", self.cache, latent_dim=8, mode="pca")
        cp1 = pk0.sample_prior_particles_cp(prior, val_ids, self.cache, n_draws=2, n_particles=12, seed=7)
        cp2 = pk0.sample_prior_particles_cp(prior, val_ids, self.cache, n_draws=2, n_particles=12, seed=7)
        self.assertTrue(torch.equal(cp1, cp2))
        for i, hid in enumerate(val_ids):
            ideal_xy = self.cache["mirrors"][hid]["ideal_cp"][..., :2]
            self.assertTrue(torch.equal(cp1[i, 0, 0, ..., :2], ideal_xy))

    def test_multi_seed_mc_spread_mode_structure_and_determinism(self) -> None:
        import json

        pm_splits = json.loads((ROOT / "results/archive/2026-12_biased_truth/prior_mean_val.json").read_text())["splits"]
        r1 = pk0.run_multi_seed_mc_spread(self.cache, pm_splits, n_seeds=3, base_seed=42, n_draws=2, n_particles=12)
        r2 = pk0.run_multi_seed_mc_spread(self.cache, pm_splits, n_seeds=3, base_seed=42, n_draws=2, n_particles=12)
        self.assertEqual(r1["n_seeds"], 3)
        self.assertEqual(set(r1["by_split_dim"].keys()), {"id_random_d8", "near_far_d8", "near_far_d32", "east_west_d8"})
        for key, entry in r1["by_split_dim"].items():
            self.assertEqual(entry["per_seed"]["cov90_z_t_pct"], r2["by_split_dim"][key]["per_seed"]["cov90_z_t_pct"])
            ct = entry["cov90_z_t_pct"]
            self.assertEqual(len(entry["per_seed"]["cov90_z_t_pct"]), 3)
            self.assertGreaterEqual(ct["sd"], 0.0)
            self.assertLessEqual(ct["min"], ct["mean"])
            self.assertLessEqual(ct["mean"], ct["max"])


if __name__ == "__main__":
    unittest.main()
