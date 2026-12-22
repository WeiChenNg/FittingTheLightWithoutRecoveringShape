"""Unit tests for Open #8 homotopy mechanism exploration (docs/OPEN8_MECHANISM_DRAFT.md)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_open8 as a8  # noqa: E402
import pca_prior as pp  # noqa: E402
import run_open8_homotopy_train as r8  # noqa: E402
import split_loader as sl  # noqa: E402

CACHE = ROOT / "data/clean_pool/nurbs_8x8_deg3_cache.pt"


class TestPureHelpers(unittest.TestCase):
    def test_seeds_distinct_and_alpha_grid(self):
        self.assertEqual(len({r8.OPT_SEED, r8.SYNTH_SEED, r8.DIAG_SEED}), 3)
        self.assertEqual(r8.ALPHAS[0], 0.0)
        self.assertEqual(r8.ALPHAS[-1], 1.0)

    def test_assign_folds_deterministic_balanced_cover(self):
        ids = [f"M{i:03d}" for i in range(23)]
        r = {h: float(i * 7 % 23) for i, h in enumerate(ids)}
        f1, f2 = r8.assign_folds(ids, r), r8.assign_folds(ids, r)
        self.assertEqual(f1, f2)
        self.assertEqual(set(f1), set(ids))
        counts = np.bincount(list(f1.values()), minlength=5)
        self.assertLessEqual(counts.max() - counts.min(), 1)
        # Stratified: every block of 5 consecutive distances holds 5 distinct folds
        order = sorted(ids, key=lambda h: (r[h], h))
        for s in range(0, 20, 5):
            self.assertEqual(len({f1[h] for h in order[s : s + 5]}), 5)

    def test_mix_observation_endpoints_and_normalization(self):
        g = torch.Generator().manual_seed(0)
        rt = torch.rand(3, 16, 16, generator=g) * 5
        ph = torch.rand(3, 16, 16, generator=g) * 0.01
        i0, i1, ih = r8.mix_observation(rt, ph, 0.0), r8.mix_observation(rt, ph, 1.0), r8.mix_observation(rt, ph, 0.5)
        torch.testing.assert_close(i0, rt / rt.sum(dim=(-2, -1), keepdim=True))
        torch.testing.assert_close(i1, ph / ph.sum(dim=(-2, -1), keepdim=True))
        torch.testing.assert_close(ih.sum(dim=(-2, -1)), torch.ones(3))
        self.assertTrue(bool((ih >= 0).all()))
        with self.assertRaises(ValueError):
            r8.mix_observation(rt, ph, 1.5)

    def test_kl_matches_map_loss_scale_invariance(self):
        g = torch.Generator().manual_seed(1)
        a, b = torch.rand(2, 8, 8, generator=g), torch.rand(2, 8, 8, generator=g)
        # alpha=0 observation is the normalized synthetic flux: loss must equal KL on the raw (unnormalized) flux
        torch.testing.assert_close(r8.kl_per_frame(r8.l1_normalize(a), b), r8.kl_per_frame(a * 3.7, b))
        self.assertLess(float(r8.kl_per_frame(a, a).abs().max()), 1e-6)
        self.assertLess(float(r8.tv_per_frame(a, 2 * a).abs().max()), 1e-6)

    def test_m1_endpoint_identity_float64_large_image(self):
        g = torch.Generator().manual_seed(7)
        r_s = torch.rand(10, 256, 256, generator=g, dtype=torch.float32) * 1e3
        photo = torch.rand(10, 256, 256, generator=g, dtype=torch.float32) * 255.0
        r_d = torch.rand(10, 256, 256, generator=g, dtype=torch.float32) * 1e3
        i0 = r8.mix_observation(r_s.double(), photo.double(), 0.0)
        i1 = r8.mix_observation(r_s.double(), photo.double(), 1.0)
        self.assertLess(abs(float(r8.kl_per_frame(i0, r_d).mean()) - float(r8.kl_per_frame(r_s, r_d).mean())), 1e-12)
        self.assertLess(abs(float(r8.kl_per_frame(i1, r_d).mean()) - float(r8.kl_per_frame(photo, r_d).mean())), 1e-12)


class TestAnalysis(unittest.TestCase):
    def test_anchors_and_retain(self):
        rng = np.random.default_rng(0)
        g0 = 0.2 + 0.05 * rng.standard_normal(40)
        g1 = np.linspace(-0.05, 0.05, 40)  # exactly symmetric around zero
        res = a8.anchors(g0, g1)
        self.assertTrue(res["alpha0"]["pass"])
        self.assertTrue(res["alpha1"]["pass"])
        self.assertTrue(res["pass"])
        self.assertFalse(a8.anchors(g0, g0)["pass"])  # alpha=1 still clearly positive -> anchor fails
        self.assertLess(a8.retain_ratio(g0, g1), 0.5)

    def test_page_detects_decreasing_trend(self):
        rng = np.random.default_rng(1)
        gain = np.column_stack([0.2 - 0.05 * j + 0.01 * rng.standard_normal(30) for j in range(5)])
        self.assertLess(a8.page_decreasing(gain), 0.01)
        self.assertGreater(a8.page_decreasing(gain[:, ::-1]), 0.5)

    def test_collapse_detects_rho_law_and_rejects_alpha_only(self):
        rng = np.random.default_rng(2)
        n, a = 60, 5
        fold = np.arange(n) % 5
        a_idx = np.tile(np.arange(a), (n, 1))
        log_rho = rng.normal(0, 1.5, (n, 1)) - np.linspace(-2, 2, a)[None, :]
        law = np.tanh(log_rho) * 0.2 + 0.01 * rng.standard_normal((n, a))
        self.assertTrue(a8.collapse_cv(log_rho, law, a_idx, fold)["pass"])
        alpha_only = np.tile(np.linspace(0.2, 0.0, a), (n, 1)) + 0.01 * rng.standard_normal((n, a))
        self.assertFalse(a8.collapse_cv(rng.normal(0, 1, (n, a)), alpha_only, a_idx, fold)["pass"])

    def test_zero_crossing(self):
        x = np.linspace(-3, 3, 101)[:, None]
        self.assertAlmostEqual(a8.zero_crossing(x, x - 0.5), 0.5, places=1)
        self.assertIsNone(a8.zero_crossing(x, x + 10))
        self.assertIsNone(a8.zero_crossing(x, x - 10))


@unittest.skipUnless(CACHE.exists(), "deg-3 cache not available")
class TestCrossFitPrior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = torch.load(CACHE, map_location="cpu", weights_only=False)

    def test_exclude_none_is_bitwise_identical(self):
        a = pp.fit_pca_prior("id_random", self.cache, 8)
        for excl in (None, []):
            b = pp.fit_pca_prior("id_random", self.cache, 8, exclude_ids=excl)
            self.assertTrue(torch.equal(a.mean_z, b.mean_z))
            self.assertTrue(torch.equal(a.basis_w, b.basis_w))
            self.assertEqual(a.n_train, b.n_train)

    def test_exclude_subset_refits_on_rest(self):
        tr = sl.get_split_ids("id_random", ("train",))
        excl = tr[:30]
        p = pp.fit_pca_prior("id_random", self.cache, 8, exclude_ids=excl)
        self.assertEqual(p.n_train, len(tr) - 30)
        z = np.stack([self.cache["mirrors"][h]["z_local"].numpy().reshape(-1) for h in tr[30:]]).astype(np.float64)
        np.testing.assert_allclose(p.mean_z.numpy(), z.mean(axis=0), rtol=0, atol=1e-7)

    def test_exclude_non_train_rejected(self):
        val = sl.get_split_ids("id_random", ("val",))
        with self.assertRaises(ValueError):
            pp.fit_pca_prior("id_random", self.cache, 8, exclude_ids=val[:1])


if __name__ == "__main__":
    unittest.main()
