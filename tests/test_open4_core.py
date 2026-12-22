"""Unit tests for Open #4 PCA prior, SVGD / OU-Langevin samplers, CRPS, coverage, and directional Wilcoxon."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pca_prior as pp
import posterior_samplers as ps
import split_loader as sl


class TestOpen4Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cache = torch.load(ROOT / "data/clean_pool/nurbs_8x8_cache.pt", map_location="cpu", weights_only=False)

    def test_pca_and_radial_prior_split_isolation_and_differentiability(self) -> None:
        expected_n = {"id_random": 148, "near_far": 139, "east_west": 76}
        priors = {}
        for s in ("id_random", "near_far", "east_west"):
            for mode in ("pca", "radial_pca"):
                pr = pp.fit_pca_prior(s, self.cache, latent_dim=16, mode=mode)
                self.assertEqual(pr.n_train, expected_n[s])
                self.assertEqual(tuple(pr.basis_w.shape), (256, 16))
                self.assertGreater(pr.explained_variance_ratio, 0.90)
                priors[(s, mode)] = pr

        # Distinct splits must yield distinct PCA bases
        self.assertGreater(float((priors[("id_random", "pca")].basis_w.abs() - priors[("near_far", "pca")].basis_w.abs()).abs().max()), 1e-4)

        # Differentiable decode & round-trip encode on radial_pca
        pr_rad = priors[("near_far", "radial_pca")]
        theta = torch.randn(4, 5, 16, requires_grad=True)
        r_m = torch.tensor([40.0, 60.0, 85.0, 110.0]).view(4, 1)
        z = pr_rad.decode(theta, r_m=r_m)
        self.assertEqual(tuple(z.shape), (4, 5, 4, 8, 8))
        z.pow(2).sum().backward()
        self.assertIsNotNone(theta.grad)
        self.assertGreater(float(theta.grad.abs().max()), 0.0)

        theta_back = pr_rad.encode(z.detach(), r_m=r_m)
        self.assertLess(float((theta_back - theta.detach()).abs().max()), 1e-4)

    def test_svgd_and_ou_langevin_recover_exact_anisotropic_gaussian(self) -> None:
        torch.manual_seed(0)
        m, p, d = 3, 64, 4
        # Target posterior: N(mu_true, diag(var_true)) where prior is N(0, I) and likelihood is Gaussian
        # log p(theta) = -0.5 * ||theta||^2 - 0.5 * sum_k prec_lik[k] * (theta_k - y_k)^2
        prec_lik = torch.tensor([9.0, 3.0, 1.0, 0.0])  # var_post = 1 / (1 + prec_lik) = [0.1, 0.25, 0.5, 1.0]
        y_obs = torch.tensor([1.5, -1.0, 0.8, 0.0])
        var_true = 1.0 / (1.0 + prec_lik)
        mu_true = (prec_lik * y_obs) * var_true

        # 1. SVGD
        theta_s = torch.randn(m, p, d)
        updater = ps.BatchedSVGDUpdater((m, p, d), lr=0.10, device=torch.device("cpu"))
        for t in range(250):
            score = -theta_s - prec_lik * (theta_s - y_obs)
            lr_scale = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * t / 250.0))
            theta_s = updater.step(theta_s, score, lr_scale=lr_scale)
        err_mu_s = float((theta_s.mean(dim=1) - mu_true).abs().max())
        err_sd_s = float((theta_s.std(dim=1, unbiased=True) - var_true.sqrt()).abs().max())
        self.assertLess(err_mu_s, 0.05)
        self.assertLess(err_sd_s, 0.12)

        # 2. OU-Langevin (exact exponential integrator on prior + Gaussian likelihood)
        gen = torch.Generator().manual_seed(123)
        theta_l = torch.randn(m, 256, d, generator=gen)
        for _ in range(300):
            lik_grad = -prec_lik * (theta_l - y_obs)
            theta_l = ps.ou_langevin_step(theta_l, lik_grad, eta=0.05, max_lik_grad_norm=50.0, generator=gen)
        err_mu_l = float((theta_l.mean(dim=1) - mu_true).abs().max())
        err_sd_l = float((theta_l.std(dim=1, unbiased=True) - var_true.sqrt()).abs().max())
        self.assertLess(err_mu_l, 0.10)
        self.assertLess(err_sd_l, 0.10)

    def test_crps_exactness_and_properness(self) -> None:
        rng = np.random.default_rng(7)
        # P=1 must equal exact MAE
        x1 = np.array([[2.5, -1.0]])
        y1 = np.array([1.0, 0.5])
        np.testing.assert_allclose(ps.ensemble_crps(x1, y1), np.abs(x1[0] - y1), atol=1e-12)

        # Compare fast O(P log P) formula against brute-force O(P^2) definition
        x = rng.normal(0.0, 1.0, size=(16, 10))
        y = rng.normal(0.0, 1.0, size=(10,))
        fast = ps.ensemble_crps(x, y)
        brute = np.mean(np.abs(x - y[None, :]), axis=0) - 0.5 * np.mean(np.abs(x[:, None, :] - x[None, :, :]), axis=(0, 1))
        np.testing.assert_allclose(fast, brute, atol=1e-12)

        # Proper scoring rule: true N(0,1) beats under-dispersed N(0, 0.1^2) and over-dispersed N(0, 3^2)
        y_many = rng.normal(0.0, 1.0, size=(500,))
        c_true = ps.ensemble_crps(rng.normal(0.0, 1.0, size=(32, 500)), y_many).mean()
        c_narrow = ps.ensemble_crps(rng.normal(0.0, 0.1, size=(32, 500)), y_many).mean()
        c_wide = ps.ensemble_crps(rng.normal(0.0, 3.0, size=(32, 500)), y_many).mean()
        self.assertLess(c_true, c_narrow)
        self.assertLess(c_true, c_wide)

    def test_directional_wilcoxon_and_non_inferiority(self) -> None:
        # Higher is better (e.g. FluxAcc): A slightly lower than B by 0.5 pp, delta = 2.0 pp -> pass NI
        b = np.linspace(88.0, 92.0, 25)
        a_good = b + 1.0
        res_good = ps.paired_wilcoxon_directional(a_good, b, higher_is_better=True)
        self.assertEqual(res_good["n_a_better"], 25)
        self.assertEqual(res_good["n_b_better"], 0)
        self.assertTrue(res_good["a_sig_better"])

        a_ni = b - 0.5
        res_ni = ps.paired_wilcoxon_directional(a_ni, b, higher_is_better=True, non_inferiority_delta=2.0)
        self.assertEqual(res_ni["n_a_better"], 0)
        self.assertEqual(res_ni["n_b_better"], 25)
        self.assertTrue(res_ni["pass_non_inferiority"])

        a_bad = b - 3.5
        res_bad = ps.paired_wilcoxon_directional(a_bad, b, higher_is_better=True, non_inferiority_delta=2.0)
        self.assertFalse(res_bad["pass_non_inferiority"])

    def test_evaluate_3d_uncertainty_matches_prior_mean_json_exact_degrees(self) -> None:
        """Prevent NURBS degree mismatch ([2,2] vs Scenario [3,3]) by asserting exact parity with prior_mean_val.json."""
        import json
        import run_open4_val as o4

        pm_json = ROOT / "results/prior_mean_val_H6_deg3.json"
        if not pm_json.exists():
            self.skipTest("results/prior_mean_val_H6_deg3.json not present")
        deg3_cache = torch.load(ROOT / "data/clean_pool/nurbs_8x8_deg3_cache.pt", map_location="cpu", weights_only=False)
        pm_data = json.loads(pm_json.read_text())["splits"]["id_random"]["balanced"]["prior_mean"]["per_mirror"]
        val_ids = sl.get_split_ids("id_random", ("val",))[:3]
        pr = pp.fit_pca_prior("id_random", deg3_cache, latent_dim=16, mode="pca")
        z_mean = pr.decode(torch.zeros(16))

        # Construct [3, 1, 1, 4, 8, 8, 3] Prior-Mean control points
        cps = []
        for hid in val_ids:
            cp = deg3_cache["mirrors"][hid]["ideal_cp"].clone()
            cp[..., 2] = z_mean
            cps.append(cp)
        particles_cp = torch.stack(cps, dim=0)[:, None, None]  # [3, D=1, P=1, 4, 8, 8, 3]
        geom = o4.evaluate_3d_uncertainty(
            particles_cp, val_ids, deg3_cache, torch.tensor([3, 3], dtype=torch.int32), torch.device("cpu")
        )
        for hid in val_ids:
            self.assertAlmostEqual(geom[hid]["normal_rmse_mrad"], pm_data[hid]["normal_rmse_mrad"], places=4)


if __name__ == "__main__":
    unittest.main()
