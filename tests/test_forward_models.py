"""Unit tests for forward_models.py (Buie sunshape, H0-H6 differentiability, metrics, distance bins)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import forward_models as fm


class TestForwardModels(unittest.TestCase):
    def test_buie_sun_distribution_rms_and_monotonicity(self) -> None:
        torch.manual_seed(0)
        dev = torch.device("cpu")
        d0 = fm.BuieSunDistribution(csr=0.0, sigma_slope_mrad=0.0, device=dev).sample((20000,))
        r0 = torch.linalg.norm(d0, dim=-1) * 1000.0  # mrad
        # Pure solar disk radius is 4.65 mrad -> max <= 4.65 mrad, 1D RMS ~ 2.2-2.4 mrad
        self.assertLessEqual(float(r0.max()), 4.66)
        rms0 = float(torch.sqrt((d0[:, 0] ** 2).mean()) * 1000.0)
        self.assertGreater(rms0, 2.0)
        self.assertLess(rms0, 2.6)

        d_csr = fm.BuieSunDistribution(csr=0.10, sigma_slope_mrad=0.0, device=dev).sample((20000,))
        r_csr = torch.linalg.norm(d_csr, dim=-1) * 1000.0
        # Roughly ~10% of rays in circumsolar aureole > 4.65 mrad
        aureole_frac = float((r_csr > 4.65).float().mean())
        self.assertGreater(aureole_frac, 0.08)
        self.assertLess(aureole_frac, 0.12)

        d_slope = fm.BuieSunDistribution(csr=0.0, sigma_slope_mrad=2.0, device=dev).sample((20000,))
        rms_slope = float(torch.sqrt((d_slope[:, 0] ** 2).mean()) * 1000.0)
        self.assertGreater(rms_slope, rms0 + 0.5)

    def test_all_hypotheses_differentiable_and_positive(self) -> None:
        yy, xx = torch.meshgrid(torch.linspace(-3, 3, 64), torch.linspace(-3, 3, 64), indexing="ij")
        base = torch.exp(-0.5 * (xx**2 + yy**2) / 0.5**2).unsqueeze(0)
        cases = [
            ("H0", {}),
            ("H1", {"sigma_psf_m": 0.20}),
            ("H3", {"sigma_psf_m": 0.15, "gamma": 0.70}),
            ("H4", {"sigma_psf_m": 0.15, "alpha": 2.5}),
            ("H5", {"sigma_psf_m": 0.15}),
            ("H6", {"sigma_psf_m": 0.10, "clip_c": 0.50, "sigma_post_m": 0.08}),
        ]
        for h, p in cases:
            x = base.clone().requires_grad_(True)
            y = fm.apply_post_optics(x, h, p, px_per_m=64.0 / 6.0)
            self.assertEqual(y.shape, base.shape)
            self.assertTrue(torch.isfinite(y).all(), f"Non-finite output for {h}")
            self.assertGreaterEqual(float(y.min()), 0.0)
            loss = y.sum()
            loss.backward()
            self.assertIsNotNone(x.grad)
            self.assertGreater(float(x.grad.abs().sum()), 0.0, f"Zero grad for {h}")
            # Zero-preservation check (prevents H3 clamp floor from turning dead frames uniform)
            z = torch.zeros_like(base)
            yz = fm.apply_post_optics(z, h, p, px_per_m=64.0 / 6.0)
            self.assertEqual(float(yz.sum()), 0.0, f"Non-zero output on all-zero input for {h}")

    def test_flux_metrics_identity_and_flat_top(self) -> None:
        yy, xx = torch.meshgrid(torch.linspace(-3, 3, 256), torch.linspace(-3, 3, 256), indexing="ij")
        g = torch.exp(-0.5 * (xx**2 + yy**2) / 0.8**2).unsqueeze(0)
        m = fm.compute_flux_metrics_per_image(g, g)
        self.assertAlmostEqual(float(m["top1_rel_err_pct"][0]), 0.0, places=4)
        self.assertAlmostEqual(float(m["a50_rel_err_pct"][0]), 0.0, places=4)
        self.assertAlmostEqual(float(m["flux_acc_pct"][0]), 100.0, places=4)
        self.assertAlmostEqual(float(m["kl"][0]), 0.0, places=5)
        # 2D Gaussian theoretical A50/A10 = ln(2)/ln(10) ~= 0.301
        self.assertAlmostEqual(float(m["a50_a10_gt"][0]), 0.301, delta=0.01)

    def test_distance_bins(self) -> None:
        self.assertEqual(fm.distance_bin(43.3), "near")
        self.assertEqual(fm.distance_bin(59.9), "near")
        self.assertEqual(fm.distance_bin(60.0), "mid")
        self.assertEqual(fm.distance_bin(116.2), "mid")
        self.assertEqual(fm.distance_bin(142.2), "far")

    def test_angular_error_mrad_small_angle_precision(self) -> None:
        """Verify float32 inputs do not underflow for small angles (< 0.5 mrad)."""
        for true_mrad in (0.01, 0.1, 0.3, 1.0, 10.0):
            theta = true_mrad * 1e-3
            n1 = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
            n2 = torch.tensor([[float(torch.sin(torch.tensor(theta))), 0.0, float(torch.cos(torch.tensor(theta)))]], dtype=torch.float32)
            got = float(fm.angular_error_mrad(n1, n2)[0])
            self.assertAlmostEqual(got, true_mrad, delta=1e-4, msg=f"Failed at {true_mrad} mrad (got {got})")


if __name__ == "__main__":
    unittest.main()
