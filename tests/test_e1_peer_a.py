"""Unit tests for E1 faithful Peer A core (scripts/e1_peer_a.py)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import forward_models as fm  # noqa: F401
import e1_peer_a as e1
import split_loader as sl


class TestE1PeerA(unittest.TestCase):
    def test_peer_a_l1_loss_scale_invariance_and_fluxacc_identity(self) -> None:
        """L1 on zero-mean intensity-normalized images equals sum(|p_pred - p_gt|) and is scale-invariant."""
        rng = torch.Generator().manual_seed(0)
        gt = torch.rand((4, 32, 32), generator=rng).clamp(min=0.0)
        pred = torch.rand((4, 32, 32), generator=rng).clamp(min=0.0)

        # Identical up to arbitrary positive scale factor -> exact zero loss
        loss_same = e1.peer_a_l1_loss(gt * 7.3, gt)
        self.assertLess(float(loss_same.max().item()), 1e-6)

        # Algebraic identity: mean(|f(pred) - f(gt)|) == sum(|p_pred - p_gt|) == 2 * (1 - FluxAcc)
        loss_val = e1.peer_a_l1_loss(pred, gt)
        p_pred = pred / pred.sum(dim=(-2, -1), keepdim=True)
        p_gt = gt / gt.sum(dim=(-2, -1), keepdim=True)
        l1_density = (p_pred - p_gt).abs().sum(dim=(-2, -1))
        self.assertLess(float((loss_val - l1_density).abs().max().item()), 1e-5)

        # Differentiable w.r.t. pred
        pred_g = pred.clone().requires_grad_(True)
        e1.peer_a_l1_loss(pred_g, gt).sum().backward()
        self.assertIsNotNone(pred_g.grad)
        self.assertTrue(torch.isfinite(pred_g.grad).all())

    def test_peer_a_l1_reg_shape_and_grad(self) -> None:
        z = torch.randn((3, 4, 7, 7), requires_grad=True)
        reg = e1.peer_a_l1_reg(z)
        self.assertEqual(tuple(reg.shape), (3,))
        reg.sum().backward()
        self.assertEqual(tuple(z.grad.shape), (3, 4, 7, 7))

    def test_build_7x7_scenario_degree3_and_cross_grid_3d(self) -> None:
        manifest = json.loads((ROOT / "data/clean_pool/manifest.json").read_text())
        cache = torch.load(ROOT / "data/clean_pool/nurbs_8x8_deg3_cache.pt", map_location="cpu", weights_only=False)
        hid = sl.get_split_ids("id_random", ("train",))[0]
        sc, ideal_7 = e1.build_7x7_scenario([hid], manifest, n_rays=20, device=torch.device("cpu"))
        hg = sc.heliostat_field.heliostat_groups[0]
        self.assertEqual(hg.nurbs_degrees.tolist(), [3, 3])
        self.assertEqual(tuple(ideal_7.shape), (1, 4, 7, 7, 3))
        # Cross-grid 7x7 ideal vs 8x8 ideal must have zero 3D error
        mrec = cache["mirrors"][hid]
        m3 = fm.compute_surface_3d_metrics(
            ideal_7, mrec["ideal_cp"].unsqueeze(0), mrec["canting"].unsqueeze(0),
            mrec["facet_translations"].unsqueeze(0), hg.nurbs_degrees, torch.device("cpu"),
        )
        for k, v in m3.items():
            self.assertLess(float(v[0]), 1e-4, msg=(k, v[0]))


if __name__ == "__main__":
    unittest.main()
