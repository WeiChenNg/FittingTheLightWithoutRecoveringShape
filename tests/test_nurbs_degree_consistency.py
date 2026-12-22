"""Unit tests enforcing NURBS fitting/evaluation degree parity (R12) and unified 3D audit metrics (R8, R10)."""

from __future__ import annotations

import inspect
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import forward_models as fm  # noqa: E402
import split_loader as sl  # noqa: E402
from artist.nurbs.surfaces import NURBSSurfaces  # noqa: E402
from run_gate_b import build_split_scenario  # noqa: E402


class TestNurbsDegreeConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((ROOT / "data/clean_pool/manifest.json").read_text())
        cls.old_cache = torch.load(ROOT / "data/clean_pool/nurbs_8x8_cache.pt", map_location="cpu", weights_only=False)
        cls.val_id = sl.get_split_ids("id_random", ("val",))[0]
        cls.sc = build_split_scenario([cls.val_id], cls.manifest, cls.old_cache, n_rays=20, device=torch.device("cpu"), use_fitted=False)
        cls.sc_degrees = cls.sc.heliostat_field.heliostat_groups[0].nurbs_degrees.detach().cpu()

    def test_fit_default_degree_equals_scenario_degree(self) -> None:
        """R12: default fitting degree in fit_nurbs_lstsq_local must match Scenario evaluation degree [3, 3]."""
        sig = inspect.signature(fm.fit_nurbs_lstsq_local)
        default_deg = list(sig.parameters["degrees"].default)
        self.assertEqual(default_deg, self.sc_degrees.tolist())
        self.assertEqual(default_deg, [3, 3])

    def test_fit_nurbs_lstsq_local_returns_scenario_degree_on_real_mirror(self) -> None:
        """Fitting a real clean-pool mirror uses [3, 3] and matches raw deflectometry evaluation at [3, 3]."""
        hinfo = self.manifest["heliostats"][self.val_id]
        prop_path = ROOT / hinfo["properties"]
        defl_path = ROOT / self.old_cache["mirrors"][self.val_id]["best_defl_path"]
        if not defl_path.exists():
            self.skipTest(f"Raw deflectometry HDF5 not present on this host: {defl_path}")
        ppos = self.old_cache["power_plant_position"]

        fit = fm.fit_nurbs_lstsq_local(
            hid=self.val_id,
            prop_path=prop_path,
            defl_path=defl_path,
            power_plant_position=ppos,
            n_ctrl=8,
            step_size=20,
            device=torch.device("cpu"),
        )
        self.assertEqual(fit["nurbs_degrees"], self.sc_degrees.tolist())
        # R10 raw deflectometry evaluation on the fitted surface must equal fit_normal_rmse_mrad exactly
        raw_rmse = fm.compute_normal_rmse_vs_raw_defl(
            fit["fitted_cp"],
            fit["ideal_cp"],
            fit["canting"],
            fit["facet_translations"],
            self.sc_degrees,
            defl_path=defl_path,
            step_size=20,
            device=torch.device("cpu"),
        )
        self.assertAlmostEqual(raw_rmse, fit["fit_normal_rmse_mrad"], places=5)

    def test_cache_degree_guard_blocks_legacy_cache(self) -> None:
        """Legacy [2, 2] cache lacks nurbs_degrees=[3, 3] and must be blocked by assert_cache_degrees_match."""
        with self.assertRaises(ValueError):
            fm.assert_cache_degrees_match(self.old_cache, self.sc_degrees)
        with self.assertRaises(ValueError):
            fm.assert_cache_degrees_match({"nurbs_degrees": [2, 2]}, self.sc_degrees)
        fm.assert_cache_degrees_match({"nurbs_degrees": [3, 3]}, self.sc_degrees)

    def test_surface_3d_metrics_cross_grid_and_detilt_invariance(self) -> None:
        """Unified SURF_PTS=50 metrics handle 7x7 vs 8x8 and R8 detilt removes pure per-facet tilt + shift."""
        mrec = self.old_cache["mirrors"][self.val_id]
        ideal_8 = mrec["ideal_cp"].unsqueeze(0)  # [1, 4, 8, 8, 3]
        cant = mrec["canting"].unsqueeze(0)
        tr = mrec["facet_translations"].unsqueeze(0)

        # Build a 7x7 ideal control grid over the exact same facet bounds
        ideal_7 = torch.zeros((1, 4, 7, 7, 3), dtype=ideal_8.dtype)
        for fi in range(4):
            xs = torch.linspace(float(ideal_8[0, fi, :, 0, 0].min()), float(ideal_8[0, fi, :, 0, 0].max()), 7)
            ys = torch.linspace(float(ideal_8[0, fi, 0, :, 1].min()), float(ideal_8[0, fi, 0, :, 1].max()), 7)
            gx, gy = torch.meshgrid(xs, ys, indexing="ij")
            ideal_7[0, fi, :, :, 0] = gx
            ideal_7[0, fi, :, :, 1] = gy

        # Exact flat 7x7 vs flat 8x8 must yield zero error on all metrics
        res_flat = fm.compute_surface_3d_metrics(ideal_7, ideal_8, cant, tr, self.sc_degrees, torch.device("cpu"))
        for k, v in res_flat.items():
            self.assertLess(float(v[0]), 1e-4, msg=f"Flat 7x7 vs 8x8 non-zero for {k}: {v[0]}")

        # Add pure per-facet linear plane tilt + z-offset to 7x7: raw error > 0, detilted error == 0
        tilted_7 = ideal_7.clone()
        tilted_7[0, :, :, :, 2] = 0.002 * tilted_7[0, :, :, :, 0] - 0.0015 * tilted_7[0, :, :, :, 1] + 0.0004
        res_tilt = fm.compute_surface_3d_metrics(tilted_7, ideal_8, cant, tr, self.sc_degrees, torch.device("cpu"))
        self.assertGreater(float(res_tilt["normal_rmse_mrad"][0]), 2.0)
        self.assertGreater(float(res_tilt["surf_z_mae_mm"][0]), 0.5)
        self.assertLess(float(res_tilt["normal_rmse_detilt_mrad"][0]), 1e-3)
        self.assertLess(float(res_tilt["surf_z_mae_detilt_mm"][0]), 1e-3)

    def test_disjoint_frame_ids_guard(self) -> None:
        fm.assert_disjoint_frame_ids(["1", "2"], ["3", "4"], label="ok")
        with self.assertRaises(AssertionError):
            fm.assert_disjoint_frame_ids(["1", "2"], ["2", "3"], label="overlap")
        with self.assertRaises(AssertionError):
            fm.assert_disjoint_frame_ids(["1", "2"], [], label="empty")


if __name__ == "__main__":
    unittest.main()
