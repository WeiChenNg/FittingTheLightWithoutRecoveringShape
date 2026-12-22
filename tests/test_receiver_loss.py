"""Unit tests for Open #7 (7a) cylindrical receiver ray-tracing and leakage guards."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import forward_models as fm
import receiver_loss as rl
import split_loader as sl
from run_gate_b import MANIFEST_PATH, build_split_scenario

DEG3_CACHE_PATH = Path("data/clean_pool/nurbs_8x8_deg3_cache.pt")


class TestReceiverLoss(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads(MANIFEST_PATH.read_text())
        cls.cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
        fm.assert_cache_degrees_match(cls.cache, (3, 3))

    def test_pure_train_guard_blocks_val_test_pilot(self) -> None:
        # Pure train passes
        meta = rl.assert_pure_train_mirrors(["AA36", "BD73"])
        self.assertIn("AA36", meta)
        # Pilot blocked
        with self.assertRaises((AssertionError, ValueError)):
            rl.assert_pure_train_mirrors(["AA28"])
        # Val mirror from id_random blocked
        val_id = sl.get_split_ids("id_random", ("val",))[0]
        with self.assertRaises((AssertionError, ValueError)):
            rl.assert_pure_train_mirrors([val_id])
        # Split train guard blocks val
        with self.assertRaises(ValueError):
            rl.assert_split_train_only("id_random", [val_id])

    def test_solar_grid_symmetry_and_sign(self) -> None:
        g = rl.build_solar_grid("12d", dt_hours=1.0, min_elev_deg=10.0)
        self.assertGreater(g["n_times"], 80)
        # Exact East-West symmetry around solar noon: mean azimuth ~ 0, mean inc_dir East ~ 0
        self.assertAlmostEqual(float(g["az_deg"].mean()), 0.0, places=5)
        self.assertAlmostEqual(float(g["inc_dirs"][:, 0].mean().item()), 0.0, places=5)
        # All incident rays travel downward (z < 0) and toward north (y > 0 at noon)
        self.assertTrue(bool((g["inc_dirs"][:, 2] < 0).all()))
        noon_mask = np.abs(g["solar_h"] - 12.0) < 1e-6
        self.assertTrue(bool((g["inc_dirs"][noon_mask, 1] > 0).all()))
        # Morning (solar_h < 12) sun is in East -> az > 0 -> inc_dir_E < 0
        am_mask = g["solar_h"] < 11.5
        self.assertTrue(bool((g["az_deg"][am_mask] > 0).all()))
        self.assertTrue(bool((g["inc_dirs"][am_mask, 0] < 0).all()))

    def test_tilt_detilt_decomposition_matches_forward_models(self) -> None:
        m = self.cache["mirrors"]["AA36"]
        cp_gt = m["fitted_cp"].unsqueeze(0)
        cp_id = m["ideal_cp"].unsqueeze(0)
        deg = torch.tensor([3, 3])
        cp_tilt, cp_detilt = rl.decompose_facet_tilt_and_detilt(cp_gt, cp_id, deg, torch.device("cpu"))
        # Exact additivity in z
        recon = cp_tilt[..., 2] + cp_detilt[..., 2] - cp_id[..., 2]
        self.assertLess(float((recon - cp_gt[..., 2]).abs().max().item()), 1e-6)
        # Exact parity with forward_models.compute_surface_3d_metrics R8 detilt
        m_full = fm.compute_surface_3d_metrics(
            cp_id, cp_gt, m["canting"].unsqueeze(0), m["facet_translations"].unsqueeze(0), deg, torch.device("cpu")
        )
        m_dt = fm.compute_surface_3d_metrics(
            cp_id, cp_detilt, m["canting"].unsqueeze(0), m["facet_translations"].unsqueeze(0), deg, torch.device("cpu")
        )
        self.assertAlmostEqual(
            float(m_full["normal_rmse_detilt_mrad"][0]),
            float(m_dt["normal_rmse_mrad"][0]),
            places=3,
        )

    def test_receiver_geometry_scaling_and_cpu_smoke(self) -> None:
        dev = torch.device("cpu")
        sc = build_split_scenario(["AA36"], self.manifest, self.cache, n_rays=5, device=dev, use_fitted=True)
        fm.assert_cache_degrees_match(self.cache, sc.heliostat_field.heliostat_groups[0].nurbs_degrees)

        patch_pt = rl.get_receiver_aim_point(sc, use_axis_center=False)
        axis_pt = rl.get_receiver_aim_point(sc, use_axis_center=True)
        self.assertAlmostEqual(float((patch_pt[:3] - axis_pt[:3]).norm().item()), 4.14, places=3)

        # Aperture scaling keeps radius fixed and scales height & opening angle
        cyl = sc.solar_tower.target_areas[1]
        r0 = float(cyl.radii[0].item())
        h0, a0 = rl.set_receiver_aperture_scale(sc, 0.75)
        self.assertAlmostEqual(float(cyl.radii[0].item()), r0, places=5)
        self.assertAlmostEqual(float(cyl.heights[0].item()), 0.75 * h0, places=5)
        self.assertAlmostEqual(float(cyl.opening_angles[0].item()), 0.75 * a0, places=5)
        rl.set_receiver_aperture_scale(sc, 1.0, base_height=h0, base_opening_angle=a0)

        # Single noon sun point CPU trace: ideal spot at patch_center should be centered near (0.5, 0.5)
        g = rl.build_solar_grid("4d", dt_hours=4.0, min_elev_deg=20.0)
        noon_i = int(np.argmin(np.abs(g["solar_h"] - 12.0)))
        g1 = {
            **g,
            "n_times": 1,
            "inc_dirs": g["inc_dirs"][noon_i : noon_i + 1],
            "dni": g["dni"][noon_i : noon_i + 1],
            "day_dt_weights": g["day_dt_weights"][noon_i : noon_i + 1],
            "az_deg": g["az_deg"][noon_i : noon_i + 1],
            "el_deg": g["el_deg"][noon_i : noon_i + 1],
            "doy": g["doy"][noon_i : noon_i + 1],
            "solar_h": g["solar_h"][noon_i : noon_i + 1],
        }
        cp_id = self.cache["mirrors"]["AA36"]["ideal_cp"].unsqueeze(0)
        cp_gt = self.cache["mirrors"]["AA36"]["fitted_cp"].unsqueeze(0)
        res = rl.trace_receiver_grid(
            sc,
            {"ideal": cp_id, "truth": cp_gt},
            g1,
            "gaussian",
            {"sigma_eff_mrad": 2.09},
            dev,
            use_axis_center=False,
            bitmap_res=(64, 64),
            track_centroids=True,
        )
        eta_id = float(res["variants"]["ideal"]["eta_weighted"][0])
        e_c = float(res["variants"]["ideal"]["centroid_e_mean"][0])
        u_c = float(res["variants"]["ideal"]["centroid_u_mean"][0])
        self.assertGreater(eta_id, 0.90)
        self.assertLess(abs(e_c - 0.5), 0.10)
        self.assertLess(abs(u_c - 0.5), 0.10)

    def test_never_val_train_pools_zero_val_overlap(self) -> None:
        from run_open7_7a_train import get_never_val_train_pools
        union_ids, per_split, all_val = get_never_val_train_pools()
        self.assertEqual(len(all_val), 70)
        self.assertEqual(len(union_ids), 138)
        self.assertEqual(len(set(union_ids) & all_val), 0)
        self.assertEqual(len(set(union_ids) & sl.PILOT_MIRRORS), 0)
        for s, ids in per_split.items():
            self.assertEqual(len(set(ids) & all_val), 0)
            sl.assert_no_leakage(s, ids, allowed_roles=("train",), allow_test=False)

    def test_spot_moments_invariance_and_f4_grad(self) -> None:
        from run_open7_7b_features_train import compute_spot_moments, fit_f4_facet_tilts_batched
        from run_gate_b import load_mirror_cal_batch

        # Analytical isotropic Gaussian: rms_r = sqrt(2)*sigma, skew3 = 0
        xs = torch.linspace(-3.0, 3.0, 128, dtype=torch.float64)
        yy, xx = torch.meshgrid(xs, xs, indexing="ij")
        sig = 0.45
        g1 = torch.exp(-0.5 * ((xx - 0.3) ** 2 + (yy + 0.2) ** 2) / (sig ** 2))
        # Rotated asymmetric spot (sum of two Gaussians) -> skew3 > 0 and rotation-invariant
        a1 = torch.exp(-0.5 * (xx ** 2 + yy ** 2) / 0.25) + 0.5 * torch.exp(-0.5 * ((xx - 0.8) ** 2 + yy ** 2) / 0.16)
        a2 = torch.exp(-0.5 * (xx ** 2 + yy ** 2) / 0.25) + 0.5 * torch.exp(-0.5 * (xx ** 2 + (yy - 0.8) ** 2) / 0.16)
        mom = compute_spot_moments(torch.stack([g1, a1, a2], dim=0), crop_m=6.0)
        self.assertAlmostEqual(float(mom["rms_r_m"][0]), (2.0 ** 0.5) * sig, places=2)
        self.assertLess(float(mom["skew3"][0]), 1e-4)
        self.assertGreater(float(mom["skew3"][1]), 0.05)
        self.assertAlmostEqual(float(mom["skew3"][1]), float(mom["skew3"][2]), places=4)

        # 1-mirror 2-step CPU grad check for F4
        dev = torch.device("cpu")
        sc = build_split_scenario(["AA36"], self.manifest, self.cache, n_rays=5, device=dev, use_fitted=False)
        cals = self.manifest["heliostats"]["AA36"]["calibrations"][:2]
        cd = load_mirror_cal_batch("AA36", cals, sc, dev)
        h6_cfg = json.loads(Path("results/gate_b_id_random.json").read_text())["candidates"]["H6"]
        res = fit_f4_facet_tilts_batched(
            sc,
            self.cache["mirrors"]["AA36"]["ideal_cp"].unsqueeze(0),
            cd["gt"].unsqueeze(0),
            cd["inc"].unsqueeze(0),
            cd["tidx"].unsqueeze(0),
            cd["tc"].unsqueeze(0),
            h6_cfg,
            dev,
            n_rays_opt=5,
            steps=2,
            k_micro=1,
        )
        self.assertTrue(np.isfinite(res["f4_tilt_rms_mrad"][0]))
        self.assertGreater(float(res["f4_tilt_rms_mrad"][0]), 0.0)


if __name__ == "__main__":
    unittest.main()
