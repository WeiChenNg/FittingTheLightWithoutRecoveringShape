"""Unit tests for Open #7 X8: LOO Prior-Mean 7a receiver loss & main-score / power analysis."""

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
from run_open7_7a_prior_mean_train import compute_loo_prior_mean_cps, summarize_eta_ideal_parity
from run_open7_7a_train import DEG3_CACHE_PATH, SPLITS, get_never_val_train_pools


class TestOpen7X8PriorMean(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads(MANIFEST_PATH.read_text())
        cls.cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
        fm.assert_cache_degrees_match(cls.cache, (3, 3))

    def test_loo_prior_mean_excludes_self_and_preserves_xy(self) -> None:
        ids = ["AA36", "AE36", "AF31"]
        # Reverse order for hg_names to ensure index mapping is order-independent
        hg_names = ["AF31", "AA36", "AE36"]
        pm_cps = compute_loo_prior_mean_cps(ids, hg_names, self.cache)
        self.assertEqual(tuple(pm_cps.shape), (3, 4, 8, 8, 3))

        for pos, h in enumerate(hg_names):
            others = [o for o in ids if o != h]
            expected_z = torch.stack(
                [self.cache["mirrors"][o]["z_local"].to(torch.float64) for o in others], dim=0
            ).mean(dim=0).to(torch.float32)
            ideal_cp = self.cache["mirrors"][h]["ideal_cp"]
            self.assertTrue(torch.allclose(pm_cps[pos, ..., :2], ideal_cp[..., :2], atol=1e-7))
            self.assertTrue(torch.allclose(pm_cps[pos, ..., 2], expected_z, atol=1e-6))

            # Confirm target mirror's own z_local is NOT equal to LOO mean (non-trivial exclusion)
            self_z = self.cache["mirrors"][h]["z_local"].to(torch.float32)
            self.assertGreater(float((pm_cps[pos, ..., 2] - self_z).abs().max().item()), 1e-6)

    def test_never_val_pools_match_stored_7a_and_exclude_all_val_pilot(self) -> None:
        ref_path = Path("results/open7_exploration/7a_train_losses.json")
        self.assertTrue(ref_path.exists(), f"Missing {ref_path}")
        ref = json.loads(ref_path.read_text())
        _, per_split, all_val = get_never_val_train_pools()
        self.assertEqual(len(all_val), 70)
        for s in SPLITS:
            self.assertEqual(per_split[s], ref["meta"]["per_split_ids"][s])
            self.assertEqual(len(set(per_split[s]) & all_val), 0)
            self.assertEqual(len(set(per_split[s]) & sl.PILOT_MIRRORS), 0)
            sl.assert_no_leakage(s, per_split[s], allowed_roles=("train",), allow_test=False, apply_defl_qc=True)

    def test_eta_ideal_parity_summary_and_cpu_trace_smoke(self) -> None:
        ids = ["AA36", "BD73"]
        dev = torch.device("cpu")
        sc = build_split_scenario(ids, self.manifest, self.cache, n_rays=5, device=dev, use_fitted=False)
        hg_names = list(sc.heliostat_field.heliostat_groups[0].names)
        cp_id = torch.stack([self.cache["mirrors"][h]["ideal_cp"] for h in hg_names], dim=0)
        cp_pm = compute_loo_prior_mean_cps(ids, hg_names, self.cache)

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
        res = rl.trace_receiver_grid(
            sc,
            {"ideal": cp_id, "prior_mean": cp_pm},
            g1,
            "gaussian",
            {"sigma_eff_mrad": 2.09},
            dev,
            use_axis_center=False,
            bitmap_res=(64, 64),
            seed=42,
        )
        eta_id = res["variants"]["ideal"]["eta_weighted"]
        eta_pm = res["variants"]["prior_mean"]["eta_weighted"]
        self.assertTrue(bool(np.all((eta_id > 0.5) & (eta_id <= 1.0))))
        self.assertTrue(bool(np.all((eta_pm > 0.5) & (eta_pm <= 1.0))))

        fake_cur = {
            "AA36": {"eta_ideal_w": 0.9990, "eta_ideal_u": 0.9980},
            "BD73": {"eta_ideal_w": 0.8505, "eta_ideal_u": 0.8400},
        }
        fake_ref = {
            "AA36": {"eta_ideal_w": 0.9990, "eta_ideal_u": 0.9981},
            "BD73": {"eta_ideal_w": 0.8500, "eta_ideal_u": 0.8402},
        }
        par = summarize_eta_ideal_parity(fake_cur, fake_ref)
        self.assertAlmostEqual(par["max_abs_diff_w"], 0.0005, places=6)
        self.assertEqual(par["worst_mirror_w"], "BD73")
        self.assertAlmostEqual(par["max_abs_diff_u"], 0.0002, places=6)


class TestOpen7X8MainScore(unittest.TestCase):
    def test_w_grid_tie_breaks_to_smaller_w_and_handles_w_zero(self) -> None:
        from analyze_open7_main_score import W_GRID, compute_main_score, select_w_grid
        from analyze_open7_train_exploration import paired_bca_bootstrap_clr_diff

        # Pure G already ranks loss perfectly -> w=0 achieves CLR@20=1.0, must pick w=0.0 on tie
        loss = np.linspace(0.0, 1.0, 25)
        g = loss.copy()
        f1 = np.zeros_like(loss)  # zero variance -> standardized to 0 -> identical across all w
        fit = select_w_grid(loss, g, f1, w_grid=W_GRID, budget_frac=0.20)
        self.assertEqual(fit["w"], 0.0)
        self.assertAlmostEqual(fit["best_clr20"], 1.0, places=6)

        # Degenerate w=0 paired BCa (S == z(G) -> exact same ranking as G -> D == 0)
        s_vec = compute_main_score(g, f1, fit["g_mean"], fit["g_std"], fit["f1_excess_pm_mean"], fit["f1_excess_pm_std"], 0.0)
        rb = paired_bca_bootstrap_clr_diff(loss, s_vec, g, budget_frac=0.20, n_boot=300, seed=42)
        self.assertEqual(rb["d_obs"], 0.0)
        self.assertEqual(rb["ci_width"], 0.0)
        self.assertEqual(rb["verdict"], "B")

    def test_g_selection_and_s2_continuous_positive_parts(self) -> None:
        from analyze_open7_main_score import compute_s2_continuous, select_g_candidate

        rng = np.random.default_rng(7)
        split_arrays = {}
        for s in ("id_random", "near_far", "east_west"):
            loss = np.exp(rng.normal(0.0, 1.0, size=30))
            split_arrays[s] = {
                "loss": loss,
                "dl_pm_w": loss + rng.normal(0.0, 0.05, size=30),
                "one_minus_eta_pm_w": -loss + rng.normal(0.0, 0.05, size=30),
            }
        gs = select_g_candidate(split_arrays, n_folds=5, seed=42)
        self.assertEqual(gs["selected_g"], "dl_pm_w")
        self.assertTrue(gs["cv_and_full_pool_agree"])

        # S2 continuous positive part: negative values clipped to 0
        dl_tilt = np.array([-0.02, 0.0, 0.01, 0.05, 0.10, -0.01, 0.0, 0.02, 0.0, 0.0])
        dl_detilt = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.10, 0.20, 0.0, 0.0, 0.0])
        score_s = np.array([0.0, 0.1, 0.2, 0.8, 0.9, 0.3, 0.4, 0.5, 0.0, 0.0])  # top-2: indices 4, 3
        s2 = compute_s2_continuous(dl_tilt, dl_detilt, {"S": score_s}, budget_frac=0.20)
        # Oracle top-2 tilt_pos = 0.10 + 0.05 = 0.15; S picks indices 4, 3 -> 0.15 -> ratio 1.0
        self.assertAlmostEqual(s2["by_score"]["S"]["tilt_recovery_ratio_at_20"], 1.0, places=5)
        # Oracle top-2 detilt_pos = 0.20 + 0.10 = 0.30; S picks 0.04 + 0.03 = 0.07 -> ratio 0.07/0.30
        self.assertAlmostEqual(s2["by_score"]["S"]["detilt_recovery_ratio_at_20"], 0.07 / 0.30, places=5)


if __name__ == "__main__":
    unittest.main()
