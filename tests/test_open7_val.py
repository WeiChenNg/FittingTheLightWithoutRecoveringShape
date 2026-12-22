"""Unit tests for Open #7 Val rendering (scripts/run_open7_val.py) and analysis (scripts/analyze_open7_val.py)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import analyze_open7_val as a7
import forward_models as fm
import receiver_loss as rl
import run_open7_val as r7
import split_loader as sl
from run_gate_b import MANIFEST_PATH, build_split_scenario
from run_open7_7a_train import DEG3_CACHE_PATH, SPLITS, get_never_val_train_pools


class TestOpen7ValPreregAndGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads(MANIFEST_PATH.read_text())
        cls.cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
        fm.assert_cache_degrees_match(cls.cache, (3, 3))

    def test_prereg_params_match_ledger_and_json(self) -> None:
        verified = r7.verify_prereg_params_consistency()
        self.assertEqual(set(verified.keys()), set(SPLITS))
        self.assertAlmostEqual(verified["id_random"]["w"], 0.10, places=8)
        self.assertAlmostEqual(verified["near_far"]["w"], 0.05, places=8)
        self.assertAlmostEqual(verified["east_west"]["w"], 0.25, places=8)
        self.assertAlmostEqual(verified["id_random"]["auroc_p80_threshold"], 0.007328, places=6)
        self.assertAlmostEqual(verified["near_far"]["auroc_p80_threshold"], 0.000402, places=6)
        self.assertAlmostEqual(verified["east_west"]["auroc_p80_threshold"], 0.003613, places=6)

        # Tampered JSON must raise AssertionError
        with tempfile.TemporaryDirectory() as td:
            bad_p = Path(td) / "bad_main.json"
            data = json.loads(r7.DEFAULT_MAIN_SCORE_JSON.read_text())
            data["by_g_candidate"]["one_minus_eta_pm_w"]["id_random"]["final_prereg_params"]["w"] = 0.99
            bad_p.write_text(json.dumps(data))
            with self.assertRaises(AssertionError):
                r7.verify_prereg_params_consistency(main_score_json=bad_p)

    def test_val_mode_requires_explicit_release_flag(self) -> None:
        env = {**__import__("os").environ, "PYTHONHASHSEED": "0"}
        proc = subprocess.run(
            [sys.executable, "scripts/run_open7_val.py", "--mode", "val"],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("confirm-val-release", proc.stderr + proc.stdout)

    def test_test_split_lock_cannot_be_bypassed(self) -> None:
        for s in SPLITS:
            with self.assertRaises(PermissionError):
                sl.get_split_ids(s, ("test",))

    def test_dry_run_mirror_selection_blocks_all_val_pilot_test(self) -> None:
        _, per_split_nv, all_val = get_never_val_train_pools()
        self.assertEqual(len(all_val), 70)
        for s in SPLITS:
            chosen = r7.select_dry_run_never_val_mirrors(s, per_split_nv, all_val, n_mirrors=10)
            self.assertEqual(len(chosen), 10)
            self.assertEqual(len(set(chosen) & all_val), 0)
            self.assertEqual(len(set(chosen) & sl.PILOT_MIRRORS), 0)
            sl.assert_no_leakage(s, chosen, allowed_roles=("train",), allow_test=False, apply_defl_qc=True)

    def test_prior_mean_matches_audit_baselines_and_4b_map300_loader(self) -> None:
        for s in SPLITS:
            z_pm, tr_ids, diff = r7.compute_split_prior_mean_z(s, self.cache, verify_audit_baseline=True)
            self.assertEqual(tuple(z_pm.shape), (4, 8, 8))
            self.assertIsNotNone(diff)
            self.assertLess(float(diff), 1e-6)
            sl.assert_no_leakage(s, tr_ids, allowed_roles=("train",), allow_test=False, apply_defl_qc=True)

            val_ids = sl.get_split_ids(s, ("val",), allow_test=False, apply_defl_qc=True)
            # Reversed order verifies index alignment is order-independent
            cp_fwd = r7.load_4b_map300_k10_cps(s, val_ids, val_ids)
            cp_rev = r7.load_4b_map300_k10_cps(s, list(reversed(val_ids)), val_ids)
            self.assertEqual(tuple(cp_fwd.shape), (len(val_ids), 4, 8, 8, 3))
            self.assertTrue(torch.allclose(cp_fwd[0], cp_rev[-1], atol=1e-7))

    def test_archived_4b_val_frame_ids_disjoint_from_unseen(self) -> None:
        # Pure metadata / frame-ID disjointness check — computes NO loss, score, or label on Val
        for s in SPLITS:
            val_ids = sl.get_split_ids(s, ("val",), allow_test=False, apply_defl_qc=True)
            sched = r7._load_frame_schedule_for_split(s, val_ids, "val", self.manifest, self.cache, None)
            self.assertEqual(set(sched.keys()), set(val_ids))
            for h in val_ids:
                self.assertEqual(len(sched[h]["frame_ids_k10"]), 10)
                self.assertEqual(len(set(sched[h]["frame_ids_k10"]) & set(sched[h]["unseen_frame_ids"])), 0)
                for k_str in ("1", "2", "5"):
                    self.assertEqual(len(sched[h]["k_draws"][k_str]), 5)


class TestOpen7ValStatistics(unittest.TestCase):
    def test_delong_matches_sklearn_and_handles_ties_and_edge_cases(self) -> None:
        rng = np.random.default_rng(123)
        y = np.array([0] * 24 + [1] * 8)
        s_a = rng.normal(0.0, 1.0, size=32) + 1.2 * y
        s_b = rng.normal(0.0, 1.0, size=32) + 0.5 * y
        # Introduce explicit ties
        s_a[0] = s_a[25]
        s_b[1] = s_b[26]

        res_ab = a7.delong_paired_test(y, s_a, s_b)
        res_ba = a7.delong_paired_test(y, s_b, s_a)
        self.assertAlmostEqual(res_ab["auc_a"], float(roc_auc_score(y, s_a)), places=5)
        self.assertAlmostEqual(res_ab["auc_b"], float(roc_auc_score(y, s_b)), places=5)
        self.assertAlmostEqual(res_ab["diff_auc"], -res_ba["diff_auc"], places=5)
        self.assertAlmostEqual(res_ab["se_diff"], res_ba["se_diff"], places=5)
        self.assertAlmostEqual(res_ab["p_two_sided"], res_ba["p_two_sided"], places=5)
        self.assertEqual(res_ab["status"], "ok")

        # Identical scores -> diff=0, p=1
        res_eq = a7.delong_paired_test(y, s_a, s_a)
        self.assertEqual(res_eq["diff_auc"], 0.0)
        self.assertEqual(res_eq["p_two_sided"], 1.0)

        # Single-class & n_pos=1 graceful handling
        res_0 = a7.delong_paired_test(np.zeros(10, dtype=int), s_a[:10], s_b[:10])
        self.assertEqual(res_0["status"], "single_class_undefined")
        y1 = np.array([1] + [0] * 9)
        res_1 = a7.delong_paired_test(y1, s_a[:10], s_b[:10])
        self.assertEqual(res_1["status"], "insufficient_class_count_for_delong_var")
        self.assertTrue(np.isfinite(res_1["auc_a"]))

    def test_intersection_union_verdict(self) -> None:
        self.assertEqual(a7.intersection_union_verdict({"id_random": "A", "near_far": "A", "east_west": "A"}), "A")
        self.assertEqual(a7.intersection_union_verdict({"id_random": "B", "near_far": "B", "east_west": "B"}), "B")
        self.assertEqual(a7.intersection_union_verdict({"id_random": "A", "near_far": "A", "east_west": "C"}), "mixed")
        self.assertEqual(a7.intersection_union_verdict({"id_random": "B", "near_far": "C", "east_west": "B"}), "mixed")
        self.assertEqual(a7.intersection_union_verdict({"id_random": "C", "near_far": "C", "east_west": "C"}), "mixed")

    def test_multidraw_bca_matches_single_when_draws_identical(self) -> None:
        rng = np.random.default_rng(7)
        loss = np.exp(rng.normal(-4.0, 1.5, size=30))
        s = loss + rng.normal(0.0, 0.01, size=30)
        g = loss + rng.normal(0.0, 0.02, size=30)
        single = a7.paired_bca_bootstrap_clr_diff(loss, s, g, budget_frac=0.20, n_boot=500, seed=42)
        multi = a7.paired_bca_bootstrap_multidraw_clr_diff(
            loss, np.tile(s[None, :], (5, 1)), g, budget_frac=0.20, n_boot=500, seed=42
        )
        self.assertAlmostEqual(single["d_obs"], multi["d_obs"], places=5)
        self.assertAlmostEqual(single["ci_low"], multi["ci_low"], places=5)
        self.assertAlmostEqual(single["ci_high"], multi["ci_high"], places=5)
        self.assertEqual(single["verdict"], multi["verdict"])

    def test_s2_empty_class_clause_enforced(self) -> None:
        ids = [f"M{i:02d}" for i in range(25)]
        dl_truth = np.linspace(0.001, 0.10, 25)
        # Among top-5 truth mirrors (indices 20..24), only 2 are tilt-dominated -> must trigger empty-class clause (<3)
        dl_tilt = np.zeros(25)
        dl_detilt = np.full(25, 0.02)
        dl_tilt[23] = 0.05
        dl_tilt[24] = 0.06
        score_s = dl_truth.copy()
        score_g = dl_truth.copy()
        res = a7._s2_binary_class_summary(ids, dl_truth, dl_tilt, dl_detilt, score_s, score_g, budget_frac=0.20)
        self.assertEqual(res["tilt_dom_in_top20"]["count"], 2)
        self.assertTrue(res["tilt_dom_in_top20"]["empty_class_clause_triggered"])
        self.assertIsNone(res["tilt_dom_in_top20"]["recall_S"])
        self.assertIsNone(res["tilt_dom_in_top20"]["recall_G"])
        self.assertEqual(res["detilt_dom_in_top20"]["count"], 3)
        self.assertFalse(res["detilt_dom_in_top20"]["empty_class_clause_triggered"])
        self.assertAlmostEqual(res["detilt_dom_in_top20"]["recall_S"], 1.0, places=4)

    def test_end_to_end_synthetic_analysis_schema(self) -> None:
        rng = np.random.default_rng(99)
        fake_raw: dict = {"meta": {"mode": "dry_run_train"}, "splits": {}}
        for s in SPLITS:
            n = 15
            ids = [f"{s[:2].upper()}{i:02d}" for i in range(n)]
            pm_100 = {}
            pm_075 = {}
            pm_125 = {}
            pm_r10 = {}
            f7b = {}
            for i, h in enumerate(ids):
                dl_t = float(0.0005 * (i + 1) ** 2 / 20.0)
                eta_id = 0.99 - 0.002 * i
                eta_gt = eta_id - dl_t
                eta_pm = eta_id - 0.7 * dl_t
                eta_map = eta_id - 0.8 * dl_t
                base_row = {
                    "r_m": 40.0 + 10.0 * i,
                    "east_m": -20.0 + 3.0 * i,
                    "north_m": 50.0 + 5.0 * i,
                    "eta_ideal_w": eta_id,
                    "eta_ideal_u": eta_id,
                    "one_minus_eta_ideal_w": 1.0 - eta_id,
                    "peak_ideal_w": 100.0,
                    "peak_ideal_u": 100.0,
                    "eta_truth_w": eta_gt,
                    "eta_truth_u": eta_gt,
                    "dl_truth_w": dl_t,
                    "dl_truth_u": dl_t * 0.95,
                    "peak_truth_w": 100.0 * (1.0 - 2.0 * dl_t),
                    "peak_rel_diff_truth_w": -2.0 * dl_t,
                    "peak_abs_rel_diff_truth_w": 2.0 * dl_t,
                    "peak_drop_rel_truth_w": 2.0 * dl_t,
                    "eta_pm_w": eta_pm,
                    "eta_pm_u": eta_pm,
                    "dl_pm_w": eta_id - eta_pm,
                    "dl_pm_u": eta_id - eta_pm,
                    "peak_pm_w": 98.0,
                    "peak_rel_diff_pm_w": -0.02,
                    "peak_abs_rel_diff_pm_w": 0.02,
                    "peak_drop_rel_pm_w": 0.02,
                    "one_minus_eta_pm_w": 1.0 - eta_pm,
                    "one_minus_eta_pm_u": 1.0 - eta_pm,
                    "eta_map300_k10_w": eta_map,
                    "dl_map300_k10_w": eta_id - eta_map,
                    "peak_rel_diff_map300_k10_w": -0.025,
                    "peak_abs_rel_diff_map300_k10_w": 0.025,
                    "dl_tilt_w": 0.1 * dl_t,
                    "dl_detilt_w": 0.8 * dl_t,
                    "eta_e1_a1_w": None,
                    "dl_e1_a1_w": None,
                    "peak_rel_diff_e1_a1_w": None,
                    "eta_e1_a2_w": None,
                    "dl_e1_a2_w": None,
                    "peak_rel_diff_e1_a2_w": None,
                }
                pm_100[h] = base_row
                pm_075[h] = {**base_row, "dl_truth_w": dl_t * 1.5, "one_minus_eta_pm_w": (1.0 - eta_pm) * 1.4}
                pm_125[h] = {**base_row, "dl_truth_w": dl_t * 0.6, "one_minus_eta_pm_w": (1.0 - eta_pm) * 0.7}
                pm_r10[h] = {"dl_raw_defl_w": dl_t * 1.02}
                f1_ex = float(0.01 * i + rng.normal(0.0, 0.02))
                f7b[h] = {
                    "r_m": base_row["r_m"],
                    "east_m": base_row["east_m"],
                    "north_m": base_row["north_m"],
                    "f1_raw_m": 0.8 + f1_ex,
                    "f1_pm_m": 0.8,
                    "f1_excess_pm_m": f1_ex,
                    "f1_major_m": 0.9 + f1_ex,
                    "f2_skew_real": 0.2,
                    "f3_kl_pm": 0.08,
                    "f3_l1_pm": 0.15,
                    "f4_tilt_rms_mrad": 0.5,
                    "f4_disp_m": 0.05,
                    "by_k_draws": {
                        k_s: {"f1_excess_pm_m": [f1_ex + float(rng.normal(0.0, 0.01)) for _ in range(5)]}
                        for k_s in ("1", "2", "5")
                    },
                }
            fake_raw["splits"][s] = {
                "split": s,
                "mirror_ids": ids,
                "receiver_7a": {
                    "by_scale": {"1.00": {"per_mirror": pm_100}, "0.75": {"per_mirror": pm_075}, "1.25": {"per_mirror": pm_125}},
                    "r10_raw_defl": {"method": "kd_nearest_50x50", "per_mirror": pm_r10},
                },
                "features_7b": {"per_mirror": f7b},
            }

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "raw.json"
            p.write_text(json.dumps(fake_raw))
            res = a7.analyze_open7_file(p, n_boot=200, seed=42)
            self.assertIn(res["overall_7b_verdict"], ("A", "B", "mixed"))
            for s in SPLITS:
                self.assertIsNone(res["part_7a"][s]["surfaces"]["e1_a1"])
                self.assertIsNotNone(res["part_7a"][s]["surfaces"]["map300_k10"])
                sec = res["part_7b"][s]["secondary"]
                self.assertIn("S_vs_r_m_clr20", sec)
                self.assertIn("auroc_delong", sec)
                self.assertIn("s2_blind_spot", sec)
                self.assertIn("1", sec["k_curve"])
                self.assertIn("peak_flux_loss", sec)
                self.assertIn("0.75", sec["sensitivities"]["aperture_scale"])
                self.assertIsNotNone(sec["sensitivities"]["r10_raw_deflectometry"])


class TestOpen7R10RawDeflSmoke(unittest.TestCase):
    def test_r10_pack_and_cpu_trace_on_pure_train_mirror(self) -> None:
        cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
        manifest = json.loads(MANIFEST_PATH.read_text())
        hid = "AA36"
        rl.assert_pure_train_mirrors([hid])
        defl_p = Path(cache["mirrors"][hid]["best_defl_path"])
        if not defl_p.exists():
            self.skipTest(f"Raw deflectometry .h5 not present on this host ({defl_p}); local Mac only")

        pack = r7.build_raw_defl_surface_pack([hid], cache, method="uniform_stride_2500")
        self.assertEqual(tuple(pack["points"][hid].shape), (10000, 4))
        self.assertEqual(tuple(pack["normals"][hid].shape), (10000, 4))
        norms = pack["normals"][hid][:, :3].norm(dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

        dev = torch.device("cpu")
        sc = build_split_scenario([hid], manifest, cache, n_rays=5, device=dev, use_fitted=False)
        cp_id = cache["mirrors"][hid]["ideal_cp"].unsqueeze(0)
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
        tr = r7.trace_raw_deflectometry_receiver(
            sc,
            cp_id,
            pack["points"][hid].unsqueeze(0),
            pack["normals"][hid].unsqueeze(0),
            g1,
            "gaussian",
            {"sigma_eff_mrad": 2.09},
            dev,
            bitmap_res=(64, 64),
            seed=42,
        )
        eta_rd = float(tr["variants"]["raw_defl"]["eta_weighted"][0])
        self.assertGreater(eta_rd, 0.80)
        self.assertLessEqual(eta_rd, 1.0)


if __name__ == "__main__":
    unittest.main()
