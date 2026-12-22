"""Unit tests for Open #9 9-1.2 prep and EP-1..EP-4 Test runners & analyzer (synthetic/mock data only).

Test set remains strictly SEALED: these tests NEVER call allow_test=True on real splits and NEVER
read any Test mirror data, fluxes, or metrics.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_open9_pillars as ap9  # noqa: E402
import run_open9_test_e1 as r9e1  # noqa: E402
import run_open9_test_p1 as r9  # noqa: E402
import run_open9_test_pillars_4bc as r94bc  # noqa: E402
import run_open9_test_prep as r9prep  # noqa: E402
import split_loader as sl  # noqa: E402

SPLITS = ("id_random", "near_far", "east_west")


def _make_mock_cal_records(n_frames: int, base_day: str = "2023-09-07") -> list[dict]:
    rng = np.random.default_rng(n_frames)
    recs = []
    for i in range(n_frames):
        day_offset = i % 20
        recs.append({
            "id": f"F{i:04d}",
            "datetime": f"2023-09-{1 + day_offset:02d}T{8 + (i % 8):02d}:{i % 60:02d}:00Z",
            "sun_azimuth": float(100.0 + (i * 7.3) % 160.0),
            "sun_elevation": float(20.0 + (i * 5.1) % 45.0),
            "target_name": "solar_tower_juelich_upper",
        })
    return recs


class TestPrep912(unittest.TestCase):
    def test_merge_manifests_preserves_base_and_blocks_pilots(self):
        base = {"n_heliostats": 2, "heliostats": {"BASE1": {"x": 1}, "BASE2": {"x": 2}}}
        merged = r9prep.merge_manifests_preserving_base(base, {"NEW1": {"x": 3}}, ["NEW1"])
        self.assertEqual(merged["n_heliostats"], 3)
        self.assertEqual(merged["heliostats"]["BASE1"], {"x": 1})
        self.assertEqual(merged["heliostats"]["NEW1"], {"x": 3})

        with self.assertRaises(ValueError):
            r9prep.merge_manifests_preserving_base(base, {"BASE1": {"x": 9}}, ["BASE1"])
        with self.assertRaises(ValueError):
            r9prep.merge_manifests_preserving_base(base, {"AA28": {"x": 9}}, ["AA28"])

    def test_qc_entry_rules(self):
        good_near = {"fit": {"qc_pass": True, "min_cal_gap_days": 5.0}, "score": (10, -5.0, -6.0, "2023-09-07"), "summary": {"id": 1}}
        good_far = {"fit": {"qc_pass": True, "min_cal_gap_days": 90.0}, "score": (0, -90.0, -95.0, "2021-09-09"), "summary": {"id": 2}}
        bad_near = {"fit": {"qc_pass": False, "min_cal_gap_days": 1.0}, "score": (20, -1.0, -2.0, "2023-09-07"), "summary": {"id": 3}}

        _, st1, rec1 = r9prep.evaluate_mirror_qc_entry("M1", [good_near, good_far])
        self.assertEqual(st1, "pass")
        self.assertIsNone(rec1)

        _, st2, rec2 = r9prep.evaluate_mirror_qc_entry("M2", [bad_near, good_far])
        self.assertEqual(st2, "excluded_val_test_only")
        self.assertIsNotNone(rec2)

        _, st3, _ = r9prep.evaluate_mirror_qc_entry("M3", [bad_near])
        self.assertEqual(st3, "excluded_all_roles")

    def test_augment_cache_and_qc_bitwise_base_preservation(self):
        t = torch.randn(4, 8, 8, 3)
        base_cache = {
            "nurbs_degrees": [3, 3],
            "mirrors": {"BASE1": {"ideal_cp": t.clone(), "fitted_cp": t + 0.1, "z_local": t[..., 2].clone(), "best_defl_datetime": "2023-09-07T20:00:00Z"}},
        }
        base_qc = {"excluded_all_roles": ["OLD_BAD"], "excluded_val_test_only": ["OLD_GAP"], "recovered_by_alt_scan": []}
        t2 = torch.randn(4, 8, 8, 3)
        new_fits = {
            "NEW1": {"ideal_cp": t2.clone(), "fitted_cp": t2 + 0.2, "z_local": t2[..., 2].clone(), "best_defl_datetime": "2022-03-03T19:00:00Z"},
            "NEW2": {"ideal_cp": t2.clone(), "fitted_cp": t2 + 0.3, "z_local": t2[..., 2].clone(), "best_defl_datetime": "2021-09-09T19:00:00Z"},
        }
        aug_c, aug_q = r9prep.augment_cache_and_qc_preserving_base(
            base_cache, base_qc, new_fits, {"NEW1": "pass", "NEW2": "excluded_val_test_only"}, []
        )
        self.assertTrue(torch.equal(aug_c["mirrors"]["BASE1"]["fitted_cp"], base_cache["mirrors"]["BASE1"]["fitted_cp"]))
        self.assertIn("NEW1", aug_c["mirrors"])
        self.assertEqual(aug_q["excluded_all_roles"], ["OLD_BAD"])
        self.assertEqual(aug_q["excluded_val_test_only"], ["NEW2", "OLD_GAP"])

        with self.assertRaises(ValueError):
            r9prep.augment_cache_and_qc_preserving_base(
                base_cache, base_qc, {"BASE1": new_fits["NEW1"]}, {"BASE1": "pass"}, []
            )

    def test_build_and_load_test_frame_archive(self):
        manifest = {
            "heliostats": {
                "M_OK1": {"calibrations": _make_mock_cal_records(40)},
                "M_OK2": {"calibrations": _make_mock_cal_records(35)},
                "M_LOW": {"calibrations": _make_mock_cal_records(12)},
            }
        }
        cache = {
            "mirrors": {
                h: {"best_defl_datetime": "2023-09-07T20:00:00Z"} for h in ("M_OK1", "M_OK2", "M_LOW")
            }
        }
        split_ids = {"id_random": ["M_OK1", "M_LOW"], "near_far": ["M_OK1", "M_OK2"], "east_west": ["M_OK1", "M_OK2"]}
        arc = r9prep.build_test_frame_archive(split_ids, manifest, cache)
        self.assertIn("M_LOW", arc["excluded_insufficient_frames"])
        self.assertEqual(arc["independence_summary"]["n_unique_test_mirrors"], 2)
        self.assertEqual(arc["independence_summary"]["n_triple_overlap"], 1)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "arc.json"
            p.write_text(json.dumps(arc))
            act, tr, un, kd, excl = r9.load_archived_frame_splits_full(p, ["M_OK1", "M_LOW"])
            self.assertEqual(act, ["M_OK1"])
            self.assertIn("M_LOW", excl)
            self.assertEqual(len(tr["M_OK1"]), 10)
            self.assertTrue(set(tr["M_OK1"]).isdisjoint(un["M_OK1"]))
            for k in ("1", "2", "5"):
                self.assertEqual(len(kd["M_OK1"][k]), 5)
                self.assertTrue(all(len(d) == int(k) for d in kd["M_OK1"][k]))


class TestSealedGatesAndConfigs(unittest.TestCase):
    def test_all_test_runner_clis_refuse_without_allow_test(self):
        with tempfile.TemporaryDirectory() as td:
            fsp = Path(td) / "frames.json"
            fsp.write_text(json.dumps({"mirrors": {}, "excluded_insufficient_frames": {}}))
            cmds = [
                [sys.executable, str(ROOT / "scripts/run_open9_test_prep.py")],
                [sys.executable, str(ROOT / "scripts/run_open9_test_pillars_4bc.py"), "--split", "id_random", "--frame-splits", str(fsp)],
                [sys.executable, str(ROOT / "scripts/run_open9_test_e1.py"), "--split", "id_random", "--variant", "a1_tuned", "--frame-splits", str(fsp)],
                [sys.executable, str(ROOT / "scripts/run_open9_test_open7.py"), "--frame-splits", str(fsp)],
            ]
            for cmd in cmds:
                proc = subprocess.run(cmd, capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0, cmd)
                self.assertIn("SEALED", proc.stderr + proc.stdout, cmd)

    def test_e1_test_variants_locked_and_pruned_rejected(self):
        for s in SPLITS:
            for v in r9e1.E1_TEST_VARIANTS:
                fh, _, lr, wr = r9e1.resolve_e1_test_variant(s, v)
                self.assertEqual(fh, "H6" if v == "a2_tuned" else "H0")
                self.assertAlmostEqual(wr, 0.2)
                self.assertAlmostEqual(lr, 3e-5 if "tuned" in v else 1e-4)
        for bad in ("a2_default", "a1_rays1500"):
            with self.assertRaises(ValueError):
                r9e1.resolve_e1_test_variant("id_random", bad)

    def test_extract_p1_alpha1_surfaces(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "p1_cp.pt"
            cp_a = torch.ones(2, 4, 8, 8, 3) * 1.0
            cp_b = torch.ones(1, 4, 8, 8, 3) * 2.0
            th_a = torch.ones(2, 8)
            th_b = torch.ones(1, 8) * 3.0
            torch.save({
                "batches": {
                    "0": {"batch_ids": ["M1", "M2"], "by_alpha": {"1": {"cp": cp_a, "theta": th_a}}},
                    "1": {"batch_ids": ["M3"], "by_alpha": {"1": {"cp": cp_b, "theta": th_b}}},
                }
            }, p)
            cps, ths = r94bc.extract_p1_alpha1_surfaces(p, ["M3", "M1"])
            self.assertEqual(tuple(cps.shape), (2, 4, 8, 8, 3))
            self.assertAlmostEqual(float(cps[0].mean()), 2.0)
            self.assertAlmostEqual(float(ths[0].mean()), 3.0)
            with self.assertRaises(KeyError):
                r94bc.extract_p1_alpha1_surfaces(p, ["M1", "MISSING"])

    def test_slurm_templates_have_safety_guards(self):
        for name in (
            "run_open9_test_p1.slurm",
            "run_open9_test_pillars_4bc.slurm",
            "run_open9_test_e1.slurm",
            "run_open9_test_open7.slurm",
        ):
            txt = (ROOT / "slurm" / name).read_text()
            self.assertIn("ALLOW_TEST", txt, name)
            self.assertIn("CSP_CODE_SHA", txt, name)
            self.assertIn("PREREG_REF", txt, name)
            self.assertIn("PYTHONHASHSEED=0", txt, name)


class TestPillarAnalyzersMockE2E(unittest.TestCase):
    def _mock_baselines_and_ep123(self):
        rng = np.random.default_rng(77)
        b_h0, b_h6, ep2, ep3 = {}, {}, {}, {}
        e1_raw = {v: {} for v in r9e1.E1_TEST_VARIANTS}
        for s in SPLITS:
            # Use Train mirror IDs ONLY as synthetic keys so split table lookup works without touching Test
            ids = sl.get_split_ids(s, ("train",))[:24]
            pm_err = rng.uniform(0.9, 1.5, size=len(ids))
            id_err = pm_err + 0.35
            for fh, store in (("H0", b_h0), ("H6", b_h6)):
                store[s] = {
                    "split": s,
                    "locked_forward_hypothesis": fh,
                    "mirror_ids": ids,
                    "balanced": {
                        "ideal": {"per_mirror": {h: {"normal_rmse_mrad": float(id_err[i]), "normal_rmse_detilt_mrad": float(0.8 * id_err[i]), "kl": 0.25, "flux_acc_pct": 75.0} for i, h in enumerate(ids)}},
                        "prior_mean": {"per_mirror": {h: {"normal_rmse_mrad": float(pm_err[i]), "normal_rmse_detilt_mrad": float(0.8 * pm_err[i]), "kl": 0.12, "flux_acc_pct": 85.0} for i, h in enumerate(ids)}},
                        "defl_ref": {"per_mirror": {h: {"normal_rmse_mrad": 0.0, "normal_rmse_detilt_mrad": 0.0, "kl": 0.09, "flux_acc_pct": 88.0} for i, h in enumerate(ids)}},
                    },
                }

            # EP-1: A1_tuned worse than PM (verdict B) but lower unseen KL than DeflRef (paradox)
            for v in r9e1.E1_TEST_VARIANTS:
                fh = "H6" if v == "a2_tuned" else "H0"
                e1_raw[v][s] = {
                    "split": s, "variant": v, "forward_hypothesis": fh, "mirror_ids": ids,
                    "n_unconverged": 0, "unconverged_frac": 0.0, "max_epoch_reached": 2500,
                    "per_mirror": {
                        h: {
                            "normal_rmse_mrad": float(pm_err[i] + 0.25),
                            "normal_rmse_detilt_mrad": float(0.8 * pm_err[i] + 0.20),
                            "surf_z_mae_mm": 1.2,
                            "surf_z_mae_detilt_mm": 0.9,
                            "kl": 0.05,  # lower than DeflRef 0.09 -> paradox
                            "flux_acc_pct": 91.0,
                            "converged_all_draws": True,
                            "converged_epochs": [1200],
                            "epochs_run": [1200],
                        }
                        for i, h in enumerate(ids)
                    },
                }

            # EP-2 (#4b): near flat (verdict B); EP-3 (#4c): strong +0.25 gain (verdict A)
            ep2[s] = {
                "split": s, "forward_hypothesis": "H6", "mirror_ids": ids,
                "by_k": {
                    str(k): {"map": {"per_mirror": {
                        h: {"normal_rmse_mrad": float(pm_err[i] - 0.01), "normal_rmse_detilt_mrad": float(0.8 * pm_err[i]), "kl": 0.11}
                        for i, h in enumerate(ids)
                    }}}
                    for k in (1, 2, 5, 10)
                },
            }
            ep3[s] = {
                "split": s, "forward_hypothesis": "H6", "mirror_ids": ids,
                "k10_optimizer_diagnostic_crn": {"frac_j_map_gt_j_star": 0.0},
                "by_k": {
                    str(k): {"map": {"per_mirror": {
                        h: {"normal_rmse_mrad": float(pm_err[i] - 0.05 * (k ** 0.7)), "normal_rmse_detilt_mrad": float(0.8 * pm_err[i] - 0.20), "kl": 0.01}
                        for i, h in enumerate(ids)
                    }}}
                    for k in (1, 2, 5, 10)
                },
            }
        return b_h0, b_h6, e1_raw, ep2, ep3

    def test_ep1_blocks_cross_forward_model_and_analyzes_mock(self):
        b_h0, b_h6, e1_raw, ep2, ep3 = self._mock_baselines_and_ep123()
        # Cross-forward-model R9 guard must raise AssertionError
        with self.assertRaises(AssertionError):
            ap9.analyze_ep1_test({"a1_tuned": e1_raw["a1_tuned"]}, b_h6, b_h6)

        res1 = ap9.analyze_ep1_test(e1_raw, b_h0, b_h6)
        self.assertEqual(res1["overall_primary_verdict"], "B")
        self.assertEqual(len(res1["by_variant"]["a1_tuned"]["key_secondary_3_flux_paradox_kl_lt_defl_ref"]["sig_splits_holm"]), 3)

        res2 = ap9.analyze_ep2_test(ep2, b_h6)
        self.assertEqual(res2["overall_verdict"], "B")

        res3 = ap9.analyze_ep3_test(ep3, b_h6, ep2)
        self.assertEqual(res3["overall_verdict"], "A")
        self.assertGreater(res3["splits"]["id_random"]["descriptive_gain_sim_minus_real_mean"], 0.15)

    def test_ep4_dual_bca_and_percentile_ci_zero_tie_transparency(self):
        rng = np.random.default_rng(123)
        loss = rng.exponential(0.01, size=35)
        g = loss + 0.002 * rng.standard_normal(size=35)
        # Identical score & baseline -> 100% exact zero diff; unbiased percentile CI must be [0, 0] -> verdict B
        pct = ap9.paired_percentile_clr_diff(loss, g, g, n_boot=1000, seed=42)
        self.assertEqual(pct["percentile_ci_low"], 0.0)
        self.assertEqual(pct["percentile_ci_high"], 0.0)
        self.assertEqual(pct["frac_exact_zero_diff"], 1.0)
        self.assertEqual(pct["percentile_verdict"], "B")

    def test_ep4_full_mock_end_to_end_with_e1_backfill(self):
        """Execute analyze_ep4_test end-to-end on mock 3-split raw JSON matching run_open9_test_open7.py schema."""
        rng = np.random.default_rng(99)
        ep4_raw = {"splits": {}}
        for s in SPLITS:
            ids = sl.get_split_ids(s, ("train",))[:25]
            tbl = sl.load_split_table(s)
            by_scale = {}
            for sc in ("1.00", "0.75", "1.25"):
                pm = {}
                for h in ids:
                    eta_id = float(rng.uniform(0.85, 0.99))
                    dl_t = float(rng.exponential(0.008))
                    dl_pm = float(0.8 * dl_t + 0.001 * rng.uniform(0, 1))
                    row = {
                        "r_m": float(tbl[h]["r_m"]),
                        "east_m": float(tbl[h]["east_m"]),
                        "north_m": float(tbl[h]["north_m"]),
                        "eta_ideal_w": eta_id,
                        "eta_ideal_u": eta_id,
                        "one_minus_eta_ideal_w": 1.0 - eta_id,
                        "peak_ideal_w": 100.0,
                        "peak_ideal_u": 100.0,
                        "eta_truth_w": eta_id - dl_t,
                        "eta_truth_u": eta_id - dl_t,
                        "dl_truth_w": dl_t,
                        "dl_truth_u": dl_t,
                        "peak_rel_diff_truth_w": -0.15,
                        "peak_abs_rel_diff_truth_w": 0.15,
                        "peak_drop_rel_truth_w": 0.15,
                        "eta_pm_w": eta_id - dl_pm,
                        "eta_pm_u": eta_id - dl_pm,
                        "dl_pm_w": dl_pm,
                        "dl_pm_u": dl_pm,
                        "peak_rel_diff_pm_w": -0.10,
                        "peak_abs_rel_diff_pm_w": 0.10,
                        "peak_drop_rel_pm_w": 0.10,
                        "eta_map300_k10_w": eta_id - dl_pm,
                        "eta_map300_k10_u": eta_id - dl_pm,
                        "dl_map300_k10_w": dl_pm,
                        "dl_map300_k10_u": dl_pm,
                        "peak_rel_diff_map300_k10_w": -0.11,
                        "peak_abs_rel_diff_map300_k10_w": 0.11,
                        "peak_drop_rel_map300_k10_w": 0.11,
                        "one_minus_eta_pm_w": 1.0 - (eta_id - dl_pm),
                        "one_minus_eta_pm_u": 1.0 - (eta_id - dl_pm),
                    }
                    if sc == "1.00":
                        row.update({
                            "dl_tilt_w": 0.1 * dl_t,
                            "dl_detilt_w": 0.8 * dl_t,
                            "dl_e1_a1_tuned_w": dl_t + 0.004,
                            "peak_rel_diff_e1_a1_tuned_w": -0.50,
                            "dl_e1_a2_tuned_w": dl_t + 0.002,
                            "peak_rel_diff_e1_a2_tuned_w": 0.08,
                            "dl_e1_a1_default_w": dl_t + 0.005,
                            "peak_rel_diff_e1_a1_default_w": -0.52,
                        })
                    pm[h] = row
                by_scale[sc] = {"per_mirror": pm}

            f7b = {}
            for h in ids:
                ex = float(rng.normal(0.02, 0.05))
                f7b[h] = {
                    "f1_raw_m": 0.6 + ex,
                    "f1_pm_m": 0.6,
                    "f1_excess_pm_m": ex,
                    "f1_major_m": 0.7 + ex,
                    "f2_skew_real": 0.05,
                    "f3_kl_pm": 0.08,
                    "f3_l1_pm": 0.25,
                    "f4_tilt_rms_mrad": 0.4,
                    "f4_disp_m": 0.05,
                    "by_k_draws": {
                        k: {"f1_excess_pm_m": [ex + 0.005 * d for d in range(5)]}
                        for k in ("1", "2", "5")
                    },
                }
            ep4_raw["splits"][s] = {
                "split": s,
                "mirror_ids": ids,
                "receiver_7a": {"by_scale": by_scale, "buie_sensitivity": None, "r10_raw_defl": None},
                "features_7b": {"per_mirror": f7b},
            }

        res4 = ap9.analyze_ep4_test(ep4_raw, n_boot=200, seed=42, verify_prereg=True)
        self.assertIn(res4["overall_7b_verdict_bca"], ("A", "B", "C", "mixed"))
        self.assertIn(res4["overall_7b_verdict_percentile"], ("A", "B", "C", "mixed"))
        for s in SPLITS:
            sp_out = res4["splits"][s]
            self.assertIn("percentile_ci_transparency", sp_out["7b"]["primary"])
            self.assertIn("a1_tuned", sp_out["7a_e1_backfill"])
            self.assertIn("a2_tuned", sp_out["7a_e1_backfill"])

    def test_s5_prep_audit_loader_and_s2_frozen_hash(self):
        import analyze_open9_p1 as a9

        self.assertEqual(
            a9.sha256_file(ROOT / a9.S2_FROZEN_MODELS_PATH),
            a9.S2_FROZEN_MODELS_SHA256,
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prep.json"
            p.write_text(json.dumps({
                "s5_campaign_classification": {"offset_campaigns": ["2022-03-03", "2023-02-08", "2025-01-15"]}
            }))
            camps = a9.resolve_s5_offset_campaigns(p)
            self.assertEqual(camps, frozenset({"2022-03-03", "2023-02-08", "2025-01-15"}))

            p_bad = Path(td) / "bad.json"
            p_bad.write_text(json.dumps({"s5_campaign_classification": {"offset_campaigns": ["2022-03-03"]}}))
            with self.assertRaises(ValueError):
                a9.resolve_s5_offset_campaigns(p_bad)

    def test_load_e1_test_k10_cps_reads_final_cp_key(self):
        import run_open9_test_open7 as r9o7

        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            t = torch.arange(2 * 1 * 4 * 7 * 7 * 3, dtype=torch.float32).reshape(2, 1, 4, 7, 7, 3)
            torch.save(
                {"split": "id_random", "k_shot": 10, "nurbs_degrees": [3, 3], "mirror_ids": ["M2", "M1"], "final_cp": t},
                sd / "e1_a1_tuned_id_random_K10_test_cp.pt",
            )
            out = r9o7.load_e1_test_k10_cps("id_random", sd, ["M1", "M2"], variants=("a1_tuned",))
            self.assertTrue(torch.equal(out["a1_tuned"][0], t[1, 0]))
            self.assertTrue(torch.equal(out["a1_tuned"][1], t[0, 0]))

    def test_independence_metadata_accepts_baselines_dict(self):
        import analyze_e1_val as ae1

        b_h6 = {
            "id_random": {"mirror_ids": ["A", "B"]},
            "near_far": {"mirror_ids": ["B", "C"]},
            "east_west": {"mirror_ids": ["B", "D"]},
        }
        meta = ae1.compute_independence_metadata(b_h6)
        self.assertEqual(meta["n_unique_mirrors"], 4)
        self.assertEqual(meta["n_mirror_split_evaluations"], 6)


if __name__ == "__main__":
    unittest.main()
