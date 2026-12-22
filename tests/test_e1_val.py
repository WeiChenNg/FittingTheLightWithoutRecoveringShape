"""Guardrail unit tests for Open #6 / E1 tuning, Val runner, statistical verdicts, and wording map."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_e1_val as ae1
import e1_peer_a as e1
import forward_models as fm
import run_e1_val as re1
import split_loader as sl
from run_gate_b import load_mirror_cal_batch
from run_open7_7a_train import get_never_val_train_pools


class TestE1ValGuardrails(unittest.TestCase):
    def test_val_release_gate_blocks_without_flag(self) -> None:
        with self.assertRaises(PermissionError):
            re1.enforce_val_release_gate("val", confirm_val_release=False)
        # Dry-run and tune do not require Val release flag
        re1.enforce_val_release_gate("dry_run_train", confirm_val_release=False)
        re1.enforce_val_release_gate("tune", confirm_val_release=False)
        re1.enforce_val_release_gate("val", confirm_val_release=True)

    def test_test_split_lock_cannot_be_bypassed(self) -> None:
        for s in re1.SPLITS:
            with self.assertRaises(PermissionError):
                sl.get_split_ids(s, ("test",), allow_test=False)

    def test_never_val_tuning_subsets_strict_isolation_and_sizes(self) -> None:
        _, per_split_nv, all_val = get_never_val_train_pools()
        self.assertEqual(len(all_val), 70)
        self.assertEqual({s: len(per_split_nv[s]) for s in re1.SPLITS}, {"id_random": 126, "near_far": 115, "east_west": 66})
        expected_n = {"id_random": 32, "near_far": 30, "east_west": 23}
        for strat in ("stratified_r", "uniform"):
            for s in re1.SPLITS:
                sub1 = re1.select_never_val_tuning_subset(s, strategy=strat, seed=42)
                sub2 = re1.select_never_val_tuning_subset(s, strategy=strat, seed=42)
                self.assertEqual(sub1, sub2, msg=(strat, s))
                self.assertEqual(len(sub1), expected_n[s])
                self.assertEqual(len(set(sub1) & all_val), 0)
                self.assertEqual(len(set(sub1) & sl.PILOT_MIRRORS), 0)
        # Injecting ANY Val mirror (even from another split) must fail assert_never_val_mirrors
        other_val = sorted(set(sl.get_split_ids("near_far", ("val",))) & set(sl.get_split_ids("id_random", ("train",))))[0]
        with self.assertRaises(AssertionError):
            re1.assert_never_val_mirrors("id_random", [other_val])

    def test_continuation_trigger_exact_10pct_boundary_and_cap(self) -> None:
        # Exactly 10% (1/10) does NOT trigger (>10% required)
        self.assertIsNone(re1.should_continue_epochs([True] + [False] * 9, 2500))
        # >10% (2/10 = 20%) triggers 2500 -> 5000 -> 10000 -> None (hard cap)
        self.assertEqual(re1.should_continue_epochs([True, True] + [False] * 8, 2500), 5000)
        self.assertEqual(re1.should_continue_epochs([True, True] + [False] * 8, 5000), 10000)
        self.assertIsNone(re1.should_continue_epochs([True, True] + [False] * 8, 10000))
        # Mirror-any vs surface unit for multi-draw K<10
        conv_map = {"M1": [400, None], "M2": [500, 600], "M3": [300, 300]}
        self.assertEqual(re1.compute_unconverged_mirror_flags(["M1", "M2", "M3"], conv_map, unit="mirror_any"), [True, False, False])
        self.assertEqual(re1.compute_unconverged_mirror_flags(["M1", "M2", "M3"], conv_map, unit="surface"), [False, True, False, False, False, False])

    def test_peer_a_exact_checkpoint_resume_and_active_freeze(self) -> None:
        """6 uninterrupted epochs must equal 3 epochs + exact resume for 3 epochs (Adam state preserved)."""
        manifest = json.loads((ROOT / "data/clean_pool/manifest.json").read_text())
        mids = ["AA36", "AG37"]
        dev = torch.device("cpu")
        sc1, ideal_cp1 = e1.build_7x7_scenario(mids, manifest, n_rays=5, device=dev)
        sc2, ideal_cp2 = e1.build_7x7_scenario(mids, manifest, n_rays=5, device=dev)
        gt_l, inc_l, tidx_l, aim_l = [], [], [], []
        for h in mids:
            cd = load_mirror_cal_batch(h, manifest["heliostats"][h]["calibrations"][:1], sc1, dev)
            gt_l.append(cd["gt"])
            inc_l.append(cd["inc"])
            tidx_l.append(cd["tidx"])
            aim_l.append(cd["tc"])
        gt_k = torch.stack(gt_l, dim=0)
        inc_k = torch.stack(inc_l, dim=0)
        tidx_k = torch.stack(tidx_l, dim=0)
        aim_k = torch.stack(aim_l, dim=0)

        full = e1.run_peer_a_batched(
            sc1, ideal_cp1, gt_k, inc_k, tidx_k, aim_k, "H0", e1.H0_CFG,
            n_rays_opt=5, lr=1e-4, w_reg=0.2, max_epochs=6, log_every=3,
            tau_cp_m=None, seed=42, device=dev,
        )
        part1 = e1.run_peer_a_batched(
            sc2, ideal_cp2, gt_k, inc_k, tidx_k, aim_k, "H0", e1.H0_CFG,
            n_rays_opt=5, lr=1e-4, w_reg=0.2, max_epochs=3, log_every=3,
            tau_cp_m=None, seed=42, device=dev,
        )
        # Round-trip through single-surface extract & collate (exact shard checkpoint path)
        s0 = re1._extract_single_surface_resume_state(part1["resume_state"], 0)
        s1 = re1._extract_single_surface_resume_state(part1["resume_state"], 1)
        merged = re1._collate_resume_states([s0, s1])
        part2 = e1.run_peer_a_batched(
            sc2, ideal_cp2, gt_k, inc_k, tidx_k, aim_k, "H0", e1.H0_CFG,
            n_rays_opt=5, lr=1e-4, w_reg=0.2, max_epochs=6, log_every=3,
            tau_cp_m=None, seed=42, device=dev, init_state=merged,
        )
        diff = float((full["final_z"] - part2["final_z"]).abs().max().item())
        self.assertLess(diff, 1e-5, msg=f"Resume mismatch: {diff}")
        self.assertEqual([t["epoch"] for t in part2["trajectory"]], [3, 6])

        # Freeze surface 0 explicitly and verify skip_converged_in_trace leaves surface 0 bit-exact frozen
        merged_frozen = re1._collate_resume_states([s0, s1])
        merged_frozen["active"][0] = False
        merged_frozen["converged_epoch"][0] = 3
        z0_before = merged_frozen["z_ctrl"][0].clone()
        z1_before = merged_frozen["z_ctrl"][1].clone()
        res_fr = e1.run_peer_a_batched(
            sc2, ideal_cp2, gt_k, inc_k, tidx_k, aim_k, "H0", e1.H0_CFG,
            n_rays_opt=5, lr=1e-4, w_reg=0.2, max_epochs=5, log_every=2,
            tau_cp_m=1e-4, seed=42, device=dev, init_state=merged_frozen, skip_converged_in_trace=True,
        )
        self.assertTrue(torch.equal(res_fr["final_z"][0], z0_before))
        self.assertGreater(float((res_fr["final_z"][1] - z1_before).abs().max().item()), 0.0)

    def test_r10_raw_defl_on_7x7_ideal_matches_8x8_ideal(self) -> None:
        cache = torch.load(ROOT / "data/clean_pool/nurbs_8x8_deg3_cache.pt", map_location="cpu", weights_only=False)
        mrec = cache["mirrors"]["AA36"]
        defl_path = Path(mrec["best_defl_path"])
        if not defl_path.exists():
            self.skipTest("Raw deflectometry .h5 only present on local Mac")
        manifest = json.loads((ROOT / "data/clean_pool/manifest.json").read_text())
        _, ideal_7 = e1.build_7x7_scenario(["AA36"], manifest, n_rays=5, device=torch.device("cpu"))
        r7 = fm.compute_normal_rmse_vs_raw_defl(
            ideal_7[0], mrec["ideal_cp"], mrec["canting"], mrec["facet_translations"], torch.tensor([3, 3]), defl_path
        )
        r8 = fm.compute_normal_rmse_vs_raw_defl(
            mrec["ideal_cp"], mrec["ideal_cp"], mrec["canting"], mrec["facet_translations"], torch.tensor([3, 3]), defl_path
        )
        self.assertAlmostEqual(r7, r8, places=5)

    def test_same_forward_model_assertion_blocks_cross_model_flux(self) -> None:
        e1_h0 = {"split": "id_random", "forward_hypothesis": "H0"}
        base_h6 = {"split": "id_random", "locked_forward_hypothesis": "H6"}
        with self.assertRaises(AssertionError):
            ae1.assert_same_forward_model(e1_h0, base_h6)
        base_other_split = {"split": "near_far", "locked_forward_hypothesis": "H0"}
        with self.assertRaises(AssertionError):
            ae1.assert_same_forward_model(e1_h0, base_other_split)
        ae1.assert_same_forward_model(e1_h0, {"split": "id_random", "locked_forward_hypothesis": "H0"})

    def test_pre_registered_verdicts_secondary_tests_and_wording_map(self) -> None:
        """Verify Primary A/B/C, Key Sec 1/2/3, Holm correction, and all 6-5 wording branches."""
        rng = np.random.default_rng(123)

        def _make_synthetic_bundle(
            a1_shift_vs_pm: float,
            ideal_gap_above_pm: float,
            kl_shift_vs_defl: float,
            fwd_h: str = "H0",
        ) -> tuple[dict[str, dict], dict[str, dict]]:
            e1_s, base_s = {}, {}
            for s, n in (("id_random", 32), ("near_far", 30), ("east_west", 23)):
                mids = [f"M{i:02d}" for i in range(n)]
                # Use real clean-pool IDs for distance lookup
                real_mids = sl.get_split_ids(s, ("train",))[:n]
                pm_3d = rng.uniform(0.75, 1.05, size=n)
                id_3d = pm_3d + ideal_gap_above_pm
                a1_3d = pm_3d - a1_shift_vs_pm + rng.normal(0.0, 0.04, size=n)
                kl_df = rng.uniform(0.18, 0.28, size=n)
                kl_a1 = kl_df + kl_shift_vs_defl + rng.normal(0.0, 0.01, size=n)
                e1_s[s] = {
                    "split": s,
                    "forward_hypothesis": fwd_h,
                    "mirror_ids": real_mids,
                    "max_epoch_reached": 2500,
                    "per_mirror": {
                        h: {
                            "normal_rmse_mrad": float(a1_3d[i]),
                            "normal_rmse_detilt_mrad": float(a1_3d[i] * 0.9),
                            "surf_z_mae_mm": 0.2,
                            "surf_z_mae_detilt_mm": 0.15,
                            "kl": float(kl_a1[i]),
                            "flux_acc_pct": 90.0,
                            "converged_epochs": [600],
                        }
                        for i, h in enumerate(real_mids)
                    },
                }
                base_s[s] = {
                    "split": s,
                    "locked_forward_hypothesis": fwd_h,
                    "balanced": {
                        "prior_mean": {
                            "per_mirror": {
                                h: {"normal_rmse_mrad": float(pm_3d[i]), "normal_rmse_detilt_mrad": float(pm_3d[i] * 0.9), "kl": float(kl_df[i] + 0.1), "flux_acc_pct": 85.0}
                                for i, h in enumerate(real_mids)
                            }
                        },
                        "ideal": {
                            "per_mirror": {
                                h: {"normal_rmse_mrad": float(id_3d[i]), "normal_rmse_detilt_mrad": float(id_3d[i] * 0.9), "kl": float(kl_df[i] + 0.2), "flux_acc_pct": 80.0}
                                for i, h in enumerate(real_mids)
                            }
                        },
                        "defl_ref": {
                            "per_mirror": {
                                h: {"normal_rmse_mrad": 0.0, "normal_rmse_detilt_mrad": 0.0, "kl": float(kl_df[i]), "flux_acc_pct": 88.0}
                                for i, h in enumerate(real_mids)
                            }
                        },
                    },
                }
            return e1_s, base_s

        # Case 1: A1 worse than PM AND worse than Ideal, but KL < DeflRef (classic paradox -> overall B + KS2 all sig + Ideal contradiction)
        e1_b, base_b = _make_synthetic_bundle(a1_shift_vs_pm=-0.80, ideal_gap_above_pm=0.55, kl_shift_vs_defl=-0.08)
        blk_b = ae1.evaluate_variant_k10("a1_tuned", e1_b, base_b)
        self.assertEqual(blk_b["primary_vs_prior_mean"]["overall"], "B")
        self.assertEqual(blk_b["key_secondary_1_vs_ideal"]["overall"], "B")
        self.assertTrue(blk_b["key_secondary_2_prior_mean_better_than_method"]["all_splits_sig_holm"])
        self.assertTrue(blk_b["key_secondary_3_flux_paradox_kl_lt_defl_ref"]["all_splits_sig_holm"])
        wm_b = ae1.map_e1_paper_wording(blk_b)
        self.assertEqual(wm_b["primary_branch"], "B_with_PM_sig_better_all_splits")
        self.assertTrue(wm_b["ideal_floor_contradiction_flag"])

        # Case 2: A1 clearly beats PM (+0.20 mrad) -> overall A
        e1_a, base_a = _make_synthetic_bundle(a1_shift_vs_pm=+0.20, ideal_gap_above_pm=0.60, kl_shift_vs_defl=-0.02)
        blk_a = ae1.evaluate_variant_k10("a1_tuned", e1_a, base_a)
        self.assertEqual(blk_a["primary_vs_prior_mean"]["overall"], "A")
        self.assertEqual(blk_a["key_secondary_1_vs_ideal"]["overall"], "A")
        self.assertFalse(blk_a["key_secondary_2_prior_mean_better_than_method"]["any_split_sig_holm"])
        wm_a = ae1.map_e1_paper_wording(blk_a, a2_block=blk_b)
        self.assertEqual(wm_a["primary_branch"], "A_beats_prior_mean")
        self.assertTrue(any("A1_A2_DISCREPANCY" in f for f in wm_a["mandatory_disclosure_flags"]))

        # Case 3: A1 ties PM (~0.00 mrad) -> overall B, KS2 NOT sig (cannot claim PM is significantly better!)
        e1_tie, base_tie = _make_synthetic_bundle(a1_shift_vs_pm=0.0, ideal_gap_above_pm=0.60, kl_shift_vs_defl=0.05)
        blk_tie = ae1.evaluate_variant_k10("a1_tuned", e1_tie, base_tie)
        self.assertEqual(blk_tie["primary_vs_prior_mean"]["overall"], "B")
        self.assertFalse(blk_tie["key_secondary_2_prior_mean_better_than_method"]["all_splits_sig_holm"])
        wm_tie = ae1.map_e1_paper_wording(blk_tie)
        self.assertEqual(wm_tie["primary_branch"], "B_without_PM_sig_better")
        self.assertFalse(wm_tie["ideal_floor_contradiction_flag"])

    def test_tuning_selection_and_cross_split_isolation(self) -> None:
        os.environ["PYTHONHASHSEED"] = "0"
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            mids = re1.select_never_val_tuning_subset("east_west", strategy="stratified_r", seed=42)
            subsets_doc = {"splits": {"east_west": {"mirror_ids": mids}}}
            (tdir / "east_west").mkdir(parents=True)
            for ci, (lr, w) in enumerate(re1.TUNE_GRID):
                rmse = 1.25 if ci == 4 else (1.40 + 0.01 * ci)
                (tdir / "east_west" / f"cfg{ci}_lr{lr:g}_w{w:g}.json").write_text(
                    json.dumps({
                        "split": "east_west",
                        "mirror_ids": mids,
                        "n_unconverged": 0,
                        "unconverged_frac": 0.0,
                        "max_epoch_reached": 2500,
                        "summary": {"normal_rmse_mrad_mean": rmse, "surf_z_mae_mm_mean": 0.25, "normal_rmse_detilt_mrad_mean": 1.1},
                    })
                )
            sel = re1.finalize_split_tuning("east_west", tdir, subsets_doc)
            self.assertEqual(sel["selected_cfg_idx"], 4)
            self.assertTrue(sel["is_peer_a_default"])

    def test_run_mirror_shard_tier_and_resume_cpu_e2e(self) -> None:
        """End-to-end CPU check of run_mirror_shard_tier (slot_name parse, multi-draw, atomic save, resume, merge)."""
        os.environ["PYTHONHASHSEED"] = "0"
        manifest = json.loads((ROOT / "data/clean_pool/manifest.json").read_text())
        cache = torch.load(ROOT / "data/clean_pool/nurbs_8x8_deg3_cache.pt", map_location="cpu", weights_only=False)
        hid = "AA36"
        cals = [str(c["id"]) for c in manifest["heliostats"][hid]["calibrations"][:4]]
        draws_by_m = {hid: [[cals[0]], [cals[1]]]}
        unseen_by_m = {hid: [cals[2], cals[3]]}
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td) / "shards"
            r1 = re1.run_mirror_shard_tier(
                mirror_ids=[hid], draws_by_m=draws_by_m, unseen_by_m=unseen_by_m,
                manifest=manifest, cache=cache, fwd_h="H0", fwd_cfg=e1.H0_CFG,
                n_rays_opt=5, lr=1e-4, w_reg=0.2, target_epochs=2, shard_dir=sd,
                device=torch.device("cpu"), eval_traj_unseen=True, eval_final_unseen=True,
                log_every=2, tau_cp_m=1e-4,
            )
            self.assertEqual(r1[hid]["final_cp"].shape, (2, 4, 7, 7, 3))
            self.assertIn("kl", r1[hid]["draw_metrics"][0])
            # Resume 2 -> 4 epochs
            r2 = re1.run_mirror_shard_tier(
                mirror_ids=[hid], draws_by_m=draws_by_m, unseen_by_m=unseen_by_m,
                manifest=manifest, cache=cache, fwd_h="H0", fwd_cfg=e1.H0_CFG,
                n_rays_opt=5, lr=1e-4, w_reg=0.2, target_epochs=4, shard_dir=sd,
                device=torch.device("cpu"), eval_traj_unseen=True, eval_final_unseen=True,
                log_every=2, tau_cp_m=1e-4,
            )
            self.assertEqual([rs["epochs_run"] for rs in r2[hid]["draw_resume_states"]], [4, 4])
            rep = re1.aggregate_shards_to_report(
                split="id_random", variant="a1_tuned", fwd_h="H0", fwd_cfg=e1.H0_CFG,
                n_rays_opt=5, lr=1e-4, w_reg=0.2, k_shot=1, mirror_ids=[hid],
                shard_dir=sd, out_json=Path(td) / "out.json", out_surf_pt=Path(td) / "out.pt",
                frame_source="unit_test", config_source="unit_test",
            )
            self.assertEqual(rep["max_epoch_reached"], 4)
            self.assertEqual(rep["per_mirror"][hid]["n_draws"], 2)


if __name__ == "__main__":
    unittest.main()
