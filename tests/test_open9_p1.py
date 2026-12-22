"""Unit tests for Open #9 P-1 and S-1..S-7 runner & analysis scripts (synthetic & mock data only).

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
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_open9_p1 as a9  # noqa: E402
import forward_models as fm  # noqa: E402
import open9_null_model as nm  # noqa: E402
import run_open9_test_p1 as r9  # noqa: E402


def _make_mock_open8_split(split: str, n: int = 50, seed: int = 0) -> dict:
    """Synthetic Open #8 Train output matching exact JSON schema."""
    rng = np.random.default_rng(seed)
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    per_mirror = {}
    for i in range(n):
        hid = f"MOCK_{split[:2].upper()}_{i:03d}"
        s_kl = float(np.exp(rng.normal(-3.8, 0.8)))
        m_real = float(np.exp(rng.normal(-2.5, 0.6)))
        by_alpha = {}
        for a in alphas:
            m_a = max(1e-6, (1.0 - a) * 1e-5 + a * m_real)
            lr = np.log(s_kl / m_a)
            gain = float(0.12 * np.tanh(0.4 * (lr + 3.0)) + 0.02 * rng.standard_normal())
            by_alpha[f"{a:g}"] = {"M_kl": m_a, "delta_kl": float(s_kl - m_a), "gain_mrad": gain}
        per_mirror[hid] = {
            "fold": i % 5,
            "S_kl": s_kl,
            "M_kl": m_real,
            "N_kl": 1e-5,
            "pm_normal_rmse_mrad": float(rng.uniform(0.4, 1.8)),
            "by_alpha": by_alpha,
        }
    return {"split": split, "roles": ["train"], "smoke": False, "alphas": alphas, "per_mirror": per_mirror}


def _make_mock_test_split(
    split: str,
    ids: list[str],
    *,
    signal_strength: float,
    seed: int,
    clamp_first_s: bool = False,
    offset_count: int = 8,
) -> dict:
    """Synthetic Open #9 Test run output matching exact schema of run_open9_test_p1.py."""
    rng = np.random.default_rng(seed)
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    per_mirror = {}
    for i, hid in enumerate(ids):
        pmerr = float(rng.uniform(0.5, 1.8))
        # S correlated with pmerr (as in reality); M independent mismatch driver
        log_s = -4.5 + 1.1 * pmerr + 0.25 * rng.standard_normal()
        log_m = -2.5 + 0.7 * rng.standard_normal()
        s_kl = 1e-15 if (clamp_first_s and i == 0) else float(np.exp(log_s))
        m_real = float(np.exp(log_m))
        camp = "2022-03-03" if i < offset_count else "2023-09-07"
        by_alpha = {}
        for a in alphas:
            m_a = max(1e-6, (1.0 - a) * 1e-5 + a * m_real)
            lr_a = np.log(max(s_kl, a9.KL_FLOOR) / m_a)
            # True gain depends on pmerr AND signal_strength * log_rho (mismatch-driven)
            g_raw = float(
                0.08 * pmerr + signal_strength * (0.14 * np.tanh(0.45 * (lr_a + 3.0))) + 0.03 * rng.standard_normal()
            )
            g_df = float(g_raw + (0.04 if camp == "2022-03-03" else 0.0) + 0.01 * rng.standard_normal())
            by_alpha[f"{a:g}"] = {
                "M_kl": m_a,
                "M_tv": float(np.sqrt(m_a)),
                "delta_kl": float(s_kl - m_a),
                "normal_rmse_mrad": float(pmerr - g_raw),
                "normal_rmse_detilt_mrad": float(0.8 * (pmerr - g_raw)),
                "normal_rmse_defocus_mrad": float(0.7 * pmerr - g_df),
                "gain_mrad": g_raw,
                "gain_detilt_mrad": float(0.8 * g_raw),
                "gain_defocus_mrad": g_df,
            }
        per_mirror[hid] = {
            "frame_ids": [f"{hid}_f{k:02d}" for k in range(10)],
            "best_defl_datetime": f"{camp}T20-00-00Z",
            "campaign": camp,
            "S_kl": s_kl,
            "M_kl": m_real,
            "N_kl": 1e-5,
            "pm_normal_rmse_mrad": pmerr,
            "pm_normal_rmse_detilt_mrad": float(0.8 * pmerr),
            "pm_normal_rmse_defocus_mrad": float(0.7 * pmerr),
            "by_alpha": by_alpha,
        }
    return {
        "experiment": "open9_test_p1_homotopy",
        "split": split,
        "roles": ["test"],
        "smoke": False,
        "alphas": alphas,
        "code_version": {"git_sha": "mocksha", "git_dirty": False, "git_dirty_files": []},
        "per_mirror": per_mirror,
    }


class TestP1CoreAndQ95(unittest.TestCase):
    def test_partial_spearman_single_source_and_ties(self):
        self.assertIs(a9.partial_spearman, nm.partial_spearman)
        # Tied inputs must use average ranks cleanly and remain finite
        x = np.array([1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0])
        z = np.array([0.5, 0.5, 1.0, 1.5, 2.0, 2.5, 2.5, 3.0])
        y = np.array([0.1, 0.3, 0.2, 0.5, 0.4, 0.9, 0.7, 0.8])
        r = a9.partial_spearman(x, y, z)
        self.assertTrue(np.isfinite(r))
        self.assertGreaterEqual(r, -1.0)
        self.assertLessEqual(r, 1.0)

    def test_p1_permutation_reproducible_signal_and_null(self):
        rng = np.random.default_rng(10)
        n = 50
        z = rng.normal(size=n)
        x = 0.8 * z + rng.normal(size=n)
        y_sig = 0.8 * z + 1.2 * x + 0.3 * rng.normal(size=n)
        y_null = 1.5 * z + 0.5 * rng.normal(size=n)

        res1 = a9.p1_permutation_test(x, y_sig, z, n_perm=400, seed=a9.PERM_SEED)
        res2 = a9.p1_permutation_test(x, y_sig, z, n_perm=400, seed=a9.PERM_SEED)
        self.assertEqual(res1, res2)
        self.assertGreater(res1["r_p"], 0.6)
        self.assertLess(res1["p_perm"], 0.01)
        self.assertGreaterEqual(res1["p_perm"], 1.0 / 401.0)

        res_null = a9.p1_permutation_test(x, y_null, z, n_perm=400, seed=a9.PERM_SEED)
        self.assertLess(abs(res_null["r_p"]), 0.3)
        self.assertGreater(res_null["p_perm"], 0.05)

    def test_safe_log_kl_floor_and_negative_guard(self):
        ids = ["A", "B", "C"]
        vals = np.array([1e-15, 0.05, 0.0])
        logv, clamped = a9.safe_log_kl(vals, ids)
        self.assertEqual(clamped, ["A", "C"])
        self.assertAlmostEqual(logv[0], np.log(a9.KL_FLOOR), places=12)
        self.assertAlmostEqual(logv[2], np.log(a9.KL_FLOOR), places=12)
        with self.assertRaises(ValueError):
            a9.safe_log_kl(np.array([-1e-4, 0.1, 0.2]), ids)

    def test_frozen_q95_lookup_hash_and_missing_n(self):
        q_path = ROOT / a9.Q95_TABLE_PATH
        self.assertTrue(q_path.exists())
        e_id = a9.load_frozen_q95("id_random", 37, q_path)
        e_nf = a9.load_frozen_q95("near_far", 45, q_path)
        e_ew = a9.load_frozen_q95("east_west", 67, q_path)
        self.assertAlmostEqual(e_id["q95"], 0.309, places=2)
        self.assertAlmostEqual(e_nf["q95"], 0.290, places=2)
        self.assertAlmostEqual(e_ew["q95"], 0.249, places=2)
        self.assertEqual(e_id["q95_table_sha256"], a9.Q95_TABLE_SHA256)

        with self.assertRaises(ValueError):
            a9.load_frozen_q95("id_random", 37, q_path, expected_sha256="0" * 64)
        with self.assertRaises(KeyError):
            a9.load_frozen_q95("id_random", 5, q_path)
        with self.assertRaises(KeyError):
            a9.load_frozen_q95("east_west", 999, q_path)


class TestS2FrozenModelsAndRoundTrip(unittest.TestCase):
    def test_fit_save_load_isotonic_exact_parity(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            o8_dir = tdp / "open8"
            o8_dir.mkdir()
            for idx, s in enumerate(a9.SPLITS):
                d = _make_mock_open8_split(s, n=45, seed=100 + idx)
                (o8_dir / f"open8_{s}_train.json").write_text(json.dumps(d))

            out_path = tdp / "s2_frozen_models.json"
            payload, digest = a9.fit_and_save_s2_frozen_models(open8_dir=o8_dir, out_path=out_path, formal=False)
            loaded, digest2 = a9.load_s2_frozen_models(out_path, expected_sha256=digest)
            self.assertEqual(digest, digest2)
            self.assertEqual(payload["splits"]["id_random"]["f_train"], loaded["splits"]["id_random"]["f_train"])

            with self.assertRaises(ValueError):
                a9.load_s2_frozen_models(out_path, expected_sha256="f" * 64)

            # Bitwise/float64 parity with sklearn IsotonicRegression including out-of-bounds clipping
            o8_id = json.loads((o8_dir / "open8_id_random_train.json").read_text())
            alphas = [f"{a:g}" for a in o8_id["alphas"]]
            ids = sorted(o8_id["per_mirror"])
            S = np.array([o8_id["per_mirror"][h]["S_kl"] for h in ids])
            M = np.array([[o8_id["per_mirror"][h]["by_alpha"][a]["M_kl"] for a in alphas] for h in ids])
            G = np.array([[o8_id["per_mirror"][h]["by_alpha"][a]["gain_mrad"] for a in alphas] for h in ids])
            lr = np.log(np.maximum(S, a9.KL_FLOOR)[:, None] / np.maximum(M, a9.KL_FLOOR))
            iso_ref = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(lr.ravel(), G.ravel())

            x_query = np.array([-20.0, -5.0, -3.0, -1.0, 0.0, 5.0, 25.0])
            np.testing.assert_allclose(
                a9.eval_frozen_isotonic(loaded["splits"]["id_random"]["f_train"], x_query),
                iso_ref.predict(x_query),
                rtol=0.0,
                atol=1e-12,
            )

    def test_fit_rejects_non_train_or_smoke(self):
        bad = _make_mock_open8_split("id_random", n=20, seed=1)
        bad["roles"] = ["val"]
        with self.assertRaises(ValueError):
            a9.fit_s2_frozen_model_for_split(bad)
        bad2 = _make_mock_open8_split("id_random", n=20, seed=1)
        bad2["smoke"] = True
        with self.assertRaises(ValueError):
            a9.fit_s2_frozen_model_for_split(bad2)

    @unittest.skipUnless((ROOT / "results/open8/open8_verdict.json").exists(), "Open #8 train outputs not present")
    def test_fit_matches_registered_open8_rho_star_train_only(self):
        verdict = json.loads((ROOT / "results/open8/open8_verdict.json").read_text())["splits"]
        for s in a9.SPLITS:
            o8 = json.loads((ROOT / f"results/open8/open8_{s}_train.json").read_text())
            m = a9.fit_s2_frozen_model_for_split(o8)
            self.assertAlmostEqual(m["rho_star_train"], verdict[s]["rho_star_kl_raw"]["rho_star"], places=10)


class TestS5CampaignOffsetAndS6DefocusAndS7(unittest.TestCase):
    def test_s5_frozen_campaign_list_immutable_and_classifier(self):
        self.assertEqual(a9.FROZEN_OFFSET_CAMPAIGNS, frozenset({"2022-03-03", "2023-02-08"}))
        # Attempting to drop a frozen campaign must raise
        with self.assertRaises(ValueError):
            a9.evaluate_s5_strata(
                ["M1", "M2"], ["2022-03-03", "2023-09-07"],
                np.array([0.1, 0.2]), np.array([0.1, 0.2]), np.array([1.0, 1.0]),
                offset_campaigns=frozenset({"2022-03-03"}),
                n_perm=20,
            )

        # Synthetic scans: 2 normal campaigns + 1 shifted by -0.9 mrad/m + 1 detected by cross-pair
        rng = np.random.default_rng(7)
        per_scan = []
        for camp, shift, n_s in [("2021-09-09", 0.0, 20), ("2023-09-07", 0.05, 15), ("2025-01-15", -0.9, 6)]:
            for i in range(n_s):
                e = float(rng.uniform(-50, 50))
                n = float(rng.uniform(20, 120))
                r = float(np.hypot(e, n))
                k = -0.5 + 0.002 * r + shift + 0.05 * rng.standard_normal()
                per_scan.append({
                    "hid": f"H{i}", "campaign": camp, "canting": "receiver canting",
                    "east_m": e, "north_m": n, "k_mean": float(k),
                })
        pairs = [
            {"hid": "H0", "a": "2021-09-09T20", "b": "2025-02-01T20", "dk_mean": -0.8, "dtilt_mean": 0.05},
            # Recanted pair (dtilt > 0.3) must be ignored
            {"hid": "H1", "a": "2021-09-09T20", "b": "2025-03-01T20", "dk_mean": -1.5, "dtilt_mean": 0.8},
        ]
        res = a9.classify_offset_campaigns(per_scan, pairs)
        self.assertIn("2022-03-03", res["offset_campaigns"])
        self.assertIn("2023-02-08", res["offset_campaigns"])
        self.assertIn("2025-01-15", res["offset_campaigns"])
        self.assertIn("2025-02-01", res["offset_campaigns"])
        self.assertNotIn("2025-03-01", res["offset_campaigns"])
        self.assertNotIn("2021-09-09", res["offset_campaigns"])

    @unittest.skipUnless((ROOT / "results/audit_defl_202203/audit_defl_202203.json").exists(), "audit json missing")
    def test_s5_classifier_reproduces_frozen_list_on_train_val_audit(self):
        audit = json.loads((ROOT / "results/audit_defl_202203/audit_defl_202203.json").read_text())
        res = a9.classify_offset_campaigns(audit["per_scan"], audit["pairs"])
        self.assertEqual(set(res["offset_campaigns"]), {"2022-03-03", "2023-02-08"})

    def test_s5_small_stratum_descriptive_only(self):
        ids = [f"M{i}" for i in range(10)]
        camps = ["2022-03-03"] * 3 + ["2023-09-07"] * 7
        rng = np.random.default_rng(3)
        res = a9.evaluate_s5_strata(
            ids, camps, rng.normal(size=10), rng.normal(size=10), rng.uniform(0.5, 1.5, size=10), n_perm=50
        )
        self.assertTrue(res["offset"]["small_n_descriptive_only"])
        self.assertIsNone(res["offset"]["P1"])
        self.assertIsNone(res["offset"]["EP2"])
        self.assertFalse(res["non_offset"]["small_n_descriptive_only"])
        self.assertIsNotNone(res["non_offset"]["P1"])
        self.assertIsNotNone(res["non_offset"]["EP2"])

    def test_s6_defocus_invariant_to_tilt_and_sphere_sensitive_to_astigmatism(self):
        # Non-square facet matching Juelich ~1.6 m x 1.27 m
        gx = torch.linspace(-0.8, 0.8, 25, dtype=torch.float64)
        gy = torch.linspace(-0.635, 0.635, 25, dtype=torch.float64)
        xx, yy = torch.meshgrid(gx, gy, indexing="ij")
        x = xx.reshape(-1)
        y = yy.reshape(-1)

        def _make_surface(a: float, b: float, c: float, k_sph: float, k_ast: float):
            z = c + a * x + b * y + 0.5 * k_sph * (x**2 + y**2) + 0.5 * k_ast * (x**2 - y**2)
            sx = a + k_sph * x + k_ast * x
            sy = b + k_sph * y - k_ast * y
            n = torch.stack([-sx, -sy, torch.ones_like(sx)], dim=-1)
            n = n / n.norm(dim=-1, keepdim=True)
            pts = torch.stack([x, y, z, torch.ones_like(x)], dim=-1)[None, None]  # [1, 1, N, 4]
            nrm = torch.cat([n, torch.zeros_like(x)[:, None]], dim=-1)[None, None]
            return pts, nrm

        # Base surface with some astigmatism; perturbed adds large tilt + uniform spherical curvature (-1.2 mrad/m)
        p_base, n_base = _make_surface(0.0, 0.0, 0.0, k_sph=-0.4e-3, k_ast=0.3e-3)
        p_pert, n_pert = _make_surface(3e-3, -2e-3, 0.01, k_sph=-1.6e-3, k_ast=0.3e-3)
        z1, nd1, k1 = a9.detrend_facet_plane_and_defocus_local(p_base, n_base)
        z2, nd2, k2 = a9.detrend_facet_plane_and_defocus_local(p_pert, n_pert)

        self.assertAlmostEqual(float(k1[0, 0]), -0.4, places=9)
        self.assertAlmostEqual(float(k2[0, 0]), -1.6, places=9)
        ang_err = fm.angular_error_mrad(nd1, nd2)
        self.assertLess(float(torch.sqrt((ang_err**2).mean())), 1e-9)
        self.assertLess(float((z1 - z2).abs().max() * 1000.0), 1e-9)

        # Different astigmatism (saddle) MUST remain visible after defocus removal
        p_ast, n_ast = _make_surface(0.0, 0.0, 0.0, k_sph=-0.4e-3, k_ast=1.3e-3)
        _, nd_ast, k_ast_fit = a9.detrend_facet_plane_and_defocus_local(p_ast, n_ast)
        self.assertAlmostEqual(float(k_ast_fit[0, 0]), -0.4, places=9)
        ang_ast = fm.angular_error_mrad(nd1, nd_ast)
        self.assertGreater(float(torch.sqrt((ang_ast**2).mean())), 0.5)

    def test_s6_nurbs_defocus_invariance_with_add_spherical(self):
        # Synthetic [1, 4, 8, 8, 3] NURBS control points perturbed by open9_null_model.add_spherical
        gx = torch.linspace(-0.8, 0.8, 8, dtype=torch.float32)
        gy = torch.linspace(-0.635, 0.635, 8, dtype=torch.float32)
        xx, yy = torch.meshgrid(gx, gy, indexing="ij")
        cp = torch.stack([xx, yy, 0.0002 * (xx**2 - yy**2)], dim=-1).expand(1, 4, 8, 8, 3).clone()
        cp_pert = nm.add_spherical(cp, torch.tensor([-1.15]))
        deg = torch.tensor([3, 3])
        cant = torch.zeros(1, 4, 2, 4)
        cant[..., 0, 0] = 1.0
        cant[..., 1, 1] = 1.0
        tr = torch.zeros(1, 4, 4)
        raw_m = fm.compute_surface_3d_metrics(cp_pert, cp, cant, tr, deg, torch.device("cpu"))
        res = a9.compute_surface_defocus_metrics(cp_pert, cp, deg, torch.device("cpu"))
        # Clamped cubic B-spline with uniform control points has slight boundary non-quadraticity (~0.036 mrad),
        # so S-6 removes >90% of the ~0.48 mrad add_spherical normal error and recovers the exact -1.15 mrad/m shift.
        self.assertGreater(float(raw_m["normal_rmse_detilt_mrad"][0]), 0.4)
        self.assertLess(float(res["normal_rmse_defocus_mrad"][0]), 0.05)
        self.assertLess(float(res["normal_rmse_defocus_mrad"][0]), 0.1 * float(raw_m["normal_rmse_detilt_mrad"][0]))
        # Clamped cubic B-spline convex hull slightly smooths uniform-grid control-point curvature (~-1.11 vs -1.15)
        self.assertAlmostEqual(float(res["rec_k_mean_mrad_per_m"][0] - res["gt_k_mean_mrad_per_m"][0]), -1.15, delta=0.06)

    def test_s7_quintile_dummies_remove_nonlinear_confounding(self):
        rng = np.random.default_rng(42)
        n = 250
        z = rng.uniform(-2.0, 2.0, size=n)
        # Pure quintile-step U-shaped nonlinear confounder: rank-linear correlation with z is ~0,
        # while quintile dummies remove 100% of the confounding structure.
        edges = np.quantile(z, np.linspace(0.0, 1.0, 6)[1:-1])
        q_bin = np.searchsorted(edges, z, side="right")
        u = np.array([3.0, 0.5, 0.0, 0.5, 3.0])[q_bin]
        x = u + 0.15 * rng.normal(size=n)
        y = u + 0.15 * rng.normal(size=n)
        r_lin = a9.partial_spearman(x, y, z)
        r_q = a9.partial_spearman_quintile_dummies(x, y, z, n_bins=5)
        self.assertGreater(r_lin, 0.7)
        self.assertLess(abs(r_q), 0.15)

        # True conditional signal still detected strongly
        x_sig = u + rng.normal(size=n)
        y_sig = u + 1.5 * (x_sig - u) + 0.2 * rng.normal(size=n)
        ev = a9.evaluate_s7(x_sig, y_sig, z, n_perm=200, seed=a9.PERM_SEED)
        self.assertTrue(ev["descriptive_only"])
        self.assertGreater(ev["r_p_quintile"], 0.6)
        self.assertLess(ev["p_perm"], 0.01)


class TestRunnerGuardsAndMockEndToEnd(unittest.TestCase):
    def test_allow_test_sealed_by_default_and_prereg_ref_required(self):
        with self.assertRaises(PermissionError):
            r9.require_test_unsealed(False, formal=True, prereg_ref="https://osf.io/fake")
        with self.assertRaises(PermissionError):
            r9.require_test_unsealed(False, formal=False)
        with self.assertRaises(PermissionError):
            r9.require_test_unsealed(True, formal=True, prereg_ref=None)
        with self.assertRaises(PermissionError):
            r9.require_test_unsealed(True, formal=True, prereg_ref="   ")
        # Non-formal smoke or formal with prereg_ref passes the gate check itself
        r9.require_test_unsealed(True, formal=False)
        r9.require_test_unsealed(True, formal=True, prereg_ref="https://doi.org/10.17605/OSF.IO/MOCK")

        with self.assertRaises(PermissionError):
            r9.assert_test_role_isolation("id_random", ["MOCK1"], allow_test=False)

    def test_runner_cli_refuses_without_allow_test(self):
        with tempfile.TemporaryDirectory() as td:
            fsp = Path(td) / "frames.json"
            fsp.write_text(json.dumps({"mirrors": {}, "excluded_insufficient_frames": {}}))
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts/run_open9_test_p1.py"),
                 "--split", "id_random", "--frame-splits", str(fsp)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("SEALED", proc.stderr + proc.stdout)

    def test_frozen_split_configs_match_protocol_and_reject_drift(self):
        for s in a9.SPLITS:
            fwd_h, fwd_cfg, d_lat, beta, _ = r9.load_frozen_split_config(s)
            r9.verify_frozen_split_config(s, fwd_h, fwd_cfg, d_lat, beta)
            with self.assertRaises(AssertionError):
                r9.verify_frozen_split_config(s, fwd_h, fwd_cfg, d_lat + 1, beta)
            bad_cfg = json.loads(json.dumps(fwd_cfg))
            bad_cfg["sun_params"]["sigma_eff_mrad"] += 0.1
            with self.assertRaises(AssertionError):
                r9.verify_frozen_split_config(s, fwd_h, bad_cfg, d_lat, beta)

    def test_archived_frame_splits_validation_and_insufficient_frames(self):
        # < 30 frames cleanly excluded per 9-1.2 step 4
        rec_low = r9.build_frame_split_record("MOCK_LOW", [{"id": "1", "target_name": "solar_tower_juelich_upper",
                                                            "datetime": "2022-03-03T12:00:00Z",
                                                            "sun_azimuth": 180.0, "sun_elevation": 45.0}],
                                              "2022-03-03T20:00:00Z")
        self.assertEqual(rec_low["status"], "excluded_insufficient_frames")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "archive.json"
            p.write_text(json.dumps({
                "mirrors": {
                    "M1": {"train": [f"t{i}" for i in range(10)], "validation": [f"v{i}" for i in range(10)],
                           "test": [f"u{i}" for i in range(10)]},
                },
                "excluded_insufficient_frames": {"M2": "only 12 planar frames"},
            }))
            active, tfids, excl = r9.load_archived_frame_splits(p, ["M1", "M2"])
            self.assertEqual(active, ["M1"])
            self.assertEqual(len(tfids["M1"]), 10)
            self.assertIn("M2", excl)

            # Overlapping train/test frames must raise AssertionError
            p_bad = Path(td) / "bad.json"
            p_bad.write_text(json.dumps({
                "mirrors": {
                    "M1": {"train": [f"t{i}" for i in range(10)], "validation": [f"v{i}" for i in range(10)],
                           "test": ["t0"] + [f"u{i}" for i in range(9)]},
                },
                "excluded_insufficient_frames": {},
            }))
            with self.assertRaises(AssertionError):
                r9.load_archived_frame_splits(p_bad, ["M1"])

    def test_mock_end_to_end_iut_confirmed_and_mixed_not_confirmed(self):
        q_path = ROOT / a9.Q95_TABLE_PATH
        s2_models = {s: a9.fit_s2_frozen_model_for_split(_make_mock_open8_split(s, n=50, seed=10 + i))
                     for i, s in enumerate(a9.SPLITS)}

        # Shared mock IDs across splits to verify overlap/independence declaration (never pooled)
        shared = [f"SHARED_{i:02d}" for i in range(5)]
        ids_by_split = {
            "id_random": shared + [f"ID_{i:02d}" for i in range(32)],      # n=37
            "near_far": shared + [f"NF_{i:02d}" for i in range(40)],       # n=45
            "east_west": shared + [f"EW_{i:02d}" for i in range(62)],      # n=67
        }

        # Case 1: all 3 splits have strong signal -> NC confirmed
        res_all = {}
        for idx, s in enumerate(a9.SPLITS):
            raw = _make_mock_test_split(s, ids_by_split[s], signal_strength=2.5, seed=200 + idx, clamp_first_s=(idx == 0))
            q_entry = a9.load_frozen_q95(s, len(ids_by_split[s]), q_path)
            res_all[s] = a9.analyze_open9_split(raw, q_entry, s2_models[s], n_perm=300)
            self.assertTrue(res_all[s]["P1"]["pass"], s)
            self.assertTrue(res_all[s]["S1_plain_spearman"]["descriptive_only"])
            self.assertTrue(res_all[s]["S2_data_collapse"]["descriptive_only"])
            self.assertTrue(res_all[s]["S3_rho_star_split"]["descriptive_only"])
            self.assertTrue(res_all[s]["S4_mismatch_alone"]["descriptive_only"])
            self.assertTrue(res_all[s]["S5_campaign_strata"]["descriptive_only"])
            self.assertTrue(res_all[s]["S6_defocus_3d"]["descriptive_only"])
            self.assertTrue(res_all[s]["S7_quintile_confounder"]["descriptive_only"])

        self.assertEqual(res_all["id_random"]["mandatory_reporting"]["clamped_S_mirrors"], [ids_by_split["id_random"][0]])
        ov_pass = a9.summarize_open9_overall(res_all)
        self.assertTrue(ov_pass["P1_overall_confirmed"])
        self.assertEqual(ov_pass["submission_route"], "Nature Communications")
        self.assertFalse(ov_pass["independence_declaration"]["pooled_hypothesis_test_performed"])
        self.assertEqual(ov_pass["independence_declaration"]["n_triple_overlap"], 5)
        self.assertEqual(ov_pass["independence_declaration"]["n_total_split_evaluations"], 37 + 45 + 67)
        self.assertEqual(ov_pass["independence_declaration"]["n_unique_test_mirrors"], 5 + 32 + 40 + 62)

        # Case 2: near_far fails (2/3 pass -> mixed) MUST still be NOT confirmed -> Solar Energy (no 2/3 rule)
        raw_nf_null = _make_mock_test_split("near_far", ids_by_split["near_far"], signal_strength=0.0, seed=999)
        res_mixed = dict(res_all)
        res_mixed["near_far"] = a9.analyze_open9_split(
            raw_nf_null, a9.load_frozen_q95("near_far", 45, q_path), s2_models["near_far"], n_perm=300
        )
        self.assertFalse(res_mixed["near_far"]["P1"]["pass"])
        ov_mixed = a9.summarize_open9_overall(res_mixed)
        self.assertFalse(ov_mixed["P1_overall_confirmed"])
        self.assertEqual(ov_mixed["n_splits_passed"], 2)
        self.assertEqual(ov_mixed["submission_route"], "Solar Energy")

        # Missing split must raise
        with self.assertRaises(ValueError):
            a9.summarize_open9_overall({"id_random": res_all["id_random"], "east_west": res_all["east_west"]})


if __name__ == "__main__":
    unittest.main()
