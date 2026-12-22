"""Open #9 unified Test analyzer for Pillar Endpoints EP-1, EP-2, EP-3, and EP-4 (protocol 9-3 & 9-4).

Reuses the locked Val statistical functions verbatim without re-tuning or pooling across splits:
  - EP-1 (E1 Peer-A): analyze_e1_val.evaluate_variant_k10, shifted_wilcoxon_abc, one_sided_wilcoxon_less,
    assert_same_forward_model (R9), Holm across 3 splits, IUT overall verdict, 6-5 baseline contradiction flag.
  - EP-2 (#4b MAP-300): analyze_kcurve.split_verdict (DELTA_MIN=0.05), Page's L trend across K in {0,1,2,5,10},
    R8 detilt & R10 raw deflectometry sensitivities, unseen H6 KL vs Prior-Mean (descriptive).
  - EP-3 (#4c Synthetic MAP-300): shifted Wilcoxon A/B/C, IUT overall, CRN optimizer non-attainment diagnostic,
    R8 / R10 sensitivities, and descriptive gain_sim - gain_real.
  - EP-4 (Open #7 7a + 7b): analyze_open7_val.analyze_7a_split & analyze_7b_split (frozen Train parameters,
    6 sensitivities, E1 7a backfill summary) PLUS mandatory unbiased percentile 95% CI alongside BCa 95% CI
    for zero-diff tie transparency (protocol 9-3 EP-4).
  - Also includes a local-Mac R10 patcher (--patch-r10) computing raw deflectometry normal RMSE for saved
    EP-1 / EP-2 / EP-3 K=10 surfaces.

Formal runs require a clean git tree (scripts/code_version.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward_models as fm  # noqa: E402  (import first: artist-csp circular import)
import analyze_e1_val as ae1  # noqa: E402
import analyze_kcurve as ak  # noqa: E402
import analyze_open7_train_exploration as ao7e  # noqa: E402
import analyze_open7_val as ao7  # noqa: E402
import run_open7_val as o7v  # noqa: E402
import run_open9_test_e1 as r9e1  # noqa: E402
import run_open9_test_p1 as r9  # noqa: E402
from code_version import require_clean_tree  # noqa: E402

SPLITS: tuple[str, ...] = ("id_random", "near_far", "east_west")
DELTA_MIN = ak.DELTA_MIN          # 0.05 mrad
ALPHA = ak.ALPHA                  # 0.05
DELTA_CLR_MIN = ao7e.DELTA_CLR_MIN  # 0.10


# ----------------------------------------------------------------------------- EP-4 dual BCa + percentile CI
def paired_percentile_clr_diff(
    loss: np.ndarray,
    score: np.ndarray,
    baseline: np.ndarray,
    *,
    budget_frac: float = 0.20,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Protocol 9-3 EP-4 transparency companion: unbiased paired percentile 95% CI & zero-diff tie fraction."""
    loss_a = np.asarray(loss, dtype=np.float64)
    sc_a = np.asarray(score, dtype=np.float64)
    bl_a = np.asarray(baseline, dtype=np.float64)
    n = len(loss_a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    d_boot = ao7e.clr_at_budget_batch(loss_a[idx], sc_a[idx], budget_frac) - ao7e.clr_at_budget_batch(
        loss_a[idx], bl_a[idx], budget_frac
    )
    lo = float(np.quantile(d_boot, alpha / 2.0))
    hi = float(np.quantile(d_boot, 1.0 - alpha / 2.0))
    verdict = "A" if lo > DELTA_CLR_MIN else ("B" if hi < DELTA_CLR_MIN else "C")
    frac_zero = float(np.mean(np.abs(d_boot) <= 1e-12))
    return {
        "percentile_ci_low": round(lo, 5),
        "percentile_ci_high": round(hi, 5),
        "percentile_verdict": verdict,
        "frac_exact_zero_diff": round(frac_zero, 5),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


# ----------------------------------------------------------------------------- EP-1 analyzer
def analyze_ep1_test(
    e1_by_variant_split: dict[str, dict[str, dict[str, Any]]],
    baselines_h0: dict[str, dict[str, Any]],
    baselines_h6: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """EP-1 (9-3): E1 K=10 primary (a1_tuned vs PM), key secondaries (vs Ideal, PM<A1, unseen KL paradox), sensitivities."""
    out: dict[str, Any] = {"endpoint": "EP-1", "variants_evaluated": sorted(e1_by_variant_split), "by_variant": {}}
    for vname in r9e1.E1_TEST_VARIANTS:
        if vname not in e1_by_variant_split:
            continue
        by_split_raw = e1_by_variant_split[vname]
        base_map = baselines_h0 if vname.startswith("a1") else baselines_h6
        res = ae1.evaluate_variant_k10(vname, by_split_raw, base_map, metric_3d_key="normal_rmse_mrad", include_flux=True)
        r8_res = ae1.evaluate_variant_k10(
            vname, by_split_raw, base_map, metric_3d_key="normal_rmse_detilt_mrad", include_flux=False
        )
        has_r10 = all(
            all("normal_rmse_raw_defl_mrad" in by_split_raw[s]["per_mirror"][h] for h in by_split_raw[s]["mirror_ids"])
            and all("normal_rmse_raw_defl_mrad" in base_map[s]["balanced"]["prior_mean"]["per_mirror"][h] for h in by_split_raw[s]["mirror_ids"])
            for s in SPLITS
        )
        r10_res = (
            ae1.evaluate_variant_k10(
                vname, by_split_raw, base_map, metric_3d_key="normal_rmse_raw_defl_mrad", include_flux=False
            )
            if has_r10 else None
        )
        out["by_variant"][vname] = {
            **res,
            "sensitivity_r8_detilt": r8_res,
            "sensitivity_r10_raw_defl": r10_res,
            "baseline_contradiction_flag_6_5": (res["key_secondary_1_vs_ideal"]["overall"] == "B"),
        }
    if "a1_tuned" in out["by_variant"]:
        out["overall_primary_verdict"] = out["by_variant"]["a1_tuned"]["primary_vs_prior_mean"]["overall"]
    return out


# ----------------------------------------------------------------------------- EP-2 (#4b) & EP-3 (#4c) analyzers
def _analyze_map_pillar(
    pillar_name: str,
    by_split: dict[str, dict[str, Any]],
    baselines_h6: dict[str, dict[str, Any]],
    *,
    real_4b_by_split: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Shared analyzer for EP-2 (#4b real) and EP-3 (#4c synthetic): shifted Wilcoxon A/B/C + Page trend + sensitivities."""
    splits_out: dict[str, Any] = {}
    for s in SPLITS:
        r = by_split[s]
        b = baselines_h6[s]
        assert r["forward_hypothesis"] == "H6" and b["locked_forward_hypothesis"] == "H6"
        ids = list(r["mirror_ids"])
        pm_m = b["balanced"]["prior_mean"]["per_mirror"]
        pm_raw = np.array([float(pm_m[h]["normal_rmse_mrad"]) for h in ids], dtype=np.float64)
        pm_dt = np.array([float(pm_m[h]["normal_rmse_detilt_mrad"]) for h in ids], dtype=np.float64)
        pm_kl = np.array([float(pm_m[h]["kl"]) for h in ids], dtype=np.float64)

        ks = sorted(int(k) for k in r["by_k"])
        err_by_k = {
            0: pm_raw,
            **{k: np.array([float(r["by_k"][str(k)]["map"]["per_mirror"][h]["normal_rmse_mrad"]) for h in ids], dtype=np.float64)
               for k in ks},
        }
        gain10 = pm_raw - err_by_k[10]
        prim = ae1.shifted_wilcoxon_abc(gain10, delta=DELTA_MIN, alpha=ALPHA)

        k10_pm = r["by_k"]["10"]["map"]["per_mirror"]
        map10_dt = np.array([float(k10_pm[h]["normal_rmse_detilt_mrad"]) for h in ids], dtype=np.float64)
        r8_res = ae1.shifted_wilcoxon_abc(pm_dt - map10_dt, delta=DELTA_MIN, alpha=ALPHA)

        has_r10 = all(("normal_rmse_raw_defl_mrad" in k10_pm[h]) and ("normal_rmse_raw_defl_mrad" in pm_m[h]) for h in ids)
        r10_res = None
        if has_r10:
            pm_r10 = np.array([float(pm_m[h]["normal_rmse_raw_defl_mrad"]) for h in ids], dtype=np.float64)
            map_r10 = np.array([float(k10_pm[h]["normal_rmse_raw_defl_mrad"]) for h in ids], dtype=np.float64)
            r10_res = ae1.shifted_wilcoxon_abc(pm_r10 - map_r10, delta=DELTA_MIN, alpha=ALPHA)

        cols = sorted(err_by_k, reverse=True)
        page_p = float(stats.page_trend_test(np.column_stack([err_by_k[k] for k in cols])).pvalue) if len(cols) >= 3 else None

        kl10 = np.array([float(k10_pm[h]["kl"]) for h in ids], dtype=np.float64)
        curve = {
            str(k): {
                "mean_3d_mrad": float(err_by_k[k].mean()),
                "mean_gain_mrad": float((pm_raw - err_by_k[k]).mean()),
            }
            for k in [0] + ks
        }
        sp_rec: dict[str, Any] = {
            "n": len(ids),
            "primary_k10": prim,
            "sensitivity_r8_detilt": r8_res,
            "sensitivity_r10_raw_defl": r10_res,
            "page_trend_p": page_p,
            "unseen_h6_kl_minus_pm_mean": float((kl10 - pm_kl).mean()),
            "curve": curve,
        }
        if "k10_optimizer_diagnostic_crn" in r:
            sp_rec["k10_optimizer_diagnostic_crn"] = r["k10_optimizer_diagnostic_crn"]
        if real_4b_by_split is not None:
            r4b = real_4b_by_split[s]["by_k"]["10"]["map"]["per_mirror"]
            gain_real = pm_raw - np.array([float(r4b[h]["normal_rmse_mrad"]) for h in ids], dtype=np.float64)
            sp_rec["descriptive_gain_sim_minus_real_mean"] = float((gain10 - gain_real).mean())
        splits_out[s] = sp_rec

    verdicts = [splits_out[s]["primary_k10"]["verdict"] for s in SPLITS]
    holm_p = ak.holm([splits_out[s]["primary_k10"]["p_gain_above_delta"] for s in SPLITS])
    for s, hp in zip(SPLITS, holm_p):
        splits_out[s]["primary_k10"]["p_gain_above_delta_holm"] = float(hp)
    return {
        "endpoint": pillar_name,
        "delta_min": DELTA_MIN,
        "alpha": ALPHA,
        "overall_verdict": ak.overall(verdicts),
        "per_split_verdicts": {s: splits_out[s]["primary_k10"]["verdict"] for s in SPLITS},
        "splits": splits_out,
    }


def analyze_ep2_test(ep2_by_split: dict[str, dict[str, Any]], baselines_h6: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return _analyze_map_pillar("EP-2 (#4b)", ep2_by_split, baselines_h6)


def analyze_ep3_test(
    ep3_by_split: dict[str, dict[str, Any]],
    baselines_h6: dict[str, dict[str, Any]],
    ep2_by_split: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return _analyze_map_pillar("EP-3 (#4c)", ep3_by_split, baselines_h6, real_4b_by_split=ep2_by_split)


# ----------------------------------------------------------------------------- EP-4 (Open #7) analyzer
def analyze_ep4_test(
    ep4_raw: dict[str, Any],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    verify_prereg: bool = True,
) -> dict[str, Any]:
    """EP-4 (9-3): 7a descriptive table + 7b primary (BCa 10000 + unbiased percentile 95% CI transparency) + sensitivities."""
    if verify_prereg:
        o7v.verify_prereg_params_consistency()

    splits_out: dict[str, Any] = {}
    bca_verdicts: dict[str, str] = {}
    pct_verdicts: dict[str, str] = {}

    for s in SPLITS:
        sp = ep4_raw["splits"][s]
        prereg = o7v.PREREG_MAIN_SCORE_PARAMS[s]
        auroc_thr = o7v.PREREG_AUROC_P80_THRESHOLDS[s]

        res_7a = ao7.analyze_7a_split(sp)
        res_7b = ao7.analyze_7b_split(s, sp, prereg, auroc_thr, n_boot=n_boot, seed=seed)

        # Protocol 9-3 EP-4 transparency: unbiased paired percentile 95% CI alongside BCa
        ids = list(sp["mirror_ids"])
        pm_100 = sp["receiver_7a"]["by_scale"]["1.00"]["per_mirror"]
        f7b = sp["features_7b"]["per_mirror"]
        dl_truth = np.array([pm_100[h]["dl_truth_w"] for h in ids], dtype=np.float64)
        g_vec = np.array([pm_100[h]["one_minus_eta_pm_w"] for h in ids], dtype=np.float64)
        f1_ex = np.array([f7b[h]["f1_excess_pm_m"] for h in ids], dtype=np.float64)
        s_vec = (g_vec - prereg["g_mean"]) / prereg["g_std"] + prereg["w"] * (
            (f1_ex - prereg["f1_excess_pm_mean"]) / prereg["f1_excess_pm_std"]
        )
        pct_ci = paired_percentile_clr_diff(dl_truth, s_vec, g_vec, budget_frac=0.20, n_boot=n_boot, seed=seed)
        bca_v = res_7b["primary"]["bca_S_vs_G"]["verdict"]
        pct_v = pct_ci["percentile_verdict"]
        pct_ci["agrees_with_bca_verdict"] = bool(bca_v == pct_v)
        res_7b["primary"]["percentile_ci_transparency"] = pct_ci

        # E1 7a backfill summary (if present in scale 1.00 per_mirror)
        e1_7a_summary: dict[str, Any] = {}
        for vname in r9e1.E1_TEST_VARIANTS:
            k_dl = f"dl_e1_{vname}_w"
            k_pk = f"peak_rel_diff_e1_{vname}_w"
            if all(k_dl in pm_100[h] and pm_100[h][k_dl] is not None for h in ids):
                dl_v = np.array([float(pm_100[h][k_dl]) for h in ids], dtype=np.float64)
                pk_v = np.array([float(pm_100[h][k_pk]) for h in ids], dtype=np.float64)
                e1_7a_summary[vname] = {
                    "dl_mean": round(float(dl_v.mean()), 6),
                    "dl_mae_vs_truth": round(float(np.abs(dl_v - dl_truth).mean()), 6),
                    "peak_rel_diff_mean": round(float(pk_v.mean()), 6),
                }

        bca_verdicts[s] = bca_v
        pct_verdicts[s] = pct_v
        splits_out[s] = {"7a": res_7a, "7a_e1_backfill": e1_7a_summary, "7b": res_7b}

    return {
        "endpoint": "EP-4 (Open #7)",
        "overall_7b_verdict_bca": ao7.intersection_union_verdict(bca_verdicts),
        "overall_7b_verdict_percentile": ao7.intersection_union_verdict(pct_verdicts),
        "per_split_bca_verdicts": bca_verdicts,
        "per_split_percentile_verdicts": pct_verdicts,
        "splits": splits_out,
    }


# ----------------------------------------------------------------------------- local Mac R10 patcher
def patch_r10_raw_defl_test(test_dir: Path, cache_path: Path = r9.TEST_CACHE_PATH) -> dict[str, int]:
    """Local Mac CPU step: compute R10 normal_rmse_raw_defl_mrad for Test baselines, EP-1, EP-2, EP-3 surfaces."""
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    deg3 = torch.tensor([3, 3], dtype=torch.int32)
    fm.assert_cache_degrees_match(cache, deg3)
    patched: dict[str, int] = {}

    def _eval_one(cp: torch.Tensor, hid: str) -> float:
        m = cache["mirrors"][hid]
        return round(
            fm.compute_normal_rmse_vs_raw_defl(
                cp, m["ideal_cp"], m["canting"], m["facet_translations"], deg3, Path(m["best_defl_path"])
            ),
            6,
        )

    for s in SPLITS:
        # Baselines H0 & H6 (Ideal & Prior-Mean)
        for tag_h in ("H0", "H6"):
            bp = test_dir / f"baselines_{s}_{tag_h}_test.json"
            if not bp.exists():
                continue
            bd = json.loads(bp.read_text())
            ids = list(bd["mirror_ids"])
            # Ideal & DeflRef (DeflRef vs raw defl = fit_normal_rmse_mrad)
            for h in ids:
                bd["balanced"]["ideal"]["per_mirror"][h]["normal_rmse_raw_defl_mrad"] = _eval_one(cache["mirrors"][h]["ideal_cp"], h)
                bd["balanced"]["defl_ref"]["per_mirror"][h]["normal_rmse_raw_defl_mrad"] = round(
                    float(cache["mirrors"][h]["fit_normal_rmse_mrad"]), 6
                )
            p1_sp = test_dir / "surfaces" / f"open9_p1_{s}_test_cp.pt"
            if p1_sp.exists():
                st = torch.load(p1_sp, map_location="cpu", weights_only=False)
                pm_by_id = {h: b["prior_mean_cp"][i] for b in st["batches"].values() for i, h in enumerate(b["batch_ids"])}
                for h in ids:
                    bd["balanced"]["prior_mean"]["per_mirror"][h]["normal_rmse_raw_defl_mrad"] = _eval_one(pm_by_id[h], h)
            bp.write_text(json.dumps(bd, indent=2) + "\n")
            patched[bp.name] = len(ids)

        # EP-2 (#4b) & EP-3 (#4c) K=10
        for tag in ("ep2_4b", "ep3_4c"):
            jp = test_dir / f"{tag}_{s}_test.json"
            sp = test_dir / "surfaces" / f"{tag}_{s}_test_cp.pt"
            if jp.exists() and sp.exists():
                jd = json.loads(jp.read_text())
                sd = torch.load(sp, map_location="cpu", weights_only=False)
                ids = list(sd["mirror_ids"])
                cps = sd["by_k"]["10"]["cp"][:, 0, 0]
                for i, h in enumerate(ids):
                    jd["by_k"]["10"]["map"]["per_mirror"][h]["normal_rmse_raw_defl_mrad"] = _eval_one(cps[i], h)
                jp.write_text(json.dumps(jd, indent=2) + "\n")
                patched[jp.name] = len(ids)

        # EP-1 (E1 K=10 variants)
        for vname in r9e1.E1_TEST_VARIANTS:
            jp = test_dir / "e1" / f"e1_{vname}_{s}_K10_test.json"
            sp = test_dir / "surfaces" / f"e1_{vname}_{s}_K10_test_cp.pt"
            if jp.exists() and sp.exists():
                jd = json.loads(jp.read_text())
                sd = torch.load(sp, map_location="cpu", weights_only=False)
                ids = list(sd["mirror_ids"])
                cp_t = sd["final_cp"] if "final_cp" in sd else sd["cp"]
                for i, h in enumerate(ids):
                    jd["per_mirror"][h]["normal_rmse_raw_defl_mrad"] = _eval_one(cp_t[i, 0], h)
                jp.write_text(json.dumps(jd, indent=2) + "\n")
                patched[jp.name] = len(ids)

    return patched


# ----------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="Open #9 unified analyzer for Pillar Endpoints EP-1..EP-4.")
    ap.add_argument("--test-dir", type=Path, default=r9.OUT_DIR)
    ap.add_argument("--cache", type=Path, default=r9.TEST_CACHE_PATH)
    ap.add_argument("--patch-r10", action="store_true", help="Run local Mac R10 raw deflectometry patch before analysis.")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    ver = require_clean_tree(formal=not args.smoke)
    if args.patch_r10:
        patched = patch_r10_raw_defl_test(args.test_dir, args.cache)
        print("Patched R10:", patched)

    b_h0 = {s: json.loads((args.test_dir / f"baselines_{s}_H0_test.json").read_text()) for s in SPLITS}
    b_h6 = {s: json.loads((args.test_dir / f"baselines_{s}_H6_test.json").read_text()) for s in SPLITS}
    ep2_raw = {s: json.loads((args.test_dir / f"ep2_4b_{s}_test.json").read_text()) for s in SPLITS}
    ep3_raw = {s: json.loads((args.test_dir / f"ep3_4c_{s}_test.json").read_text()) for s in SPLITS}

    e1_raw: dict[str, dict[str, dict[str, Any]]] = {}
    for vname in r9e1.E1_TEST_VARIANTS:
        paths = {s: args.test_dir / "e1" / f"e1_{vname}_{s}_K10_test.json" for s in SPLITS}
        if all(p.exists() for p in paths.values()):
            e1_raw[vname] = {s: json.loads(paths[s].read_text()) for s in SPLITS}

    ep4_path = args.test_dir / "ep4_open7_test_raw.json"
    ep4_raw = json.loads(ep4_path.read_text()) if ep4_path.exists() else None

    out = {
        "experiment": "open9_test_pillars_verdict",
        "protocol_doc": "docs/OPEN9_TEST_PREREG_DRAFT.md",
        "code_version": ver,
        "independence_metadata": ae1.compute_independence_metadata(b_h6),
        "EP1": analyze_ep1_test(e1_raw, b_h0, b_h6) if e1_raw else None,
        "EP2": analyze_ep2_test(ep2_raw, b_h6),
        "EP3": analyze_ep3_test(ep3_raw, b_h6, ep2_raw),
        "EP4": analyze_ep4_test(ep4_raw, n_boot=args.n_boot) if ep4_raw is not None else None,
    }
    out_path = args.out or (args.test_dir / "open9_pillars_verdict.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Open #9 Pillars verdict -> {out_path}")
    for k in ("EP1", "EP2", "EP3", "EP4"):
        if out[k] is not None:
            print(f"  {k}: {out[k].get('overall_primary_verdict') or out[k].get('overall_verdict') or out[k].get('overall_7b_verdict_bca')}")


if __name__ == "__main__":
    main()
