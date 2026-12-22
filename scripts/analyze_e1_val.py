"""Pre-registered statistical analyzer and wording mapper for Open #6 / E1 (LEDGER.md v6.9).

Implements every pre-registered endpoint, key secondary test, sensitivity, descriptive table,
and fixed wording map in LEDGER.md Open #6 (6-1 to 6-5):
- Primary (K=10, A1 tuned H0 vs Prior-Mean): shifted one-sided Wilcoxon (DELTA_MIN=0.05 mrad, ALPHA=0.05),
  A/B/C per split + intersection-union overall + 3-split Holm on p(>delta); unshifted p(>0) descriptive.
- Key Secondary 1 (R5, vs Ideal): identical A/B/C + intersection-union + Holm on (Ideal - A1).
- Key Secondary 2 (R5, Prior-Mean better than A1): unshifted one-sided Wilcoxon (A1 - PM > 0) + 3-split Holm.
- Key Secondary 3 (R9, unseen flux paradox): unshifted one-sided Wilcoxon (KL_A < KL_DeflRef) + 3-split Holm,
  strictly same-forward-model (A1 vs H0 DeflRef; A2 vs H6 DeflRef) enforced by hard runtime assertion.
- Sensitivities: (1) R8 per-facet detilt, (2) R10 raw deflectometry, (3) A2 H6, (4) A1 1500-ray K=10.
- Descriptive (6-4): K=1,2,5,10 curve + Page trend + audited #4b MAP-300 (R13), <100 m vs >=100 m distance
  grouping, unseen FluxAcc & KL-PM, convergence epoch stats, 85-eval / 70-unique-mirror independence metadata.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_kcurve as ak
import split_loader as sl

DELTA_MIN = ak.DELTA_MIN   # 0.05 mrad
ALPHA = ak.ALPHA           # 0.05
K_PRIMARY = ak.K_PRIMARY   # 10
SPLITS = ak.SPLITS         # ("id_random", "near_far", "east_west")
DIST_SPLIT_M = 100.0       # Peer A 100 m descriptive boundary (6-4)

PRIOR_MEAN_H0_PATH = Path("results/prior_mean_val_H0_deg3.json")
PRIOR_MEAN_H6_PATH = Path("results/prior_mean_val_H6_deg3.json")


def _safe_wilcoxon_p(x: np.ndarray, alternative: str) -> float:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0 or not np.any(np.abs(arr) > 1e-12):
        return 1.0
    return float(stats.wilcoxon(arr, alternative=alternative, zero_method="wilcox").pvalue)


def shifted_wilcoxon_abc(gain: np.ndarray, delta: float = DELTA_MIN, alpha: float = ALPHA) -> dict[str, Any]:
    """Exact pre-registered shifted one-sided Wilcoxon A/B/C rule (reuses ak.DELTA_MIN / ak.ALPHA)."""
    arr = np.asarray(gain, dtype=np.float64)
    shifted = arr - float(delta)
    if np.any(np.abs(shifted) > 1e-12) and np.any(np.abs(arr) > 1e-12):
        return ak.split_verdict(arr, delta=delta, alpha=alpha)
    p_above = _safe_wilcoxon_p(shifted, "greater")
    p_below = _safe_wilcoxon_p(shifted, "less")
    p_pos = _safe_wilcoxon_p(arr, "greater")
    v = "A" if p_above < alpha else ("B" if p_below < alpha else "C")
    return {
        "n": int(arr.size),
        "mean_gain": float(np.mean(arr)),
        "median_gain": float(np.median(arr)),
        "n_better": int(np.sum(arr > 0)),
        "p_gain_above_delta": p_above,
        "p_gain_below_delta": p_below,
        "p_gain_positive": p_pos,
        "verdict": v,
    }


def one_sided_wilcoxon_less(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Paired unshifted one-sided Wilcoxon testing H1: a < b (i.e. a - b < 0)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    diff = aa - bb
    p = _safe_wilcoxon_p(diff, "less")
    return {
        "n": int(diff.size),
        "mean_a": float(np.mean(aa)),
        "mean_b": float(np.mean(bb)),
        "mean_diff_a_minus_b": float(np.mean(diff)),
        "median_diff_a_minus_b": float(np.median(diff)),
        "n_a_lt_b": int(np.sum(diff < -1e-12)),
        "p_one_sided": p,
    }


def assert_same_forward_model(e1_rec: dict[str, Any], baseline_rec: dict[str, Any]) -> None:
    """Hard runtime guard (R9): forbid cross-forward-model flux comparisons (A1=H0 only vs H0; A2=H6 only vs H6)."""
    s1 = e1_rec["split"]
    s2 = baseline_rec["split"]
    if s1 != s2:
        raise AssertionError(f"CROSS-SPLIT MISMATCH BLOCKED: E1 split={s1!r} vs baseline split={s2!r}")
    h1 = e1_rec["forward_hypothesis"]
    h2 = baseline_rec["locked_forward_hypothesis"]
    if h1 != h2:
        raise AssertionError(
            f"CROSS-FORWARD-MODEL FLUX COMPARISON BLOCKED (R9) [{s1}]: "
            f"E1 forward_hypothesis={h1!r} != baseline locked_forward_hypothesis={h2!r}"
        )


def _aggregate_abc_across_splits(by_split: dict[str, dict[str, Any]]) -> dict[str, Any]:
    verdicts = [by_split[s]["verdict"] for s in SPLITS]
    p_above = [by_split[s]["p_gain_above_delta"] for s in SPLITS]
    adj = ak.holm(p_above)
    out_splits = {}
    for s, a in zip(SPLITS, adj):
        out_splits[s] = {**by_split[s], "p_gain_above_delta_holm": float(a)}
    return {
        "overall": ak.overall(verdicts),
        "per_split_verdicts": {s: by_split[s]["verdict"] for s in SPLITS},
        "splits": out_splits,
    }


def _aggregate_holm_one_sided(by_split: dict[str, dict[str, Any]], alpha: float = ALPHA) -> dict[str, Any]:
    raw_p = [by_split[s]["p_one_sided"] for s in SPLITS]
    adj = ak.holm(raw_p)
    out_splits = {}
    sig_splits = []
    for s, a in zip(SPLITS, adj):
        sig = bool(a < alpha)
        if sig:
            sig_splits.append(s)
        out_splits[s] = {**by_split[s], "p_holm": float(a), "sig_holm": sig}
    return {
        "alpha": alpha,
        "all_splits_sig_holm": len(sig_splits) == len(SPLITS),
        "any_split_sig_holm": len(sig_splits) > 0,
        "sig_splits_holm": sig_splits,
        "splits": out_splits,
    }


def evaluate_variant_k10(
    variant: str,
    e1_by_split: dict[str, dict[str, Any]],
    base_by_split: dict[str, dict[str, Any]],
    *,
    metric_3d_key: str = "normal_rmse_mrad",
    include_flux: bool = True,
) -> dict[str, Any]:
    """Run Primary (vs Prior-Mean), Key Sec 1 (vs Ideal), Key Sec 2 (PM < A), and Key Sec 3 (KL < DeflRef)."""
    prim_s: dict[str, dict[str, Any]] = {}
    ks1_s: dict[str, dict[str, Any]] = {}
    ks2_s: dict[str, dict[str, Any]] = {}
    ks3_s: dict[str, dict[str, Any]] = {}
    flux_desc: dict[str, dict[str, Any]] = {}
    dist_desc: dict[str, dict[str, Any]] = {}
    conv_desc: dict[str, dict[str, Any]] = {}

    for split in SPLITS:
        rec = e1_by_split[split]
        base = base_by_split[split]
        assert_same_forward_model(rec, base)
        mids = list(rec["mirror_ids"])
        b_pm = base["balanced"]["prior_mean"]["per_mirror"]
        b_id = base["balanced"]["ideal"]["per_mirror"]
        b_df = base["balanced"]["defl_ref"]["per_mirror"]
        assert set(mids) <= set(b_pm) and set(mids) <= set(b_id) and set(mids) <= set(b_df), (split, variant)

        e_a = np.array([float(rec["per_mirror"][h][metric_3d_key]) for h in mids], dtype=np.float64)
        e_pm = np.array([float(b_pm[h][metric_3d_key]) for h in mids], dtype=np.float64)
        e_id = np.array([float(b_id[h][metric_3d_key]) for h in mids], dtype=np.float64)

        prim_s[split] = {
            **shifted_wilcoxon_abc(e_pm - e_a),
            "mean_method": float(np.mean(e_a)),
            "mean_prior_mean": float(np.mean(e_pm)),
        }
        ks1_s[split] = {
            **shifted_wilcoxon_abc(e_id - e_a),
            "mean_method": float(np.mean(e_a)),
            "mean_ideal": float(np.mean(e_id)),
        }
        # Key Sec 2: Prior-Mean better than A (PM < A)
        ks2_s[split] = one_sided_wilcoxon_less(e_pm, e_a)

        if include_flux:
            kl_a = np.array([float(rec["per_mirror"][h]["kl"]) for h in mids], dtype=np.float64)
            kl_df = np.array([float(b_df[h]["kl"]) for h in mids], dtype=np.float64)
            kl_pm = np.array([float(b_pm[h]["kl"]) for h in mids], dtype=np.float64)
            acc_a = np.array([float(rec["per_mirror"][h]["flux_acc_pct"]) for h in mids], dtype=np.float64)
            acc_df = np.array([float(b_df[h]["flux_acc_pct"]) for h in mids], dtype=np.float64)
            acc_pm = np.array([float(b_pm[h]["flux_acc_pct"]) for h in mids], dtype=np.float64)
            ks3_s[split] = one_sided_wilcoxon_less(kl_a, kl_df)
            flux_desc[split] = {
                "forward_hypothesis": rec["forward_hypothesis"],
                "kl_method_mean": float(np.mean(kl_a)),
                "kl_defl_ref_mean": float(np.mean(kl_df)),
                "kl_prior_mean_mean": float(np.mean(kl_pm)),
                "kl_minus_defl_ref_mean": float(np.mean(kl_a - kl_df)),
                "kl_minus_prior_mean_mean": float(np.mean(kl_a - kl_pm)),
                "flux_acc_pct_method_mean": float(np.mean(acc_a)),
                "flux_acc_pct_defl_ref_mean": float(np.mean(acc_df)),
                "flux_acc_pct_prior_mean_mean": float(np.mean(acc_pm)),
            }

            # Descriptive <100 m vs >=100 m breakdown (Peer A 100 m boundary, 6-4)
            tbl = sl.load_split_table(split)
            bins = {}
            for bname, mask_fn in (("lt_100m", lambda r: r < DIST_SPLIT_M), ("ge_100m", lambda r: r >= DIST_SPLIT_M)):
                idxs = [i for i, h in enumerate(mids) if mask_fn(float(tbl[h]["r_m"]))]
                if idxs:
                    bins[bname] = {
                        "n": len(idxs),
                        "method_3d_mean": float(np.mean(e_a[idxs])),
                        "prior_mean_3d_mean": float(np.mean(e_pm[idxs])),
                        "ideal_3d_mean": float(np.mean(e_id[idxs])),
                        "gain_vs_pm_mean": float(np.mean(e_pm[idxs] - e_a[idxs])),
                        "gain_vs_ideal_mean": float(np.mean(e_id[idxs] - e_a[idxs])),
                        "kl_method_mean": float(np.mean(kl_a[idxs])),
                        "kl_defl_ref_mean": float(np.mean(kl_df[idxs])),
                    }
                else:
                    bins[bname] = {"n": 0}
            dist_desc[split] = {"descriptive_only": True, "threshold_m": DIST_SPLIT_M, **bins}

            # Convergence epoch distribution (6-4)
            conv_eps = [rec["per_mirror"][h]["converged_epochs"][0] for h in mids]
            conv_only = [int(x) for x in conv_eps if x is not None]
            conv_desc[split] = {
                "n_mirrors": len(mids),
                "n_converged": len(conv_only),
                "n_unconverged": len(mids) - len(conv_only),
                "unconverged_frac": round(float(len(mids) - len(conv_only)) / float(len(mids)), 6),
                "unconverged_mirrors": [h for h, c in zip(mids, conv_eps) if c is None],
                "max_epoch_reached": int(rec["max_epoch_reached"]),
                "conv_epoch_median": float(np.median(conv_only)) if conv_only else None,
                "conv_epoch_p90": float(np.percentile(conv_only, 90)) if conv_only else None,
                "conv_epoch_max": int(max(conv_only)) if conv_only else None,
                "surf_z_mae_mm_mean": float(np.mean([rec["per_mirror"][h]["surf_z_mae_mm"] for h in mids])),
                "surf_z_mae_detilt_mm_mean": float(np.mean([rec["per_mirror"][h]["surf_z_mae_detilt_mm"] for h in mids])),
            }

    out: dict[str, Any] = {
        "variant": variant,
        "metric_3d_key": metric_3d_key,
        "forward_hypothesis": e1_by_split[SPLITS[0]]["forward_hypothesis"],
        "primary_vs_prior_mean": _aggregate_abc_across_splits(prim_s),
        "key_secondary_1_vs_ideal": _aggregate_abc_across_splits(ks1_s),
        "key_secondary_2_prior_mean_better_than_method": _aggregate_holm_one_sided(ks2_s),
    }
    if include_flux:
        out["key_secondary_3_flux_paradox_kl_lt_defl_ref"] = _aggregate_holm_one_sided(ks3_s)
        out["descriptive_flux_same_model"] = flux_desc
        out["descriptive_distance_100m"] = dist_desc
        out["descriptive_convergence_and_z_mae"] = conv_desc
    return out


def compute_k_curve_summary(
    variant: str,
    e1_dir: Path,
    base_by_split: dict[str, dict[str, Any]],
    *,
    include_4b_comparator: bool = True,
) -> dict[str, Any]:
    """Descriptive K=1,2,5,10 curve + Page trend test + audited #4b MAP-300 comparison (R13)."""
    out: dict[str, Any] = {"variant": variant, "descriptive_only": True, "splits": {}}
    for split in SPLITS:
        by_k_recs: dict[int, dict[str, Any]] = {}
        for k in (1, 2, 5, 10):
            p = e1_dir / f"e1_{variant}_{split}_K{k}.json"
            if p.exists():
                by_k_recs[k] = json.loads(p.read_text())
        if not by_k_recs:
            continue
        k_ref = max(by_k_recs)
        mids = list(by_k_recs[k_ref]["mirror_ids"])
        base = base_by_split[split]
        assert_same_forward_model(by_k_recs[k_ref], base)
        b_pm = base["balanced"]["prior_mean"]["per_mirror"]
        b_id = base["balanced"]["ideal"]["per_mirror"]
        pm_3d = np.array([float(b_pm[h]["normal_rmse_mrad"]) for h in mids], dtype=np.float64)
        id_3d = np.array([float(b_id[h]["normal_rmse_mrad"]) for h in mids], dtype=np.float64)
        pm_kl = np.array([float(b_pm[h]["kl"]) for h in mids], dtype=np.float64)

        kc_4b = None
        kc_path = Path(f"results/kcurve_{split}_H6_deg3_map300.json")
        if include_4b_comparator and kc_path.exists():
            tmp_kc = json.loads(kc_path.read_text())
            if tmp_kc.get("val_ids") == mids:
                kc_4b = tmp_kc

        err_by_k: dict[int, np.ndarray] = {0: id_3d}  # K=0 anchor for E1 is Ideal planar init
        curve_rows: dict[str, Any] = {
            "0_ideal_init": {
                "normal_rmse_mrad_mean": float(np.mean(id_3d)),
                "prior_mean_3d_mrad": float(np.mean(pm_3d)),
            }
        }
        for k in sorted(by_k_recs):
            r = by_k_recs[k]
            assert r["mirror_ids"] == mids
            e3 = np.array([float(r["per_mirror"][h]["normal_rmse_mrad"]) for h in mids], dtype=np.float64)
            dt3 = np.array([float(r["per_mirror"][h]["normal_rmse_detilt_mrad"]) for h in mids], dtype=np.float64)
            kl = np.array([float(r["per_mirror"][h]["kl"]) for h in mids], dtype=np.float64)
            acc = np.array([float(r["per_mirror"][h]["flux_acc_pct"]) for h in mids], dtype=np.float64)
            err_by_k[k] = e3
            row: dict[str, Any] = {
                "normal_rmse_mrad_mean": float(np.mean(e3)),
                "normal_rmse_detilt_mrad_mean": float(np.mean(dt3)),
                "gain_vs_prior_mean": float(np.mean(pm_3d - e3)),
                "gain_vs_ideal": float(np.mean(id_3d - e3)),
                "kl_mean": float(np.mean(kl)),
                "kl_minus_pm": float(np.mean(kl - pm_kl)),
                "flux_acc_pct_mean": float(np.mean(acc)),
            }
            if kc_4b is not None and str(k) in kc_4b["by_k"]:
                e_4b = np.array([float(kc_4b["by_k"][str(k)]["map"]["per_mirror"][h]["normal_rmse_mrad"]) for h in mids])
                row["audited_4b_map300_3d_mean"] = float(np.mean(e_4b))
                row["e1_minus_4b_map300_3d_mean"] = float(np.mean(e3 - e_4b))
            curve_rows[str(k)] = row

        ks_avail = sorted(k for k in err_by_k if k > 0)
        page_p = None
        if len(ks_avail) >= 2:
            # Ordered K descending so Page tests monotonic error decrease as K increases (K=0_ideal -> K_max)
            cols = [err_by_k[k] for k in sorted(err_by_k, reverse=True)]
            page_p = float(stats.page_trend_test(np.column_stack(cols)).pvalue)
        out["splits"][split] = {"page_trend_p_from_ideal": page_p, "by_k": curve_rows}
    return out


def map_e1_paper_wording(
    a1_primary_block: dict[str, Any],
    *,
    a2_block: dict[str, Any] | None = None,
    a1_1500_block: dict[str, Any] | None = None,
    r8_detilt_block: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic implementation of LEDGER.md 6-5 fixed result-to-wording map."""
    ov = a1_primary_block["primary_vs_prior_mean"]["overall"]
    ks1 = a1_primary_block["key_secondary_1_vs_ideal"]
    ks2 = a1_primary_block["key_secondary_2_prior_mean_better_than_method"]
    ks3 = a1_primary_block["key_secondary_3_flux_paradox_kl_lt_defl_ref"]

    if ov == "B":
        if ks2["all_splits_sig_holm"]:
            primary_branch = "B_with_PM_sig_better_all_splits"
            primary_claim = (
                "走完整四幕叙事（①悖论 → ②平均镜对照 → ③实拍链条丢失信息 #4c → ④后果与建议）；"
                "关键次要 ② 全划分 Holm 显著成立，可写「平均镜显著优于同行 A 方法」。"
            )
        elif ks2["any_split_sig_holm"]:
            primary_branch = "B_with_PM_sig_better_partial_splits"
            primary_claim = (
                f"走完整四幕叙事；主判定全 B，关键次要 ② 仅在 {ks2['sig_splits_holm']} 上 Holm 显著，"
                "全局层面只写「A 方法未显著好出平均镜 0.05 mrad」，并逐划分如实报告关键次要 ②。"
            )
        else:
            primary_branch = "B_without_PM_sig_better"
            primary_claim = (
                "走完整四幕叙事；关键次要 ② 未达 Holm 显著，只能写「A 方法未显著好出平均镜 0.05 mrad」，"
                "不得写「平均镜显著更好」。"
            )
    elif ov == "A":
        primary_branch = "A_beats_prior_mean"
        primary_claim = "论文主线转向「需要足够多视角照片才能超过全场平均，并应以平均镜作为标配基线」。"
    else:
        primary_branch = "C_or_mixed_inconclusive"
        primary_claim = (
            "如实报告为「不确定」，不强行宣称有效或无效；"
            "论文主线改靠「能否赢过平板镜（关键次要 ①）」与「光斑准不等于形状准（关键次要 ③）」。"
        )

    # Ideal floor check (6-5)
    ideal_ov = ks1["overall"]
    means_not_better = all(
        ks1["splits"][s]["mean_gain"] <= 0.0 for s in SPLITS
    )
    ideal_contradiction = bool(ideal_ov != "A" and means_not_better)

    flags: list[str] = []
    if ideal_contradiction:
        flags.append(
            "IDEAL_FLOOR_CONTRADICTION: K=10 时 A1 连理想平板镜都未赢过且均值不优于平板镜，"
            "按 6-5 须在文中明确指出与同行 A 摘要「实拍可测亚毫米级缺陷」声称存在矛盾，并同附 R8 去倾斜敏感性。"
        )
    if a2_block is not None and a2_block["primary_vs_prior_mean"]["overall"] != ov:
        flags.append(
            f"A1_A2_DISCREPANCY: A1 (H0) overall={ov} vs A2 (H6) overall={a2_block['primary_vs_prior_mean']['overall']}; "
            "按 6-5 必须同时报告两者并讨论正向模型（H0 vs H6）的影响。"
        )
    if a1_1500_block is not None and a1_1500_block["primary_vs_prior_mean"]["overall"] != ov:
        flags.append(
            f"RAYS_100_1500_DISCREPANCY: 100-ray overall={ov} vs 1500-ray overall={a1_1500_block['primary_vs_prior_mean']['overall']}; "
            "按 6-4 敏感性 ④ 必须同时报告两者，措辞同时提及。"
        )
    if r8_detilt_block is not None and r8_detilt_block["primary_vs_prior_mean"]["overall"] != ov:
        flags.append(
            f"R8_DETILT_DISCREPANCY: primary overall={ov} vs R8 detilt overall={r8_detilt_block['primary_vs_prior_mean']['overall']}; "
            "按 6-4 敏感性 ① 必须同时报告两者。"
        )

    return {
        "primary_overall": ov,
        "primary_branch": primary_branch,
        "primary_claim_guidance": primary_claim,
        "ideal_floor_overall": ideal_ov,
        "ideal_floor_contradiction_flag": ideal_contradiction,
        "flux_paradox_a1_sig_splits_holm": ks3["sig_splits_holm"],
        "flux_paradox_a2_sig_splits_holm": (
            a2_block["key_secondary_3_flux_paradox_kl_lt_defl_ref"]["sig_splits_holm"] if a2_block is not None else None
        ),
        "mandatory_disclosure_flags": flags,
    }


def compute_independence_metadata(e1_by_split: dict[str, dict[str, Any]]) -> dict[str, Any]:
    sets = {s: set(e1_by_split[s]["mirror_ids"]) for s in SPLITS}
    union = set().union(*sets.values())
    return {
        "n_mirror_split_evaluations": sum(len(v) for v in sets.values()),
        "n_unique_mirrors": len(union),
        "per_split_counts": {s: len(sets[s]) for s in SPLITS},
        "pairwise_overlaps": {
            "id_random_x_near_far": len(sets["id_random"] & sets["near_far"]),
            "id_random_x_east_west": len(sets["id_random"] & sets["east_west"]),
            "near_far_x_east_west": len(sets["near_far"] & sets["east_west"]),
            "triple_overlap": len(sets["id_random"] & sets["near_far"] & sets["east_west"]),
        },
        "pooled_independent_test_forbidden": True,
    }


def _load_variant_k10(e1_dir: Path, variant: str) -> dict[str, dict[str, Any]] | None:
    out = {}
    for s in SPLITS:
        p = e1_dir / f"e1_{variant}_{s}_K10.json"
        if not p.exists():
            return None
        out[s] = json.loads(p.read_text())
    return out


def _has_r10(e1_by_split: dict[str, dict[str, Any]], base_by_split: dict[str, dict[str, Any]]) -> bool:
    for s in SPLITS:
        h0 = e1_by_split[s]["mirror_ids"][0]
        if "normal_rmse_raw_defl_mrad" not in e1_by_split[s]["per_mirror"][h0]:
            return False
        if "normal_rmse_raw_defl_mrad" not in base_by_split[s]["balanced"]["prior_mean"]["per_mirror"][h0]:
            return False
    return True


def analyze_e1_directory(
    e1_dir: Path,
    *,
    dry_run: bool = False,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Analyze all available E1 variants under e1_dir against same-model baselines."""
    if dry_run:
        base_h0 = json.loads((e1_dir / "dryrun_baselines_H0.json").read_text())["splits"]
        base_h6 = json.loads((e1_dir / "dryrun_baselines_H6.json").read_text())["splits"]
    else:
        base_h0 = json.loads(PRIOR_MEAN_H0_PATH.read_text())["splits"]
        base_h6 = json.loads(PRIOR_MEAN_H6_PATH.read_text())["splits"]

    a1_tuned = _load_variant_k10(e1_dir, "a1_tuned")
    if a1_tuned is None:
        raise FileNotFoundError(f"Missing primary variant a1_tuned K=10 JSONs across all 3 splits under {e1_dir}")

    result: dict[str, Any] = {
        "experiment": "Open6_E1",
        "dry_run": bool(dry_run),
        "e1_dir": str(e1_dir),
        "delta_min_mrad": DELTA_MIN,
        "alpha": ALPHA,
        "k_primary": K_PRIMARY,
        "independence": compute_independence_metadata(a1_tuned),
        "variants": {},
        "k_curves": {},
    }

    variant_specs = [
        ("a1_tuned", base_h0),
        ("a1_default", base_h0),
        ("a2_tuned", base_h6),
        ("a2_default", base_h6),
        ("a1_rays1500", base_h0),
    ]
    for vname, base_map in variant_specs:
        vdata = _load_variant_k10(e1_dir, vname)
        if vdata is None:
            continue
        block: dict[str, Any] = {
            "primary_metric": evaluate_variant_k10(vname, vdata, base_map, metric_3d_key="normal_rmse_mrad", include_flux=True),
            "sensitivity_r8_detilt": evaluate_variant_k10(
                vname, vdata, base_map, metric_3d_key="normal_rmse_detilt_mrad", include_flux=False
            ),
        }
        if _has_r10(vdata, base_map):
            block["sensitivity_r10_raw_defl"] = evaluate_variant_k10(
                vname, vdata, base_map, metric_3d_key="normal_rmse_raw_defl_mrad", include_flux=False
            )
        result["variants"][vname] = block

        if vname in ("a1_tuned", "a1_default", "a2_tuned", "a2_default"):
            kc = compute_k_curve_summary(vname, e1_dir, base_map, include_4b_comparator=not dry_run)
            if kc["splits"]:
                result["k_curves"][vname] = kc

    a1_blk = result["variants"]["a1_tuned"]["primary_metric"]
    a2_blk = result["variants"]["a2_tuned"]["primary_metric"] if "a2_tuned" in result["variants"] else None
    r1500_blk = result["variants"]["a1_rays1500"]["primary_metric"] if "a1_rays1500" in result["variants"] else None
    r8_blk = result["variants"]["a1_tuned"]["sensitivity_r8_detilt"]
    result["wording_map_6_5"] = map_e1_paper_wording(
        a1_blk, a2_block=a2_blk, a1_1500_block=r1500_blk, r8_detilt_block=r8_blk
    )

    dst = out_path or (e1_dir / "e1_verdict.json")
    dst.write_text(json.dumps(result, indent=2))

    # Concise terminal summary
    p_ov = a1_blk["primary_vs_prior_mean"]["overall"]
    print(f"[E1 {'DRY-RUN' if dry_run else 'VAL'}] Primary A1(H0) vs Prior-Mean OVERALL={p_ov}", flush=True)
    for s in SPLITS:
        sp = a1_blk["primary_vs_prior_mean"]["splits"][s]
        k1 = a1_blk["key_secondary_1_vs_ideal"]["splits"][s]
        k2 = a1_blk["key_secondary_2_prior_mean_better_than_method"]["splits"][s]
        k3 = a1_blk["key_secondary_3_flux_paradox_kl_lt_defl_ref"]["splits"][s]
        print(
            f"  {s:10s} (n={sp['n']:2d}): A1={sp['mean_method']:.4f} vs PM={sp['mean_prior_mean']:.4f} "
            f"(gain={sp['mean_gain']:+.4f} -> {sp['verdict']}) | vs Ideal -> {k1['verdict']} ({k1['mean_gain']:+.4f}) | "
            f"PM<A1 Holm p={k2['p_holm']:.3g} | KL<DeflRef Holm p={k3['p_holm']:.3g}",
            flush=True,
        )
    print(f"Saved verdict -> {dst}", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze E1 (Open #6) outputs with pre-registered decision rules")
    ap.add_argument("--e1-dir", type=Path, default=Path("results/e1"))
    ap.add_argument("--dry-run", action="store_true", help="Use Stage-1 dry-run baselines under --e1-dir")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    analyze_e1_directory(args.e1_dir, dry_run=args.dry_run, out_path=args.out)


if __name__ == "__main__":
    main()
