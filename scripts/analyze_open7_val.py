"""Open #7 (7a + 7b) Val formal statistical analysis, verdicts, and Stage-1 parity verification.

Implements LEDGER.md v6.10 Open #7 §§7-3 through 7-7:
- Reuses tie-safe clr_at_budget, clr_at_budget_batch, paired_bca_bootstrap_clr_diff from
  scripts/analyze_open7_train_exploration.py and compute_main_score, compute_s2_continuous from
  scripts/analyze_open7_main_score.py.
- Asserts exact equality between hardcoded §7-5/§7-7 preregistered parameters and the frozen JSON
  files (results/open7_exploration/open7_main_score_power.json & open7_train_cv_power.json).
- Never re-estimates any weight, standardizer, or AUROC threshold on Val.
- Produces complete 7a tables, 7b primary verdict (per-split A/B/C + cross-split intersection-union),
  and ALL §7-7 secondary analyses (S vs r_m, CLR@10/30, AUROC + exact DeLong, S2 continuous +
  empty-class-guarded binary, K=1/2/5/10 curve under both draw-averaging definitions, peak flux CLR@20,
  and aperture / energy-weight / R10 / optional Buie sensitivities).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_open7_main_score import compute_main_score, compute_s2_continuous
from analyze_open7_train_exploration import (
    DELTA_CLR_MIN,
    SPLITS,
    clr_at_budget,
    clr_at_budget_batch,
    paired_bca_bootstrap_clr_diff,
)
from run_open7_val import (
    DEFAULT_EXPL_7A_JSON,
    DEFAULT_EXPL_7B_JSON,
    DEFAULT_MAIN_SCORE_JSON,
    DEFAULT_TRAIN_CV_JSON,
    PREREG_AUROC_P80_THRESHOLDS,
    PREREG_MAIN_SCORE_PARAMS,
    verify_prereg_params_consistency,
)

DEFAULT_EXPL_PM_JSON = Path("results/open7_exploration/7a_train_prior_mean_losses.json")
EMPTY_CLASS_MIN_N = 3  # §7-3 / §7-11 item 12: <3 mirrors -> counts & mirror details only


def intersection_union_verdict(split_verdicts: dict[str, str]) -> str:
    """§7-7 intersection-union verdict across splits: all A -> 'A', all B -> 'B', else 'mixed'."""
    vals = [split_verdicts[s] for s in SPLITS if s in split_verdicts]
    if not vals:
        return "mixed"
    if all(v == "A" for v in vals):
        return "A"
    if all(v == "B" for v in vals):
        return "B"
    return "mixed"


def _delong_placements(y_true: np.ndarray, score: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact DeLong (1988) structural components V10 (positives) and V01 (negatives), tie-exact."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    # psi(x_i, y_j) = 1 if x_i > y_j, 0.5 if x_i == y_j, 0 if x_i < y_j
    psi = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
    v10 = psi.mean(axis=1)  # [m]
    v01 = psi.mean(axis=0)  # [n0]
    auc = float(v10.mean())
    return auc, v10, v01


def delong_paired_test(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact DeLong (1988) test for two correlated ROC curves (score_a vs score_b on same labels)."""
    y = np.asarray(y_true, dtype=int)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auc_a": float("nan"),
            "auc_b": float("nan"),
            "diff_auc": float("nan"),
            "se_diff": float("nan"),
            "z_stat": float("nan"),
            "p_two_sided": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "status": "single_class_undefined",
        }

    auc_a, v10_a, v01_a = _delong_placements(y, score_a)
    auc_b, v10_b, v01_b = _delong_placements(y, score_b)
    diff = auc_a - auc_b

    if n_pos < 2 or n_neg < 2:
        return {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auc_a": round(auc_a, 5),
            "auc_b": round(auc_b, 5),
            "diff_auc": round(diff, 5),
            "se_diff": float("nan"),
            "z_stat": float("nan"),
            "p_two_sided": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "status": "insufficient_class_count_for_delong_var",
        }

    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)  # 2x2
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)  # 2x2
    cov_auc = s10 / float(n_pos) + s01 / float(n_neg)
    var_diff = max(0.0, float(cov_auc[0, 0] + cov_auc[1, 1] - 2.0 * cov_auc[0, 1]))
    se_diff = math.sqrt(var_diff)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    if se_diff <= 1e-15:
        z_stat = 0.0 if abs(diff) <= 1e-15 else math.copysign(float("inf"), diff)
        p_val = 1.0 if abs(diff) <= 1e-15 else 0.0
        ci_lo = diff
        ci_hi = diff
        status = "zero_variance_identical_rankings"
    else:
        z_stat = diff / se_diff
        p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
        ci_lo = diff - z_crit * se_diff
        ci_hi = diff + z_crit * se_diff
        status = "ok"

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auc_a": round(auc_a, 5),
        "auc_b": round(auc_b, 5),
        "diff_auc": round(diff, 5),
        "se_diff": round(se_diff, 5),
        "z_stat": round(z_stat, 5) if math.isfinite(z_stat) else z_stat,
        "p_two_sided": round(p_val, 6),
        "ci_low": round(ci_lo, 5),
        "ci_high": round(ci_hi, 5),
        "status": status,
    }


def paired_bca_bootstrap_multidraw_clr_diff(
    loss: np.ndarray,
    scores_draws: np.ndarray,  # [D, n]
    baseline: np.ndarray,      # [n]
    *,
    budget_frac: float = 0.20,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired mirror-level BCa bootstrap for draw-averaged D = mean_d[CLR(S_d) - CLR(baseline)].

    For K < 10 (D=5 draws), resamples mirrors jointly across all D draws so every bootstrap replicate
    measures the expected screening difference of a single K-photo draw without collapsing variance.
    """
    loss = np.asarray(loss, dtype=np.float64)
    scores_draws = np.asarray(scores_draws, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    n_draws, n = scores_draws.shape
    assert len(loss) == n and len(baseline) == n

    clr_draws = np.array([clr_at_budget(loss, scores_draws[d], budget_frac) for d in range(n_draws)], dtype=np.float64)
    clr_s = float(np.mean(clr_draws))
    clr_b = float(clr_at_budget(loss, baseline, budget_frac))
    d_obs = clr_s - clr_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    l_b = loss[idx]
    b_clr = clr_at_budget_batch(l_b, baseline[idx], budget_frac)
    s_clr_acc = np.zeros(n_boot, dtype=np.float64)
    for d in range(n_draws):
        s_clr_acc += clr_at_budget_batch(l_b, scores_draws[d][idx], budget_frac)
    d_boot = (s_clr_acc / float(n_draws)) - b_clr
    d_boot = d_boot[np.isfinite(d_boot)]
    if len(d_boot) < 100 or not np.isfinite(d_obs):
        return {
            "clr_score": round(clr_s, 5),
            "clr_score_per_draw": [round(float(x), 5) for x in clr_draws],
            "clr_baseline": round(clr_b, 5),
            "d_obs": float(d_obs),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "ci_width": float("nan"),
            "verdict": "C",
            "method": "degenerate",
        }

    p_less = float(np.mean(d_boot < d_obs))
    p_less = min(max(p_less, 1.0 / (len(d_boot) + 1.0)), 1.0 - 1.0 / (len(d_boot) + 1.0))
    z0 = float(stats.norm.ppf(p_less))

    jack = np.empty(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        s_j = np.mean([clr_at_budget(loss[mask], scores_draws[d, mask], budget_frac) for d in range(n_draws)])
        b_j = clr_at_budget(loss[mask], baseline[mask], budget_frac)
        jack[i] = s_j - b_j
    jack_v = jack[np.isfinite(jack)]
    if len(jack_v) >= 3:
        diff_j = jack_v.mean() - jack_v
        denom = 6.0 * (float(np.sum(diff_j ** 2)) ** 1.5)
        acc = float(np.sum(diff_j ** 3) / denom) if denom > 1e-18 else 0.0
    else:
        acc = 0.0

    z_lo = float(stats.norm.ppf(alpha / 2.0))
    z_hi = float(stats.norm.ppf(1.0 - alpha / 2.0))

    def _adj_q(z_a: float) -> float:
        den = 1.0 - acc * (z0 + z_a)
        if abs(den) < 1e-9:
            return float(stats.norm.cdf(z_a))
        return float(stats.norm.cdf(z0 + (z0 + z_a) / den))

    q_lo = min(max(_adj_q(z_lo), 0.0005), 0.9995)
    q_hi = min(max(_adj_q(z_hi), 0.0005), 0.9995)
    ci_lo = float(np.quantile(d_boot, q_lo))
    ci_hi = float(np.quantile(d_boot, q_hi))
    verdict = "A" if ci_lo > DELTA_CLR_MIN else ("B" if ci_hi < DELTA_CLR_MIN else "C")

    return {
        "clr_score": round(clr_s, 5),
        "clr_score_per_draw": [round(float(x), 5) for x in clr_draws],
        "clr_baseline": round(clr_b, 5),
        "d_obs": round(float(d_obs), 5),
        "ci_low": round(ci_lo, 5),
        "ci_high": round(ci_hi, 5),
        "ci_width": round(ci_hi - ci_lo, 5),
        "verdict": verdict,
    }


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def _random_clr_expected(loss: np.ndarray, budget_frac: float) -> float:
    loss = np.asarray(loss, dtype=np.float64)
    n = len(loss)
    k = max(1, int(round(budget_frac * n)))
    oracle_sum = float(np.sort(loss)[::-1][:k].sum())
    if oracle_sum <= 1e-12:
        return float("nan")
    return float((loss.mean() * k) / oracle_sum)


def _rank_desc(vals: np.ndarray) -> np.ndarray:
    """1-based descending ranks (average rank on ties)."""
    return stats.rankdata(-np.asarray(vals, dtype=np.float64), method="average")


def _top_k_mask(score: np.ndarray, budget_frac: float = 0.20) -> np.ndarray:
    n = len(score)
    k = max(1, int(round(budget_frac * n)))
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="mergesort")
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def analyze_7a_split(split_data: dict[str, Any]) -> dict[str, Any]:
    """Summarize 7a receiver intercept losses, peak flux deviations, prediction errors, and R8 decomposition."""
    ids = list(split_data["mirror_ids"])
    pm_100 = split_data["receiver_7a"]["by_scale"]["1.00"]["per_mirror"]
    n = len(ids)

    dl_truth = np.array([pm_100[h]["dl_truth_w"] for h in ids], dtype=np.float64)
    dl_tilt = np.array([pm_100[h]["dl_tilt_w"] for h in ids], dtype=np.float64)
    dl_detilt = np.array([pm_100[h]["dl_detilt_w"] for h in ids], dtype=np.float64)

    def _summarize_surface(tag: str) -> dict[str, Any] | None:
        if tag == "ideal":
            dl_v = np.zeros(n, dtype=np.float64)
            pk_rel = np.zeros(n, dtype=np.float64)
            pk_abs = np.zeros(n, dtype=np.float64)
            eta_v = np.array([pm_100[h]["eta_ideal_w"] for h in ids], dtype=np.float64)
        else:
            key_dl = f"dl_{tag}_w"
            if pm_100[ids[0]].get(key_dl) is None:
                return None
            dl_v = np.array([pm_100[h][key_dl] for h in ids], dtype=np.float64)
            eta_v = np.array([pm_100[h][f"eta_{tag}_w"] for h in ids], dtype=np.float64)
            pk_rel = np.array([pm_100[h][f"peak_rel_diff_{tag}_w"] for h in ids], dtype=np.float64)
            pk_abs = np.array([pm_100[h][f"peak_abs_rel_diff_{tag}_w"] for h in ids], dtype=np.float64)

        err_vs_truth = dl_v - dl_truth
        return {
            "eta_mean": round(float(eta_v.mean()), 6),
            "dl_mean": round(float(dl_v.mean()), 6),
            "dl_median": round(float(np.median(dl_v)), 6),
            "dl_p80": round(float(np.quantile(dl_v, 0.80)), 6),
            "dl_max": round(float(dl_v.max()), 6),
            "dl_sum": round(float(dl_v.sum()), 6),
            "peak_rel_diff_mean": round(float(pk_rel.mean()), 6),
            "peak_rel_diff_median": round(float(np.median(pk_rel)), 6),
            "peak_abs_rel_diff_mean": round(float(pk_abs.mean()), 6),
            "peak_abs_rel_diff_median": round(float(np.median(pk_abs)), 6),
            "err_vs_truth_bias": round(float(err_vs_truth.mean()), 6),
            "err_vs_truth_mae": round(float(np.abs(err_vs_truth).mean()), 6),
            "err_vs_truth_rmse": round(float(np.sqrt(np.mean(err_vs_truth ** 2))), 6),
            "err_vs_truth_max_abs": round(float(np.abs(err_vs_truth).max()), 6),
            "spearman_vs_truth_dl": round(_safe_spearman(dl_v, dl_truth), 5),
        }

    surfaces = {
        "ideal": _summarize_surface("ideal"),
        "truth": _summarize_surface("truth"),
        "prior_mean": _summarize_surface("pm"),
        "map300_k10": _summarize_surface("map300_k10"),
        "e1_a1": None,  # Reserved per §7-4 until Open #6 completes
        "e1_a2": None,  # Reserved per §7-4 until Open #6 completes
    }

    # R8 tilt vs detilt decomposition summary (§7-3, x1.00 only)
    tilt_pos = np.maximum(dl_tilt, 0.0)
    detilt_pos = np.maximum(dl_detilt, 0.0)
    is_tilt_dom = dl_tilt > dl_detilt
    k20 = max(1, int(round(0.20 * n)))
    top20_idx = np.argsort(-dl_truth, kind="mergesort")[:k20]
    top20_mask = np.zeros(n, dtype=bool)
    top20_mask[top20_idx] = True

    n_tilt_all = int(is_tilt_dom.sum())
    n_detilt_all = int((~is_tilt_dom).sum())
    n_tilt_top20 = int((is_tilt_dom & top20_mask).sum())
    n_detilt_top20 = int(((~is_tilt_dom) & top20_mask).sum())

    r8_decomp = {
        "sum_dl_truth": round(float(dl_truth.sum()), 6),
        "sum_dl_tilt": round(float(dl_tilt.sum()), 6),
        "sum_dl_detilt": round(float(dl_detilt.sum()), 6),
        "sum_dl_tilt_pos": round(float(tilt_pos.sum()), 6),
        "sum_dl_detilt_pos": round(float(detilt_pos.sum()), 6),
        "sum_components_to_truth_ratio": round(
            float((dl_tilt.sum() + dl_detilt.sum()) / max(abs(dl_truth.sum()), 1e-12)), 4
        ),
        "non_additivity_note": "dl_tilt + dl_detilt is generally < dl_truth; binary class only indicates larger standalone component (§7-3).",
        "all_mirrors": {
            "n_tilt_dom": n_tilt_all,
            "n_detilt_dom": n_detilt_all,
            "tilt_dom_ids": [ids[i] for i in range(n) if is_tilt_dom[i]],
            "tilt_dom_loss_sum": round(float(dl_truth[is_tilt_dom].sum()), 6),
            "detilt_dom_loss_sum": round(float(dl_truth[~is_tilt_dom].sum()), 6),
            "empty_class_triggered_tilt": n_tilt_all < EMPTY_CLASS_MIN_N,
            "empty_class_triggered_detilt": n_detilt_all < EMPTY_CLASS_MIN_N,
        },
        "top20_truth_loss": {
            "k20": k20,
            "n_tilt_dom": n_tilt_top20,
            "n_detilt_dom": n_detilt_top20,
            "tilt_dom_ids": [ids[i] for i in range(n) if is_tilt_dom[i] and top20_mask[i]],
            "empty_class_triggered_tilt": n_tilt_top20 < EMPTY_CLASS_MIN_N,
            "empty_class_triggered_detilt": n_detilt_top20 < EMPTY_CLASS_MIN_N,
        },
    }

    return {
        "n_mirrors": n,
        "surfaces": surfaces,
        "r8_decomposition": r8_decomp,
    }


def _compute_id_random_spatial_knn5(
    target_ids: list[str],
    pm_100: dict[str, dict[str, Any]],
    train_losses_path: Path = DEFAULT_EXPL_7A_JSON,
    k_neighbors: int = 5,
) -> dict[str, Any] | None:
    """§7-6 item 4: ID-Random only spatial kNN baseline using Train mirrors' truth losses."""
    if not train_losses_path.exists():
        return None
    ref = json.loads(train_losses_path.read_text())
    tr_ids = list(ref["meta"]["per_split_ids"]["id_random"])
    ref_pm = ref["by_scale"]["1.00"]["per_mirror"]
    # Exclude target mirror itself if running in dry_run_train mode (leave-one-out safe)
    tr_pos = np.array([[ref_pm[h]["east_m"], ref_pm[h]["north_m"]] for h in tr_ids], dtype=np.float64)
    tr_dl = np.array([ref_pm[h]["dl_truth_w"] for h in tr_ids], dtype=np.float64)

    scores = np.zeros(len(target_ids), dtype=np.float64)
    for i, hid in enumerate(target_ids):
        p = np.array([pm_100[hid]["east_m"], pm_100[hid]["north_m"]], dtype=np.float64)
        dists = np.linalg.norm(tr_pos - p[None, :], axis=1)
        # Never use self as neighbor
        for j, th in enumerate(tr_ids):
            if th == hid:
                dists[j] = float("inf")
        nn = np.argsort(dists)[:k_neighbors]
        scores[i] = float(tr_dl[nn].mean())
    return {
        "k_neighbors": k_neighbors,
        "neighbor_pool": "id_random_never_val_train_126 (7a_train_losses.json)",
        "scores": scores,
    }


def _s2_binary_class_summary(
    ids: list[str],
    dl_truth: np.ndarray,
    dl_tilt: np.ndarray,
    dl_detilt: np.ndarray,
    score_s: np.ndarray,
    score_g: np.ndarray,
    budget_frac: float = 0.20,
) -> dict[str, Any]:
    """Descriptive binary defect-type recall among top-20% truth-loss mirrors with §7-3 empty-class clause."""
    n = len(ids)
    k20 = max(1, int(round(budget_frac * n)))
    top20_truth = np.zeros(n, dtype=bool)
    top20_truth[np.argsort(-dl_truth, kind="mergesort")[:k20]] = True
    picked_s = _top_k_mask(score_s, budget_frac)
    picked_g = _top_k_mask(score_g, budget_frac)

    is_tilt = dl_tilt > dl_detilt
    out: dict[str, Any] = {}
    for cls_name, cls_mask in (("tilt_dom_in_top20", top20_truth & is_tilt), ("detilt_dom_in_top20", top20_truth & (~is_tilt))):
        idxs = [i for i in range(n) if cls_mask[i]]
        cnt = len(idxs)
        n_hit_s = int((cls_mask & picked_s).sum())
        n_hit_g = int((cls_mask & picked_g).sum())
        details = [
            {
                "heliostat_id": ids[i],
                "dl_truth_w": round(float(dl_truth[i]), 6),
                "dl_tilt_w": round(float(dl_tilt[i]), 6),
                "dl_detilt_w": round(float(dl_detilt[i]), 6),
                "picked_by_S": bool(picked_s[i]),
                "picked_by_G": bool(picked_g[i]),
            }
            for i in idxs
        ]
        empty_clause = cnt < EMPTY_CLASS_MIN_N
        out[cls_name] = {
            "count": cnt,
            "empty_class_clause_triggered": empty_clause,
            "n_picked_by_S": n_hit_s,
            "n_picked_by_G": n_hit_g,
            # Strictly suppress ratios when count < 3 per §7-3 empty-class clause
            "recall_S": None if empty_clause else round(n_hit_s / float(cnt), 4),
            "recall_G": None if empty_clause else round(n_hit_g / float(cnt), 4),
            "mirrors": details,
        }
    return out


def analyze_7b_split(
    split_name: str,
    split_data: dict[str, Any],
    prereg_params: dict[str, float],
    auroc_threshold: float,
    *,
    n_boot: int = 10000,
    seed: int = 42,
    train_losses_path: Path = DEFAULT_EXPL_7A_JSON,
) -> dict[str, Any]:
    """Run primary 7b verdict and ALL §7-7 secondary analyses for a single split."""
    ids = list(split_data["mirror_ids"])
    n = len(ids)
    pm_100 = split_data["receiver_7a"]["by_scale"]["1.00"]["per_mirror"]
    f7b = split_data["features_7b"]["per_mirror"]
    assert set(ids) == set(pm_100.keys()) == set(f7b.keys())

    # Extract arrays aligned with ids
    dl_truth = np.array([pm_100[h]["dl_truth_w"] for h in ids], dtype=np.float64)
    dl_truth_u = np.array([pm_100[h]["dl_truth_u"] for h in ids], dtype=np.float64)
    dl_tilt = np.array([pm_100[h]["dl_tilt_w"] for h in ids], dtype=np.float64)
    dl_detilt = np.array([pm_100[h]["dl_detilt_w"] for h in ids], dtype=np.float64)
    g_vec = np.array([pm_100[h]["one_minus_eta_pm_w"] for h in ids], dtype=np.float64)
    g_u_vec = np.array([pm_100[h]["one_minus_eta_pm_u"] for h in ids], dtype=np.float64)
    r_m = np.array([pm_100[h]["r_m"] for h in ids], dtype=np.float64)
    f1_ex = np.array([f7b[h]["f1_excess_pm_m"] for h in ids], dtype=np.float64)

    # Primary frozen score S = z(G) + w * z(F1_excess_pm) using strictly preregistered params
    w = float(prereg_params["w"])
    g_mu = float(prereg_params["g_mean"])
    g_sd = float(prereg_params["g_std"])
    f1_mu = float(prereg_params["f1_excess_pm_mean"])
    f1_sd = float(prereg_params["f1_excess_pm_std"])
    z_g = (g_vec - g_mu) / g_sd
    z_f1 = (f1_ex - f1_mu) / f1_sd
    s_vec = compute_main_score(g_vec, f1_ex, g_mu, g_sd, f1_mu, f1_sd, w)
    assert np.allclose(s_vec, z_g + w * z_f1, atol=1e-12)

    # 1. Primary endpoint: D = CLR@20(S) - CLR@20(G) with BCa 10000
    primary_bca = paired_bca_bootstrap_clr_diff(
        dl_truth, s_vec, g_vec, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
    )
    rand_clr20 = _random_clr_expected(dl_truth, 0.20)
    rank_s = _rank_desc(s_vec)
    rank_g = _rank_desc(g_vec)
    rank_truth = _rank_desc(dl_truth)
    picked_s20 = _top_k_mask(s_vec, 0.20)
    picked_g20 = _top_k_mask(g_vec, 0.20)

    per_mirror_scores = {
        h: {
            "r_m": round(float(r_m[i]), 3),
            "east_m": round(float(pm_100[h]["east_m"]), 3),
            "dl_truth_w": round(float(dl_truth[i]), 6),
            "G_one_minus_eta_pm_w": round(float(g_vec[i]), 6),
            "F1_excess_pm_m": round(float(f1_ex[i]), 6),
            "z_G": round(float(z_g[i]), 6),
            "z_F1_excess_pm": round(float(z_f1[i]), 6),
            "S_primary": round(float(s_vec[i]), 6),
            "rank_S": float(rank_s[i]),
            "rank_G": float(rank_g[i]),
            "rank_truth": float(rank_truth[i]),
            "picked_top20_S": bool(picked_s20[i]),
            "picked_top20_G": bool(picked_g20[i]),
        }
        for i, h in enumerate(ids)
    }

    primary_out = {
        "n_mirrors": n,
        "k20": max(1, int(round(0.20 * n))),
        "prereg_params_used": prereg_params,
        "delta_clr_min": DELTA_CLR_MIN,
        "n_boot": n_boot,
        "random_clr20_expected": round(rand_clr20, 5),
        "spearman_S_vs_truth": round(_safe_spearman(s_vec, dl_truth), 5),
        "spearman_G_vs_truth": round(_safe_spearman(g_vec, dl_truth), 5),
        "bca_S_vs_G": primary_bca,
        "per_mirror": per_mirror_scores,
    }

    # 2. Secondary analyses (all items in §7-7)
    # 2a) S vs r_m paired BCa
    s_vs_rm = paired_bca_bootstrap_clr_diff(
        dl_truth, s_vec, r_m, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
    )
    g_vs_rm = paired_bca_bootstrap_clr_diff(
        dl_truth, g_vec, r_m, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
    )

    # 2b) CLR@10 / 20 / 30 across all scores & baselines
    all_scores: dict[str, np.ndarray] = {
        "S_primary": s_vec,
        "G_zero_photo": g_vec,
        "r_m_distance": r_m,
        "one_minus_eta_ideal": np.array([pm_100[h]["one_minus_eta_ideal_w"] for h in ids], dtype=np.float64),
        "F1_raw_m": np.array([f7b[h]["f1_raw_m"] for h in ids], dtype=np.float64),
        "F1_pm_m": np.array([f7b[h]["f1_pm_m"] for h in ids], dtype=np.float64),
        "F1_excess_pm_m": f1_ex,
        "F1_major_m": np.array([f7b[h]["f1_major_m"] for h in ids], dtype=np.float64),
        "F2_skew_real": np.array([f7b[h]["f2_skew_real"] for h in ids], dtype=np.float64),
        "F3_kl_pm": np.array([f7b[h]["f3_kl_pm"] for h in ids], dtype=np.float64),
        "F3_l1_pm": np.array([f7b[h]["f3_l1_pm"] for h in ids], dtype=np.float64),
        "F4_tilt_rms_mrad": np.array([f7b[h]["f4_tilt_rms_mrad"] for h in ids], dtype=np.float64),
        "F4_disp_m": np.array([f7b[h]["f4_disp_m"] for h in ids], dtype=np.float64),
    }
    knn_info: dict[str, Any] | None = None
    if split_name == "id_random":
        knn_res = _compute_id_random_spatial_knn5(ids, pm_100, train_losses_path=train_losses_path, k_neighbors=5)
        if knn_res is not None:
            all_scores["baseline_spatial_knn5"] = knn_res["scores"]
            knn_info = {"k_neighbors": knn_res["k_neighbors"], "neighbor_pool": knn_res["neighbor_pool"]}

    budgets_out: dict[str, Any] = {
        "random_expected": {
            "clr10": round(_random_clr_expected(dl_truth, 0.10), 5),
            "clr20": round(_random_clr_expected(dl_truth, 0.20), 5),
            "clr30": round(_random_clr_expected(dl_truth, 0.30), 5),
        },
        "spatial_knn_meta": knn_info,
        "by_score": {},
    }
    for sname, sarr in all_scores.items():
        budgets_out["by_score"][sname] = {
            "clr10": round(float(clr_at_budget(dl_truth, sarr, 0.10)), 5),
            "clr20": round(float(clr_at_budget(dl_truth, sarr, 0.20)), 5),
            "clr30": round(float(clr_at_budget(dl_truth, sarr, 0.30)), 5),
            "spearman_r": round(_safe_spearman(sarr, dl_truth), 5),
        }
    budgets_out["bca_S_vs_G_clr10"] = paired_bca_bootstrap_clr_diff(
        dl_truth, s_vec, g_vec, budget_frac=0.10, n_boot=n_boot, alpha=0.05, seed=seed
    )
    budgets_out["bca_S_vs_G_clr30"] = paired_bca_bootstrap_clr_diff(
        dl_truth, s_vec, g_vec, budget_frac=0.30, n_boot=n_boot, alpha=0.05, seed=seed
    )

    # 2c) AUROC & DeLong test with frozen never-Val Train p80 threshold (§7-7)
    y_repair = (dl_truth >= auroc_threshold).astype(int)
    delong_s_vs_rm = delong_paired_test(y_repair, s_vec, r_m)
    delong_s_vs_g = delong_paired_test(y_repair, s_vec, g_vec)
    delong_g_vs_rm = delong_paired_test(y_repair, g_vec, r_m)
    auc_f1_raw, _, _ = _delong_placements(y_repair, all_scores["F1_raw_m"])
    auroc_out = {
        "threshold_dl_truth_w": auroc_threshold,
        "threshold_pct_intercept_loss": round(auroc_threshold * 100.0, 4),
        "n_pos": int(y_repair.sum()),
        "n_neg": int((1 - y_repair).sum()),
        "auroc_S": delong_s_vs_rm["auc_a"],
        "auroc_r_m": delong_s_vs_rm["auc_b"],
        "auroc_G": delong_s_vs_g["auc_b"],
        "auroc_F1_raw_m": round(auc_f1_raw, 5) if math.isfinite(auc_f1_raw) else float("nan"),
        "delong_S_vs_r_m_prereg": delong_s_vs_rm,
        "delong_S_vs_G_descriptive": delong_s_vs_g,
        "delong_G_vs_r_m_descriptive": delong_g_vs_rm,
    }

    # 2d) S2 blind-spot analysis: continuous recovery ratios (primary) + empty-class-guarded binary (descriptive)
    s2_cont = compute_s2_continuous(
        dl_tilt, dl_detilt, {"S_primary": s_vec, "G_zero_photo": g_vec, "r_m_distance": r_m}, budget_frac=0.20
    )
    s2_bin = _s2_binary_class_summary(ids, dl_truth, dl_tilt, dl_detilt, s_vec, g_vec, budget_frac=0.20)
    s2_out = {
        "continuous_primary": s2_cont,
        "binary_descriptive": s2_bin,
    }

    # 2e) K = 1, 2, 5, 10 screening curve (reports BOTH Choice #1 aggregation modes!)
    k_curve_out: dict[str, Any] = {
        "10": {
            "n_draws": 1,
            "draw_clr_mean_vs_G": primary_bca,
            "mirror_score_mean_vs_G": primary_bca,
            "draw_clr_mean_vs_r_m": s_vs_rm,
        }
    }
    for k_str in ("1", "2", "5"):
        f1_draws = np.array([f7b[h]["by_k_draws"][k_str]["f1_excess_pm_m"] for h in ids], dtype=np.float64).T  # [5, n]
        s_draws = np.stack(
            [compute_main_score(g_vec, f1_draws[d], g_mu, g_sd, f1_mu, f1_sd, w) for d in range(f1_draws.shape[0])],
            axis=0,
        )  # [5, n]
        s_mirror_avg = s_draws.mean(axis=0)  # [n]
        k_curve_out[k_str] = {
            "n_draws": int(s_draws.shape[0]),
            # Option 1A: average CLR@20 across the 5 draws (and bootstrap mirror indices jointly across 5 draws)
            "draw_clr_mean_vs_G": paired_bca_bootstrap_multidraw_clr_diff(
                dl_truth, s_draws, g_vec, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
            ),
            "draw_clr_mean_vs_r_m": paired_bca_bootstrap_multidraw_clr_diff(
                dl_truth, s_draws, r_m, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
            ),
            # Option 1B: average each mirror's score across the 5 draws first, then compute single CLR@20 & BCa
            "mirror_score_mean_vs_G": paired_bca_bootstrap_clr_diff(
                dl_truth, s_mirror_avg, g_vec, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
            ),
            "mirror_score_mean_vs_r_m": paired_bca_bootstrap_clr_diff(
                dl_truth, s_mirror_avg, r_m, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
            ),
        }

    # 2f) Peak flux deviation as loss quantity (§7-7; reports both abs_rel_diff and positive peak drop for Choice #4)
    pk_abs_loss = np.array([pm_100[h]["peak_abs_rel_diff_truth_w"] for h in ids], dtype=np.float64)
    pk_drop_pos = np.maximum(np.array([pm_100[h]["peak_drop_rel_truth_w"] for h in ids], dtype=np.float64), 0.0)
    peak_loss_out = {
        "abs_rel_diff_w": {
            "clr20_S": round(float(clr_at_budget(pk_abs_loss, s_vec, 0.20)), 5),
            "clr20_G": round(float(clr_at_budget(pk_abs_loss, g_vec, 0.20)), 5),
            "clr20_r_m": round(float(clr_at_budget(pk_abs_loss, r_m, 0.20)), 5),
            "clr20_F1_raw_m": round(float(clr_at_budget(pk_abs_loss, all_scores["F1_raw_m"], 0.20)), 5),
            "bca_S_vs_G": paired_bca_bootstrap_clr_diff(
                pk_abs_loss, s_vec, g_vec, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
            ),
        },
        "peak_drop_rel_pos_w": {
            "clr20_S": round(float(clr_at_budget(pk_drop_pos, s_vec, 0.20)), 5),
            "clr20_G": round(float(clr_at_budget(pk_drop_pos, g_vec, 0.20)), 5),
            "clr20_r_m": round(float(clr_at_budget(pk_drop_pos, r_m, 0.20)), 5),
            "bca_S_vs_G": paired_bca_bootstrap_clr_diff(
                pk_drop_pos, s_vec, g_vec, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
            ),
        },
    }

    # 2g) Three registered sensitivities (+ optional Buie sunshape)
    sens_out: dict[str, Any] = {}
    # (i) Receiver aperture x0.75 & x1.25
    aperture_sens: dict[str, Any] = {}
    for s_key in ("0.75", "1.25"):
        if s_key not in split_data["receiver_7a"]["by_scale"]:
            continue
        pm_s = split_data["receiver_7a"]["by_scale"][s_key]["per_mirror"]
        dl_s = np.array([pm_s[h]["dl_truth_w"] for h in ids], dtype=np.float64)
        g_s = np.array([pm_s[h]["one_minus_eta_pm_w"] for h in ids], dtype=np.float64)
        aperture_sens[s_key] = {
            "mean_dl_truth_w": round(float(dl_s.mean()), 6),
            "clr20_S_frozen": round(float(clr_at_budget(dl_s, s_vec, 0.20)), 5),
            "clr20_G_frozen_x100": round(float(clr_at_budget(dl_s, g_vec, 0.20)), 5),
            "clr20_G_matched_scale": round(float(clr_at_budget(dl_s, g_s, 0.20)), 5),
            "clr20_r_m": round(float(clr_at_budget(dl_s, r_m, 0.20)), 5),
            "bca_S_frozen_vs_G_frozen": paired_bca_bootstrap_clr_diff(
                dl_s, s_vec, g_vec, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
            ),
            "bca_S_frozen_vs_G_matched_scale": paired_bca_bootstrap_clr_diff(
                dl_s, s_vec, g_s, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
            ),
        }
    sens_out["aperture_scale"] = aperture_sens

    # (ii) Unweighted annual average
    sens_out["unweighted_solar_grid"] = {
        "mean_dl_truth_u": round(float(dl_truth_u.mean()), 6),
        "clr20_S_frozen": round(float(clr_at_budget(dl_truth_u, s_vec, 0.20)), 5),
        "clr20_G_frozen_weighted": round(float(clr_at_budget(dl_truth_u, g_vec, 0.20)), 5),
        "clr20_G_unweighted": round(float(clr_at_budget(dl_truth_u, g_u_vec, 0.20)), 5),
        "clr20_r_m": round(float(clr_at_budget(dl_truth_u, r_m, 0.20)), 5),
        "bca_S_frozen_vs_G_frozen": paired_bca_bootstrap_clr_diff(
            dl_truth_u, s_vec, g_vec, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
        ),
        "bca_S_frozen_vs_G_unweighted": paired_bca_bootstrap_clr_diff(
            dl_truth_u, s_vec, g_u_vec, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
        ),
    }

    # (iii) R10 raw deflectometry points sensitivity (if computed)
    r10_raw = split_data["receiver_7a"].get("r10_raw_defl")
    if r10_raw is not None:
        r10_pm = r10_raw["per_mirror"]
        dl_r10 = np.array([r10_pm[h]["dl_raw_defl_w"] for h in ids], dtype=np.float64)
        diff_r10 = dl_r10 - dl_truth
        sens_out["r10_raw_deflectometry"] = {
            "method": r10_raw["method"],
            "mean_dl_raw_defl_w": round(float(dl_r10.mean()), 6),
            "mean_dl_nurbs_truth_w": round(float(dl_truth.mean()), 6),
            "diff_raw_minus_nurbs_mean": round(float(diff_r10.mean()), 6),
            "diff_raw_minus_nurbs_mae": round(float(np.abs(diff_r10).mean()), 6),
            "diff_raw_minus_nurbs_max_abs": round(float(np.abs(diff_r10).max()), 6),
            "spearman_raw_vs_nurbs": round(_safe_spearman(dl_r10, dl_truth), 5),
            "clr20_S": round(float(clr_at_budget(dl_r10, s_vec, 0.20)), 5),
            "clr20_G": round(float(clr_at_budget(dl_r10, g_vec, 0.20)), 5),
            "clr20_r_m": round(float(clr_at_budget(dl_r10, r_m, 0.20)), 5),
            "bca_S_vs_G": paired_bca_bootstrap_clr_diff(
                dl_r10, s_vec, g_vec, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
            ),
        }
    else:
        sens_out["r10_raw_deflectometry"] = None

    # (iv) Optional Buie sunshape sensitivity
    buie_raw = split_data["receiver_7a"].get("buie_sensitivity")
    if buie_raw:
        buie_sens: dict[str, Any] = {}
        for b_tag, b_entry in buie_raw.items():
            b_pm = b_entry["per_mirror"]
            dl_b = np.array([b_pm[h]["dl_truth_w"] for h in ids], dtype=np.float64)
            g_b = np.array([b_pm[h]["one_minus_eta_pm_w"] for h in ids], dtype=np.float64)
            buie_sens[b_tag] = {
                "sun_params": b_entry["sun_params"],
                "mean_dl_truth_w": round(float(dl_b.mean()), 6),
                "clr20_S_frozen": round(float(clr_at_budget(dl_b, s_vec, 0.20)), 5),
                "clr20_G_frozen": round(float(clr_at_budget(dl_b, g_vec, 0.20)), 5),
                "clr20_G_buie": round(float(clr_at_budget(dl_b, g_b, 0.20)), 5),
                "bca_S_frozen_vs_G_frozen": paired_bca_bootstrap_clr_diff(
                    dl_b, s_vec, g_vec, budget_frac=0.20, n_boot=n_boot, alpha=0.05, seed=seed
                ),
            }
        sens_out["buie_sunshape"] = buie_sens
    else:
        sens_out["buie_sunshape"] = None

    return {
        "primary": primary_out,
        "secondary": {
            "S_vs_r_m_clr20": s_vs_rm,
            "G_vs_r_m_clr20": g_vs_rm,
            "budgets_clr10_20_30": budgets_out,
            "auroc_delong": auroc_out,
            "s2_blind_spot": s2_out,
            "k_curve": k_curve_out,
            "peak_flux_loss": peak_loss_out,
            "sensitivities": sens_out,
        },
    }


def check_dryrun_parity_against_exploration(
    raw_data: dict[str, Any],
    *,
    expl_7a_path: Path = DEFAULT_EXPL_7A_JSON,
    expl_pm_path: Path = DEFAULT_EXPL_PM_JSON,
    expl_7b_path: Path = DEFAULT_EXPL_7B_JSON,
) -> dict[str, Any]:
    """Compare Stage-1 dry-run never-Val Train outputs mirror-by-mirror against results/open7_exploration/."""
    assert raw_data["meta"]["mode"] == "dry_run_train", "Parity check only applies to dry_run_train mode"
    ref_7a = json.loads(expl_7a_path.read_text())
    ref_pm = json.loads(expl_pm_path.read_text())
    ref_7b = json.loads(expl_7b_path.read_text())

    parity: dict[str, Any] = {}
    for s, sdata in raw_data["splits"].items():
        ids = sdata["mirror_ids"]
        cur_100 = sdata["receiver_7a"]["by_scale"]["1.00"]["per_mirror"]
        ref_100 = ref_7a["by_scale"]["1.00"]["per_mirror"]
        ref_pm_100 = ref_pm["splits"][s]["by_scale"]["1.00"]["per_mirror"]
        cur_f7b = sdata["features_7b"]["per_mirror"]
        ref_f7b = ref_7b["splits"][s]["per_mirror"]

        def _max_diff(cur_d: dict[str, Any], ref_d: dict[str, Any], key: str) -> dict[str, Any]:
            diffs = [(abs(float(cur_d[h][key]) - float(ref_d[h][key])), h) for h in ids]
            arr = np.array([d for d, _ in diffs], dtype=np.float64)
            mx, worst = max(diffs, key=lambda x: x[0])
            return {
                "max_abs_diff": round(float(mx), 6),
                "mean_abs_diff": round(float(arr.mean()), 6),
                "worst_mirror": worst,
            }

        sp_par: dict[str, Any] = {
            "n_mirrors": len(ids),
            "prior_mean_mode": sdata["prior_mean_mode"],
            "7a_scale_1.00_vs_X3": {
                "eta_ideal_w": _max_diff(cur_100, ref_100, "eta_ideal_w"),
                "eta_truth_w": _max_diff(cur_100, ref_100, "eta_truth_w"),
                "dl_truth_w": _max_diff(cur_100, ref_100, "dl_truth_w"),
                "dl_tilt_w": _max_diff(cur_100, ref_100, "dl_tilt_w"),
                "dl_detilt_w": _max_diff(cur_100, ref_100, "dl_detilt_w"),
                "peak_abs_rel_diff_truth_w": {
                    "max_abs_diff": round(
                        float(max(abs(cur_100[h]["peak_abs_rel_diff_truth_w"] - ref_100[h]["peak_abs_rel_diff_w"]) for h in ids)),
                        6,
                    ),
                },
            },
            "7a_prior_mean_vs_X8a": {
                "eta_pm_w": _max_diff(cur_100, ref_pm_100, "eta_pm_w"),
                "one_minus_eta_pm_w": _max_diff(cur_100, ref_pm_100, "one_minus_eta_pm_w"),
                "dl_pm_w": _max_diff(cur_100, ref_pm_100, "dl_pm_w"),
            },
            "7b_features_vs_X4": {
                "frame_ids_exact_match": all(cur_f7b[h]["frame_ids_k10"] == ref_f7b[h]["frame_ids"] for h in ids),
                "f1_raw_m": _max_diff(cur_f7b, ref_f7b, "f1_raw_m"),
                "f1_pm_m": _max_diff(cur_f7b, ref_f7b, "f1_pm_m"),
                "f1_excess_pm_m": _max_diff(cur_f7b, ref_f7b, "f1_excess_pm_m"),
                "f2_skew_real": _max_diff(cur_f7b, ref_f7b, "f2_skew_real"),
                "f3_kl_pm": _max_diff(cur_f7b, ref_f7b, "f3_kl_pm"),
                "f4_tilt_rms_mrad": _max_diff(cur_f7b, ref_f7b, "f4_tilt_rms_mrad"),
            },
        }
        parity[s] = sp_par
    return parity


def analyze_open7_file(
    raw_path: Path,
    *,
    n_boot: int = 10000,
    seed: int = 42,
    main_score_json: Path = DEFAULT_MAIN_SCORE_JSON,
    train_cv_json: Path = DEFAULT_TRAIN_CV_JSON,
    train_losses_path: Path = DEFAULT_EXPL_7A_JSON,
    check_dryrun_parity: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prereg_verified = verify_prereg_params_consistency(main_score_json, train_cv_json)
    raw = json.loads(raw_path.read_text())
    mode = raw["meta"]["mode"]

    splits_7a: dict[str, Any] = {}
    splits_7b: dict[str, Any] = {}
    verdicts_map: dict[str, str] = {}
    unique_mirrors: set[str] = set()
    total_evals = 0

    for s in SPLITS:
        if s not in raw["splits"]:
            continue
        sdata = raw["splits"][s]
        unique_mirrors |= set(sdata["mirror_ids"])
        total_evals += len(sdata["mirror_ids"])
        splits_7a[s] = analyze_7a_split(sdata)
        splits_7b[s] = analyze_7b_split(
            s,
            sdata,
            PREREG_MAIN_SCORE_PARAMS[s],
            PREREG_AUROC_P80_THRESHOLDS[s],
            n_boot=n_boot,
            seed=seed,
            train_losses_path=train_losses_path,
        )
        verdicts_map[s] = splits_7b[s]["primary"]["bca_S_vs_G"]["verdict"]

    overall_v = intersection_union_verdict(verdicts_map)
    parity_out = check_dryrun_parity_against_exploration(raw) if (check_dryrun_parity and mode == "dry_run_train") else None

    return {
        "meta": {
            "mode": mode,
            "raw_input_path": str(raw_path),
            "n_boot": n_boot,
            "seed": seed,
            "delta_clr_min": DELTA_CLR_MIN,
            "empty_class_min_n": EMPTY_CLASS_MIN_N,
            "total_mirror_split_evaluations": total_evals,
            "n_unique_mirrors": len(unique_mirrors),
            "independence_note": (
                "Splits share overlapping mirrors; never pool evaluations across splits as independent samples (§7-7)."
            ),
            "prereg_params_verified": prereg_verified,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "overall_7b_verdict": overall_v,
        "per_split_7b_verdict": verdicts_map,
        "part_7a": splits_7a,
        "part_7b": splits_7b,
        "stage1_dryrun_parity": parity_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Open #7 Val statistical analysis & verdict")
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("results/open7_val/stage1_dryrun/open7_dryrun_raw.json"),
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-dryrun-parity", action="store_true")
    args = parser.parse_args()

    res = analyze_open7_file(
        args.raw,
        n_boot=args.n_boot,
        seed=args.seed,
        check_dryrun_parity=args.check_dryrun_parity,
    )
    mode = res["meta"]["mode"]
    default_out = (
        Path("results/open7_val/open7_val_verdict.json")
        if mode == "val"
        else Path("results/open7_val/stage1_dryrun/open7_dryrun_verdict.json")
    )
    out_p = args.out or default_out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))

    print(f"=== Open #7 Analysis [{mode}] OVERALL 7b = {res['overall_7b_verdict']} ({res['per_split_7b_verdict']}) ===")
    for s, b in res["part_7b"].items():
        p = b["primary"]["bca_S_vs_G"]
        sr = b["secondary"]["S_vs_r_m_clr20"]
        au = b["secondary"]["auroc_delong"]
        print(
            f"  [{s:10s}] CLR@20 S={p['clr_score']:.4f} vs G={p['clr_baseline']:.4f} "
            f"D={p['d_obs']:+.4f} [{p['ci_low']:+.4f}, {p['ci_high']:+.4f}] -> {p['verdict']} | "
            f"vs r_m D={sr['d_obs']:+.4f} | AUROC S={au['auroc_S']} r_m={au['auroc_r_m']} G={au['auroc_G']}"
        )
    print(f"Saved {out_p} in {res['meta']['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
