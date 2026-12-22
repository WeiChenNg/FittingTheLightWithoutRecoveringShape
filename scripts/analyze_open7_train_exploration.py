"""Open #7 Train-only analysis (X5): defect-type rule, 5-fold cross-fitting (F1–F5), and Val-size power simulation.

Operates STRICTLY on results/open7_exploration/7a_train_losses.json and 7b_train_features.json
(138 never-Val Train mirrors; ZERO Val, ZERO Test, ZERO Pilot mirrors).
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SPLITS = ("id_random", "near_far", "east_west")
VAL_SIZES = {"id_random": 32, "near_far": 30, "east_west": 23}
DELTA_CLR_MIN = 0.10


def clr_at_budget(loss: np.ndarray, score: np.ndarray, budget_frac: float = 0.20) -> float:
    """Tie-safe Captured Loss Ratio at fixed mirror repair budget fraction."""
    loss = np.asarray(loss, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    n = len(loss)
    k = max(1, int(round(budget_frac * n)))
    oracle_sum = float(np.sort(loss)[::-1][:k].sum())
    if oracle_sum <= 1e-12:
        return float("nan")

    # Sort descending by score; average exact fractional weight across any ties straddling cutoff k
    order = np.argsort(-score, kind="mergesort")
    s_ord = score[order]
    l_ord = loss[order]
    cutoff = s_ord[k - 1]
    strictly_above = s_ord > cutoff
    tied_at_cut = s_ord == cutoff
    n_above = int(strictly_above.sum())
    rem = k - n_above
    captured = float(l_ord[strictly_above].sum())
    if rem > 0 and tied_at_cut.any():
        captured += float(l_ord[tied_at_cut].mean()) * rem
    return captured / oracle_sum


def clr_at_budget_batch(loss_mat: np.ndarray, score_mat: np.ndarray, budget_frac: float = 0.20) -> np.ndarray:
    """Vectorized CLR@budget across [B, n] bootstrap resamples (with tiny deterministic jitter break only on ties? No, exact)."""
    b, n = loss_mat.shape
    k = max(1, int(round(budget_frac * n)))
    # Oracle top-k sum per row
    oracle_sum = np.partition(loss_mat, n - k, axis=1)[:, n - k :].sum(axis=1)
    # Fast path when no score ties straddle cutoff; exact loop fallback for rare tie rows
    order = np.argsort(-score_mat, axis=1)
    rows = np.arange(b)[:, None]
    s_ord = score_mat[rows, order]
    l_ord = loss_mat[rows, order]
    captured = l_ord[:, :k].sum(axis=1)
    if k < n:
        has_tie = s_ord[:, k - 1] == s_ord[:, k]
        if np.any(has_tie):
            for bi in np.where(has_tie)[0]:
                cut = s_ord[bi, k - 1]
                above = s_ord[bi] > cut
                tied = s_ord[bi] == cut
                rem = k - int(above.sum())
                captured[bi] = l_ord[bi, above].sum() + l_ord[bi, tied].mean() * rem
    out = np.full(b, np.nan, dtype=np.float64)
    valid = oracle_sum > 1e-12
    out[valid] = captured[valid] / oracle_sum[valid]
    return out


def paired_bca_bootstrap_clr_diff(
    loss: np.ndarray,
    score: np.ndarray,
    baseline: np.ndarray,
    *,
    budget_frac: float = 0.20,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired mirror-level BCa bootstrap for D = CLR(score) - CLR(baseline) per draft §7."""
    loss = np.asarray(loss, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    n = len(loss)

    clr_s = clr_at_budget(loss, score, budget_frac)
    clr_b = clr_at_budget(loss, baseline, budget_frac)
    d_obs = clr_s - clr_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    l_b = loss[idx]
    d_boot = clr_at_budget_batch(l_b, score[idx], budget_frac) - clr_at_budget_batch(l_b, baseline[idx], budget_frac)
    d_boot = d_boot[np.isfinite(d_boot)]
    if len(d_boot) < 100 or not np.isfinite(d_obs):
        return {"d_obs": float(d_obs), "ci_low": float("nan"), "ci_high": float("nan"), "verdict": "C", "method": "degenerate"}

    # BCa bias-correction z0
    p_less = float(np.mean(d_boot < d_obs))
    p_less = min(max(p_less, 1.0 / (len(d_boot) + 1.0)), 1.0 - 1.0 / (len(d_boot) + 1.0))
    z0 = float(stats.norm.ppf(p_less))

    # Jackknife acceleration a
    jack = np.empty(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        jack[i] = clr_at_budget(loss[mask], score[mask], budget_frac) - clr_at_budget(loss[mask], baseline[mask], budget_frac)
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
    if ci_lo > DELTA_CLR_MIN:
        verdict = "A"
    elif ci_hi < DELTA_CLR_MIN:
        verdict = "B"
    else:
        verdict = "C"

    return {
        "clr_score": round(float(clr_s), 5),
        "clr_baseline": round(float(clr_b), 5),
        "d_obs": round(float(d_obs), 5),
        "ci_low": round(ci_lo, 5),
        "ci_high": round(ci_hi, 5),
        "ci_width": round(ci_hi - ci_lo, 5),
        "verdict": verdict,
    }


def _standardize_fit_apply(x_tr: np.ndarray, x_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = np.where(x_tr.std(axis=0, keepdims=True) > 1e-12, x_tr.std(axis=0, keepdims=True), 1.0)
    return (x_tr - mu) / sd, (x_te - mu) / sd


def _stratified_5fold_indices(loss: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratify by top-20% high-loss label + rank quantile so every fold has representative loss mirrors."""
    n = len(loss)
    y_bin = (loss >= np.quantile(loss, 0.80)).astype(int)
    if y_bin.sum() >= n_splits and (n - y_bin.sum()) >= n_splits:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(skf.split(np.arange(n), y_bin))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_splits)
    out = []
    for fi in range(n_splits):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(n_splits) if j != fi])
        out.append((tr, te))
    return out


def analyze_defect_types(losses_100: dict[str, dict[str, Any]], per_split_ids: dict[str, list[str]]) -> dict[str, Any]:
    """Summarize 7a loss distribution & tilt vs detilt defect decomposition on Train mirrors."""
    out: dict[str, Any] = {}
    for label, ids in [("all_138_union", sorted(losses_100.keys())), *[(s, per_split_ids[s]) for s in SPLITS]]:
        dl = np.array([losses_100[h]["dl_truth_w"] for h in ids], dtype=np.float64)
        dt = np.array([losses_100[h]["dl_tilt_w"] for h in ids], dtype=np.float64)
        dd = np.array([losses_100[h]["dl_detilt_w"] for h in ids], dtype=np.float64)
        p80 = float(np.quantile(dl, 0.80))
        top20 = dl >= p80
        pos_mask = dl >= 1e-4

        # Classification rule: tilt-dominated if dl_tilt_w > dl_detilt_w (equiv. dl_tilt_w / (dl_tilt_w + dl_detilt_w) > 0.5)
        tilt_dom_top20 = (dt[top20] > dd[top20])
        tilt_dom_pos = (dt[pos_mask] > dd[pos_mask]) if pos_mask.any() else np.array([], dtype=bool)
        tot_dl = float(dl.sum())
        tot_dt = float(dt.sum())
        tot_dd = float(dd.sum())
        # Loss share held by tilt-dominated vs detilt-dominated mirrors among dl >= 1e-4
        dl_in_tilt_dom = float(dl[pos_mask & (dt > dd)].sum())
        dl_in_detilt_dom = float(dl[pos_mask & (dt <= dd)].sum())

        out[label] = {
            "n_mirrors": len(ids),
            "n_dl_ge_1e4": int(pos_mask.sum()),
            "n_dl_ge_1e3": int((dl >= 1e-3).sum()),
            "n_dl_ge_1e2": int((dl >= 1e-2).sum()),
            "mean_dl": round(float(dl.mean()), 6),
            "median_dl": round(float(np.median(dl)), 6),
            "p80_dl": round(p80, 6),
            "p90_dl": round(float(np.quantile(dl, 0.90)), 6),
            "max_dl": round(float(dl.max()), 6),
            "sum_dl": round(tot_dl, 6),
            "sum_dl_tilt": round(tot_dt, 6),
            "sum_dl_detilt": round(tot_dd, 6),
            "tilt_to_sum_ratio": round(tot_dt / max(tot_dt + tot_dd, 1e-12), 4),
            "top20_n": int(top20.sum()),
            "top20_tilt_dominated_n": int(tilt_dom_top20.sum()),
            "top20_detilt_dominated_n": int((~tilt_dom_top20).sum()),
            "pos_tilt_dominated_n": int(tilt_dom_pos.sum()),
            "pos_detilt_dominated_n": int((~tilt_dom_pos).sum()),
            "loss_share_tilt_dom_mirrors": round(dl_in_tilt_dom / max(tot_dl, 1e-12), 4),
            "loss_share_detilt_dom_mirrors": round(dl_in_detilt_dom / max(tot_dl, 1e-12), 4),
        }
    return out


def run_split_cv_and_power(
    split_name: str,
    ids: list[str],
    losses_100: dict[str, dict[str, Any]],
    feats: dict[str, dict[str, Any]],
    *,
    n_folds: int = 5,
    n_sim: int = 400,
    n_boot_sim: int = 2000,
) -> dict[str, Any]:
    n = len(ids)
    loss = np.array([losses_100[h]["dl_truth_w"] for h in ids], dtype=np.float64)
    dl_tilt = np.array([losses_100[h]["dl_tilt_w"] for h in ids], dtype=np.float64)
    dl_detilt = np.array([losses_100[h]["dl_detilt_w"] for h in ids], dtype=np.float64)
    r_m = np.array([feats[h]["r_m"] for h in ids], dtype=np.float64)
    east_m = np.array([feats[h]["east_m"] for h in ids], dtype=np.float64)
    north_m = np.array([losses_100[h]["north_m"] for h in ids], dtype=np.float64)
    pos_xy = np.stack([east_m, north_m], axis=1)

    # Extract raw feature vectors
    raw_f = {
        "F1_raw_m": np.array([feats[h]["f1_raw_m"] for h in ids], dtype=np.float64),
        "F1_excess_pm_m": np.array([feats[h]["f1_excess_pm_m"] for h in ids], dtype=np.float64),
        "F1_ratio_pm": np.array([feats[h]["f1_ratio_pm"] for h in ids], dtype=np.float64),
        "F1_major_m": np.array([feats[h]["f1_major_m"] for h in ids], dtype=np.float64),
        "F1_excess_major_m": np.array([feats[h]["f1_excess_major_m"] for h in ids], dtype=np.float64),
        "F2_skew_real": np.array([feats[h]["f2_skew_real"] for h in ids], dtype=np.float64),
        "F2_skew_excess_pm": np.array([feats[h]["f2_skew_excess_pm"] for h in ids], dtype=np.float64),
        "F3_kl_pm": np.array([feats[h]["f3_kl_pm"] for h in ids], dtype=np.float64),
        "F3_l1_pm": np.array([feats[h]["f3_l1_pm"] for h in ids], dtype=np.float64),
        "F4_tilt_rms_mrad": np.array([feats[h]["f4_tilt_rms_mrad"] for h in ids], dtype=np.float64),
        "F4_disp_m": np.array([feats[h]["f4_disp_m"] for h in ids], dtype=np.float64),
        "F4_kl_drop": np.array([feats[h]["f4_kl_drop"] for h in ids], dtype=np.float64),
    }

    folds = _stratified_5fold_indices(loss, n_splits=n_folds, seed=42)

    # Out-of-fold score matrix for all candidates
    oof_scores: dict[str, np.ndarray] = {k: v.copy() for k, v in raw_f.items()}
    oof_scores["baseline_dist"] = r_m.copy()
    oof_scores["F1_resid_r"] = np.zeros(n, dtype=np.float64)
    oof_scores["F5_ridge_photo4"] = np.zeros(n, dtype=np.float64)
    oof_scores["F5_ridge_phys4"] = np.zeros(n, dtype=np.float64)
    oof_scores["F5_ridge_photo4_plus_r"] = np.zeros(n, dtype=np.float64)
    oof_scores["F5_logit_phys4_plus_r"] = np.zeros(n, dtype=np.float64)
    if split_name == "id_random":
        oof_scores["baseline_spatial_knn5"] = np.zeros(n, dtype=np.float64)

    # Feature matrices for F5 variants (strictly within F1-F4 +/- on-site r_m)
    x_photo4 = np.stack([raw_f["F1_excess_pm_m"], raw_f["F2_skew_real"], raw_f["F3_kl_pm"], raw_f["F4_tilt_rms_mrad"]], axis=1)
    x_phys4 = np.stack([raw_f["F1_raw_m"], raw_f["F2_skew_real"], raw_f["F3_kl_pm"], raw_f["F4_disp_m"]], axis=1)
    x_photo4_r = np.stack([raw_f["F1_excess_pm_m"], raw_f["F2_skew_real"], raw_f["F3_kl_pm"], raw_f["F4_tilt_rms_mrad"], r_m], axis=1)
    x_phys4_r = np.stack([raw_f["F1_raw_m"], raw_f["F2_skew_real"], raw_f["F3_kl_pm"], raw_f["F4_disp_m"], r_m], axis=1)

    fold_thresholds = []
    for tr, te in folds:
        # F1_resid_r: quadratic fit of F1_raw_m on r_m using training fold only
        coef = np.polyfit(r_m[tr], raw_f["F1_raw_m"][tr], deg=2)
        oof_scores["F1_resid_r"][te] = raw_f["F1_raw_m"][te] - np.polyval(coef, r_m[te])

        # F5_ridge_photo4
        xt, xv = _standardize_fit_apply(x_photo4[tr], x_photo4[te])
        oof_scores["F5_ridge_photo4"][te] = Ridge(alpha=10.0).fit(xt, loss[tr]).predict(xv)

        # F5_ridge_phys4
        xt, xv = _standardize_fit_apply(x_phys4[tr], x_phys4[te])
        oof_scores["F5_ridge_phys4"][te] = Ridge(alpha=10.0).fit(xt, loss[tr]).predict(xv)

        # F5_ridge_photo4_plus_r
        xt, xv = _standardize_fit_apply(x_photo4_r[tr], x_photo4_r[te])
        oof_scores["F5_ridge_photo4_plus_r"][te] = Ridge(alpha=10.0).fit(xt, loss[tr]).predict(xv)

        # F5_logit_phys4_plus_r predicting top-20% loss threshold fitted on training fold
        th = float(np.quantile(loss[tr], 0.80))
        fold_thresholds.append(th)
        y_tr = (loss[tr] >= th).astype(int)
        xt, xv = _standardize_fit_apply(x_phys4_r[tr], x_phys4_r[te])
        oof_scores["F5_logit_phys4_plus_r"][te] = LogisticRegression(C=0.5, max_iter=500).fit(xt, y_tr).predict_proba(xv)[:, 1]

        # Spatial kNN baseline on id_random (strictly using training-fold neighbors)
        if split_name == "id_random":
            dmat = np.linalg.norm(pos_xy[te][:, None, :] - pos_xy[tr][None, :, :], axis=-1)
            nn_idx = np.argsort(dmat, axis=1)[:, :5]
            oof_scores["baseline_spatial_knn5"][te] = loss[tr][nn_idx].mean(axis=1)

    # Fit full-split standardized Ridge weights (for logging draft §5 / §12)
    def _fit_ridge_coefs(x_mat: np.ndarray, names: list[str]) -> dict[str, float]:
        mu = x_mat.mean(axis=0)
        sd = np.where(x_mat.std(axis=0) > 1e-12, x_mat.std(axis=0), 1.0)
        xs = (x_mat - mu) / sd
        reg = Ridge(alpha=10.0).fit(xs, loss)
        return {nm: round(float(c), 6) for nm, c in zip(names, reg.coef_)}

    f5_coefs = {
        "F5_ridge_photo4": _fit_ridge_coefs(x_photo4, ["F1_excess_pm_m", "F2_skew_real", "F3_kl_pm", "F4_tilt_rms_mrad"]),
        "F5_ridge_phys4": _fit_ridge_coefs(x_phys4, ["F1_raw_m", "F2_skew_real", "F3_kl_pm", "F4_disp_m"]),
        "F5_ridge_photo4_plus_r": _fit_ridge_coefs(x_photo4_r, ["F1_excess_pm_m", "F2_skew_real", "F3_kl_pm", "F4_tilt_rms_mrad", "r_m"]),
    }

    # Evaluate every candidate score (pooled OOF + 5-fold mean + S2 tilt/detilt recall)
    y_top20_full = (loss >= np.quantile(loss, 0.80)).astype(int)
    k20 = max(1, int(round(0.20 * n)))
    oracle_top20 = np.argsort(-loss)[:k20]
    tilt_dom_mask = np.zeros(n, dtype=bool)
    detilt_dom_mask = np.zeros(n, dtype=bool)
    for idx_m in oracle_top20:
        if dl_tilt[idx_m] > dl_detilt[idx_m]:
            tilt_dom_mask[idx_m] = True
        else:
            detilt_dom_mask[idx_m] = True

    cand_results: dict[str, Any] = {}
    clr_dist_20 = clr_at_budget(loss, r_m, 0.20)
    rand_clr_20 = (float(loss.mean()) * k20) / max(float(np.sort(loss)[::-1][:k20].sum()), 1e-12)

    for cname, sc_vec in oof_scores.items():
        clr10 = clr_at_budget(loss, sc_vec, 0.10)
        clr20 = clr_at_budget(loss, sc_vec, 0.20)
        clr30 = clr_at_budget(loss, sc_vec, 0.30)
        fold_clrs = [clr_at_budget(loss[te], sc_vec[te], 0.20) for _, te in folds]
        fold_d = [clr_at_budget(loss[te], sc_vec[te], 0.20) - clr_at_budget(loss[te], r_m[te], 0.20) for _, te in folds]
        auroc = float(roc_auc_score(y_top20_full, sc_vec)) if len(np.unique(y_top20_full)) == 2 else float("nan")
        rho = float(stats.spearmanr(loss, sc_vec).statistic)
        boot = paired_bca_bootstrap_clr_diff(loss, sc_vec, r_m, budget_frac=0.20, n_boot=10000, seed=42)

        # S2 blind-spot recall among oracle top-20% mirrors
        picked = np.zeros(n, dtype=bool)
        picked[np.argsort(-sc_vec)[:k20]] = True
        rec_tilt = float((picked & tilt_dom_mask).sum() / max(int(tilt_dom_mask.sum()), 1))
        rec_detilt = float((picked & detilt_dom_mask).sum() / max(int(detilt_dom_mask.sum()), 1))

        cand_results[cname] = {
            "clr10": round(float(clr10), 5),
            "clr20": round(float(clr20), 5),
            "clr30": round(float(clr30), 5),
            "d_vs_dist_pooled": round(float(clr20 - clr_dist_20), 5),
            "d_vs_dist_5fold_mean": round(float(np.nanmean(fold_d)), 5),
            "clr20_5fold_mean": round(float(np.nanmean(fold_clrs)), 5),
            "auroc_top20": round(auroc, 5),
            "spearman_r": round(rho, 5),
            "bca_full_train": boot,
            "s2_recall_tilt_top20": round(rec_tilt, 4),
            "s2_recall_detilt_top20": round(rec_detilt, 4),
        }

    # Power simulation at exact Val size (32 / 30 / 23) for top candidates
    n_val = VAL_SIZES[split_name]
    power_cands = [
        "F1_raw_m", "F1_excess_pm_m", "F1_major_m", "F3_kl_pm", "F4_disp_m",
        "F5_ridge_photo4", "F5_ridge_phys4", "F5_ridge_photo4_plus_r",
    ]
    power_out: dict[str, Any] = {}
    rng_sim = np.random.default_rng(12345)
    sub_indices = [rng_sim.choice(n, size=n_val, replace=False) for _ in range(n_sim)]

    for cname in power_cands:
        sc_vec = oof_scores[cname]
        d_vals, widths, verdicts = [], [], {"A": 0, "B": 0, "C": 0}
        for si, sub in enumerate(sub_indices):
            res_b = paired_bca_bootstrap_clr_diff(
                loss[sub], sc_vec[sub], r_m[sub], budget_frac=0.20, n_boot=n_boot_sim, seed=1000 + si
            )
            if np.isfinite(res_b["d_obs"]) and np.isfinite(res_b["ci_width"]):
                d_vals.append(res_b["d_obs"])
                widths.append(res_b["ci_width"])
                verdicts[res_b["verdict"]] += 1
        n_ok = max(len(d_vals), 1)
        power_out[cname] = {
            "n_val_sim": n_val,
            "n_sim_valid": len(d_vals),
            "mean_d": round(float(np.mean(d_vals)), 5),
            "sd_d": round(float(np.std(d_vals)), 5),
            "median_ci_width": round(float(np.median(widths)), 5),
            "mean_ci_width": round(float(np.mean(widths)), 5),
            "p_verdict_A": round(verdicts["A"] / n_ok, 4),
            "p_verdict_B": round(verdicts["B"] / n_ok, 4),
            "p_verdict_C": round(verdicts["C"] / n_ok, 4),
        }

    return {
        "split": split_name,
        "n_train_never_val": n,
        "val_size": n_val,
        "random_clr20_expected": round(float(rand_clr_20), 5),
        "dist_clr20": round(float(clr_dist_20), 5),
        "p80_threshold_full_train": round(float(np.quantile(loss, 0.80)), 6),
        "p80_threshold_5fold_mean": round(float(np.mean(fold_thresholds)), 6),
        "top20_defect_counts": {"tilt_dom": int(tilt_dom_mask.sum()), "detilt_dom": int(detilt_dom_mask.sum())},
        "f5_std_coefs": f5_coefs,
        "candidates": cand_results,
        "power_sim_val_size": power_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--losses", default="results/open7_exploration/7a_train_losses.json")
    parser.add_argument("--features", default="results/open7_exploration/7b_train_features.json")
    parser.add_argument("--out", default="results/open7_exploration/open7_train_cv_power.json")
    parser.add_argument("--n-sim", type=int, default=400)
    parser.add_argument("--n-boot-sim", type=int, default=2000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    l_data = json.loads(Path(args.losses).read_text())
    f_data = json.loads(Path(args.features).read_text())

    losses_100 = l_data["by_scale"]["1.00"]["per_mirror"]
    per_split_ids = l_data["meta"]["per_split_ids"]

    defect_summary = analyze_defect_types(losses_100, per_split_ids)
    split_reports: dict[str, Any] = {}
    for s in SPLITS:
        ids = per_split_ids[s]
        feats_s = f_data["splits"][s]["per_mirror"]
        assert set(ids) == set(feats_s.keys()), f"Mirror mismatch in {s}"
        split_reports[s] = run_split_cv_and_power(
            s, ids, losses_100, feats_s, n_folds=5, n_sim=args.n_sim, n_boot_sim=args.n_boot_sim
        )

    out = {
        "meta": {
            "losses_path": args.losses,
            "features_path": args.features,
            "n_folds": 5,
            "delta_clr_min": DELTA_CLR_MIN,
            "n_sim": args.n_sim,
            "n_boot_sim": args.n_boot_sim,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "defect_summary": defect_summary,
        "splits": split_reports,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} in {out['meta']['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
