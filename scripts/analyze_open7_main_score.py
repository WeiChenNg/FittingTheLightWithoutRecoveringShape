"""Open #7 Train-only main score selection, nested 5-fold CV, Val-size power simulation, and S2 continuous metric (X8).

Reads ONLY the three Train-only exploration JSONs (never touches Val or Test):
- results/open7_exploration/7a_train_losses.json
- results/open7_exploration/7b_train_features.json
- results/open7_exploration/7a_train_prior_mean_losses.json

Outputs:
- results/open7_exploration/open7_main_score_power.json

Reproducible in one command from those three JSON files.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_open7_train_exploration import (
    DELTA_CLR_MIN,
    SPLITS,
    VAL_SIZES,
    _stratified_5fold_indices,
    clr_at_budget,
    paired_bca_bootstrap_clr_diff,
)

W_GRID: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(41))  # [0.00, 0.05, ..., 2.00]
G_CANDIDATES: tuple[str, ...] = ("dl_pm_w", "one_minus_eta_pm_w")
PILOT_MIRRORS: frozenset[str] = frozenset({"AA28", "AP35", "BA72"})


def verify_zero_val_pilot_overlap(
    per_split_ids: dict[str, list[str]],
    splits_dir: Path = Path("data/splits"),
    qc_path: Path = Path("data/clean_pool/defl_qc_exclusions.json"),
) -> dict[str, Any]:
    """Cross-check per_split_ids against split CSVs + defl QC (matching split_loader.get_split_ids)."""
    for s in SPLITS:
        assert not (set(per_split_ids[s]) & PILOT_MIRRORS), f"Pilot mirror leaked into {s}"

    csv_paths = {s: splits_dir / f"split_{s}.csv" for s in SPLITS}
    if not all(p.exists() for p in csv_paths.values()):
        return {"checked_against_split_csvs": False}

    qc_all_roles: set[str] = set()
    qc_val_test_only: set[str] = set()
    if qc_path.exists():
        qc_raw = json.loads(qc_path.read_text())
        qc_all_roles = set(qc_raw.get("excluded_all_roles", []))
        qc_val_test_only = set(qc_raw.get("excluded_val_test_only", []))

    all_val_qc: set[str] = set()
    all_test_qc: dict[str, set[str]] = {}
    all_train_qc: dict[str, set[str]] = {}
    for s, p in csv_paths.items():
        all_test_qc[s] = set()
        all_train_qc[s] = set()
        with p.open("r", newline="") as f:
            for row in csv.DictReader(f):
                hid = row["heliostat_id"].strip()
                role = row["split"].strip()
                if hid in PILOT_MIRRORS or hid in qc_all_roles:
                    continue
                if role == "val" and hid not in qc_val_test_only:
                    all_val_qc.add(hid)
                elif role == "test" and hid not in qc_val_test_only:
                    all_test_qc[s].add(hid)
                elif role == "train":
                    all_train_qc[s].add(hid)

    assert len(all_val_qc) == 70, f"Expected 70 unique QC-passed Val mirrors, got {len(all_val_qc)}"
    for s in SPLITS:
        s_set = set(per_split_ids[s])
        assert not (s_set & qc_all_roles), f"QC-excluded mirror leaked into {s}: {sorted(s_set & qc_all_roles)}"
        assert not (s_set & all_val_qc), f"Val mirror leaked into {s}: {sorted(s_set & all_val_qc)}"
        assert not (s_set & all_test_qc[s]), f"Test mirror leaked into {s}: {sorted(s_set & all_test_qc[s])}"
        assert s_set <= all_train_qc[s], f"Non-train mirror found in {s}: {sorted(s_set - all_train_qc[s])}"

    return {
        "checked_against_split_csvs": True,
        "n_blocked_unique_val_qc": len(all_val_qc),
        "per_split_n": {s: len(per_split_ids[s]) for s in SPLITS},
    }


def fit_standardizer(x: np.ndarray) -> tuple[float, float]:
    """Compute (mean, std) with ddof=0 (matching analyze_open7_train_exploration.py)."""
    arr = np.asarray(x, dtype=np.float64)
    mu = float(np.mean(arr))
    sd_raw = float(np.std(arr, ddof=0))
    sd = sd_raw if sd_raw > 1e-12 else 1.0
    return mu, sd


def compute_main_score(
    g: np.ndarray,
    f1_ex: np.ndarray,
    mu_g: float,
    sd_g: float,
    mu_f1: float,
    sd_f1: float,
    w: float,
) -> np.ndarray:
    """Compute S = z(G) + w * z(F1_excess_pm)."""
    zg = (np.asarray(g, dtype=np.float64) - mu_g) / sd_g
    zf = (np.asarray(f1_ex, dtype=np.float64) - mu_f1) / sd_f1
    return zg + float(w) * zf


def select_w_grid(
    loss: np.ndarray,
    g: np.ndarray,
    f1_ex: np.ndarray,
    *,
    w_grid: tuple[float, ...] = W_GRID,
    budget_frac: float = 0.20,
) -> dict[str, Any]:
    """Fit z-standardizers and pick w in w_grid maximizing CLR@budget (ties broken by smaller w)."""
    mu_g, sd_g = fit_standardizer(g)
    mu_f1, sd_f1 = fit_standardizer(f1_ex)

    best_w = float(w_grid[0])
    best_clr = -1.0
    curve: list[dict[str, float]] = []
    for w in w_grid:
        s_vec = compute_main_score(g, f1_ex, mu_g, sd_g, mu_f1, sd_f1, w)
        clr = float(clr_at_budget(loss, s_vec, budget_frac))
        curve.append({"w": float(w), "clr20": round(clr, 6)})
        if clr > best_clr + 1e-12:
            best_clr = clr
            best_w = float(w)

    return {
        "w": best_w,
        "best_clr20": round(best_clr, 6),
        "g_mean": mu_g,
        "g_std": sd_g,
        "f1_excess_pm_mean": mu_f1,
        "f1_excess_pm_std": sd_f1,
        "w_grid_curve": curve,
    }


def select_g_candidate(
    split_arrays: dict[str, dict[str, np.ndarray]],
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare dl_pm_w vs one_minus_eta_pm_w via stratified 5-fold CV CLR@20 across all 3 splits."""
    cand_out: dict[str, Any] = {}
    raw_cv: dict[str, float] = {}
    raw_full: dict[str, float] = {}
    for g_key in G_CANDIDATES:
        per_split: dict[str, Any] = {}
        for s in SPLITS:
            loss = split_arrays[s]["loss"]
            g_vec = split_arrays[s][g_key]
            folds = _stratified_5fold_indices(loss, n_splits=n_folds, seed=seed)
            f_clr20 = [float(clr_at_budget(loss[te], g_vec[te], 0.20)) for _, te in folds]
            f_clr10 = [float(clr_at_budget(loss[te], g_vec[te], 0.10)) for _, te in folds]
            f_clr30 = [float(clr_at_budget(loss[te], g_vec[te], 0.30)) for _, te in folds]
            full_clr20 = float(clr_at_budget(loss, g_vec, 0.20))
            rho = float(stats.spearmanr(loss, g_vec).statistic)
            per_split[s] = {
                "cv_5fold_mean_clr20": round(float(np.mean(f_clr20)), 5),
                "cv_5fold_mean_clr10": round(float(np.mean(f_clr10)), 5),
                "cv_5fold_mean_clr30": round(float(np.mean(f_clr30)), 5),
                "fold_clr20": [round(x, 5) for x in f_clr20],
                "full_pool_clr20": round(full_clr20, 5),
                "spearman_r": round(rho, 5),
            }
        mean_cv20 = float(np.mean([per_split[s]["cv_5fold_mean_clr20"] for s in SPLITS]))
        mean_full20 = float(np.mean([per_split[s]["full_pool_clr20"] for s in SPLITS]))
        raw_cv[g_key] = float(np.mean([float(np.mean([float(clr_at_budget(split_arrays[s]["loss"][te], split_arrays[s][g_key][te], 0.20)) for _, te in _stratified_5fold_indices(split_arrays[s]["loss"], n_splits=n_folds, seed=seed)])) for s in SPLITS]))
        raw_full[g_key] = float(np.mean([float(clr_at_budget(split_arrays[s]["loss"], split_arrays[s][g_key], 0.20)) for s in SPLITS]))
        cand_out[g_key] = {
            "mean_3split_cv_5fold_clr20": round(mean_cv20, 5),
            "mean_3split_cv_5fold_clr20_exact": raw_cv[g_key],
            "mean_3split_full_pool_clr20": round(mean_full20, 5),
            "mean_3split_full_pool_clr20_exact": raw_full[g_key],
            "per_split": per_split,
        }

    exact_tie_cv = abs(raw_cv[G_CANDIDATES[0]] - raw_cv[G_CANDIDATES[1]]) <= 1e-12
    selected_full = max(G_CANDIDATES, key=lambda k: raw_full[k])
    if exact_tie_cv:
        selected_g = selected_full
        tie_break = "mean_3split_full_pool_clr20 (exact tie on 5-fold mean CLR@20 across all 15 folds)"
    else:
        selected_g = max(G_CANDIDATES, key=lambda k: raw_cv[k])
        tie_break = None
    return {
        "criterion": "higher_3split_mean_5fold_cv_clr20 (tie-broken by mean_3split_full_pool_clr20)",
        "exact_tie_on_5fold_cv_clr20": bool(exact_tie_cv),
        "tie_break_used": tie_break,
        "selected_g": selected_g,
        "full_pool_winner": selected_full,
        "cv_and_full_pool_agree": bool(selected_g == selected_full),
        "candidates": cand_out,
    }


def compute_s2_continuous(
    dl_tilt: np.ndarray,
    dl_detilt: np.ndarray,
    scores: dict[str, np.ndarray],
    *,
    budget_frac: float = 0.20,
) -> dict[str, Any]:
    """Compute S2 continuous recovery ratios for positive parts of tilt & detilt losses at top 20%."""
    tilt_pos = np.maximum(np.asarray(dl_tilt, dtype=np.float64), 0.0)
    detilt_pos = np.maximum(np.asarray(dl_detilt, dtype=np.float64), 0.0)
    n = len(tilt_pos)
    k = max(1, int(round(budget_frac * n)))
    oracle_tilt = float(np.sort(tilt_pos)[::-1][:k].sum())
    oracle_detilt = float(np.sort(detilt_pos)[::-1][:k].sum())

    by_score: dict[str, Any] = {}
    for name, sc_vec in scores.items():
        r_tilt = float(clr_at_budget(tilt_pos, sc_vec, budget_frac))
        r_detilt = float(clr_at_budget(detilt_pos, sc_vec, budget_frac))
        by_score[name] = {
            "tilt_recovery_ratio_at_20": round(r_tilt, 5),
            "detilt_recovery_ratio_at_20": round(r_detilt, 5),
            "tilt_captured_sum": round(r_tilt * oracle_tilt, 6) if np.isfinite(r_tilt) else float("nan"),
            "detilt_captured_sum": round(r_detilt * oracle_detilt, 6) if np.isfinite(r_detilt) else float("nan"),
        }

    return {
        "budget_frac": budget_frac,
        "n_mirrors": n,
        "k_selected": k,
        "n_tilt_pos": int((tilt_pos > 0.0).sum()),
        "n_detilt_pos": int((detilt_pos > 0.0).sum()),
        "oracle_top20_tilt_pos_sum": round(oracle_tilt, 6),
        "oracle_top20_detilt_pos_sum": round(oracle_detilt, 6),
        "total_tilt_pos_sum": round(float(tilt_pos.sum()), 6),
        "total_detilt_pos_sum": round(float(detilt_pos.sum()), 6),
        "by_score": by_score,
    }


def run_split_main_analysis(
    split_name: str,
    arrs: dict[str, np.ndarray],
    selected_g: str,
    *,
    n_folds: int = 5,
    n_sim: int = 400,
    n_boot_sim: int = 2000,
    cv_seed: int = 42,
    sim_seed: int = 12345,
) -> dict[str, Any]:
    loss = arrs["loss"]
    g_vec = arrs[selected_g]
    f1_ex = arrs["f1_excess_pm_m"]
    r_m = arrs["r_m"]
    f1_raw = arrs["f1_raw_m"]
    dl_tilt = arrs["dl_tilt_w"]
    dl_detilt = arrs["dl_detilt_w"]
    n = len(loss)
    n_val = VAL_SIZES[split_name]

    # 2a) Final w & standardization params on full never-Val Train pool of this split
    final_fit = select_w_grid(loss, g_vec, f1_ex, w_grid=W_GRID, budget_frac=0.20)
    s_final = compute_main_score(
        g_vec,
        f1_ex,
        final_fit["g_mean"],
        final_fit["g_std"],
        final_fit["f1_excess_pm_mean"],
        final_fit["f1_excess_pm_std"],
        final_fit["w"],
    )

    # 2b) Nested 5-fold cross-fitting: fit z-params & w strictly on tr, evaluate on te
    folds = _stratified_5fold_indices(loss, n_splits=n_folds, seed=cv_seed)
    s_oof = np.zeros(n, dtype=np.float64)
    fold_records: list[dict[str, Any]] = []
    score_names = ("S", "G", "r_m", "F1_raw_m")
    fold_metrics: dict[str, dict[str, list[float]]] = {
        nm: {"clr10": [], "clr20": [], "clr30": []} for nm in score_names
    }
    for fi, (tr, te) in enumerate(folds):
        f_fit = select_w_grid(loss[tr], g_vec[tr], f1_ex[tr], w_grid=W_GRID, budget_frac=0.20)
        s_te = compute_main_score(
            g_vec[te],
            f1_ex[te],
            f_fit["g_mean"],
            f_fit["g_std"],
            f_fit["f1_excess_pm_mean"],
            f_fit["f1_excess_pm_std"],
            f_fit["w"],
        )
        s_oof[te] = s_te
        te_map = {"S": s_te, "G": g_vec[te], "r_m": r_m[te], "F1_raw_m": f1_raw[te]}
        for nm, vec_te in te_map.items():
            for tag, bf in (("clr10", 0.10), ("clr20", 0.20), ("clr30", 0.30)):
                fold_metrics[nm][tag].append(float(clr_at_budget(loss[te], vec_te, bf)))
        fold_records.append(
            {
                "fold": fi,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "w_fold": f_fit["w"],
                "train_clr20": f_fit["best_clr20"],
                "test_clr20_S": round(fold_metrics["S"]["clr20"][-1], 5),
                "test_clr20_G": round(fold_metrics["G"]["clr20"][-1], 5),
                "test_delta_S_minus_G_clr20": round(
                    fold_metrics["S"]["clr20"][-1] - fold_metrics["G"]["clr20"][-1], 5
                ),
            }
        )

    oof_map = {"S": s_oof, "G": g_vec, "r_m": r_m, "F1_raw_m": f1_raw}
    nested_summary: dict[str, Any] = {}
    for nm in score_names:
        nested_summary[nm] = {
            "cv_5fold_mean": {
                tag: round(float(np.mean(fold_metrics[nm][tag])), 5) for tag in ("clr10", "clr20", "clr30")
            },
            "pooled_oof": {
                tag: round(float(clr_at_budget(loss, oof_map[nm], bf)), 5)
                for tag, bf in (("clr10", 0.10), ("clr20", 0.20), ("clr30", 0.30))
            },
        }
    nested_delta_s_vs_g = {
        "cv_5fold_mean": {
            tag: round(
                nested_summary["S"]["cv_5fold_mean"][tag] - nested_summary["G"]["cv_5fold_mean"][tag], 5
            )
            for tag in ("clr10", "clr20", "clr30")
        },
        "pooled_oof": {
            tag: round(nested_summary["S"]["pooled_oof"][tag] - nested_summary["G"]["pooled_oof"][tag], 5)
            for tag in ("clr10", "clr20", "clr30")
        },
    }

    # 3) Val-size power simulation using final frozen S (optimistic because w was fitted on same pool)
    rng_sim = np.random.default_rng(sim_seed)
    sub_indices = [rng_sim.choice(n, size=n_val, replace=False) for _ in range(n_sim)]
    comparisons = {
        "S_vs_G": (s_final, g_vec),
        "S_vs_r_m": (s_final, r_m),
        "oracle_vs_G": (loss, g_vec),
    }
    power_out: dict[str, Any] = {}
    for cmp_name, (sc_a, sc_b) in comparisons.items():
        cmp_res: dict[str, Any] = {}
        for tag, bf in (("clr20", 0.20), ("clr10", 0.10), ("clr30", 0.30)):
            d_vals, widths = [], []
            verdicts = {"A": 0, "B": 0, "C": 0}
            for si, sub in enumerate(sub_indices):
                rb = paired_bca_bootstrap_clr_diff(
                    loss[sub], sc_a[sub], sc_b[sub], budget_frac=bf, n_boot=n_boot_sim, seed=1000 + si
                )
                if np.isfinite(rb["d_obs"]) and np.isfinite(rb.get("ci_width", float("nan"))):
                    d_vals.append(float(rb["d_obs"]))
                    widths.append(float(rb["ci_width"]))
                    verdicts[rb["verdict"]] += 1
            n_ok = max(len(d_vals), 1)
            row_p: dict[str, Any] = {
                "n_val_sim": n_val,
                "n_sim_valid": len(d_vals),
                "mean_d": round(float(np.mean(d_vals)), 5),
                "sd_d": round(float(np.std(d_vals)), 5),
                "median_ci_width": round(float(np.median(widths)), 5),
            }
            if tag == "clr20":
                row_p["mean_ci_width"] = round(float(np.mean(widths)), 5)
                row_p["p_verdict_A"] = round(verdicts["A"] / n_ok, 4)
                row_p["p_verdict_B"] = round(verdicts["B"] / n_ok, 4)
                row_p["p_verdict_C"] = round(verdicts["C"] / n_ok, 4)
            cmp_res[tag] = row_p
        power_out[cmp_name] = cmp_res

    # 4) S2 continuous recovery feasibility on Train pool
    s2_out = compute_s2_continuous(dl_tilt, dl_detilt, {"S": s_final, "G": g_vec}, budget_frac=0.20)

    return {
        "split": split_name,
        "n_train_never_val": n,
        "val_size": n_val,
        "final_prereg_params": {
            "selected_g": selected_g,
            "w": final_fit["w"],
            "w_is_zero": bool(final_fit["w"] == 0.0),
            "std_ddof": 0,
            "g_mean": round(final_fit["g_mean"], 8),
            "g_std": round(final_fit["g_std"], 8),
            "f1_excess_pm_mean": round(final_fit["f1_excess_pm_mean"], 8),
            "f1_excess_pm_std": round(final_fit["f1_excess_pm_std"], 8),
            "train_pool_clr20_S": final_fit["best_clr20"],
            "train_pool_clr20_G": round(float(clr_at_budget(loss, g_vec, 0.20)), 6),
            "train_pool_clr20_r_m": round(float(clr_at_budget(loss, r_m, 0.20)), 6),
            "train_pool_clr20_F1_raw_m": round(float(clr_at_budget(loss, f1_raw, 0.20)), 6),
            "w_grid_curve": final_fit["w_grid_curve"],
        },
        "nested_5fold_cv": {
            "scores": nested_summary,
            "delta_S_minus_G": nested_delta_s_vs_g,
            "per_fold": fold_records,
        },
        "power_sim_val_size": power_out,
        "s2_continuous_train_pool": s2_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--losses", default="results/open7_exploration/7a_train_losses.json")
    parser.add_argument("--features", default="results/open7_exploration/7b_train_features.json")
    parser.add_argument("--prior-mean", default="results/open7_exploration/7a_train_prior_mean_losses.json")
    parser.add_argument("--out", default="results/open7_exploration/open7_main_score_power.json")
    parser.add_argument("--n-sim", type=int, default=400)
    parser.add_argument("--n-boot-sim", type=int, default=2000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    l_data = json.loads(Path(args.losses).read_text())
    f_data = json.loads(Path(args.features).read_text())
    pm_data = json.loads(Path(args.prior_mean).read_text())

    losses_100 = l_data["by_scale"]["1.00"]["per_mirror"]
    per_split_ids = l_data["meta"]["per_split_ids"]
    pm_per_split_ids = pm_data["meta"]["per_split_ids"]
    for s in SPLITS:
        assert per_split_ids[s] == pm_per_split_ids[s], f"per_split_ids mismatch in {s} between 7a and prior_mean"
    leak_check = verify_zero_val_pilot_overlap(per_split_ids)

    split_arrays: dict[str, dict[str, np.ndarray]] = {}
    for s in SPLITS:
        ids = per_split_ids[s]
        feats_s = f_data["splits"][s]["per_mirror"]
        pm_100_s = pm_data["splits"][s]["by_scale"]["1.00"]["per_mirror"]
        assert set(ids) == set(feats_s.keys()), f"Mirror mismatch in {s} features"
        assert set(ids) == set(pm_100_s.keys()), f"Mirror mismatch in {s} prior_mean"

        split_arrays[s] = {
            "loss": np.array([losses_100[h]["dl_truth_w"] for h in ids], dtype=np.float64),
            "dl_tilt_w": np.array([losses_100[h]["dl_tilt_w"] for h in ids], dtype=np.float64),
            "dl_detilt_w": np.array([losses_100[h]["dl_detilt_w"] for h in ids], dtype=np.float64),
            "r_m": np.array([feats_s[h]["r_m"] for h in ids], dtype=np.float64),
            "f1_raw_m": np.array([feats_s[h]["f1_raw_m"] for h in ids], dtype=np.float64),
            "f1_excess_pm_m": np.array([feats_s[h]["f1_excess_pm_m"] for h in ids], dtype=np.float64),
            "dl_pm_w": np.array([pm_100_s[h]["dl_pm_w"] for h in ids], dtype=np.float64),
            "one_minus_eta_pm_w": np.array([pm_100_s[h]["one_minus_eta_pm_w"] for h in ids], dtype=np.float64),
        }

    g_selection = select_g_candidate(split_arrays, n_folds=5, seed=42)
    selected_g = g_selection["selected_g"]
    print(
        f"Selected G = {selected_g} (exact_tie_on_5fold_cv={g_selection['exact_tie_on_5fold_cv_clr20']}; "
        f"5-fold CV CLR@20: dl_pm_w={g_selection['candidates']['dl_pm_w']['mean_3split_cv_5fold_clr20']:.5f}, "
        f"one_minus_eta_pm_w={g_selection['candidates']['one_minus_eta_pm_w']['mean_3split_cv_5fold_clr20']:.5f}; "
        f"full-pool CLR@20: dl_pm_w={g_selection['candidates']['dl_pm_w']['mean_3split_full_pool_clr20']:.5f}, "
        f"one_minus_eta_pm_w={g_selection['candidates']['one_minus_eta_pm_w']['mean_3split_full_pool_clr20']:.5f})"
    )

    # When 5-fold CV is an exact tie, compute full results for BOTH G candidates so researcher can audit/confirm without re-running
    cands_to_run = list(G_CANDIDATES) if g_selection["exact_tie_on_5fold_cv_clr20"] else [selected_g]
    by_g_out: dict[str, dict[str, Any]] = {}
    for g_key in cands_to_run:
        print(f"--- Running main score & power analysis for G = {g_key} ---")
        g_splits: dict[str, Any] = {}
        for s in SPLITS:
            g_splits[s] = run_split_main_analysis(
                s,
                split_arrays[s],
                g_key,
                n_folds=5,
                n_sim=args.n_sim,
                n_boot_sim=args.n_boot_sim,
                cv_seed=42,
                sim_seed=12345,
            )
            fp = g_splits[s]["final_prereg_params"]
            nd = g_splits[s]["nested_5fold_cv"]["delta_S_minus_G"]["cv_5fold_mean"]["clr20"]
            p_sg = g_splits[s]["power_sim_val_size"]["S_vs_G"]["clr20"]
            p_og = g_splits[s]["power_sim_val_size"]["oracle_vs_G"]["clr20"]
            print(
                f"  [{g_key} | {s}] w={fp['w']:.2f}, nested_d(S-G)={nd:+.5f}, "
                f"power(S vs G): mean_d={p_sg['mean_d']:+.4f}, med_w={p_sg['median_ci_width']:.4f}, "
                f"P(A/B/C)={p_sg['p_verdict_A']:.3f}/{p_sg['p_verdict_B']:.3f}/{p_sg['p_verdict_C']:.3f} | "
                f"oracle vs G P(A)={p_og['p_verdict_A']:.3f}"
            )
        by_g_out[g_key] = g_splits

    out = {
        "meta": {
            "experiment_id": "X8",
            "losses_path": str(args.losses),
            "features_path": str(args.features),
            "prior_mean_path": str(args.prior_mean),
            "loss_key": "dl_truth_w (scale 1.00)",
            "photo_key": "f1_excess_pm_m",
            "n_folds": 5,
            "cv_seed": 42,
            "w_grid": {"min": 0.0, "max": 2.0, "step": 0.05, "n_points": len(W_GRID), "tie_break": "smaller_w"},
            "std_ddof": 0,
            "delta_clr_min": DELTA_CLR_MIN,
            "val_sizes": VAL_SIZES,
            "n_sim": int(args.n_sim),
            "n_boot_sim": int(args.n_boot_sim),
            "sim_seed": 12345,
            "optimism_note": (
                "Power simulation evaluates the frozen main score S whose weight w and standardization "
                "parameters were fitted on the same never-Val Train pool; therefore power estimates for S "
                "are optimistic (in-sample w selection bias)."
            ),
            "anti_leakage_check": leak_check,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "g_selection": g_selection,
        "splits": by_g_out[selected_g],
        "by_g_candidate": by_g_out,
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} in {out['meta']['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
