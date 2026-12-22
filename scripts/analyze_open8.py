"""Open #8 analysis (docs/OPEN8_MECHANISM_DRAFT.md 8-4 anchors, 8-5 H-M1..H-M3, 8-6 stop-loss).

Reads results/open8/open8_{split}_train.json for each split and writes results/open8/open8_verdict.json.
Train-mirror exploration only: every quantity here is descriptive/exploratory, to be confirmed on Test (Open #9).
Splits overlap in Train mirrors, so each split is analysed separately and never pooled.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.isotonic import IsotonicRegression

SPLITS = ("id_random", "near_far", "east_west")
OUT_DIR = Path("results/open8")
ALPHA_TEST = 0.05
RETAIN_STOP = 0.5
N_BOOT = 1000
BOOT_SEED = 42


def _wilcoxon_greater(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if not np.any(np.abs(x) > 1e-12):
        return 1.0
    return float(stats.wilcoxon(x, alternative="greater").pvalue)


def anchors(gain0: np.ndarray, gain1: np.ndarray) -> dict[str, Any]:
    """8-4: alpha=0 must show a positive, majority, significant gain (#4c direction);
    alpha=1 must NOT show a significantly positive gain (#4b direction)."""
    p0 = _wilcoxon_greater(gain0)
    p1 = _wilcoxon_greater(gain1)
    a0 = bool(gain0.mean() > 0 and (gain0 > 0).sum() > len(gain0) / 2 and p0 < ALPHA_TEST)
    a1 = bool(p1 >= ALPHA_TEST)
    return {
        "alpha0": {"mean_gain": float(gain0.mean()), "n_better": int((gain0 > 0).sum()), "n": len(gain0), "p_greater": p0, "pass": a0},
        "alpha1": {"mean_gain": float(gain1.mean()), "n_better": int((gain1 > 0).sum()), "n": len(gain1), "p_greater": p1, "pass": a1},
        "pass": a0 and a1,
    }


def retain_ratio(gain0: np.ndarray, gain1: np.ndarray) -> float:
    m0 = float(gain0.mean())
    return float(gain1.mean() / m0) if m0 > 1e-12 else float("nan")


def page_decreasing(gain_by_alpha: np.ndarray) -> float:
    """H-M1: gain [n, A] (columns in increasing alpha) decreases with alpha. Page's L tests an increasing trend
    across the column order, so the columns are reversed."""
    return float(stats.page_trend_test(gain_by_alpha[:, ::-1]).pvalue)


def spearman_greater(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    r = stats.spearmanr(x, y, alternative="greater")
    return {"rho": float(r.statistic), "p_greater": float(r.pvalue)}


def collapse_cv(log_rho: np.ndarray, gain: np.ndarray, alpha_idx: np.ndarray, fold: np.ndarray) -> dict[str, Any]:
    """H-M3 data collapse. Points are (mirror, alpha) pairs; arrays are [n, A].
    Cross-fitted by mirror fold: model_rho = increasing isotonic gain ~ log rho; model_alpha = per-alpha mean gain.
    Compare per-mirror MAE (mean over its A points) with a one-sided paired Wilcoxon (alpha-only worse)."""
    n, a = gain.shape
    err_rho = np.zeros(n)
    err_alpha = np.zeros(n)
    for f in np.unique(fold):
        te, tr = fold == f, fold != f
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(log_rho[tr].ravel(), gain[tr].ravel())
        pred_rho = iso.predict(log_rho[te].ravel()).reshape(-1, a)
        alpha_mean = np.array([gain[tr][:, j].mean() for j in range(a)])
        pred_alpha = alpha_mean[alpha_idx[te]]
        err_rho[te] = np.abs(pred_rho - gain[te]).mean(axis=1)
        err_alpha[te] = np.abs(pred_alpha - gain[te]).mean(axis=1)
    p = _wilcoxon_greater(err_alpha - err_rho)
    return {
        "mae_rho_model": float(err_rho.mean()),
        "mae_alpha_model": float(err_alpha.mean()),
        "n_mirrors_rho_better": int((err_rho < err_alpha).sum()),
        "p_alpha_worse": p,
        "pass": bool(p < ALPHA_TEST),
    }


def zero_crossing(log_rho: np.ndarray, gain: np.ndarray) -> float | None:
    """log rho* where the increasing isotonic fit of gain on log rho first reaches >= 0 (None if never crosses)."""
    x, y = log_rho.ravel(), gain.ravel()
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y)
    xs = np.sort(x)
    ys = iso.predict(xs)
    if ys[0] >= 0 or ys[-1] < 0:
        return None
    i = int(np.argmax(ys >= 0))
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return float(x1 if y1 == y0 else x0 + (0 - y0) * (x1 - x0) / (y1 - y0))


def boot_crossing(log_rho: np.ndarray, gain: np.ndarray) -> dict[str, Any]:
    point = zero_crossing(log_rho, gain)
    rng = np.random.default_rng(BOOT_SEED)
    n = gain.shape[0]
    vals = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        v = zero_crossing(log_rho[idx], gain[idx])
        if v is not None:
            vals.append(v)
    ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) >= N_BOOT // 2 else None
    return {
        "log_rho_star": point,
        "rho_star": float(np.exp(point)) if point is not None else None,
        "log_rho_star_ci95": ci,
        "boot_frac_with_crossing": len(vals) / N_BOOT,
    }


def analyze_split(r: dict[str, Any]) -> dict[str, Any]:
    alphas = [f"{a:g}" for a in r["alphas"]]
    ids = sorted(r["per_mirror"])
    pm = r["per_mirror"]
    fold = np.array([pm[h]["fold"] for h in ids])
    a_idx = np.tile(np.arange(len(alphas)), (len(ids), 1))

    def mat(key: str) -> np.ndarray:
        return np.array([[pm[h]["by_alpha"][a][key] for a in alphas] for h in ids], dtype=float)

    gain, gain_dt = mat("gain_mrad"), mat("gain_detilt_mrad")
    S = {m: np.array([pm[h][f"S_{m}"] for h in ids]) for m in ("kl", "tv")}
    M_alpha = {m: mat(f"M_{m}") for m in ("kl", "tv")}
    M_real = {m: np.array([pm[h][f"M_{m}"] for h in ids]) for m in ("kl", "tv")}
    log_rho_alpha = {m: np.log(S[m][:, None] / np.maximum(M_alpha[m], 1e-12)) for m in ("kl", "tv")}
    log_rho_real = {m: np.log(S[m] / np.maximum(M_real[m], 1e-12)) for m in ("kl", "tv")}
    delta = mat("delta_kl")

    out: dict[str, Any] = {"n_train_mirrors": len(ids), "alphas": alphas}
    out["anchors"] = anchors(gain[:, 0], gain[:, -1])
    out["anchors_detilt_r8"] = anchors(gain_dt[:, 0], gain_dt[:, -1])
    out["retain_ratio_alpha1_over_alpha0"] = retain_ratio(gain[:, 0], gain[:, -1])
    out["curve"] = {
        a: {
            "mean_gain": float(gain[:, j].mean()),
            "median_gain": float(np.median(gain[:, j])),
            "n_better": int((gain[:, j] > 0).sum()),
            "mean_gain_detilt": float(gain_dt[:, j].mean()),
            "mean_M_kl": float(M_alpha["kl"][:, j].mean()),
            "mean_delta_kl": float(delta[:, j].mean()),
            "frac_delta_le_0": float((delta[:, j] <= 0).mean()),
        }
        for j, a in enumerate(alphas)
    }
    out["H_M1_page_decreasing_p"] = page_decreasing(gain)
    out["H_M1_pass"] = bool(out["H_M1_page_decreasing_p"] < ALPHA_TEST)
    out["H_M2"] = {m: spearman_greater(log_rho_real[m], gain[:, -1]) for m in ("kl", "tv")}
    out["H_M2_pass"] = bool(out["H_M2"]["kl"]["p_greater"] < ALPHA_TEST)
    out["H_M3"] = {
        f"{m}_{g}": collapse_cv(log_rho_alpha[m], gg, a_idx, fold)
        for m in ("kl", "tv")
        for g, gg in (("raw", gain), ("detilt", gain_dt))
    }
    out["H_M3_pass"] = out["H_M3"]["kl_raw"]["pass"]
    out["rho_star_kl_raw"] = boot_crossing(log_rho_alpha["kl"], gain)
    out["m1_descriptive"] = {
        "mean_S_kl": float(S["kl"].mean()),
        "mean_M_kl_real": float(M_real["kl"].mean()),
        "mean_N_kl": float(np.mean([pm[h]["N_kl"] for h in ids])),
        "median_rho_kl_real": float(np.exp(np.median(log_rho_real["kl"]))),
        "frac_rho_kl_real_lt_1": float((log_rho_real["kl"] < 0).mean()),
    }
    # In-sample check (8-1): Gate B's H6 was fitted on Train mirrors; compare Train mismatch with the
    # already-registered Val value (different frame sets: Gate B 24 frames vs balanced-10 here -> approximate).
    gb = json.loads(Path("results/gate_b_h6_deg3_check.json").read_text())["splits"][r["split"]]
    val_kl = float(gb["new_deg3_cache_val_summary"]["all"]["kl_mean"])
    out["train_vs_val_mismatch"] = {
        "train_M_kl_mean": float(M_real["kl"].mean()),
        "val_gate_b_deg3_kl_mean_registered": val_kl,
        "ratio_train_over_val": float(M_real["kl"].mean() / val_kl),
        "note": "approximate: Gate B used 24 frames per mirror, Open #8 uses the 10-frame balanced train pool",
    }
    out["stop_loss"] = {
        "SL1_anchor_fail": not out["anchors"]["pass"],
        "SL2_retain_ge_half": bool(out["retain_ratio_alpha1_over_alpha0"] >= RETAIN_STOP),
        "SL3_collapse_fail": not out["H_M3_pass"],
    }
    return out


def main() -> None:
    res: dict[str, Any] = {"experiment": "open8_homotopy_train_verdict", "design_doc": "docs/OPEN8_MECHANISM_DRAFT.md", "splits": {}}
    for s in SPLITS:
        p = OUT_DIR / f"open8_{s}_train.json"
        if not p.exists():
            print(f"[open8] missing {p}; skipped", flush=True)
            continue
        r = json.loads(p.read_text())
        assert r["roles"] == ["train"] and not r["smoke"]
        res["splits"][s] = analyze_split(r)
        a = res["splits"][s]
        print(
            f"[open8] {s:10s} anchors={a['anchors']['pass']} retain={a['retain_ratio_alpha1_over_alpha0']:.2f} "
            f"H-M1={a['H_M1_pass']} H-M2={a['H_M2_pass']} H-M3={a['H_M3_pass']} rho*={a['rho_star_kl_raw']['rho_star']}",
            flush=True,
        )
    done = list(res["splits"])
    if len(done) == len(SPLITS):
        def n_true(key: str) -> int:
            return sum(bool(res["splits"][s]["stop_loss"][key]) for s in SPLITS)

        res["cross_split_rule"] = "a stop-loss fires when it holds on >= 2 of 3 splits (8-5 cross-split rule)"
        res["stop_loss_fired"] = {k: n_true(k) >= 2 for k in ("SL1_anchor_fail", "SL2_retain_ge_half", "SL3_collapse_fail")}
        res["nc_route_survives"] = not (res["stop_loss_fired"]["SL1_anchor_fail"] or res["stop_loss_fired"]["SL3_collapse_fail"])
        print(f"[open8] stop-loss fired: {res['stop_loss_fired']} -> NC route survives: {res['nc_route_survives']}", flush=True)
    (OUT_DIR / "open8_verdict.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    sys.exit(main())
