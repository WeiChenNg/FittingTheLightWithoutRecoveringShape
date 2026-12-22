"""Pre-registered verdict & descriptive diagnostics for Open #4c sim-to-sim (LEDGER.md v6.7).

Reuses the exact K-curve primary endpoint and Wilcoxon/Holm rules from analyze_kcurve.py, and adds:
- 4-case 4c-3 overall classification: A (all A), B (all B), all_C (all C), mixed (otherwise).
- 4c-4 #1 optimizer-reachability diagnostic: if strictly > 50% of mirrors in a split have J(theta_MAP) > J(theta*),
  a B verdict on that split is tagged 'optimizer_limited' (cannot be written as identifiability-limited).
- 4c-4 #2-#6 descriptive summaries: K=1,2,5 & Page trend; Prior-Mean median low/high-warp split;
  PCA projection ceiling gap & headroom recovered; paired gain_sim - gain_real at K=10; synthetic train/unseen KL.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from analyze_kcurve import ALPHA, DELTA_MIN, K_PRIMARY, SPLITS, holm, split_verdict


def overall_4c(verdicts: list[str]) -> str:
    """4-case classification per LEDGER.md v6.7 4c-3."""
    if all(v == "A" for v in verdicts):
        return "A"
    if all(v == "B" for v in verdicts):
        return "B"
    if all(v == "C" for v in verdicts):
        return "all_C"
    return "mixed"


def b_interpretation_for_split(verdict: str, n_not_reached: int, n_total: int) -> str | None:
    """Pre-registered 4c-4 #1 qualifier: >50% optimizer_not_reached restricts B to 'optimizer_limited'."""
    if verdict != "B":
        return None
    if n_not_reached > n_total / 2.0:
        return "optimizer_limited"
    return "identifiability_limited_under_config"


def summarize_low_warp_subgroup(pm: np.ndarray, gain: np.ndarray) -> dict[str, Any]:
    """Fixed median split by Prior-Mean 3D error (LEDGER.md v6.7 4c-4 #3)."""
    med = float(np.median(pm))
    low_mask = pm <= med
    high_mask = pm > med
    out: dict[str, Any] = {"pm_median_mrad": med}
    for name, mask in (("low_warp", low_mask), ("high_warp", high_mask)):
        g = gain[mask]
        out[name] = {
            "n": int(mask.sum()),
            "mean_gain": float(g.mean()) if g.size else float("nan"),
            "median_gain": float(np.median(g)) if g.size else float("nan"),
            "frac_worse": float((g < 0).mean()) if g.size else float("nan"),
            "frac_worse_gt_005": float((g < -0.05).mean()) if g.size else float("nan"),
        }
    return out


def main(suffix: str = "_H6_map300") -> None:
    pm_all = json.loads(Path("results/prior_mean_val.json").read_text())["splits"]
    out: dict[str, Any] = {
        "experiment": "open4c_sim2sim",
        "ledger_version": "v6.7",
        "delta_min": DELTA_MIN,
        "alpha": ALPHA,
        "k_primary": K_PRIMARY,
        "splits": {},
    }

    for split in SPLITS:
        r = json.loads(Path(f"results/sim2sim_{split}{suffix}.json").read_text())
        real = json.loads(Path(f"results/kcurve_{split}_H6_map300.json").read_text())
        assert r["forward_hypothesis"] == "H6" and real["forward_hypothesis"] == "H6"
        assert r["val_ids"] == real["val_ids"], f"val_ids mismatch on {split}"
        assert len({r["opt_seed"], r["synth_seed"], r["diag_seed"]}) == 3, f"Seed isolation violated on {split}"

        ids = r["val_ids"]
        pm = np.array([pm_all[split]["balanced"]["prior_mean"]["per_mirror"][h]["normal_rmse_mrad"] for h in ids])
        ks = sorted(int(k) for k in r["by_k"])
        err = {0: pm, **{k: np.array([r["by_k"][str(k)]["map"]["per_mirror"][h]["normal_rmse_mrad"] for h in ids]) for k in ks}}
        gain_sim = pm - err[K_PRIMARY]
        prim = split_verdict(gain_sim)

        # 4c-4 #1: CRN optimizer-reachability diagnostic
        diag = r["k10_optimizer_diagnostic"]
        n_not = int(sum(1 for h in ids if diag[h]["optimizer_not_reached"]))
        n_tot = len(ids)
        opt_limited = bool(n_not > n_tot / 2.0)
        b_interp = b_interpretation_for_split(prim["verdict"], n_not, n_tot)
        ceiling = np.array([diag[h]["ceiling_3d_mrad"] for h in ids])
        headroom = pm - ceiling
        headroom_mean_ratio = float(gain_sim.mean() / headroom.mean()) if headroom.mean() > 1e-12 else float("nan")
        valid_hr = headroom > 1e-6
        headroom_med_ratio = float(np.median(gain_sim[valid_hr] / headroom[valid_hr])) if valid_hr.any() else float("nan")

        # 4c-4 #2: Page trend & per-K curve (+ #6 synthetic train/unseen KL self-check)
        cols = sorted(err, reverse=True)
        page_p = float(stats.page_trend_test(np.column_stack([err[k] for k in cols])).pvalue)
        curve: dict[int, dict[str, float]] = {}
        for k in [0] + ks:
            row: dict[str, float] = {"map_3d": float(err[k].mean()), "map_gain_mean": float((pm - err[k]).mean())}
            if k:
                bk = r["by_k"][str(k)]["map"]
                pm_dict = bk["per_mirror"]
                row["unseen_kl_synth"] = float(np.mean([pm_dict[h]["kl"] for h in ids]))
                row["train_kl_synth"] = float(np.mean([pm_dict[h]["train_kl_synth"] for h in ids]))
                row["last_step_norm_max"] = float(bk["last_step_norm_max"])
            curve[k] = row

        # 4c-4 #3 & #5: low-warp subgroup + paired gain_sim - gain_real at K=10
        real_err10 = np.array([real["by_k"][str(K_PRIMARY)]["map"]["per_mirror"][h]["normal_rmse_mrad"] for h in ids])
        gain_real = pm - real_err10
        diff_sr = gain_sim - gain_real
        p_sr = float(stats.wilcoxon(diff_sr, alternative="two-sided").pvalue) if np.any(np.abs(diff_sr) > 1e-12) else 1.0

        res = {
            "primary": prim,
            "b_interpretation": b_interp,
            "optimizer_diagnostic": {
                "diag_seed": r["diag_seed"],
                "synth_seed": r["synth_seed"],
                "opt_seed": r["opt_seed"],
                "n_not_reached": n_not,
                "n_total": n_tot,
                "frac_not_reached": float(n_not / n_tot),
                "opt_limited_over_half": opt_limited,
                "j_star_mean": float(np.mean([diag[h]["j_star"] for h in ids])),
                "j_map_mean": float(np.mean([diag[h]["j_map_mean"] for h in ids])),
            },
            "ceiling_gap": {
                "ceiling_3d_mean": float(ceiling.mean()),
                "map_k10_3d_mean": float(err[K_PRIMARY].mean()),
                "remaining_gap_mean": float((err[K_PRIMARY] - ceiling).mean()),
                "headroom_recovered_ratio_of_means": headroom_mean_ratio,
                "headroom_recovered_per_mirror_median": headroom_med_ratio,
            },
            "low_warp_subgroup_sim": summarize_low_warp_subgroup(pm, gain_sim),
            "low_warp_subgroup_real_4b": summarize_low_warp_subgroup(pm, gain_real),
            "sim_minus_real_k10": {
                "mean_diff": float(diff_sr.mean()),
                "median_diff": float(np.median(diff_sr)),
                "n_sim_higher": int(np.sum(diff_sr > 0)),
                "p_two_sided_descriptive": p_sr,
            },
            "page_trend_p": page_p,
            "curve": curve,
        }
        out["splits"][split] = res
        print(
            f"{split:10s} K=10 sim_gain={prim['mean_gain']:+.4f} ({prim['n_better']}/{prim['n']}) "
            f"p(>d)={prim['p_gain_above_delta']:.3g} p(<d)={prim['p_gain_below_delta']:.3g} -> {prim['verdict']} "
            f"| opt_not_reached={n_not}/{n_tot} | ceil_rec={headroom_mean_ratio:.1%} "
            f"| sim-real={diff_sr.mean():+.4f} | trend p={page_p:.3g}"
        )

    verdicts = [out["splits"][s]["primary"]["verdict"] for s in SPLITS]
    adj = holm([out["splits"][s]["primary"]["p_gain_above_delta"] for s in SPLITS])
    for s, a in zip(SPLITS, adj):
        out["splits"][s]["primary"]["p_gain_above_delta_holm"] = a
    out["overall"] = overall_4c(verdicts)
    print(f"OVERALL (4c-3): {out['overall']}  (per split {verdicts}; Holm p(>delta) {[round(a, 4) for a in adj]})")
    Path(f"results/sim2sim_verdict{suffix}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
