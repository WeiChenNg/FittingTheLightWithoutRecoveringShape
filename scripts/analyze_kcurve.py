"""Pre-registered decision rule for the K-curve (LEDGER.md v6.5, Open #4b: every threshold and its derivation).

Primary endpoint, per split: gain = Prior-Mean 3D - PCA-MAP 3D at K=10 (mrad, per mirror, paired).
  A  "images carry individual 3D information": one-sided Wilcoxon on (gain - DELTA_MIN) > 0, p < ALPHA
  B  "flat":                                  one-sided Wilcoxon on (gain - DELTA_MIN) < 0, p < ALPHA
  C  otherwise (inconclusive)
A and B are the two tails of the same shifted test, so they cannot both hold.
Overall: all three splits A -> A; all three B -> B (intersection-union: each at ALPHA, no adjustment needed);
otherwise mixed, and any single-split A claim must survive Holm across the three splits.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

DELTA_MIN = 0.05   # mrad
ALPHA = 0.05
K_PRIMARY = 10
COVERAGE_ALARM = 80.0   # % (Langevin cov90_z_t at K=10)
SPLITS = ("id_random", "near_far", "east_west")


def split_verdict(gain: np.ndarray, delta: float = DELTA_MIN, alpha: float = ALPHA) -> dict:
    shifted = np.asarray(gain, dtype=np.float64) - delta
    p_above = float(stats.wilcoxon(shifted, alternative="greater").pvalue)
    p_below = float(stats.wilcoxon(shifted, alternative="less").pvalue)
    p_pos = float(stats.wilcoxon(gain, alternative="greater").pvalue)  # descriptive: any gain at all
    v = "A" if p_above < alpha else ("B" if p_below < alpha else "C")
    return {"n": int(len(gain)), "mean_gain": float(np.mean(gain)), "median_gain": float(np.median(gain)),
            "n_better": int(np.sum(np.asarray(gain) > 0)), "p_gain_above_delta": p_above,
            "p_gain_below_delta": p_below, "p_gain_positive": p_pos, "verdict": v}


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def overall(verdicts: list[str]) -> str:
    if all(v == "A" for v in verdicts):
        return "A"
    if all(v == "B" for v in verdicts):
        return "B"
    return "mixed"


def main(suffix: str = "_H6_deg3_map300") -> None:
    if "_deg3" in suffix:
        pm_all = json.loads(Path("results/prior_mean_val_H6_deg3.json").read_text())["splits"]
        pm_kl_all = pm_all
        res_dir = Path("results")
    else:
        res_dir = Path("results/archive/2026-12_biased_truth")
        pm_all = json.loads((res_dir / "prior_mean_val.json").read_text())["splits"]
        pm_kl_path = (res_dir / "prior_mean_val_H6.json") if "_H6" in suffix else (res_dir / "prior_mean_val.json")
        pm_kl_all = json.loads(pm_kl_path.read_text())["splits"]
    out: dict = {"delta_min": DELTA_MIN, "alpha": ALPHA, "k_primary": K_PRIMARY, "splits": {}}
    for split in SPLITS:
        r = json.loads((res_dir / f"kcurve_{split}{suffix}.json").read_text())
        assert pm_kl_all[split]["locked_forward_hypothesis"] == r["forward_hypothesis"], (
            f"Forward model mismatch for {split} KL baseline: "
            f"{pm_kl_all[split]['locked_forward_hypothesis']} != {r['forward_hypothesis']}"
        )
        ids = r["val_ids"]
        pm = np.array([pm_all[split]["balanced"]["prior_mean"]["per_mirror"][h]["normal_rmse_mrad"] for h in ids])
        pm_kl = np.array([pm_kl_all[split]["balanced"]["prior_mean"]["per_mirror"][h]["kl"] for h in ids])
        ks = sorted(int(k) for k in r["by_k"])
        err = {0: pm, **{k: np.array([r["by_k"][str(k)]["map"]["per_mirror"][h]["normal_rmse_mrad"] for h in ids]) for k in ks}}
        res = {"primary": split_verdict(pm - err[K_PRIMARY])}
        # Secondary 1: monotone trend in K (Page's L; columns ordered by predicted increasing error)
        cols = sorted(err, reverse=True)
        res["page_trend_p"] = float(stats.page_trend_test(np.column_stack([err[k] for k in cols])).pvalue)
        # Secondary 2: curve, flux, Langevin coverage (descriptive)
        res["curve"] = {}
        for k in [0] + ks:
            row = {"map_3d": float(err[k].mean()), "map_gain_mean": float((pm - err[k]).mean())}
            if k:
                bk = r["by_k"][str(k)]
                kl = np.array([bk["map"]["per_mirror"][h]["kl"] for h in ids])
                row["map_kl_minus_pm"] = float((kl - pm_kl).mean())
                if "langevin" in bk:
                    lp = bk["langevin"]["per_mirror"]
                    row["lang_3d"] = float(np.mean([lp[h]["normal_rmse_mrad"] for h in ids]))
                    row["lang_cov90_z_t"] = float(np.mean([lp[h]["cov90_z_t_pct"] for h in ids]))
            res["curve"][k] = row
        lc = res["curve"][K_PRIMARY].get("lang_cov90_z_t")
        res["coverage_alarm"] = None if lc is None else bool(lc < COVERAGE_ALARM)
        out["splits"][split] = res
        p = res["primary"]
        print(f"{split:10s} K=10 gain {p['mean_gain']:+.3f} ({p['n_better']}/{p['n']}) "
              f"p(>delta)={p['p_gain_above_delta']:.3g} p(<delta)={p['p_gain_below_delta']:.3g} -> {p['verdict']} | "
              f"trend p={res['page_trend_p']:.3g} | " + " ".join(f"K{k}:{v['map_3d']:.3f}" for k, v in res["curve"].items()))
    verdicts = [out["splits"][s]["primary"]["verdict"] for s in SPLITS]
    adj = holm([out["splits"][s]["primary"]["p_gain_above_delta"] for s in SPLITS])
    for s, a in zip(SPLITS, adj):
        out["splits"][s]["primary"]["p_gain_above_delta_holm"] = a
    out["overall"] = overall(verdicts)
    print(f"OVERALL: {out['overall']}  (per split {verdicts}; Holm-adjusted p(>delta) {[round(a, 4) for a in adj]})")
    (res_dir / f"kcurve_verdict{suffix}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
