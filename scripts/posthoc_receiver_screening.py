"""Post hoc, descriptive re-analysis of ARCHIVED Test outputs (made after unsealing, 2026-12-23).

Nothing is rerun or retuned: this script only reads per-mirror values already stored by the
pre-registered Test run and does arithmetic on them. No verdict may be derived from its output.
Splits are analysed separately and never pooled. Intervals are uncorrected for multiplicity.

    python scripts/posthoc_receiver_screening.py   ->  results/posthoc_receiver_screening.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results/test"
SPLITS = ("id_random", "near_far", "east_west")
N_BOOT, SEED = 10_000, 20261223


def load(p):
    return json.loads(Path(p).read_text())


def clr(score, loss, k):
    """Captured loss ratio: loss in the k top-scored mirrors over loss in the k worst mirrors."""
    top = np.argsort(-score, kind="stable")[:k]
    return loss[top].sum() / np.sort(loss)[::-1][:k].sum()


def rho(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def partial_rho(a, b, z):
    ab, az, bz = rho(a, b), rho(a, z), rho(b, z)
    return (ab - az * bz) / np.sqrt((1 - az**2) * (1 - bz**2))


def ci(x):
    return [round(float(q), 4) for q in np.quantile(x, [0.025, 0.975])]


raw = load(T / "ep4_open7_test_raw.json")["splits"]
verdict = load(T / "open9_pillars_verdict.json")["EP4"]["splits"]
fill = {m: v["fill_share"] for m, v in load(ROOT / "results/audit_defl_fill_share.json")["per_mirror"].items()}
out = {
    "status": "post hoc, descriptive; archived Test values only; no verdict; splits never pooled; no multiplicity correction",
    "n_boot": N_BOOT, "seed": SEED, "splits": {},
}

for s in SPLITS:
    pm = raw[s]["receiver_7a"]["by_scale"]["1.00"]["per_mirror"]
    ids = list(pm)
    g = lambda key: np.array([pm[i][key] for i in ids], float)
    prim = verdict[s]["7b"]["primary"]
    k20, n = prim["k20"], len(ids)
    loss, r_m, warp = g("dl_truth_w"), g("r_m"), g("warp_3d_mrad")
    G = g("one_minus_eta_pm_w")
    assert abs(clr(G, loss, k20) - prim["bca_S_vs_G"]["clr_baseline"]) < 1e-3, "archived CLR not reproduced"

    # 1. Rankings by predicted intercept loss (1 - eta) of each reconstructed surface
    scores = {
        "G_prior_mean": G, "S_preregistered": np.array([prim["per_mirror"][i]["S_primary"] for i in ids]),
        "pca_map": 1 - g("eta_map300_k10_w"), "prior_free_H0": 1 - g("eta_e1_a1_tuned_w"),
        "prior_free_H6": 1 - g("eta_e1_a2_tuned_w"), "distance": r_m, "reference_3d_deviation": warp,
    }
    idx = np.random.default_rng(SEED).integers(0, n, (N_BOOT, n))
    top = lambda x: set(np.argsort(-x, kind="stable")[:k20])
    ranking = {}
    for name, c in scores.items():
        row = {"clr20": round(float(clr(c, loss, k20)), 4), "spearman_with_loss": round(rho(c, loss), 4)}
        if name in ("pca_map", "prior_free_H0", "prior_free_H6"):
            dc = [clr(c[i], loss[i], k20) - clr(G[i], loss[i], k20) for i in idx]
            dr = [rho(c[i], loss[i]) - rho(G[i], loss[i]) for i in idx]
            row |= {"d_clr20_vs_G": round(row["clr20"] - float(clr(G, loss, k20)), 4), "d_clr20_ci95": ci(dc),
                    "d_spearman_vs_G": round(rho(c, loss) - rho(G, loss), 4), "d_spearman_ci95": ci(dr),
                    "top20_mirrors_not_in_G": len(top(c) - top(G))}
        ranking[name] = row

    # 2. Does the size of the 3D deviation from the ideal surface track intercept loss?
    dev = {"spearman_deviation_loss": round(rho(warp, loss), 4),
           "spearman_deviation_loss_ci95": ci([rho(warp[i], loss[i]) for i in idx]),
           "partial_spearman_deviation_loss_given_distance": round(float(partial_rho(warp, loss, r_m)), 4),
           "partial_ci95": ci([partial_rho(warp[i], loss[i], r_m[i]) for i in idx]),
           "spearman_distance_loss": round(rho(r_m, loss), 4)}

    # 3. Per-mirror intercept-loss error versus Prior-Mean
    e_pm = np.abs(g("dl_pm_w") - loss)
    err = {}
    for name, key in (("pca_map", "dl_map300_k10_w"), ("prior_free_H0", "dl_e1_a1_tuned_w"), ("prior_free_H6", "dl_e1_a2_tuned_w")):
        d = e_pm - np.abs(g(key) - loss)
        err[name] = {"mae_pct": round(100 * float(np.abs(g(key) - loss).mean()), 4), "prior_mean_mae_pct": round(100 * float(e_pm.mean()), 4),
                     "n_better": int((d > 0).sum()), "n": n, "wilcoxon_two_sided_p": float(f"{wilcoxon(d).pvalue:.3g}")}

    # 4. Can unseen-angle flux tell the reference surface from the mean mirror?
    disc, base = {}, {}
    for fw in ("H0", "H6"):
        b = base[fw] = load(T / f"baselines_{s}_{fw}_test.json")["balanced"]
        kl = {m: np.array([b[m]["per_mirror"][i]["kl"] for i in ids]) for m in ("prior_mean", "defl_ref")}
        disc[fw] = {"kl_reference": round(float(kl["defl_ref"].mean()), 4), "kl_prior_mean": round(float(kl["prior_mean"].mean()), 4),
                    "n_reference_better": int((kl["defl_ref"] < kl["prior_mean"]).sum()), "n": n}

    # 5. Filled deflectometry points: repeat the EP-1 contrasts on mirrors with a small filled share
    e1 = load(T / f"e1/e1_a1_tuned_{s}_K10_test.json")
    tbl = next(v for v in e1.values() if isinstance(v, dict) and isinstance(v.get(ids[0]), dict) and "normal_rmse_mrad" in v[ids[0]])
    rm = lambda t: np.array([t[i]["normal_rmse_mrad"] for i in ids])
    A, ideal, mean = rm(tbl), rm(base["H0"]["ideal"]["per_mirror"]), rm(base["H0"]["prior_mean"]["per_mirror"])
    f = np.array([fill[i] for i in ids])
    fills = {}
    for thr in (1.0, 0.05, 0.02):
        q = f <= thr
        fills[f"fill_le_{thr}"] = {"n": int(q.sum()), "gain_vs_ideal_mrad": round(float((ideal - A)[q].mean()), 4),
                                   "gain_vs_prior_mean_mrad": round(float((mean - A)[q].mean()), 4)}

    out["splits"][s] = {"n": n, "k20": k20, "ranking": ranking, "deviation_vs_loss": dev, "loss_error": err,
                        "flux_discrimination": disc, "fill_sensitivity": fills}

(ROOT / "results/posthoc_receiver_screening.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out["splits"], indent=None))
