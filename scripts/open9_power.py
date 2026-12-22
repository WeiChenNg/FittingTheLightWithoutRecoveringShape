"""Open #9 P-1 power re-estimate (independent-review item 3). Train mirrors only, gap <= 30 d subset (Test-like
population). Bootstrap Test-size samples, one-sided permutation p for the partial Spearman, alpha 0.05.
Overall power is bounded: product of per-split powers (independent) <= overall <= min per-split (fully dependent);
the three Test sets overlap, so the truth lies between."""
import csv, json, sys
import numpy as np
sys.path.insert(0, "scripts")
from open9_null_model import partial_spearman

N_TEST = {"id_random": 37, "near_far": 45, "east_west": 67}  # QC'd downloaded + 11 triple-Test, upper bound
rng = np.random.default_rng(40042)


def perm_p(x, y, z, n_perm=200):
    r = partial_spearman(x, y, z)
    null = [partial_spearman(rng.permutation(x), y, z) for _ in range(n_perm)]
    return r, (1 + sum(v >= r for v in null)) / (n_perm + 1)


out = {}
for s, n in N_TEST.items():
    gap = {r["heliostat_id"]: float(r["gap_days"]) for r in csv.DictReader(open(f"data/splits/split_{s}.csv"))}
    pm = json.load(open(f"results/open8/open8_{s}_train.json"))["per_mirror"]
    ids = [h for h in pm if gap[h] <= 30]
    lr = np.array([np.log(pm[h]["S_kl"] / pm[h]["M_kl"]) for h in ids])
    g = np.array([pm[h]["by_alpha"]["1"]["gain_mrad"] for h in ids])
    pe = np.array([pm[h]["pm_normal_rmse_mrad"] for h in ids])
    r_full = partial_spearman(lr, g, pe)
    hits, rs = 0, []
    B = 300
    for _ in range(B):
        i = rng.choice(len(ids), size=n, replace=True)
        r, p = perm_p(lr[i], g[i], pe[i])
        rs.append(r); hits += p < 0.05
    out[s] = {"n_gap_le_30": len(ids), "partial_r_gap_le_30": r_full, "n_test": n, "power": hits / B,
              "boot_r_median": float(np.median(rs))}
    print(s, out[s])
pw = [v["power"] for v in out.values()]
out["overall_power_bounds"] = [float(np.prod(pw)), float(min(pw))]
print("overall bounds", out["overall_power_bounds"])
json.dump(out, open("results/open9_null/power_gap_le_30.json", "w"), indent=1)
