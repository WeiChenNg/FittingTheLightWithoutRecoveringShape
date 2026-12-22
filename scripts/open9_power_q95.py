"""Open #9 P-1 power with the null threshold (extends open9_power.py): same gap <= 30 d bootstrap and seed 40042, success
requires permutation p < 0.05 AND r_p > q95(n) from results/open9_null/q95_table.json. Train mirrors only."""
import csv, json, sys
import numpy as np
sys.path.insert(0, "scripts")
from open9_null_model import partial_spearman
q=json.load(open("results/open9_null/q95_table.json"))["splits"]
N_TEST = {"id_random": 37, "near_far": 45, "east_west": 67}
rng = np.random.default_rng(40042)
def perm_p(x, y, z, n_perm=200):
    r = partial_spearman(x, y, z)
    null = [partial_spearman(rng.permutation(x), y, z) for _ in range(n_perm)]
    return r, (1 + sum(v >= r for v in null)) / (n_perm + 1)
pw={}
for s, n in N_TEST.items():
    gap = {r["heliostat_id"]: float(r["gap_days"]) for r in csv.DictReader(open(f"data/splits/split_{s}.csv"))}
    pm = json.load(open(f"results/open8/open8_{s}_train.json"))["per_mirror"]
    ids = [h for h in pm if gap[h] <= 30]
    lr = np.array([np.log(pm[h]["S_kl"] / pm[h]["M_kl"]) for h in ids])
    g = np.array([pm[h]["by_alpha"]["1"]["gain_mrad"] for h in ids])
    pe = np.array([pm[h]["pm_normal_rmse_mrad"] for h in ids])
    t=q[s]["q95_by_n"][str(n)]["q95"]; a=b=0; B=300
    for _ in range(B):
        i = rng.choice(len(ids), size=n, replace=True)
        r, p = perm_p(lr[i], g[i], pe[i]); a+= p<0.05; b+= (p<0.05 and r>t)
    pw[s]=(a/B,b/B); print(s,n,t,pw[s])
v=[x[1] for x in pw.values()]; print("overall with threshold", np.prod(v), min(v))
json.dump({"per_split": {s: {"n_test": N_TEST[s], "power_perm_only": a, "power_with_q95": b} for s, (a, b) in pw.items()}, "overall_bounds_with_q95": [float(np.prod(v)), float(min(v))]}, open("results/open9_null/power_with_q95.json", "w"), indent=1)
