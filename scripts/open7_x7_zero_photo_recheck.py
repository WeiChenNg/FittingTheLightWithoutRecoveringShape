"""Open #7 X7: CPU re-check of X6 (zero-photo geometry vs photo width) from saved never-Val training files only. No Val, no GPU, no fitting."""
import json, numpy as np
from scipy.stats import spearmanr
L=json.load(open("results/open7_exploration/7a_train_losses.json"))["by_scale"]["1.00"]["per_mirror"]
F=json.load(open("results/open7_exploration/7b_train_features.json"))["splits"]
P=json.load(open("results/open7_exploration/open7_train_cv_power.json"))
def clr(score,loss,frac):
    n=len(loss); k=max(1,int(round(frac*n)))
    return loss[np.argsort(-score)[:k]].sum()/np.sort(loss)[::-1][:k].sum()
for s,d in F.items():
    ids=sorted(d["per_mirror"]); pm=d["per_mirror"]
    y=np.array([L[i]["dl_truth_w"] for i in ids])
    sc={"oracle":y,"r_m":np.array([pm[i]["r_m"] for i in ids]),
        "geo_1-eta_ideal":np.array([1-L[i]["eta_ideal_w"] for i in ids]),
        "geo_F1_pm":np.array([pm[i]["f1_pm_m"] for i in ids]),
        "photo_F1_raw":np.array([pm[i]["f1_raw_m"] for i in ids]),
        "photo_F1_excess_pm":np.array([pm[i]["f1_excess_pm_m"] for i in ids])}
    print(f"== {s} n={len(ids)}  loss share top20%={np.sort(y)[::-1][:round(.2*len(y))].sum()/y.sum():.2f}")
    for k,v in sc.items():
        print(f"  {k:20s} CLR@10={clr(v,y,.1):.3f} CLR@20={clr(v,y,.2):.3f} CLR@30={clr(v,y,.3):.3f}  rho={spearmanr(v,y)[0]:+.2f}")
    g=sc["geo_1-eta_ideal"]; top=np.zeros(len(g),bool); top[np.argsort(-g)[:int(round(.3*len(g)))]]=True
    print(f"  within geo top30% (n={top.sum()}): rho(F1_excess_pm, loss)={spearmanr(sc['photo_F1_excess_pm'][top],y[top])[0]:+.2f}")
    # decompose F1_raw gain over r_m
    a,b,c=clr(sc["photo_F1_raw"],y,.2),clr(sc["r_m"],y,.2),clr(g,y,.2)
    print(f"  F1_raw-r_m={a-b:+.3f}; geo-r_m={c-b:+.3f}; F1_raw-geo={a-c:+.3f}")
    ps=P["splits"][s]
    print("  power keys:", list(ps["power_sim_val_size"]["F1_raw_m"].keys()))
    print("  power F1_raw_m:", {k:v for k,v in ps["power_sim_val_size"]["F1_raw_m"].items() if not isinstance(v,(list,dict))})
    print("  top20 defect counts:", ps["top20_defect_counts"])
