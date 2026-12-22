"""Open #7 X11: independent CPU re-check of X8 (G selection, w, standardization, nested CV, reduced power) from saved never-Val training files only."""
import json, sys, numpy as np
sys.path.insert(0,"scripts")
from analyze_open7_train_exploration import clr_at_budget as clr, _stratified_5fold_indices as folds5, paired_bca_bootstrap_clr_diff as bca
import split_loader as sl
L=json.load(open("results/open7_exploration/7a_train_losses.json"))["by_scale"]["1.00"]["per_mirror"]
F=json.load(open("results/open7_exploration/7b_train_features.json"))["splits"]
A=json.load(open("results/open7_exploration/7a_train_prior_mean_losses.json"))
B=json.load(open("results/open7_exploration/open7_main_score_power.json"))
allval=set()
for s in ("id_random","near_far","east_west"): allval|=set(sl.get_split_ids(s,("val",)))
print("A keys split:", list(A["splits"]["id_random"].keys()))
def pmA(s):
    d=A["splits"][s]; d=d.get("by_scale",d); d=d.get("1.00",d); return d.get("per_mirror",d)
for s in ("id_random","near_far","east_west"):
    pa=pmA(s); ids=sorted(F[s]["per_mirror"])
    assert set(ids)==set(pa) and not (set(pa)&allval) and not (set(pa)&set(sl.PILOT_MIRRORS))
    y=np.array([L[i]["dl_truth_w"] for i in ids]); x=np.array([F[s]["per_mirror"][i]["f1_excess_pm_m"] for i in ids])
    k0=next(iter(pa)); 
    for g in ("dl_pm_w","one_minus_eta_pm_w"):
        G=np.array([pa[i][g] if g in pa[i] else 1-pa[i]["eta_pm_w"] for i in ids])
        z=lambda v:(v-v.mean())/v.std()
        grid=np.round(np.arange(0,2.0001,0.05),2); cl=[clr(y,z(G)+w*z(x)) for w in grid]
        w=grid[int(np.argmax(np.round(cl,12)))]
        fo=folds5(y); fc=[clr(y[te],G[te]) for tr,te in fo]
        # nested
        oof=[];
        for tr,te in fo:
            mg,sg,mx,sx=G[tr].mean(),G[tr].std(),x[tr].mean(),x[tr].std()
            cc=[clr(y[tr],(G[tr]-mg)/sg+ww*(x[tr]-mx)/sx) for ww in grid]; ww=grid[int(np.argmax(np.round(cc,12)))]
            oof.append(clr(y[te],(G[te]-mg)/sg+ww*(x[te]-mx)/sx))
        P=B["by_g_candidate"][g][s]["final_prereg_params"]
        print(f"{s:9s} {g:18s} fullG={clr(y,G):.4f} foldG_mean={np.mean(fc):.5f} w={w} (X8 {P['w']}) Gmu={G.mean():.6g}/{P['g_mean']} Gsd={G.std():.6g}/{P['g_std']} S_full={clr(y,z(G)+w*z(x)):.4f} nestedS_mean={np.mean(oof):.4f}")
    # small independent power check for the selected G
    G=np.array([1-pa[i]["eta_pm_w"] if "one_minus_eta_pm_w" not in pa[i] else pa[i]["one_minus_eta_pm_w"] for i in ids])
    P=B["by_g_candidate"]["one_minus_eta_pm_w"][s]["final_prereg_params"]
    S=(G-P["g_mean"])/P["g_std"]+P["w"]*(x-P["f1_excess_pm_mean"])/P["f1_excess_pm_std"]
    n=B["meta"]["val_sizes"][s]; rng=np.random.default_rng(7); v=[]
    for r in range(100):
        idx=rng.choice(len(ids),n,replace=False); o=bca(y[idx],S[idx],G[idx],n_boot=1000,seed=r)
        lo,hi=o.get("ci_low",o.get("lo")),o.get("ci_high",o.get("hi"))
        v.append("A" if lo>0.10 else "B" if hi<0.10 else "C")
    print("   indep power (100x1000) S vs G:", {c:v.count(c)/100 for c in "ABC"}, "keys:", list(o.keys())[:8])
