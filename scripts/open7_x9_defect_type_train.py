"""Open #7 X9: defect-type (tilt vs detilt) distribution on saved never-Val training 7a losses only (CPU, no Val, no fitting)."""
import json, numpy as np
L = json.load(open("results/open7_exploration/7a_train_losses.json"))
ids_by = L["meta"]["per_split_ids"]
for scale in ("1.00",):  # tilt/detilt decomposition only stored at x1.00
    pm = L["by_scale"][scale]["per_mirror"]
    print(f"######## aperture x{scale}")
    for s, ids in [("union_138", sorted(pm))] + sorted(ids_by.items()):
        t = np.array([pm[i]["dl_tilt_w"] for i in ids]); d = np.array([pm[i]["dl_detilt_w"] for i in ids])
        y = np.array([pm[i]["dl_truth_w"] for i in ids])
        tp, dp = np.clip(t, 0, None), np.clip(d, 0, None)
        share = np.where(tp + dp > 0, tp / np.maximum(tp + dp, 1e-12), np.nan)
        k = int(round(0.2 * len(ids))); top = np.argsort(-y)[:k]
        add = (t + d) / np.where(y > 0, y, np.nan)
        print(f"== {s} n={len(ids)} top20%={k}")
        print(f"   neg tilt/detilt losses: {(t<0).sum()}/{(d<0).sum()}; additivity (tilt+detilt)/truth median={np.nanmedian(add):.2f} IQR=[{np.nanpercentile(add,25):.2f},{np.nanpercentile(add,75):.2f}]")
        print(f"   tilt share all: median={np.nanmedian(share):.2f}  p90={np.nanpercentile(share,90):.2f}  max={np.nanmax(share):.2f}")
        print(f"   tilt share top20%: median={np.nanmedian(share[top]):.2f} max={np.nanmax(share[top]):.2f}")
        for thr in (0.5, 0.4, 0.3, 0.2):
            print(f"   share>{thr}: all={int(np.nansum(share>thr))}  top20%={int(np.nansum(share[top]>thr))}")
        print(f"   field total loss share from tilt part (sum tilt+ / sum(tilt+ + detilt+)) = {tp.sum()/(tp.sum()+dp.sum()):.3f}")
