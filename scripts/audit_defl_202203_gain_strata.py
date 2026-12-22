"""Exploratory (post-hoc) companion to audit_defl_campaign_202203.py: per-mirror Val #4b and Train Open #8 (alpha=1)
gain grouped by the exact selected deflectometry scan day, with that night's air temperature (Open-Meteo ERA5
archive, results/audit_defl_202203/wx_*.json). Train/Val only; Test is never read."""
import json,sys,numpy as np
sys.path.insert(0,'scripts')
from split_loader import select_best_deflectometry
T={'2021-09-08':18.6,'2021-09-09':19.1,'2022-03-03':4.9,'2023-02-06':3.7,'2023-02-08':-1.0,'2023-09-07':20.9,'2024-07-08':15.7}
pm_all=json.load(open('results/prior_mean_val_H6_deg3.json'))['splits']
from scipy.stats import spearmanr
for s in ['id_random','near_far','east_west']:
    kc=json.load(open(f'results/kcurve_{s}_H6_deg3_map300.json'))['by_k']['10']['map']['per_mirror']
    pmv=pm_all[s]['balanced']['prior_mean']['per_mirror']
    tr=json.load(open(f'results/open8/open8_{s}_train.json'))['per_mirror']
    out=[]
    for role,src in [('val',kc),('train',tr)]:
        for h,v in src.items():
            m=json.load(open(f'data/clean_pool/{h}/mirror_manifest.json'))
            day=select_best_deflectometry(m['deflectometry'],m['calibrations'])['datetime'][:10]
            g=pmv[h]['normal_rmse_mrad']-v['normal_rmse_mrad'] if role=='val' else v['by_alpha']['1']['gain_mrad']
            out.append((role,h,day,g))
    for role in ['val','train']:
        R=[o for o in out if o[0]==role]
        days=sorted(set(o[2] for o in R))
        print(s,role,' '.join(f"{d}({T[d]:+.0f}C):n={sum(o[2]==d for o in R)},g={np.mean([o[3] for o in R if o[2]==d]):+.3f}" for d in days))
        x=[T[o[2]] for o in R]; y=[o[3] for o in R]; r=spearmanr(x,y)
        print(f'   spearman(scan air T, gain) rho={r.correlation:+.2f} p={r.pvalue:.3g}')
