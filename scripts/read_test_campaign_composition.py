"""Covariate-only read of Test-mirror deflectometry campaign composition (researcher-approved 2026-12-16,
before Open #9 re-registration). Reads only split CSVs and mirror_manifest.json dates/timestamps:
no flux image, no deflectometry surface, no metric. Applies the same QC role rule as split_loader
(val_test_only exclusions) and the same select_best_deflectometry rule."""
import csv, collections, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from split_loader import select_best_deflectometry, load_defl_qc_exclusions, DEFL_QC_PATH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFSET = {"2022-03-03", "2023-02-08"}
qc = load_defl_qc_exclusions(DEFL_QC_PATH)
out = {}
for s in ["id_random", "near_far", "east_west"]:
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "data", "splits", f"split_{s}.csv"))) if r["split"] == "test"]
    c, missing, excluded = collections.Counter(), [], []
    for r in rows:
        h = r["heliostat_id"]
        if h in qc["all_roles"] or h in qc["val_test_only"]:
            excluded.append(h); continue
        mp = os.path.join(ROOT, "data", "clean_pool", h, "mirror_manifest.json")
        if not os.path.exists(mp):
            missing.append(h); continue
        m = json.load(open(mp))
        c[select_best_deflectometry(m["deflectometry"], m["calibrations"])["datetime"][:10]] += 1
    n = sum(c.values())
    out[s] = {"n_listed": len(rows), "n_qc_excluded_known": len(excluded), "n_not_downloaded": len(missing),
              "by_campaign": dict(sorted(c.items())), "n_offset_campaign": sum(v for k, v in c.items() if k in OFFSET)}
    print(s, out[s])
json.dump(out, open(os.path.join(ROOT, "results", "audit_defl_202203", "test_campaign_composition.json"), "w"), indent=1)
