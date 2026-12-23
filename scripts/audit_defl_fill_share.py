"""Post-hoc descriptive input audit: share of ideal-filled points in PAINT deflectometry scans.

PAINT's `filled_measurement` replaces missing points with ideal normals (Phipps et al., 2026);
`raw_measurement` omits them. Both store the same per-point record, so the share is estimated as
1 - raw_bytes / filled_bytes. Only STAC metadata and HTTP HEAD sizes are read: no measurement is
downloaded, no error metric is computed and no verdict is touched. Splits are reported separately.
"""
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from split_loader import get_split_ids  # noqa: E402

BASE = "https://paint-database.org/WRI1030197"
SPLITS = ("id_random", "near_far", "east_west")
OUT = ROOT / "results" / "audit_defl_fill_share.json"


def _open(url, method="GET"):
    req = urllib.request.Request(url, method=method, headers={"User-Agent": "python-urllib"})
    return urllib.request.urlopen(req, timeout=20)


def fill_share(hid, path):
    name = Path(path).name
    stamp = re.search(r"\d{4}-\d\d-\d\dT\d\d-\d\d-\d\dZ", name).group(0)
    with _open(f"{BASE}/{hid}/Deflectometry/{hid}-deflectometry-collection-stac.json") as r:
        links = [l["href"] for l in json.load(r)["links"] if l.get("rel") == "item"]
    href = next(h for h in links if stamp in h)
    with _open(href) as r:
        assets = json.load(r)["assets"]
    assert assets["filled_measurement"]["href"].endswith(name), (hid, name)
    size = {}
    for key in ("raw_measurement", "filled_measurement"):
        with _open(assets[key]["href"], "HEAD") as r:
            size[key] = int(r.headers["Content-Length"])
    local = ROOT / path if not os.path.isabs(path) else Path(path)
    assert local.stat().st_size == size["filled_measurement"], (hid, "local/remote size differ")
    return hid, {"scan": name, **size, "fill_share": 1 - size["raw_measurement"] / size["filled_measurement"]}


def summary(ids, per):
    q = np.array([per[i]["fill_share"] for i in ids])
    return {"n": len(q), "median": float(np.median(q)), "mean": float(q.mean()), "p95": float(np.quantile(q, 0.95)),
            "max": float(q.max()), "n_gt_5pct": int((q > 0.05).sum()), "n_gt_10pct": int((q > 0.10).sum())}


def main():
    mirrors = torch.load(ROOT / "data/clean_pool/nurbs_8x8_deg3_cache_with_test.pt", map_location="cpu", weights_only=False)["mirrors"]
    groups = {s: get_split_ids(s, ["test"], allow_test=True) for s in SPLITS}
    assert [len(groups[s]) for s in SPLITS] == [37, 45, 67]
    train = [set(get_split_ids(s, ["train"])) for s in SPLITS]
    common = sorted(set.intersection(*train))
    ids = sorted(set().union(*groups.values(), common))
    with ThreadPoolExecutor(12) as ex:
        per = dict(ex.map(lambda i: fill_share(i, mirrors[i]["best_defl_path"]), ids))
    out = {"note": __doc__, "test": {s: summary(groups[s], per) for s in SPLITS},
           "train_in_all_three_splits": summary(common, per), "per_mirror": per}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("test", "train_in_all_three_splits")}, indent=1))
    print("top test:", sorted(((round(per[i]["fill_share"], 3), i) for i in set().union(*groups.values())), reverse=True)[:8])


if __name__ == "__main__":
    main()
