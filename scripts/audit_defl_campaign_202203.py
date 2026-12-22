"""Post-hoc audit of the PAINT 2022-03-03 deflectometry campaign (exploratory, zero GPU).

Motivation: after Open #8, Train/Val stratification showed Val mirrors whose selected
deflectometry is from 2022-03-03 have negative #4b gains. This script asks whether that
campaign carries a systematic surface offset, using only local Train/Val deflectometry
(never Test): per-facet curvature of every scan, and same-mirror scan-to-scan differences
against repeatability baselines (same night, consecutive days, multi-year).

Curvature model per facet (heliostat frame, z ~ up): slopes sx = -nx/nz, sy = -ny/nz,
fit sx = a + kx*x + cx*y, sy = b + cy*x + ky*y on centred points; k = (kx + ky)/2 in mrad/m.
"""
import csv
import glob
import itertools
import json
import os
from collections import defaultdict

import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POOL = os.path.join(ROOT, "data", "clean_pool")
OUT = os.path.join(ROOT, "results", "audit_defl_202203", "audit_defl_202203.json")


def facet_fit(points, normals):
    x = points[:, 0] - points[:, 0].mean()
    y = points[:, 1] - points[:, 1].mean()
    sx = -normals[:, 0] / normals[:, 2]
    sy = -normals[:, 1] / normals[:, 2]
    A = np.stack([np.ones_like(x), x, y], 1)
    cx, *_ = np.linalg.lstsq(A, sx, rcond=None)
    cy, *_ = np.linalg.lstsq(A, sy, rcond=None)
    res = np.concatenate([sx - A @ cx, sy - A @ cy])
    return {
        "tilt_x": cx[0] * 1e3, "tilt_y": cy[0] * 1e3,
        "kx": cx[1] * 1e3, "ky": cy[2] * 1e3, "twist": 0.5 * (cx[2] + cy[1]) * 1e3,
        "k": 0.5 * (cx[1] + cy[2]) * 1e3, "resid_rms": float(np.sqrt(np.mean(res**2)) * 1e3),
    }, A, np.stack([sx, sy], 1)


def load(path):
    with h5py.File(path) as h:
        return {f: (h[f]["surface_points"][:].astype(np.float64), h[f]["surface_normals"][:].astype(np.float64))
                for f in sorted(h.keys())}


def scan_date(path):
    return os.path.basename(path).split("-filled-")[1][:20]


def pair_diff(sa, sb):
    """Per-facet slope difference B - A decomposed into tilt / curvature / residual (mrad, mrad/m)."""
    out = []
    for f in sa:
        pa, na = sa[f]
        pb, nb = sb[f]
        assert np.abs(pa[:, :2] - pb[:, :2]).max() < 1e-9
        fa, A, Sa = facet_fit(pa, na)
        fb, _, Sb = facet_fit(pb, nb)
        d = Sb - Sa
        cx, *_ = np.linalg.lstsq(A, d[:, 0], rcond=None)
        cy, *_ = np.linalg.lstsq(A, d[:, 1], rcond=None)
        res = np.concatenate([d[:, 0] - A @ cx, d[:, 1] - A @ cy])
        out.append({
            "dk": fb["k"] - fa["k"], "dkx": fb["kx"] - fa["kx"], "dky": fb["ky"] - fa["ky"],
            "dtilt": float(np.hypot(cx[0], cy[0]) * 1e3),
            "rms_total": float(np.sqrt(np.mean(d**2)) * 1e3),
            "rms_resid": float(np.sqrt(np.mean(res**2)) * 1e3),
        })
    return out


def category(da, db):
    if da[:10] == db[:10]:
        return "same_night"
    if abs((np.datetime64(db[:10]) - np.datetime64(da[:10])).astype(int)) <= 3:
        return "within_3d"
    a, b = da[:7], db[:7]
    if "2022-03" in (a, b):
        return f"cross_{a}_vs_{b}"
    return "cross_other"


def main():
    meta = {r["heliostat_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data", "audit", "paint_deflectometry_audit.csv")))}
    per_scan, pairs = [], []
    for d in sorted(glob.glob(os.path.join(POOL, "*", "Deflectometry"))):
        hid = d.split(os.sep)[-2]
        files = sorted(glob.glob(os.path.join(d, "*.h5")))
        scans = {}
        for f in files:
            s = load(f)
            scans[f] = s
            fits = [facet_fit(*s[k])[0] for k in s]
            per_scan.append({
                "hid": hid, "date": scan_date(f), "campaign": scan_date(f)[:10],
                "canting": meta.get(hid, {}).get("canting_type", "?"),
                "east_m": float(meta[hid]["east_m"]) if hid in meta else None,
                "north_m": float(meta[hid]["north_m"]) if hid in meta else None,
                "k_mean": float(np.mean([x["k"] for x in fits])),
                "kx_mean": float(np.mean([x["kx"] for x in fits])),
                "ky_mean": float(np.mean([x["ky"] for x in fits])),
                "resid_rms_mean": float(np.mean([x["resid_rms"] for x in fits])),
                "facets": fits,
            })
        for fa, fb in itertools.combinations(files, 2):
            da, db = scan_date(fa), scan_date(fb)
            diffs = pair_diff(scans[fa], scans[fb])
            pairs.append({
                "hid": hid, "a": da, "b": db, "category": category(da, db),
                "canting": meta.get(hid, {}).get("canting_type", "?"),
                "dk_mean": float(np.mean([x["dk"] for x in diffs])),
                "dk_facets": [x["dk"] for x in diffs],
                "dtilt_mean": float(np.mean([x["dtilt"] for x in diffs])),
                "rms_total_mean": float(np.mean([x["rms_total"] for x in diffs])),
                "rms_resid_mean": float(np.mean([x["rms_resid"] for x in diffs])),
            })
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"per_scan": per_scan, "pairs": pairs}, open(OUT, "w"), indent=1)

    print("== per-scan mean facet curvature k (mrad/m) by campaign x canting (all local scans)")
    g = defaultdict(list)
    for s in per_scan:
        g[(s["campaign"], s["canting"])].append(s["k_mean"])
    for k in sorted(g):
        v = np.array(g[k])
        print(f"  {k[0]}  {k[1]:24s} n={len(v):3d}  k={v.mean():+.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}")
    print("\n== same-mirror pairs: dk = k(later) - k(earlier), mean over facets")
    g = defaultdict(list)
    for p in pairs:
        g[p["category"]].append(p)
    for c in sorted(g):
        P = g[c]
        dk = np.array([p["dk_mean"] for p in P])
        print(f"  {c:30s} n={len(P):3d}  dk={dk.mean():+.3f} (sd {dk.std(ddof=1) if len(P) > 1 else 0:.3f}, "
              f"range {dk.min():+.2f}..{dk.max():+.2f})  dtilt={np.mean([p['dtilt_mean'] for p in P]):.3f}  "
              f"rms_total={np.mean([p['rms_total_mean'] for p in P]):.3f}  rms_resid={np.mean([p['rms_resid_mean'] for p in P]):.3f}")
    print("\n== every pair involving 2022-03")
    for p in pairs:
        if "2022-03" in p["a"] or "2022-03" in p["b"]:
            print(f"  {p['hid']} {p['canting'][:8]} {p['a']} -> {p['b']}  dk={p['dk_mean']:+.3f}  facets="
                  + " ".join(f"{x:+.2f}" for x in p["dk_facets"]) + f"  rms_total={p['rms_total_mean']:.3f}")


if __name__ == "__main__":
    main()
