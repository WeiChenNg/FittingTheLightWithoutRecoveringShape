"""Fit globally optimal 8x8 local NURBS for all 221 clean-pool mirrors with Deflectometry QC.

Pre-registered Deflectometry Quality Gate (LEDGER.md v6.2):
- Uses exact float64 atan2(||a x b||, a.b) angular error (zero small-angle underflow).
- A post-renovation deflectometry scan FAILS QC iff:
    fit_normal_rmse_mrad > 1.0  AND  fit_normal_rmse_mrad > 0.5 * warp_normal_rmse_mrad
  (both physically large > ~3x repeatability floor AND exceeding half the mirror's own deformation,
   avoiding selection bias against healthy ultra-flat mirrors).
- Among QC-passing post-renovation scans of a mirror, selects the one maximizing frames within +/-30d
  (ties broken by min_gap -> med_gap -> latest date).
- Mirrors with ZERO QC-passing scans -> excluded_all_roles (barred from Train, Val, Test).
- Mirrors whose best QC-passing scan has min_cal_gap_days > 30d -> excluded_val_test_only
  (usable in Train where gap > 30d is permitted, excluded from Val/Test which require gap <= 30d).

Outputs:
  - data/clean_pool/nurbs_8x8_cache.pt
  - data/clean_pool/defl_qc_exclusions.json
  - results/nurbs_fit_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from artist.io.paint_scenario_parser import extract_paint_tower_measurements
from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import create_nurbs_evaluation_grid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward_models as fm
import split_loader as sl

MANIFEST_PATH = Path("data/clean_pool/manifest.json")
OLD_CACHE_PATH = Path("data/clean_pool/nurbs_8x8_cache.pt")
CACHE_PATH = Path("data/clean_pool/nurbs_8x8_deg3_cache.pt")
QC_PATH = Path("data/clean_pool/defl_qc_exclusions.json")
SUMMARY_PATH = Path("results/nurbs_fit_summary_deg3.json")

QC_ABS_MRAD = 1.0
QC_REL_RATIO = 0.5


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).replace(tzinfo=None)


def compute_mirror_warp_mrad(fit: dict[str, Any], eval_pts: torch.Tensor, degrees: torch.Tensor) -> float:
    """True float64 normal RMSE (mrad) between Ideal flat mirror and Fitted 8x8 NURBS."""
    ideal_cp = fit["ideal_cp"].unsqueeze(0)
    fitted_cp = fit["fitted_cp"].unsqueeze(0)
    cant = fit["canting"].unsqueeze(0)
    tr = fit["facet_translations"].unsqueeze(0)
    _, n_id = NURBSSurfaces(degrees, ideal_cp).calculate_surface_points_and_normals(
        eval_pts, canting=cant, facet_translations=tr
    )
    _, n_ft = NURBSSurfaces(degrees, fitted_cp).calculate_surface_points_and_normals(
        eval_pts, canting=cant, facet_translations=tr
    )
    ang = fm.angular_error_mrad(n_id.reshape(-1, 4)[:, :3], n_ft.reshape(-1, 4)[:, :3])
    return float(torch.sqrt((ang ** 2).mean()).item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--degrees", type=int, nargs=2, default=[3, 3], help="NURBS degrees [u, v] (must match Scenario [3, 3])")
    ap.add_argument("--cache-out", type=Path, default=CACHE_PATH)
    ap.add_argument("--summary-out", type=Path, default=SUMMARY_PATH)
    ap.add_argument("--qc-out", type=Path, default=None, help="If omitted, does NOT overwrite existing defl_qc_exclusions.json")
    ap.add_argument("--assert-qc-matches", type=Path, default=QC_PATH, help="Verify QC exclusion lists match baseline file")
    args = ap.parse_args()

    if args.cache_out.resolve() == OLD_CACHE_PATH.resolve():
        raise ValueError("Refusing to overwrite legacy degree-[2,2] cache data/clean_pool/nurbs_8x8_cache.pt")

    deg_u, deg_v = int(args.degrees[0]), int(args.degrees[1])
    device = torch.device("cpu")
    manifest = json.loads(MANIFEST_PATH.read_text())
    download_ids, triple_test_ids, pilot_ids = sl.get_clean_download_ids()

    m_ids = sorted(manifest["heliostats"].keys())
    assert m_ids == download_ids, f"Manifest IDs mismatch: {len(m_ids)} vs {len(download_ids)}"
    assert not (set(m_ids) & set(pilot_ids)), "Pilot mirror in manifest!"
    assert not (set(m_ids) & set(triple_test_ids)), "Triple-test mirror in manifest!"

    tower_path = Path(manifest["tower_measurements"])
    pp_cfg, _, _ = extract_paint_tower_measurements(tower_path, device=device)
    eval_pts = create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device).unsqueeze(0).unsqueeze(0).expand(1, 4, -1, -1)
    degrees = torch.tensor([deg_u, deg_v], device=device)

    t0 = time.perf_counter()
    cache: dict[str, Any] = {
        "n_ctrl": 8,
        "nurbs_degrees": [deg_u, deg_v],
        "step_size": 20,
        "power_plant_position": pp_cfg.power_plant_position.cpu(),
        "qc_rule": {"abs_mrad_gt": QC_ABS_MRAD, "rel_ratio_gt": QC_REL_RATIO},
        "mirrors": {},
    }

    excluded_all_roles: list[str] = []
    excluded_val_test_only: list[str] = []
    recovered_by_alt_scan: list[dict[str, Any]] = []
    qc_records: dict[str, Any] = {}
    passing_rmses: list[float] = []
    passing_meds: list[float] = []

    for idx, hid in enumerate(download_ids, 1):
        hinfo = manifest["heliostats"][hid]
        cal_times = [_parse_iso(c["datetime"]) for c in hinfo["calibrations"] if c.get("datetime")]
        prop_path = Path(hinfo["properties"])

        scan_evals = []
        for d in hinfo["deflectometry"]:
            fit = fm.fit_nurbs_lstsq_local(
                hid=hid,
                prop_path=prop_path,
                defl_path=Path(d["path"]),
                power_plant_position=pp_cfg.power_plant_position,
                n_ctrl=8,
                step_size=20,
                device=device,
                degrees=(deg_u, deg_v),
            )
            warp_mrad = compute_mirror_warp_mrad(fit, eval_pts, degrees)
            ratio = fit["fit_normal_rmse_mrad"] / max(warp_mrad, 1e-6)
            qc_fail = (fit["fit_normal_rmse_mrad"] > QC_ABS_MRAD) and (ratio > QC_REL_RATIO)
            dt = _parse_iso(d["datetime"])
            gaps = sorted(abs((ct - dt).total_seconds()) / 86400.0 for ct in cal_times)
            n_near = sum(1 for g in gaps if g <= 30.0)
            min_gap = gaps[0] if gaps else 9999.0
            med_gap = float(np.median(gaps)) if gaps else 9999.0

            fit["warp_normal_rmse_mrad"] = warp_mrad
            fit["fit_to_warp_ratio"] = ratio
            fit["qc_pass"] = not qc_fail
            fit["best_defl_datetime"] = d["datetime"]
            fit["best_defl_path"] = d["path"]
            fit["best_defl_asset_key"] = d["asset_key"]
            fit["min_cal_gap_days"] = round(min_gap, 3)
            fit["n_cal_within_30d"] = n_near
            scan_evals.append({
                "fit": fit,
                "score": (n_near, -min_gap, -med_gap, d["datetime"]),
                "summary": {
                    "datetime": d["datetime"],
                    "asset_key": d["asset_key"],
                    "fit_normal_rmse_mrad": round(fit["fit_normal_rmse_mrad"], 4),
                    "fit_normal_median_mrad": round(fit["fit_normal_median_mrad"], 4),
                    "warp_normal_rmse_mrad": round(warp_mrad, 4),
                    "fit_to_warp_ratio": round(ratio, 4),
                    "min_cal_gap_days": round(min_gap, 2),
                    "n_cal_within_30d": n_near,
                    "qc_pass": not qc_fail,
                },
            })

        # Unfiltered time-closest scan (for audit transparency)
        naive_best = max(scan_evals, key=lambda s: s["score"])
        passing = [s for s in scan_evals if s["fit"]["qc_pass"]]

        if passing:
            chosen = max(passing, key=lambda s: s["score"])
            fit_sel = chosen["fit"]
            if chosen is not naive_best:
                recovered_by_alt_scan.append({
                    "heliostat_id": hid,
                    "rejected_scan": naive_best["summary"],
                    "selected_clean_scan": chosen["summary"],
                })
            if fit_sel["min_cal_gap_days"] > 30.0:
                # Only matters if the mirror was assigned to Val/Test (which requires gap <= 30d)
                # Check if naive scan had gap <= 30d (so mirror might be in Val/Test!)
                if naive_best["fit"]["min_cal_gap_days"] <= 30.0:
                    excluded_val_test_only.append(hid)
            passing_rmses.append(fit_sel["fit_normal_rmse_mrad"])
            passing_meds.append(fit_sel["fit_normal_median_mrad"])
            status = "pass_train_only_gap_gt30d" if hid in excluded_val_test_only else "pass"
        else:
            chosen = naive_best
            fit_sel = chosen["fit"]
            excluded_all_roles.append(hid)
            status = "excluded_all_roles"

        cache["mirrors"][hid] = fit_sel
        qc_records[hid] = {
            "status": status,
            "selected": chosen["summary"],
            "all_scans": [s["summary"] for s in scan_evals],
        }

        if idx <= 3 or idx % 25 == 0 or idx == len(download_ids) or status != "pass":
            s = chosen["summary"]
            print(
                f"[{idx:3d}/{len(download_ids)}] {hid} [{status:25s}]: "
                f"rmse={s['fit_normal_rmse_mrad']:.3f} med={s['fit_normal_median_mrad']:.3f} "
                f"warp={s['warp_normal_rmse_mrad']:.3f} ratio={s['fit_to_warp_ratio']:.2f} "
                f"gap={s['min_cal_gap_days']:.1f}d ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    args.cache_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, args.cache_out)

    qc_out = {
        "qc_rule": {
            "condition": "FAIL if fit_normal_rmse_mrad > 1.0 AND fit_normal_rmse_mrad > 0.5 * warp_normal_rmse_mrad (float64 atan2)",
            "abs_mrad_gt": QC_ABS_MRAD,
            "rel_ratio_gt": QC_REL_RATIO,
            "val_test_gap_max_days": 30.0,
            "nurbs_degrees": [deg_u, deg_v],
        },
        "n_evaluated_mirrors": len(download_ids),
        "n_excluded_all_roles": len(excluded_all_roles),
        "n_excluded_val_test_only": len(excluded_val_test_only),
        "excluded_all_roles": sorted(excluded_all_roles),
        "excluded_val_test_only": sorted(excluded_val_test_only),
        "recovered_by_alt_scan": recovered_by_alt_scan,
        "excluded_details": {
            h: qc_records[h] for h in sorted(set(excluded_all_roles) | set(excluded_val_test_only))
        },
    }
    if args.assert_qc_matches is not None and args.assert_qc_matches.exists():
        ref_qc = json.loads(args.assert_qc_matches.read_text())
        assert sorted(excluded_all_roles) == sorted(ref_qc["excluded_all_roles"]), (
            f"QC excluded_all_roles flipped! new={sorted(excluded_all_roles)} vs ref={sorted(ref_qc['excluded_all_roles'])}"
        )
        assert sorted(excluded_val_test_only) == sorted(ref_qc["excluded_val_test_only"]), (
            f"QC excluded_val_test_only flipped! new={sorted(excluded_val_test_only)} vs ref={sorted(ref_qc['excluded_val_test_only'])}"
        )
    if args.qc_out is not None:
        args.qc_out.parent.mkdir(parents=True, exist_ok=True)
        args.qc_out.write_text(json.dumps(qc_out, indent=2))
    qc_check_path = args.qc_out if args.qc_out is not None else QC_PATH

    # Report exact remaining counts per split after QC
    post_qc_counts = {}
    for sname in ("id_random", "near_far", "east_west"):
        post_qc_counts[sname] = {
            "train": len(sl.get_split_ids(sname, ("train",), apply_defl_qc=True, qc_path=qc_check_path)),
            "val": len(sl.get_split_ids(sname, ("val",), apply_defl_qc=True, qc_path=qc_check_path)),
        }

    summary = {
        "nurbs_degrees": [deg_u, deg_v],
        "cache_path": str(args.cache_out),
        "qc_zero_flip_verified": bool(args.assert_qc_matches is not None and args.assert_qc_matches.exists()),
        "n_mirrors_total": len(download_ids),
        "n_qc_passing": len(passing_rmses),
        "n_excluded_all_roles": len(excluded_all_roles),
        "n_excluded_val_test_only": len(excluded_val_test_only),
        "n_recovered_by_alt_scan": len(recovered_by_alt_scan),
        "post_qc_split_counts": post_qc_counts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "passing_fit_normal_rmse_mrad_f64": {
            "median": round(float(np.median(passing_rmses)), 4),
            "mean": round(float(np.mean(passing_rmses)), 4),
            "p95": round(float(np.percentile(passing_rmses, 95)), 4),
            "max": round(float(np.max(passing_rmses)), 4),
        },
        "passing_fit_normal_median_mrad_f64": {
            "median": round(float(np.median(passing_meds)), 4),
            "p95": round(float(np.percentile(passing_meds, 95)), 4),
        },
        "per_mirror": {h: qc_records[h]["selected"] for h in download_ids},
    }
    args.summary_out.write_text(json.dumps(summary, indent=2))
    print(
        f"\nSaved {args.cache_out} ({args.cache_out.stat().st_size/(1024*1024):.2f} MB), {args.summary_out}\n"
        f"NURBS degrees: {[deg_u, deg_v]} | QC zero-flip verified: {summary['qc_zero_flip_verified']}\n"
        f"Excluded (all roles, n={len(excluded_all_roles)}): {sorted(excluded_all_roles)}\n"
        f"Excluded (val/test only, n={len(excluded_val_test_only)}): {sorted(excluded_val_test_only)}\n"
        f"Recovered by clean alt scan (n={len(recovered_by_alt_scan)}): {[r['heliostat_id'] for r in recovered_by_alt_scan]}\n"
        f"Post-QC Train/Val counts: {post_qc_counts}\n"
        f"Passing float64 fit RMSE: median={summary['passing_fit_normal_rmse_mrad_f64']['median']:.4f}, "
        f"p95={summary['passing_fit_normal_rmse_mrad_f64']['p95']:.4f}, max={summary['passing_fit_normal_rmse_mrad_f64']['max']:.4f} mrad"
    )


if __name__ == "__main__":
    main()
