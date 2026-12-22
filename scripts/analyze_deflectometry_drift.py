"""Quantify post-renovation deflectometry surface drift (noise floor) and inspect flux PNG scales.

Measures both:
1. Raw deflectometry point-cloud & surface-normal differences (z MAE/RMSE in mm, slope error in mrad,
   both raw and after per-facet mean piston/tilt removal to separate canting/mounting drift from shape warp).
2. Fitted NURBS control-point differences (8x8 and 10x10 per facet, matching iDLR and ARTIST defaults)
   plus exact NURBS tensor dimensions and fitting time.
3. Calibration PNG shapes and intensity statistics (-flux.png vs -flux-centered.png).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

from artist.io.paint_scenario_parser import (
    extract_paint_deflectometry_data,
    extract_paint_heliostat_properties,
    extract_paint_tower_measurements,
)
from artist.scenario.surface_generator import SurfaceGenerator
from artist.util import constants

MANIFEST_PATH = Path("data/pilot_open3/manifest.json")
OUT_JSON = Path("data/pilot_open3/deflectometry_drift_report.json")


def load_h5_facets(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    facets = []
    with h5py.File(path, "r") as f:
        for i in range(1, 5):
            g = f[f"facet{i}"]
            pts = np.asarray(g["surface_points"][()], dtype=np.float64)
            nrm = np.asarray(g["surface_normals"][()], dtype=np.float64)
            facets.append((pts, nrm))
    return facets


def compare_raw_deflectometry(path_a: Path, path_b: Path) -> dict[str, Any]:
    fa = load_h5_facets(path_a)
    fb = load_h5_facets(path_b)

    xy_max_diffs = []
    z_diffs_raw = []
    z_diffs_detrend = []
    angle_raw_mrad = []
    angle_detilt_mrad = []
    n_pts_a = []
    n_pts_b = []

    for (pa, na), (pb, nb) in zip(fa, fb):
        n_pts_a.append(len(pa))
        n_pts_b.append(len(pb))
        # Match by (x, y) nearest neighbor if grids differ, or direct if identical
        if len(pa) == len(pb) and np.max(np.abs(pa[:, :2] - pb[:, :2])) < 1e-6:
            xy_diff = float(np.max(np.abs(pa[:, :2] - pb[:, :2])))
            dz = pb[:, 2] - pa[:, 2]
            na_m, nb_m = na, nb
            xy_pts = pa[:, :2]
        else:
            tree = cKDTree(pb[:, :2])
            dists, idx = tree.query(pa[:, :2], k=1)
            mask = dists < 0.005  # within 5 mm in x-y
            xy_diff = float(np.median(dists[mask])) if np.any(mask) else float(np.median(dists))
            dz = pb[idx[mask], 2] - pa[mask, 2]
            na_m = na[mask]
            nb_m = nb[idx[mask]]
            xy_pts = pa[mask, :2]

        xy_max_diffs.append(xy_diff)
        z_diffs_raw.append(dz)

        # Remove per-facet piston + tip/tilt plane: dz ~ c0 + cx*x + cy*y
        A = np.column_stack([np.ones(len(dz)), xy_pts[:, 0], xy_pts[:, 1]])
        coef, *_ = np.linalg.lstsq(A, dz, rcond=None)
        dz_detrend = dz - A @ coef
        z_diffs_detrend.append(dz_detrend)

        # Normal angle difference in mrad
        na_u = na_m / np.linalg.norm(na_m, axis=-1, keepdims=True)
        nb_u = nb_m / np.linalg.norm(nb_m, axis=-1, keepdims=True)
        dots = np.clip(np.sum(na_u * nb_u, axis=-1), -1.0, 1.0)
        ang = np.arccos(dots) * 1000.0  # mrad
        angle_raw_mrad.append(ang)

        # Slope difference (nx/nz, ny/nz) with per-facet mean tilt removed
        sa = na_u[:, :2] / np.clip(na_u[:, 2:3], 1e-6, None)
        sb = nb_u[:, :2] / np.clip(nb_u[:, 2:3], 1e-6, None)
        ds = sb - sa
        ds_detilt = ds - np.mean(ds, axis=0, keepdims=True)
        ang_detilt = np.linalg.norm(ds_detilt, axis=-1) * 1000.0
        angle_detilt_mrad.append(ang_detilt)

    dz_all = np.concatenate(z_diffs_raw) * 1000.0  # mm
    dz_dt = np.concatenate(z_diffs_detrend) * 1000.0  # mm
    ang_all = np.concatenate(angle_raw_mrad)
    ang_dt = np.concatenate(angle_detilt_mrad)

    return {
        "n_points_per_facet_a": n_pts_a,
        "n_points_per_facet_b": n_pts_b,
        "xy_match_diff_m": max(xy_max_diffs),
        "z_mae_raw_mm": float(np.mean(np.abs(dz_all))),
        "z_rmse_raw_mm": float(np.sqrt(np.mean(dz_all**2))),
        "z_mae_detrend_mm": float(np.mean(np.abs(dz_dt))),
        "z_rmse_detrend_mm": float(np.sqrt(np.mean(dz_dt**2))),
        "normal_mae_raw_mrad": float(np.mean(ang_all)),
        "normal_rmse_raw_mrad": float(np.sqrt(np.mean(ang_all**2))),
        "normal_p95_raw_mrad": float(np.percentile(ang_all, 95)),
        "slope_rmse_detilt_mrad": float(np.sqrt(np.mean(ang_dt**2))),
        "slope_mae_detilt_mrad": float(np.mean(ang_dt)),
    }


def fit_nurbs_ctrl_points(
    hid: str,
    prop_path: Path,
    defl_path: Path,
    power_plant_pos: torch.Tensor,
    n_ctrl: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    _, facet_trans, canting, _, _, _ = extract_paint_heliostat_properties(
        heliostat_properties_path=prop_path,
        power_plant_position=power_plant_pos,
        device=device,
    )
    pts_list, nrm_list = extract_paint_deflectometry_data(
        heliostat_deflectometry_path=defl_path,
        number_of_facets=facet_trans.shape[0],
        device=device,
    )
    sg = SurfaceGenerator(
        number_of_control_points=torch.tensor([n_ctrl, n_ctrl], device=device),
        device=device,
    )
    # Match ARTIST default optimizer/scheduler for deflectometry fitting
    dummy = torch.zeros(1, requires_grad=True, device=device)
    opt = torch.optim.Adam([dummy], lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=20, min_lr=1e-6)
    t0 = time.perf_counter()
    surf_cfg = sg.generate_fitted_surface_config(
        heliostat_name=hid,
        facet_translation_vectors=facet_trans,
        canting=canting,
        surface_points_with_facets_list=pts_list,
        surface_normals_with_facets_list=nrm_list,
        optimizer=opt,
        scheduler=sched,
        deflectometry_step_size=100,
        fit_method=constants.fit_nurbs_from_normals,
        tolerance=1e-10,
        max_epoch=400,
        device=device,
    )
    dt = time.perf_counter() - t0
    # Stack control points: [4, n_ctrl, n_ctrl, 3]
    ctrl = torch.stack([fc.control_points for fc in surf_cfg.facet_list], dim=0).detach().cpu().numpy()
    return ctrl, dt


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cpu")
    manifest = json.loads(MANIFEST_PATH.read_text())
    pp_cfg, _, _ = extract_paint_tower_measurements(Path(manifest["tower_measurements"]), device=device)

    report: dict[str, Any] = {"pairs": [], "nurbs_fits": {}, "flux_png_stats": {}}

    print("=== 1. Raw Deflectometry Repeatability & Cross-Year Drift ===")
    for hid, hinfo in manifest["heliostats"].items():
        defls = hinfo["deflectometry"]
        prop_path = Path(hinfo["properties"])
        report["nurbs_fits"][hid] = {}

        # Fit 8x8 (iDLR) and 10x10 (ARTIST default) NURBS for every scan
        ctrls_by_grid: dict[int, list[np.ndarray]] = {8: [], 10: []}
        for n_ctrl in (8, 10):
            times = []
            for d in defls:
                ctrl, dt = fit_nurbs_ctrl_points(hid, prop_path, Path(d["path"]), pp_cfg.power_plant_position, n_ctrl, device)
                ctrls_by_grid[n_ctrl].append(ctrl)
                times.append(dt)
            report["nurbs_fits"][hid][f"{n_ctrl}x{n_ctrl}"] = {
                "shape": list(ctrls_by_grid[n_ctrl][0].shape),
                "n_params_total": int(ctrls_by_grid[n_ctrl][0].size),
                "n_z_params": int(4 * n_ctrl * n_ctrl),
                "n_free_xy_params_edge_locked": int(4 * (n_ctrl - 2) * (n_ctrl - 2) * 2),
                "n_free_total_artist_edge_locked": int(4 * n_ctrl * n_ctrl + 4 * (n_ctrl - 2) * (n_ctrl - 2) * 2),
                "mean_fit_time_s": float(np.mean(times)),
            }

        for i in range(len(defls)):
            for j in range(i + 1, len(defls)):
                da, db = defls[i], defls[j]
                t_a = datetime.fromisoformat(da["datetime"].replace("Z", "+00:00"))
                t_b = datetime.fromisoformat(db["datetime"].replace("Z", "+00:00"))
                days = (t_b - t_a).total_seconds() / 86400.0
                raw_m = compare_raw_deflectometry(Path(da["path"]), Path(db["path"]))

                nurbs_m = {}
                for n_ctrl in (8, 10):
                    ca = ctrls_by_grid[n_ctrl][i]
                    cb = ctrls_by_grid[n_ctrl][j]
                    # Compare z-component after removing per-facet mean z (since normal-only fit has arbitrary z piston)
                    za = ca[..., 2] - ca[..., 2].mean(axis=(1, 2), keepdims=True)
                    zb = cb[..., 2] - cb[..., 2].mean(axis=(1, 2), keepdims=True)
                    dz_mm = (zb - za) * 1000.0
                    nurbs_m[f"{n_ctrl}x{n_ctrl}_z_mae_mm"] = float(np.mean(np.abs(dz_mm)))
                    nurbs_m[f"{n_ctrl}x{n_ctrl}_z_rmse_mm"] = float(np.sqrt(np.mean(dz_mm**2)))

                entry = {
                    "heliostat_id": hid,
                    "date_a": da["datetime"][:10],
                    "date_b": db["datetime"][:10],
                    "delta_days": round(days, 1),
                    "raw": raw_m,
                    "nurbs": nurbs_m,
                }
                report["pairs"].append(entry)
                print(
                    f"[{hid}] {entry['date_a']} -> {entry['date_b']} ({days:5.1f} d) | "
                    f"raw z MAE={raw_m['z_mae_raw_mm']:.3f} mm (detrend {raw_m['z_mae_detrend_mm']:.3f} mm) | "
                    f"normal RMSE={raw_m['normal_rmse_raw_mrad']:.3f} mrad (detilt {raw_m['slope_rmse_detilt_mrad']:.3f} mrad) | "
                    f"NURBS 8x8 z MAE={nurbs_m['8x8_z_mae_mm']:.3f} mm, 10x10={nurbs_m['10x10_z_mae_mm']:.3f} mm"
                )

    print("\n=== 2. Calibration Flux PNG Statistics ===")
    for hid, hinfo in manifest["heliostats"].items():
        stats = {}
        for key in ("flux", "flux_centered"):
            shapes, mins, maxs, sums = [], [], [], []
            for c in hinfo["calibrations"]:
                arr = np.asarray(Image.open(c[key]), dtype=np.float32)
                shapes.append(arr.shape)
                mins.append(float(arr.min()))
                maxs.append(float(arr.max()))
                sums.append(float(arr.sum()))
            stats[key] = {
                "shapes": sorted(set(map(tuple, shapes))),
                "min_range": [min(mins), max(mins)],
                "max_range": [min(maxs), max(maxs)],
                "sum_range": [round(min(sums), 1), round(max(sums), 1)],
            }
            print(
                f"[{hid}] {key:13s}: shape={stats[key]['shapes']} "
                f"min={stats[key]['min_range']} max={stats[key]['max_range']} sum={stats[key]['sum_range']}"
            )
        report["flux_png_stats"][hid] = stats

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
