"""Root-cause diagnostics for Open #3 pilot anomalies:
1. Why is Mode A (motor-aligned) offset ~35 mrad on all 3 mirrors? (Check nominal motor vs inverse-kinematics motor & real focal spot)
2. Why does Deflectometry Reference have +75%..+130% peak flux bias despite 79-85% FluxAcc?
   - Check Monte Carlo noise (n_rays=20 vs 100 vs 300)
   - Check background pedestal in measured -flux-centered.png (pixel quantiles & fraction of sum outside spot)
   - Check spot physical width (std_x, std_y in meters) of predicted vs measured flux!
   - Check physical target size vs crop size (6m x 6m)!
3. Check Pure ARTIST learning rate sensitivity (lr=1e-4 vs 1e-3, plus z-only vs xyz).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from artist.flux import bitmap
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from PIL import Image

import forward_models as fm
from run_open3_demo import (
    BITMAP_RES,
    MANIFEST_PATH,
    build_and_load_scenario,
    flux_metrics,
    forward_trace,
    load_cal_tensors,
    normalize_density,
    normal_error_mrad,
    reconstruct_surface_fewshot,
    TEST_IDX,
    TRAIN_IDX_K1,
    TRAIN_IDX_K2,
)


def spot_stats(img: torch.Tensor, width_m: float, height_m: float) -> dict[str, float]:
    p = normalize_density(img.unsqueeze(0))[0]
    H, W = p.shape
    y = torch.linspace(-height_m / 2, height_m / 2, H)
    x = torch.linspace(-width_m / 2, width_m / 2, W)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    mx = (p * xx).sum()
    my = (p * yy).sum()
    sx = torch.sqrt(((xx - mx) ** 2 * p).sum())
    sy = torch.sqrt(((yy - my) ** 2 * p).sum())
    # Fraction of energy in pixels < 1% of max
    raw_max = img.max().clamp(min=1e-12)
    bg_frac = img[img < 0.02 * raw_max].sum() / img.sum().clamp(min=1e-12)
    nz_frac = (img > 0).float().mean()
    return {
        "max_p": float(p.max()),
        "sigma_x_m": float(sx),
        "sigma_y_m": float(sy),
        "bg_lt2pct_energy_frac": float(bg_frac),
        "nonzero_px_frac": float(nz_frac),
    }


def main() -> None:
    device = torch.device("cpu")
    manifest = json.loads(MANIFEST_PATH.read_text())
    tower_path = Path(manifest["tower_measurements"])

    print("=== DIAG 1: Kinematics Offset Root Cause (Motor vs Ideal IK Motor) ===")
    for hid, hinfo in manifest["heliostats"].items():
        sc = build_and_load_scenario(hid, Path(hinfo["properties"]), tower_path, "defl_latest", 8, 20, Path(hinfo["deflectometry"][-1]["path"]), device)
        hg = sc.heliostat_field.heliostat_groups[0]
        _, focal_spots, inc_dirs, motor_pos, mask, tidx = load_cal_tensors(hid, hinfo["calibrations"], sc, "flux", device)
        # Check what motor positions ARTIST's rigid-body kinematics predicts to hit the measured focal spot!
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        # Compare orientations from motor_pos vs ideal aiming at focal_spots
        ori_mot = hg.kinematics.motor_positions_to_orientations(motor_positions=motor_pos, device=device)
        ori_aim = hg.kinematics.incident_ray_directions_to_orientations(
            incident_ray_directions=inc_dirs, aim_points=focal_spots, device=device
        )
        # In ARTIST, heliostat unaligned normal in local frame is [0, 0, 1, 0] (check KinematicsReconstructor line 516!)
        n0 = torch.tensor([0.0, 0.0, 1.0, 0.0], device=device)
        n_mot = (ori_mot @ n0)[:, :3]
        n_aim = (ori_aim @ n0)[:, :3]
        ang_n_mrad = fm.angular_error_mrad(n_mot, n_aim)
        # Decompose into azimuth & elevation difference
        az_mot = torch.atan2(n_mot[:, 0], n_mot[:, 1]) * 1000.0
        az_aim = torch.atan2(n_aim[:, 0], n_aim[:, 1]) * 1000.0
        el_mot = torch.asin(n_mot[:, 2].clamp(-1, 1)) * 1000.0
        el_aim = torch.asin(n_aim[:, 2].clamp(-1, 1)) * 1000.0
        dist = torch.norm(focal_spots[0, :3] - hg.positions[0, :3]).item()
        print(
            f"[{hid}] dist={dist:5.1f}m | normal angle diff: mean={ang_n_mrad.mean():.2f} std={ang_n_mrad.std():.2f} mrad "
            f"(d_az={float((az_mot - az_aim).mean()):+.2f}±{float((az_mot - az_aim).std()):.2f}, "
            f"d_el={float((el_mot - el_aim).mean()):+.2f}±{float((el_mot - el_aim).std()):.2f} mrad) "
            f"| 2x beam shift ~ {2*ang_n_mrad.mean()*dist/1000:.2f}m"
        )
        # Also check kinematics rotation_deviation_parameters & optimizable actuator params in scenario!
        print(
            f"    rot_dev={hg.kinematics.rotation_deviation_parameters.detach().tolist()} | "
            f"act_opt={hg.kinematics.actuators.optimizable_parameters.detach().tolist()}"
        )

    print("\n=== DIAG 2: Peak Flux Bias Root Cause (MC Noise vs Spot Width vs Background Pedestal) ===")
    for hid in ("AA28", "AP35", "BA72"):
        hinfo = manifest["heliostats"][hid]
        defl_p = Path(hinfo["deflectometry"][-1]["path"])
        prop_p = Path(hinfo["properties"])
        for n_rays in (20, 100, 300):
            sc = build_and_load_scenario(hid, prop_p, tower_path, "defl_latest", 8, n_rays, defl_p, device)
            flux_c_gt, _, inc_dirs, _, _, tidx = load_cal_tensors(hid, hinfo["calibrations"], sc, "flux_centered", device)
            t_centers = sc.solar_tower.get_centers_of_target_areas(target_area_indices=tidx, device=device)
            with torch.no_grad():
                pred = forward_trace(sc, inc_dirs[:4], tidx[:4], "aim", aim_points=t_centers[:4], crop_centered=True, device=device)
            m = flux_metrics(pred, flux_c_gt[:4])
            st_pred = spot_stats(pred[0], 6.0, 6.0)
            st_gt = spot_stats(flux_c_gt[0], 6.0, 6.0)
            print(
                f"[{hid} rays={n_rays:3d}] PeakErr={m['peak_rel_err_pct_mean']:5.1f}% (bias {m['peak_signed_bias_pct_mean']:+6.1f}%) "
                f"Acc={m['flux_acc_pct_mean']:5.1f}% | "
                f"pred: max_p={st_pred['max_p']:.5f} sig=({st_pred['sigma_x_m']:.2f},{st_pred['sigma_y_m']:.2f})m bg={st_pred['bg_lt2pct_energy_frac']:.3f} | "
                f"gt: max_p={st_gt['max_p']:.5f} sig=({st_gt['sigma_x_m']:.2f},{st_gt['sigma_y_m']:.2f})m bg={st_gt['bg_lt2pct_energy_frac']:.3f}"
            )
            # Check what happens if we inspect target plane dimensions vs 6m crop!
            if n_rays == 20:
                planar = sc.solar_tower.target_areas[0]
                print(f"    Target planar dims (m): {planar.dimensions.tolist()} | tidx[:4]={tidx[:4].tolist()}")

    print("\n=== DIAG 3: Pure ARTIST LR Sensitivity on AA28 & BA72 (K=2) ===")
    for hid in ("AA28", "BA72"):
        hinfo = manifest["heliostats"][hid]
        defl_p = Path(hinfo["deflectometry"][-1]["path"])
        prop_p = Path(hinfo["properties"])
        sc_defl = build_and_load_scenario(hid, prop_p, tower_path, "defl_latest", 8, 20, defl_p, device)
        flux_c_gt, _, inc_dirs, _, _, tidx = load_cal_tensors(hid, hinfo["calibrations"], sc_defl, "flux_centered", device)
        t_centers = sc_defl.solar_tower.get_centers_of_target_areas(target_area_indices=tidx, device=device)
        for lr in (1e-4, 3e-4, 1e-3):
            sc_inv = build_and_load_scenario(hid, prop_p, tower_path, f"diag_lr{lr}", 8, 20, None, device)
            fit = reconstruct_surface_fewshot(
                sc_inv, flux_c_gt[TRAIN_IDX_K2], inc_dirs[TRAIN_IDX_K2], tidx[TRAIN_IDX_K2],
                epochs=60, lr=lr, weight_smooth=0.05, weight_ideal=0.01, device=device
            )
            with torch.no_grad():
                pred = forward_trace(sc_inv, inc_dirs[TEST_IDX], tidx[TEST_IDX], "aim", aim_points=t_centers[TEST_IDX], crop_centered=True, device=device)
            mc = flux_metrics(pred, flux_c_gt[TEST_IDX])
            ne = normal_error_mrad(sc_inv, sc_defl)
            print(
                f"[{hid} K=2 lr={lr:.0e}] trainKL {fit['init_train_kl']:.3f}->{fit['final_train_kl']:.3f} | "
                f"Unseen PeakErr={mc['peak_rel_err_pct_mean']:5.1f}% Acc={mc['flux_acc_pct_mean']:5.1f}% KL={mc['kl_mean']:.3f} | "
                f"3D NormalRMSE={ne['normal_rmse_mrad']:.2f} mrad"
            )


if __name__ == "__main__":
    main()
