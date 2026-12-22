"""Open #3 Empirical Benchmark: ARTIST Forward Ray-Tracing, Kinematics Decomposition, K=1/2 Inverse Demo & Timing.

Runs on the 3-mirror pilot subset (AA28 near ~43m, AP35 mid ~96m, BA72 far ~233m):
  Part A: Forward ray-tracing of Deflectometry Reference across 4 alignment/cropping modes
          (Motor+Full, FocalSpotAim+Full, Motor+CenteredCrop, TargetCenterAim+CenteredCrop)
          plus cross-year deflectometry flux-space noise floor.
  Part B: Pure ARTIST K=1 & K=2 inverse surface reconstruction (vs Ideal & Deflectometry Ref)
          evaluated on 10 held-out unseen solar angles + 3D surface normal error.
  Part C: Forward/backward wall-clock timing (n_rays=20 & 100, 8x8 & 10x10 NURBS) and exact tensor dims.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from artist.flux import bitmap
from artist.io.paint_calibration_parser import PaintCalibrationDataParser
from artist.io.paint_scenario_parser import (
    extract_paint_heliostats_fitted_surface,
    extract_paint_heliostats_ideal_surface,
    extract_paint_tower_measurements,
)
from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import create_nurbs_evaluation_grid
from artist.optim.loss import FocalSpotLoss, KLDivergenceLoss
from artist.optim.regularizers import IdealSurfaceRegularizer, SmoothnessRegularizer
from artist.optim.surface_reconstructor import SurfaceReconstructor
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from artist.scenario.h5_scenario_generator import H5ScenarioGenerator
from artist.scenario.scenario import Scenario
from artist.util import constants
from artist.util.config import LightSourceConfig, LightSourceListConfig

MANIFEST_PATH = Path("data/pilot_open3/manifest.json")
SCENARIO_DIR = Path("data/pilot_open3/scenarios")
OUT_JSON = Path("data/pilot_open3/open3_benchmark_report.json")

SEED = 42
SURF_PTS = torch.tensor([50, 50])
BITMAP_RES = torch.tensor([256, 256])
N_RAYS_DEMO = 20
N_CTRL_MAIN = 8  # iDLR uses 8x8; we also benchmark 10x10 (ARTIST default)
INV_EPOCHS = 60
INV_LR = 1e-3
# Split 12 azimuth-sorted calibrations: K=1 uses [5], K=2 uses [2, 9], Test uses the other 10 (all except 2, 9? Wait: to keep IDENTICAL test set for K=1 and K=2, hold out indices [0,1,3,4,6,7,8,10,11] + pick K=1 from [2] and K=2 from [2,9]!)
TRAIN_IDX_K1 = [2]
TRAIN_IDX_K2 = [2, 9]
TEST_IDX = [0, 1, 3, 4, 5, 6, 7, 8, 10, 11]  # 10 unseen angles shared by Ideal, K=1, K=2, DeflRef


def normalize_density(flux: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Normalize each [H, W] flux bitmap to unit integral (spatial flux density per pixel)."""
    s = flux.sum(dim=(-2, -1), keepdim=True).clamp(min=eps)
    return flux / s


def flux_metrics(pred: torch.Tensor, gt: torch.Tensor) -> dict[str, Any]:
    """Compute scale-invariant physical flux metrics on [N, H, W] bitmaps."""
    p_hat = normalize_density(pred)
    p_gt = normalize_density(gt)

    peak_hat = p_hat.amax(dim=(-2, -1))
    peak_gt = p_gt.amax(dim=(-2, -1)).clamp(min=1e-12)
    peak_rel_err = ((peak_hat - peak_gt).abs() / peak_gt) * 100.0  # %
    peak_signed_bias = ((peak_hat - peak_gt) / peak_gt) * 100.0  # %

    l1 = (p_hat - p_gt).abs().sum(dim=(-2, -1))
    flux_acc = (1.0 - 0.5 * l1) * 100.0  # % overlap, iDLR/ARTIST convention

    eps = 1e-12
    kl = (p_gt * (torch.log(p_gt + eps) - torch.log(p_hat + eps))).sum(dim=(-2, -1))

    return {
        "peak_rel_err_pct_mean": float(peak_rel_err.mean().item()),
        "peak_rel_err_pct_median": float(peak_rel_err.median().item()),
        "peak_signed_bias_pct_mean": float(peak_signed_bias.mean().item()),
        "flux_acc_pct_mean": float(flux_acc.mean().item()),
        "flux_acc_pct_median": float(flux_acc.median().item()),
        "l1_mean": float(l1.mean().item()),
        "kl_mean": float(kl.mean().item()),
        "kl_median": float(kl.median().item()),
        "per_sample_peak_rel_err_pct": [round(float(x), 3) for x in peak_rel_err.tolist()],
        "per_sample_flux_acc_pct": [round(float(x), 3) for x in flux_acc.tolist()],
        "per_sample_kl": [round(float(x), 4) for x in kl.tolist()],
    }


def build_and_load_scenario(
    hid: str,
    prop_path: Path,
    tower_path: Path,
    tag: str,
    n_ctrl: int,
    n_rays: int,
    defl_path: Path | None,
    device: torch.device,
) -> Scenario:
    SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    h5_path = SCENARIO_DIR / f"{hid}_{tag}_c{n_ctrl}_r{n_rays}.h5"
    pp_cfg, planar_cfg, cyl_cfg = extract_paint_tower_measurements(tower_path, device=device)

    ls_cfg = LightSourceListConfig([
        LightSourceConfig(
            light_source_key="sun_1",
            light_source_type=constants.sun_key,
            number_of_rays=n_rays,
            distribution_type=constants.light_source_distribution_is_normal,
            mean=0.0,
            covariance=4.3681e-06,
        )
    ])

    ctrl_tensor = torch.tensor([n_ctrl, n_ctrl], device=device)
    if defl_path is None:
        hlist_cfg, proto_cfg = extract_paint_heliostats_ideal_surface(
            paths=[(hid, prop_path)],
            power_plant_position=pp_cfg.power_plant_position,
            number_of_nurbs_control_points=ctrl_tensor,
            device=device,
        )
    else:
        dummy = torch.zeros(1, requires_grad=True, device=device)
        opt = torch.optim.Adam([dummy], lr=1e-3)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=20, min_lr=1e-6)
        hlist_cfg, proto_cfg = extract_paint_heliostats_fitted_surface(
            paths=[(hid, prop_path, defl_path)],
            power_plant_position=pp_cfg.power_plant_position,
            nurbs_fit_optimizer=opt,
            nurbs_fit_scheduler=sched,
            number_of_nurbs_control_points=ctrl_tensor,
            deflectometry_step_size=100,
            nurbs_fit_method=constants.fit_nurbs_from_normals,
            nurbs_fit_tolerance=1e-10,
            nurbs_fit_max_epoch=400,
            device=device,
        )

    gen = H5ScenarioGenerator(
        file_path=h5_path,
        power_plant_config=pp_cfg,
        target_area_list_planar_config=planar_cfg,
        target_area_list_cylindrical_config=cyl_cfg,
        light_source_list_config=ls_cfg,
        heliostat_list_config=hlist_cfg,
        prototype_config=proto_cfg,
    )
    gen.generate_scenario()

    with h5py.File(h5_path, "r") as f:
        scenario = Scenario.load_scenario_from_hdf5(
            scenario_file=f,
            number_of_surface_points_per_facet=SURF_PTS,
            device=device,
        )
    return scenario


def load_cal_tensors(
    hid: str,
    cal_entries: list[dict[str, Any]],
    scenario: Scenario,
    image_key: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    parser = PaintCalibrationDataParser()
    hg = scenario.heliostat_field.heliostat_groups[0]
    prop_paths = [Path(c["properties"]) for c in cal_entries]
    img_paths = [Path(c[image_key]) for c in cal_entries]
    return parser.parse_data_for_reconstruction(
        heliostat_data_mapping=[(hid, prop_paths, img_paths)],
        heliostat_group=hg,
        scenario=scenario,
        bitmap_resolution=BITMAP_RES,
        device=device,
    )


def forward_trace(
    scenario: Scenario,
    incident_ray_directions: torch.Tensor,
    target_area_indices: torch.Tensor,
    align_mode: str,
    motor_positions: torch.Tensor | None = None,
    aim_points: torch.Tensor | None = None,
    crop_centered: bool = False,
    device: torch.device = torch.device("cpu"),
    seed: int = SEED,
) -> torch.Tensor:
    """Run forward ray tracing for a single-heliostat scenario across N samples."""
    hg = scenario.heliostat_field.heliostat_groups[0]
    n_samples = incident_ray_directions.shape[0]
    mask = torch.tensor([n_samples], dtype=torch.int32, device=device)

    hg.activate_heliostats(active_heliostats_mask=mask, device=device)
    if align_mode == "motor":
        assert motor_positions is not None
        hg.align_surfaces_with_motor_positions(
            motor_positions=motor_positions,
            active_heliostats_mask=mask,
            device=device,
        )
    elif align_mode == "aim":
        assert aim_points is not None
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_points,
            incident_ray_directions=incident_ray_directions,
            active_heliostats_mask=mask,
            device=device,
        )
    else:
        raise ValueError(align_mode)

    rt = HeliostatRayTracer(
        scenario=scenario,
        heliostat_group=hg,
        blocking_active=False,
        batch_size=n_samples,
        random_seed=seed,
        bitmap_resolution=BITMAP_RES,
        dni=None,
    )
    flux, _, _, _ = rt.trace_rays(
        incident_ray_directions=incident_ray_directions,
        active_heliostats_mask=mask,
        target_area_indices=target_area_indices,
        device=device,
    )
    if crop_centered:
        flux = bitmap.crop_flux_distributions_around_center(
            flux_distributions=flux,
            solar_tower=scenario.solar_tower,
            target_area_indices=target_area_indices,
            device=device,
        )
    return flux


def reconstruct_surface_fewshot(
    scenario: Scenario,
    flux_train: torch.Tensor,
    inc_train: torch.Tensor,
    target_idx_train: torch.Tensor,
    epochs: int = INV_EPOCHS,
    lr: float = INV_LR,
    weight_smooth: float = 0.05,
    weight_ideal: float = 0.01,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Run Pure ARTIST differentiable surface reconstruction on K training images (starting from Ideal)."""
    hg = scenario.heliostat_field.heliostat_groups[0]
    k = flux_train.shape[0]
    mask = torch.tensor([k], dtype=torch.int32, device=device)

    eval_pts = (
        create_nurbs_evaluation_grid(number_of_evaluation_points=SURF_PTS, device=device)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(k, hg.number_of_facets_per_heliostat, -1, -1)
    )
    with torch.no_grad():
        orig_ctrl = hg.nurbs_control_points.clone()

    hg.nurbs_control_points.requires_grad_(True)
    opt = torch.optim.Adam([hg.nurbs_control_points], lr=lr)
    kl_loss_fn = KLDivergenceLoss()
    smooth_reg = SmoothnessRegularizer(reduction_dimensions=(1,))
    ideal_reg = IdealSurfaceRegularizer(reduction_dimensions=(1,))

    aim_centers = scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=target_idx_train, device=device
    )

    step_times = []
    loss_hist = []
    t_total0 = time.perf_counter()

    for ep in range(epochs):
        t0 = time.perf_counter()
        opt.zero_grad()

        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        nurbs = NURBSSurfaces(
            degrees=hg.nurbs_degrees,
            control_points=hg.active_nurbs_control_points,
            device=device,
        )
        pts, nrms = nurbs.calculate_surface_points_and_normals(
            evaluation_points=eval_pts,
            canting=hg.active_canting,
            facet_translations=hg.active_facet_translations,
            device=device,
        )
        hg.active_surface_points = pts.reshape(k, -1, 4)
        hg.active_surface_normals = nrms.reshape(k, -1, 4)

        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_centers,
            incident_ray_directions=inc_train,
            active_heliostats_mask=mask,
            device=device,
        )
        rt = HeliostatRayTracer(
            scenario=scenario,
            heliostat_group=hg,
            blocking_active=False,
            batch_size=k,
            random_seed=SEED,
            bitmap_resolution=BITMAP_RES,
            dni=None,
        )
        pred_full, _, _, _ = rt.trace_rays(
            incident_ray_directions=inc_train,
            active_heliostats_mask=mask,
            target_area_indices=target_idx_train,
            device=device,
        )
        pred_crop = bitmap.crop_flux_distributions_around_center(
            flux_distributions=pred_full,
            solar_tower=scenario.solar_tower,
            target_area_indices=target_idx_train,
            device=device,
        )

        flux_loss = kl_loss_fn(
            prediction=pred_crop,
            ground_truth=flux_train,
            reduction_dimensions=(1, 2),
        ).mean()

        s_loss = smooth_reg(
            current_control_points=hg.nurbs_control_points,
            original_control_points=orig_ctrl,
            device=device,
        ).mean()
        i_loss = ideal_reg(
            current_control_points=hg.nurbs_control_points,
            original_control_points=orig_ctrl,
            device=device,
        ).mean()

        # Dynamic balancing matching ARTIST SurfaceReconstructor
        eps = 1e-12
        alpha = weight_smooth * flux_loss.detach() / (s_loss.detach() + eps)
        beta = weight_ideal * flux_loss.detach() / (i_loss.detach() + eps)
        total_loss = flux_loss + alpha * s_loss + beta * i_loss

        total_loss.backward()
        hg.nurbs_control_points.grad = SurfaceReconstructor.lock_control_points_on_outer_edges(
            gradients=hg.nurbs_control_points.grad, device=device
        )
        opt.step()
        step_times.append(time.perf_counter() - t0)
        loss_hist.append(float(flux_loss.detach().item()))

    total_time = time.perf_counter() - t_total0

    # Sync updated NURBS back into hg.surface_points / surface_normals for evaluation
    with torch.no_grad():
        hg.nurbs_control_points.requires_grad_(False)
        eval_single = (
            create_nurbs_evaluation_grid(number_of_evaluation_points=SURF_PTS, device=device)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(1, hg.number_of_facets_per_heliostat, -1, -1)
        )
        nurbs = NURBSSurfaces(
            degrees=hg.nurbs_degrees,
            control_points=hg.nurbs_control_points,
            device=device,
        )
        pts, nrms = nurbs.calculate_surface_points_and_normals(
            evaluation_points=eval_single,
            canting=hg.canting,
            facet_translations=hg.facet_translations,
            device=device,
        )
        hg.surface_points = pts.reshape(1, -1, 4)
        hg.surface_normals = nrms.reshape(1, -1, 4)

    return {
        "k": k,
        "epochs": epochs,
        "total_time_s": round(total_time, 3),
        "mean_step_s": round(float(np.mean(step_times)), 4),
        "init_train_kl": round(loss_hist[0], 5),
        "final_train_kl": round(loss_hist[-1], 5),
    }


def normal_error_mrad(sc_a: Scenario, sc_b: Scenario) -> dict[str, float]:
    """Compare surface_normals [1, 10000, 4] of two scenarios using float64 atan2(||a x b||, a.b)."""
    na = sc_a.heliostat_field.heliostat_groups[0].surface_normals[0, :, :3].detach().to(torch.float64)
    nb = sc_b.heliostat_field.heliostat_groups[0].surface_normals[0, :, :3].detach().to(torch.float64)
    na = torch.nn.functional.normalize(na, dim=-1)
    nb = torch.nn.functional.normalize(nb, dim=-1)
    cross = torch.linalg.norm(torch.linalg.cross(na, nb, dim=-1), dim=-1)
    dot = (na * nb).sum(dim=-1)
    ang = torch.atan2(cross, dot) * 1000.0  # mrad
    return {
        "normal_mae_mrad": round(float(ang.mean().item()), 4),
        "normal_rmse_mrad": round(float(torch.sqrt((ang**2).mean()).item()), 4),
    }


def run_timing_benchmark(
    hid: str,
    prop_path: Path,
    tower_path: Path,
    cal_entries: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Measure forward and forward+backward latency for n_rays in (20, 100) and n_ctrl in (8, 10)."""
    timings: dict[str, Any] = {}
    for n_ctrl in (8, 10):
        for n_rays in (20, 100):
            key = f"ctrl_{n_ctrl}x{n_ctrl}_rays_{n_rays}"
            sc = build_and_load_scenario(hid, prop_path, tower_path, "timing_ideal", n_ctrl, n_rays, None, device)
            hg = sc.heliostat_field.heliostat_groups[0]
            flux_c, _, inc, _, _, tidx = load_cal_tensors(hid, cal_entries, sc, "flux_centered", device)
            aim_centers = sc.solar_tower.get_centers_of_target_areas(target_area_indices=tidx, device=device)

            # Warmup + 1-angle forward
            with torch.no_grad():
                _ = forward_trace(sc, inc[:1], tidx[:1], "aim", aim_points=aim_centers[:1], crop_centered=True, device=device)
                t0 = time.perf_counter()
                _ = forward_trace(sc, inc[:1], tidx[:1], "aim", aim_points=aim_centers[:1], crop_centered=True, device=device)
                t_fwd_1 = time.perf_counter() - t0

                t0 = time.perf_counter()
                _ = forward_trace(sc, inc[:10], tidx[:10], "aim", aim_points=aim_centers[:10], crop_centered=True, device=device)
                t_fwd_10 = time.perf_counter() - t0

            # 1 forward+backward step for K=1 and K=2
            step_stats = {}
            for k in (1, 2):
                sc_k = build_and_load_scenario(hid, prop_path, tower_path, f"timing_k{k}", n_ctrl, n_rays, None, device)
                res_k = reconstruct_surface_fewshot(
                    sc_k, flux_c[:k], inc[:k], tidx[:k], epochs=3, lr=INV_LR, device=device
                )
                step_stats[f"k{k}_step_s"] = res_k["mean_step_s"]

            timings[key] = {
                "nurbs_shape": list(hg.nurbs_control_points.shape),
                "n_rays_per_img": int(4 * int(SURF_PTS[0]) * int(SURF_PTS[1]) * n_rays),
                "fwd_1_angle_s": round(t_fwd_1, 4),
                "fwd_10_angles_s": round(t_fwd_10, 4),
                **step_stats,
            }
            print(
                f"[Timing {key}] shape={timings[key]['nurbs_shape']} "
                f"fwd(1)={t_fwd_1:.3f}s fwd(10)={t_fwd_10:.3f}s "
                f"step(K=1)={step_stats['k1_step_s']:.3f}s step(K=2)={step_stats['k2_step_s']:.3f}s"
            )
    return timings


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cpu")
    manifest = json.loads(MANIFEST_PATH.read_text())
    tower_path = Path(manifest["tower_measurements"])

    report: dict[str, Any] = {
        "env": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "device": str(device),
            "dtype": "float32",
            "surface_points_per_facet": SURF_PTS.tolist(),
            "bitmap_resolution": BITMAP_RES.tolist(),
            "n_rays_demo": N_RAYS_DEMO,
            "n_ctrl_main": N_CTRL_MAIN,
            "inv_epochs": INV_EPOCHS,
            "seed": SEED,
            "train_idx_k1": TRAIN_IDX_K1,
            "train_idx_k2": TRAIN_IDX_K2,
            "test_idx": TEST_IDX,
        },
        "heliostats": {},
    }

    for hid, hinfo in manifest["heliostats"].items():
        print(f"\n==================== {hid} ====================")
        prop_path = Path(hinfo["properties"])
        defls = hinfo["deflectometry"]
        defl_latest = Path(defls[-1]["path"])
        defl_prev = Path(defls[0]["path"])
        cals = hinfo["calibrations"]

        sc_defl = build_and_load_scenario(hid, prop_path, tower_path, "defl_latest", N_CTRL_MAIN, N_RAYS_DEMO, defl_latest, device)
        sc_prev = build_and_load_scenario(hid, prop_path, tower_path, "defl_prev", N_CTRL_MAIN, N_RAYS_DEMO, defl_prev, device)
        sc_ideal = build_and_load_scenario(hid, prop_path, tower_path, "ideal", N_CTRL_MAIN, N_RAYS_DEMO, None, device)

        flux_full_gt, focal_spots, inc_dirs, motor_pos, _, tidx = load_cal_tensors(hid, cals, sc_defl, "flux", device)
        flux_cent_gt, _, _, _, _, _ = load_cal_tensors(hid, cals, sc_defl, "flux_centered", device)
        target_centers = sc_defl.solar_tower.get_centers_of_target_areas(target_area_indices=tidx, device=device)
        focal_loss_fn = FocalSpotLoss(scenario=sc_defl)

        # ---- PART A: Deflectometry Reference Forward & Kinematics Decomposition (all 12 angles) ----
        with torch.no_grad():
            pred_A = forward_trace(sc_defl, inc_dirs, tidx, "motor", motor_positions=motor_pos, crop_centered=False, device=device)
            pred_B = forward_trace(sc_defl, inc_dirs, tidx, "aim", aim_points=focal_spots, crop_centered=False, device=device)
            pred_C = forward_trace(sc_defl, inc_dirs, tidx, "motor", motor_positions=motor_pos, crop_centered=True, device=device)
            pred_D = forward_trace(sc_defl, inc_dirs, tidx, "aim", aim_points=target_centers, crop_centered=True, device=device)
            # Cross-year deflectometry sim-vs-sim flux noise floor (centered)
            pred_prev_D = forward_trace(sc_prev, inc_dirs, tidx, "aim", aim_points=target_centers, crop_centered=True, device=device)

        fs_err_A = focal_loss_fn(prediction=pred_A, ground_truth=flux_full_gt, target_area_indices=tidx, device=device)
        fs_err_B = focal_loss_fn(prediction=pred_B, ground_truth=flux_full_gt, target_area_indices=tidx, device=device)

        mA = flux_metrics(pred_A, flux_full_gt)
        mB = flux_metrics(pred_B, flux_full_gt)
        mC = flux_metrics(pred_C, flux_cent_gt)
        mD = flux_metrics(pred_D, flux_cent_gt)
        m_drift_flux = flux_metrics(pred_prev_D, pred_D)

        kin_l1_frac = (mA["l1_mean"] - mB["l1_mean"]) / max(mA["l1_mean"], 1e-12) * 100.0
        kin_kl_frac = (mA["kl_mean"] - mB["kl_mean"]) / max(mA["kl_mean"], 1e-12) * 100.0

        print(f"[{hid}] Part A (DeflRef, 12 angles):")
        print(f"  Mode A (Motor + Full, uncentered):      Centroid={fs_err_A.mean():.3f}m (med {fs_err_A.median():.3f}m) | PeakErr={mA['peak_rel_err_pct_mean']:.1f}% (bias {mA['peak_signed_bias_pct_mean']:+.1f}%) | FluxAcc={mA['flux_acc_pct_mean']:.1f}% | KL={mA['kl_mean']:.3f}")
        print(f"  Mode B (FocalAim + Full, no-kin err):   Centroid={fs_err_B.mean():.3f}m (med {fs_err_B.median():.3f}m) | PeakErr={mB['peak_rel_err_pct_mean']:.1f}% (bias {mB['peak_signed_bias_pct_mean']:+.1f}%) | FluxAcc={mB['flux_acc_pct_mean']:.1f}% | KL={mB['kl_mean']:.3f}")
        print(f"  Mode C (Motor + Centered 6m Crop):      PeakErr={mC['peak_rel_err_pct_mean']:.1f}% (bias {mC['peak_signed_bias_pct_mean']:+.1f}%) | FluxAcc={mC['flux_acc_pct_mean']:.1f}% | KL={mC['kl_mean']:.3f}")
        print(f"  Mode D (ARTIST Default Aim + 6m Crop):  PeakErr={mD['peak_rel_err_pct_mean']:.1f}% (bias {mD['peak_signed_bias_pct_mean']:+.1f}%) | FluxAcc={mD['flux_acc_pct_mean']:.1f}% | KL={mD['kl_mean']:.3f}")
        print(f"  Kinematics Share of Full-Target Error:  L1 share={kin_l1_frac:.1f}%, KL share={kin_kl_frac:.1f}%")
        print(f"  Cross-Year Defl Flux Drift (sim vs sim): PeakErr={m_drift_flux['peak_rel_err_pct_mean']:.1f}% | FluxAcc={m_drift_flux['flux_acc_pct_mean']:.1f}% | KL={m_drift_flux['kl_mean']:.4f}")

        # ---- PART B: Few-Shot Inverse Reconstruction (K=1, K=2) vs Ideal vs DeflRef on 10 Unseen Angles ----
        sc_k1 = build_and_load_scenario(hid, prop_path, tower_path, "inv_k1", N_CTRL_MAIN, N_RAYS_DEMO, None, device)
        sc_k2 = build_and_load_scenario(hid, prop_path, tower_path, "inv_k2", N_CTRL_MAIN, N_RAYS_DEMO, None, device)

        fit_k1 = reconstruct_surface_fewshot(
            sc_k1, flux_cent_gt[TRAIN_IDX_K1], inc_dirs[TRAIN_IDX_K1], tidx[TRAIN_IDX_K1], device=device
        )
        fit_k2 = reconstruct_surface_fewshot(
            sc_k2, flux_cent_gt[TRAIN_IDX_K2], inc_dirs[TRAIN_IDX_K2], tidx[TRAIN_IDX_K2], device=device
        )

        # Evaluate all 4 models on the 10 shared unseen test angles
        inc_te = inc_dirs[TEST_IDX]
        tidx_te = tidx[TEST_IDX]
        aim_c_te = target_centers[TEST_IDX]
        aim_fs_te = focal_spots[TEST_IDX]
        mot_te = motor_pos[TEST_IDX]
        gt_cent_te = flux_cent_gt[TEST_IDX]
        gt_full_te = flux_full_gt[TEST_IDX]

        models = {
            "ideal": sc_ideal,
            "pure_artist_k1": sc_k1,
            "pure_artist_k2": sc_k2,
            "deflectometry_ref": sc_defl,
        }
        eval_unseen: dict[str, Any] = {}
        print(f"[{hid}] Part B (10 Unseen Angles | K=1 fit {fit_k1['total_time_s']}s, K=2 fit {fit_k2['total_time_s']}s):")
        for mname, sc_m in models.items():
            with torch.no_grad():
                p_cent = forward_trace(sc_m, inc_te, tidx_te, "aim", aim_points=aim_c_te, crop_centered=True, device=device)
                p_full_aim = forward_trace(sc_m, inc_te, tidx_te, "aim", aim_points=aim_fs_te, crop_centered=False, device=device)
                p_full_mot = forward_trace(sc_m, inc_te, tidx_te, "motor", motor_positions=mot_te, crop_centered=False, device=device)
            mc = flux_metrics(p_cent, gt_cent_te)
            mfa = flux_metrics(p_full_aim, gt_full_te)
            mfm = flux_metrics(p_full_mot, gt_full_te)
            nrm_e = normal_error_mrad(sc_m, sc_defl)
            eval_unseen[mname] = {
                "centered_6m": mc,
                "full_focal_aimed": mfa,
                "full_motor_uncalibrated": mfm,
                "normal_vs_defl": nrm_e,
            }
            print(
                f"  {mname:18s} | Cent PeakErr={mc['peak_rel_err_pct_mean']:5.1f}% (med {mc['peak_rel_err_pct_median']:4.1f}%) "
                f"Acc={mc['flux_acc_pct_mean']:5.1f}% KL={mc['kl_mean']:.3f} | "
                f"MotorFull Acc={mfm['flux_acc_pct_mean']:5.1f}% PeakErr={mfm['peak_rel_err_pct_mean']:5.1f}% | "
                f"3D NormalRMSE={nrm_e['normal_rmse_mrad']:.2f} mrad"
            )

        report["heliostats"][hid] = {
            "defl_latest": defls[-1]["datetime"],
            "defl_prev": defls[0]["datetime"],
            "part_a_forward_12angles": {
                "mode_a_motor_full": {**mA, "centroid_err_m_mean": float(fs_err_A.mean()), "centroid_err_m_median": float(fs_err_A.median()), "centroid_err_m_max": float(fs_err_A.max())},
                "mode_b_focal_aim_full": {**mB, "centroid_err_m_mean": float(fs_err_B.mean()), "centroid_err_m_median": float(fs_err_B.median())},
                "mode_c_motor_centered": mC,
                "mode_d_artist_default_centered": mD,
                "kinematics_l1_share_pct": round(kin_l1_frac, 2),
                "kinematics_kl_share_pct": round(kin_kl_frac, 2),
                "cross_year_defl_flux_drift": m_drift_flux,
            },
            "part_b_fewshot_unseen10": {
                "fit_k1": fit_k1,
                "fit_k2": fit_k2,
                "eval": eval_unseen,
            },
        }

    # ---- PART C: Timing & NURBS Dimension Benchmark on AA28 ----
    print("\n==================== Part C: Timing & NURBS Dims (AA28) ====================")
    aa28_info = manifest["heliostats"]["AA28"]
    report["part_c_timing_benchmark"] = run_timing_benchmark(
        "AA28", Path(aa28_info["properties"]), tower_path, aa28_info["calibrations"], device
    )

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nSaved complete Open #3 benchmark -> {OUT_JSON}")


if __name__ == "__main__":
    main()
