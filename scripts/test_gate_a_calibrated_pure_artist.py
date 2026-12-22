"""Gate A Counterfactual: Does Pure ARTIST (K=1, 2) STILL corrupt 3D mirror geometry
after plugging in the calibrated forward model (H1: se=2.90, psf=0.26 | H3: se=2.09, psf=0.15, gamma=0.70)?

Also runs a quick 1-parameter soft-saturation check x/(1 + alpha*x) on Deflectometry Reference
to test whether AP35's high A50/A10=0.50 is UTIS/camera top-saturation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from artist.flux import bitmap
from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import create_nurbs_evaluation_grid
from artist.optim.loss import KLDivergenceLoss
from artist.optim.regularizers import IdealSurfaceRegularizer, SmoothnessRegularizer
from artist.optim.surface_reconstructor import SurfaceReconstructor
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer

from calibrate_forward_model_pilot import CROP_M, gaussian_blur_2d, robust_flux_metrics, trace_with_sigma
from run_open3_demo import (
    BITMAP_RES,
    MANIFEST_PATH,
    SEED,
    SURF_PTS,
    TEST_IDX,
    TRAIN_IDX_K1,
    TRAIN_IDX_K2,
    build_and_load_scenario,
    load_cal_tensors,
    normal_error_mrad,
)
from test_gate_b_gamma_vs_psf import apply_forward_optics, check_gt_saturation_and_shape

OUT_JSON = Path("data/pilot_open3/gate_a_calibrated_pure_artist.json")
PX_PER_M = 256.0 / CROP_M


def set_sun_sigma(sc, sigma_mrad: float, device: torch.device) -> None:
    sun = sc.light_sources.light_source_list[0]
    cov = (sigma_mrad * 1e-3) ** 2
    sun.distribution = torch.distributions.MultivariateNormal(
        torch.zeros(2, device=device),
        torch.tensor([[cov, 0.0], [0.0, cov]], device=device),
    )


def reconstruct_calibrated(
    sc,
    flux_train: torch.Tensor,
    inc_train: torch.Tensor,
    tidx_train: torch.Tensor,
    sigma_eff_mrad: float,
    sigma_psf_m: float,
    gamma: float,
    epochs: int = 80,
    lr: float = 1e-4,
    weight_smooth: float = 0.05,
    weight_ideal: float = 0.01,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Differentiable Pure ARTIST reconstruction using the calibrated forward optics (se, psf, gamma)."""
    set_sun_sigma(sc, sigma_eff_mrad, device)
    hg = sc.heliostat_field.heliostat_groups[0]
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
    aim_centers = sc.solar_tower.get_centers_of_target_areas(target_area_indices=tidx_train, device=device)

    t0 = time.perf_counter()
    losses = []
    for _ in range(epochs):
        opt.zero_grad()
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        nurbs = NURBSSurfaces(degrees=hg.nurbs_degrees, control_points=hg.active_nurbs_control_points, device=device)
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
            scenario=sc,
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
            target_area_indices=tidx_train,
            device=device,
        )
        pred_crop = bitmap.crop_flux_distributions_around_center(
            flux_distributions=pred_full,
            solar_tower=sc.solar_tower,
            target_area_indices=tidx_train,
            device=device,
        )
        # Apply differentiable calibrated forward optics (PSF + gamma)
        pred_opt = apply_forward_optics(pred_crop, sigma_psf_m, gamma, PX_PER_M)

        flux_loss = kl_loss_fn(prediction=pred_opt, ground_truth=flux_train, reduction_dimensions=(1, 2)).mean()
        s_loss = smooth_reg(current_control_points=hg.nurbs_control_points, original_control_points=orig_ctrl, device=device).mean()
        i_loss = ideal_reg(current_control_points=hg.nurbs_control_points, original_control_points=orig_ctrl, device=device).mean()
        eps = 1e-12
        alpha = weight_smooth * flux_loss.detach() / (s_loss.detach() + eps)
        beta = weight_ideal * flux_loss.detach() / (i_loss.detach() + eps)
        total = flux_loss + alpha * s_loss + beta * i_loss
        total.backward()
        hg.nurbs_control_points.grad = SurfaceReconstructor.lock_control_points_on_outer_edges(
            gradients=hg.nurbs_control_points.grad, device=device
        )
        opt.step()
        losses.append(float(flux_loss.detach().item()))

    # Sync surface points/normals
    with torch.no_grad():
        hg.nurbs_control_points.requires_grad_(False)
        eval_1 = (
            create_nurbs_evaluation_grid(number_of_evaluation_points=SURF_PTS, device=device)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(1, hg.number_of_facets_per_heliostat, -1, -1)
        )
        nurbs = NURBSSurfaces(degrees=hg.nurbs_degrees, control_points=hg.nurbs_control_points, device=device)
        pts, nrms = nurbs.calculate_surface_points_and_normals(
            evaluation_points=eval_1, canting=hg.canting, facet_translations=hg.facet_translations, device=device
        )
        hg.surface_points = pts.reshape(1, -1, 4)
        hg.surface_normals = nrms.reshape(1, -1, 4)

    return {
        "time_s": round(time.perf_counter() - t0, 2),
        "init_kl": round(losses[0], 4),
        "final_kl": round(losses[-1], 4),
    }


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cpu")
    manifest = json.loads(MANIFEST_PATH.read_text())
    tower_path = Path(manifest["tower_measurements"])

    # Quick check: soft saturation x / (1 + alpha * x) vs gamma on DeflRef
    print("=== Bonus Check: Soft Saturation x/(1 + alpha*x) on DeflRef (se=2.09, psf=0.15) ===")
    sat_check: dict[str, Any] = {}
    for hid, hinfo in manifest["heliostats"].items():
        sc_d = build_and_load_scenario(hid, Path(hinfo["properties"]), tower_path, "defl_latest", 8, 100, Path(hinfo["deflectometry"][-1]["path"]), device)
        gt, _, inc, _, _, tidx = load_cal_tensors(hid, hinfo["calibrations"], sc_d, "flux_centered", device)
        tc = sc_d.solar_tower.get_centers_of_target_areas(target_area_indices=tidx, device=device)
        raw = trace_with_sigma(sc_d, inc, tidx, tc, 2.09, device)
        blurred = gaussian_blur_2d(raw, 0.15 * PX_PER_M)
        mx = blurred.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
        xn = blurred / mx
        best_a, best_m, best_st = None, None, None
        for a in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            y = xn / (1.0 + a * xn)
            m = robust_flux_metrics(y, gt, CROP_M, CROP_M)
            if best_m is None or m["kl_mean"] < best_m["kl_mean"]:
                best_a, best_m, best_st = a, m, check_gt_saturation_and_shape(y)
        sat_check[hid] = {"best_alpha": best_a, "metrics": best_m, "shape": best_st}
        print(
            f"[{hid}] best alpha={best_a:.1f} -> Top1%={best_m['top1_rel_err_pct']:5.1f}% (bias {best_m['top1_bias_pct']:+5.1f}%) "
            f"| A50%={best_m['a50_rel_err_pct']:5.1f}% (A50/A10={best_st['ratio_ge50_to_ge10']:.3f}) | Acc={best_m['flux_acc_pct']:5.1f}% | KL={best_m['kl_mean']:.4f}"
        )

    # Gate A: Compare Pure ARTIST (K=1, K=2) under H0, H1, H3 across lr in {5e-5, 1e-4}
    forward_configs = {
        "H0_uncalibrated": (2.09, 0.00, 1.00),
        "H1_linear_blur": (2.90, 0.26, 1.00),
        "H3_blur_gamma": (2.09, 0.15, 0.70),
    }

    report: dict[str, Any] = {"soft_saturation_check": sat_check, "gate_a": {}}

    for cfg_name, (se, psf, gm) in forward_configs.items():
        print(f"\n================ GATE A: {cfg_name} (se={se}, psf={psf}, gamma={gm}) ================")
        report["gate_a"][cfg_name] = {"params": {"se": se, "psf": psf, "gamma": gm}, "heliostats": {}}
        for hid, hinfo in manifest["heliostats"].items():
            prop_p = Path(hinfo["properties"])
            defl_p = Path(hinfo["deflectometry"][-1]["path"])
            cals = hinfo["calibrations"]

            sc_defl = build_and_load_scenario(hid, prop_p, tower_path, "defl_latest", 8, 100, defl_p, device)
            sc_ideal = build_and_load_scenario(hid, prop_p, tower_path, "ideal", 8, 100, None, device)
            gt, _, inc, _, _, tidx = load_cal_tensors(hid, cals, sc_defl, "flux_centered", device)
            tc = sc_defl.solar_tower.get_centers_of_target_areas(target_area_indices=tidx, device=device)

            def eval_model(sc_m):
                sc_m.light_sources.light_source_list[0].number_of_rays = 100
                raw = trace_with_sigma(sc_m, inc[TEST_IDX], tidx[TEST_IDX], tc[TEST_IDX], se, device)
                pred = apply_forward_optics(raw, psf, gm, PX_PER_M)
                m = robust_flux_metrics(pred, gt[TEST_IDX], CROP_M, CROP_M)
                ne = normal_error_mrad(sc_m, sc_defl)
                return {**m, **ne}

            res_h: dict[str, Any] = {
                "ideal": eval_model(sc_ideal),
                "defl_ref": eval_model(sc_defl),
            }
            print(f"[{hid}]")
            print(
                f"  {'ideal':22s} | Top1%={res_h['ideal']['top1_rel_err_pct']:5.1f}% A50%={res_h['ideal']['a50_rel_err_pct']:5.1f}% "
                f"Acc={res_h['ideal']['flux_acc_pct']:5.1f}% KL={res_h['ideal']['kl_mean']:.4f} | 3D={res_h['ideal']['normal_rmse_mrad']:.2f} mrad"
            )
            print(
                f"  {'defl_ref':22s} | Top1%={res_h['defl_ref']['top1_rel_err_pct']:5.1f}% A50%={res_h['defl_ref']['a50_rel_err_pct']:5.1f}% "
                f"Acc={res_h['defl_ref']['flux_acc_pct']:5.1f}% KL={res_h['defl_ref']['kl_mean']:.4f} | 3D={res_h['defl_ref']['normal_rmse_mrad']:.2f} mrad"
            )

            for lr in (5e-5, 1e-4):
                for k_lbl, tr_idx in (("k1", TRAIN_IDX_K1), ("k2", TRAIN_IDX_K2)):
                    sc_inv = build_and_load_scenario(hid, prop_p, tower_path, f"ga_{cfg_name}_{k_lbl}", 8, 20, None, device)
                    fit = reconstruct_calibrated(
                        sc_inv, gt[tr_idx], inc[tr_idx], tidx[tr_idx], se, psf, gm, epochs=80, lr=lr, device=device
                    )
                    ev = eval_model(sc_inv)
                    key = f"pure_artist_{k_lbl}_lr{lr:.0e}"
                    res_h[key] = {**ev, "fit": fit}
                    print(
                        f"  {key:22s} | Top1%={ev['top1_rel_err_pct']:5.1f}% A50%={ev['a50_rel_err_pct']:5.1f}% "
                        f"Acc={ev['flux_acc_pct']:5.1f}% KL={ev['kl_mean']:.4f} | 3D={ev['normal_rmse_mrad']:.2f} mrad"
                    )

            report["gate_a"][cfg_name]["heliostats"][hid] = res_h

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Gate A report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
