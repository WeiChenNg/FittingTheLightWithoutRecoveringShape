"""Forward-Model Calibration Pilot (Step 1 of Decision 1):
1. Re-evaluate Mode A / B / C / D (explicitly including Mode C: Motor + Centered 6m Crop) with
   flat-top / noise-robust peak metrics:
     - Top-1% Peak Flux Density Rel. Err (%) on unit-integral density p = F / sum(F)
     - A50% Area Rel. Err (%) (area of pixels >= 50% of peak, in m^2)
     - Flux Overlap Accuracy (1 - 0.5*L1) and KL divergence
2. Test whether effective angular blur (sigma_eff, mrad) + target-plane Gaussian PSF (sigma_psf, m)
   should be Field-Global, Per-Mirror, or Per-Image (weather/CSR-driven), using Leave-One-Mirror-Out
   and per-image fitting on the 3 pilot mirrors (AA28 61m, AP35 104m, BA72 237m; 36 real images total).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from run_open3_demo import (
    MANIFEST_PATH,
    SEED,
    build_and_load_scenario,
    forward_trace,
    load_cal_tensors,
    normalize_density,
)

OUT_JSON = Path("data/pilot_open3/forward_calibration_pilot.json")
CROP_M = 6.0  # 6m x 6m UTIS centered crop
N_RAYS = 100  # Low MC variance


def gaussian_blur_2d(x: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Separable 2D Gaussian blur on [N, H, W] flux tensor."""
    if sigma_px <= 1e-4:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma_px)))
    coords = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k1d = torch.exp(-0.5 * (coords / sigma_px) ** 2)
    k1d = k1d / k1d.sum()
    x4 = x.unsqueeze(1)
    x4 = F.conv2d(x4, k1d.view(1, 1, 1, -1), padding=(0, radius))
    x4 = F.conv2d(x4, k1d.view(1, 1, -1, 1), padding=(radius, 0))
    return x4.squeeze(1)


def robust_flux_metrics(pred: torch.Tensor, gt: torch.Tensor, fov_w_m: float = CROP_M, fov_h_m: float = CROP_M) -> dict[str, Any]:
    """Compute flat-top/noise-robust peak and area metrics on [N, H, W] bitmaps."""
    N, H, W = gt.shape
    px_area = (fov_w_m / W) * (fov_h_m / H)
    k_top1 = max(1, int(round(0.01 * H * W)))  # 655 pixels for 256x256

    p_hat = normalize_density(pred)
    p_gt = normalize_density(gt)

    # 1. Single-pixel max (reference)
    max_hat = p_hat.amax(dim=(-2, -1))
    max_gt = p_gt.amax(dim=(-2, -1)).clamp(min=1e-12)
    max_rel = ((max_hat - max_gt).abs() / max_gt) * 100.0
    max_bias = ((max_hat - max_gt) / max_gt) * 100.0

    # 2. Top-1% brightest pixels mean density (robust to MC spikes and flat-top saturation)
    top1_hat = p_hat.reshape(N, -1).topk(k_top1, dim=-1).values.mean(dim=-1)
    top1_gt = p_gt.reshape(N, -1).topk(k_top1, dim=-1).values.mean(dim=-1).clamp(min=1e-12)
    top1_rel = ((top1_hat - top1_gt).abs() / top1_gt) * 100.0
    top1_bias = ((top1_hat - top1_gt) / top1_gt) * 100.0

    # 3. Area >= 50% of robust peak (using top-0.1% ~ 66 px as peak anchor to avoid 1-px noise)
    k_anchor = max(1, int(round(0.001 * H * W)))
    anc_hat = p_hat.reshape(N, -1).topk(k_anchor, dim=-1).values.mean(dim=-1, keepdim=True)
    anc_gt = p_gt.reshape(N, -1).topk(k_anchor, dim=-1).values.mean(dim=-1, keepdim=True).clamp(min=1e-12)
    a50_hat = (p_hat.reshape(N, -1) >= 0.5 * anc_hat).float().sum(dim=-1) * px_area
    a50_gt = (p_gt.reshape(N, -1) >= 0.5 * anc_gt).float().sum(dim=-1) * px_area
    a50_rel = ((a50_hat - a50_gt).abs() / a50_gt.clamp(min=1e-6)) * 100.0
    a50_bias = ((a50_hat - a50_gt) / a50_gt.clamp(min=1e-6)) * 100.0

    # 4. FluxAcc & KL
    l1 = (p_hat - p_gt).abs().sum(dim=(-2, -1))
    flux_acc = (1.0 - 0.5 * l1) * 100.0
    eps = 1e-12
    kl = (p_gt * (torch.log(p_gt + eps) - torch.log(p_hat + eps))).sum(dim=(-2, -1))

    return {
        "top1_rel_err_pct": round(float(top1_rel.mean()), 2),
        "top1_bias_pct": round(float(top1_bias.mean()), 2),
        "top1_rel_med_pct": round(float(top1_rel.median()), 2),
        "a50_rel_err_pct": round(float(a50_rel.mean()), 2),
        "a50_bias_pct": round(float(a50_bias.mean()), 2),
        "a50_gt_m2_mean": round(float(a50_gt.mean()), 3),
        "a50_pred_m2_mean": round(float(a50_hat.mean()), 3),
        "max1px_rel_err_pct": round(float(max_rel.mean()), 2),
        "max1px_bias_pct": round(float(max_bias.mean()), 2),
        "flux_acc_pct": round(float(flux_acc.mean()), 2),
        "kl_mean": round(float(kl.mean()), 4),
        "per_img_top1_rel": [round(float(v), 2) for v in top1_rel.tolist()],
        "per_img_kl": [round(float(v), 4) for v in kl.tolist()],
    }


def trace_with_sigma(sc, inc_dirs, tidx, aim_points, sigma_mrad: float, device: torch.device) -> torch.Tensor:
    sun = sc.light_sources.light_source_list[0]
    cov = (sigma_mrad * 1e-3) ** 2
    sun.distribution = torch.distributions.MultivariateNormal(
        torch.zeros(2, device=device),
        torch.tensor([[cov, 0.0], [0.0, cov]], device=device),
    )
    with torch.no_grad():
        return forward_trace(sc, inc_dirs, tidx, "aim", aim_points=aim_points, crop_centered=True, device=device)


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cpu")
    manifest = json.loads(MANIFEST_PATH.read_text())
    tower_path = Path(manifest["tower_measurements"])

    # Candidate grid for forward optical blur calibration
    sigma_eff_grid = [2.09, 2.5, 2.9, 3.3, 3.7, 4.2]  # mrad (angular beam/sunshape)
    sigma_psf_grid_m = [0.0, 0.08, 0.14, 0.20, 0.26, 0.32]  # meters on target plane (UTIS/camera PSF)
    px_per_m = 256.0 / CROP_M

    # Load all 3 pilot mirrors
    cache: dict[str, Any] = {}
    mode_abcd_summary: dict[str, Any] = {}

    print("=== 1. Mode A / B / C / D with Robust Metrics (Deflectometry Ref, n_rays=100, default sigma=2.09 mrad) ===")
    for hid, hinfo in manifest["heliostats"].items():
        prop_p = Path(hinfo["properties"])
        defl_p = Path(hinfo["deflectometry"][-1]["path"])
        cals = hinfo["calibrations"]
        sc = build_and_load_scenario(hid, prop_p, tower_path, "defl_latest", 8, N_RAYS, defl_p, device)
        flux_full_gt, focal_spots, inc_dirs, motor_pos, _, tidx = load_cal_tensors(hid, cals, sc, "flux", device)
        flux_cent_gt, _, _, _, _, _ = load_cal_tensors(hid, cals, sc, "flux_centered", device)
        t_centers = sc.solar_tower.get_centers_of_target_areas(target_area_indices=tidx, device=device)

        with torch.no_grad():
            pA = forward_trace(sc, inc_dirs, tidx, "motor", motor_positions=motor_pos, crop_centered=False, device=device)
            pB = forward_trace(sc, inc_dirs, tidx, "aim", aim_points=focal_spots, crop_centered=False, device=device)
            pC = forward_trace(sc, inc_dirs, tidx, "motor", motor_positions=motor_pos, crop_centered=True, device=device)
            pD = forward_trace(sc, inc_dirs, tidx, "aim", aim_points=t_centers, crop_centered=True, device=device)

        # Full target approx 8.62m x 7.21m; centered crop 6.0m x 6.0m
        mA = robust_flux_metrics(pA, flux_full_gt, 8.62, 7.21)
        mB = robust_flux_metrics(pB, flux_full_gt, 8.62, 7.21)
        mC = robust_flux_metrics(pC, flux_cent_gt, CROP_M, CROP_M)
        mD = robust_flux_metrics(pD, flux_cent_gt, CROP_M, CROP_M)
        mode_abcd_summary[hid] = {"mode_a": mA, "mode_b": mB, "mode_c": mC, "mode_d": mD}

        print(f"[{hid}]")
        for lbl, m in [("Mode A (Motor+Full)", mA), ("Mode B (FocalAim+Full)", mB), ("Mode C (Motor+6mCrop)", mC), ("Mode D (ARTIST Aim+6mCrop)", mD)]:
            print(
                f"  {lbl:26s} | Top1% Err={m['top1_rel_err_pct']:5.1f}% (bias {m['top1_bias_pct']:+6.1f}%) | "
                f"A50% Err={m['a50_rel_err_pct']:5.1f}% ({m['a50_pred_m2_mean']:.2f} vs {m['a50_gt_m2_mean']:.2f} m^2) | "
                f"Acc={m['flux_acc_pct']:5.1f}% | KL={m['kl_mean']:.4f}"
            )

        # Precompute Mode D predictions for every sigma_eff in grid (fast!)
        preds_by_sigma = {}
        for se in sigma_eff_grid:
            preds_by_sigma[se] = trace_with_sigma(sc, inc_dirs, tidx, t_centers, se, device)
        cache[hid] = {
            "gt": flux_cent_gt,
            "cals": cals,
            "preds_by_sigma": preds_by_sigma,
        }

    # Evaluate full 2D grid (sigma_eff, sigma_psf) on every mirror and every image
    print("\n=== 2. Forward Blur Grid Search: Global vs Per-Mirror vs Per-Image ===")
    grid_kl_per_mirror_img: dict[tuple[float, float], dict[str, np.ndarray]] = {}
    grid_metrics_per_mirror: dict[tuple[float, float], dict[str, dict[str, Any]]] = {}

    for se in sigma_eff_grid:
        for sp in sigma_psf_grid_m:
            sp_px = sp * px_per_m
            grid_kl_per_mirror_img[(se, sp)] = {}
            grid_metrics_per_mirror[(se, sp)] = {}
            for hid, cdata in cache.items():
                pred_blur = gaussian_blur_2d(cdata["preds_by_sigma"][se], sp_px)
                m = robust_flux_metrics(pred_blur, cdata["gt"], CROP_M, CROP_M)
                grid_kl_per_mirror_img[(se, sp)][hid] = np.array(m["per_img_kl"])
                grid_metrics_per_mirror[(se, sp)][hid] = m

    # 2a. Best Field-Global (sigma_eff, sigma_psf) by mean KL across all 3 mirrors
    best_global = min(
        grid_kl_per_mirror_img.keys(),
        key=lambda k: np.mean([grid_kl_per_mirror_img[k][h].mean() for h in cache]),
    )
    print(f"\n[Model 1: Field-Global] Best (sigma_eff={best_global[0]:.2f} mrad, sigma_psf={best_global[1]:.2f} m):")
    for hid in cache:
        m = grid_metrics_per_mirror[best_global][hid]
        print(
            f"  {hid}: Top1% Err={m['top1_rel_err_pct']:5.1f}% (bias {m['top1_bias_pct']:+5.1f}%) | "
            f"A50% Err={m['a50_rel_err_pct']:5.1f}% ({m['a50_pred_m2_mean']:.2f} vs {m['a50_gt_m2_mean']:.2f} m^2) | "
            f"Acc={m['flux_acc_pct']:5.1f}% | KL={m['kl_mean']:.4f}"
        )

    # 2b. Leave-One-Mirror-Out (LOMO) generalization of Global (sigma_eff, sigma_psf)
    print("\n[Leave-One-Mirror-Out Check for Field-Global]:")
    lomo = {}
    for held_hid in cache:
        train_hids = [h for h in cache if h != held_hid]
        best_lomo = min(
            grid_kl_per_mirror_img.keys(),
            key=lambda k: np.mean([grid_kl_per_mirror_img[k][h].mean() for h in train_hids]),
        )
        m = grid_metrics_per_mirror[best_lomo][held_hid]
        lomo[held_hid] = {"fit_params": {"sigma_eff_mrad": best_lomo[0], "sigma_psf_m": best_lomo[1]}, "held_out_metrics": m}
        print(
            f"  Held-out {held_hid} (fit on {train_hids}: se={best_lomo[0]:.2f} mrad, psf={best_lomo[1]:.2f} m): "
            f"Top1% Err={m['top1_rel_err_pct']:5.1f}% | A50% Err={m['a50_rel_err_pct']:5.1f}% | Acc={m['flux_acc_pct']:5.1f}% | KL={m['kl_mean']:.4f}"
        )

    # 2c. Per-Mirror optimum (sigma_eff_m, sigma_psf_m)
    print("\n[Model 2: Per-Mirror Best (sigma_eff, sigma_psf)]:")
    per_mirror_best = {}
    for hid in cache:
        bm = min(grid_kl_per_mirror_img.keys(), key=lambda k: grid_kl_per_mirror_img[k][hid].mean())
        m = grid_metrics_per_mirror[bm][hid]
        per_mirror_best[hid] = {"sigma_eff_mrad": bm[0], "sigma_psf_m": bm[1], "metrics": m}
        print(
            f"  {hid}: best=(se={bm[0]:.2f} mrad, psf={bm[1]:.2f} m) -> "
            f"Top1% Err={m['top1_rel_err_pct']:5.1f}% (bias {m['top1_bias_pct']:+5.1f}%) | "
            f"A50% Err={m['a50_rel_err_pct']:5.1f}% | Acc={m['flux_acc_pct']:5.1f}% | KL={m['kl_mean']:.4f}"
        )

    # 2d. Per-Image sigma_eff_i (fixing global sigma_psf = best_global[1]) -> weather/CSR variability!
    fixed_psf = best_global[1]
    print(f"\n[Model 3: Per-Image sigma_eff_i Oracle (with global sigma_psf={fixed_psf:.2f} m)]:")
    per_image_report = {}
    for hid, cdata in cache.items():
        n_img = len(cdata["cals"])
        chosen_se = []
        chosen_kl = []
        chosen_top1 = []
        elevs = []
        dates = []
        for idx in range(n_img):
            best_se = min(sigma_eff_grid, key=lambda se: grid_kl_per_mirror_img[(se, fixed_psf)][hid][idx])
            chosen_se.append(best_se)
            chosen_kl.append(float(grid_kl_per_mirror_img[(best_se, fixed_psf)][hid][idx]))
            chosen_top1.append(float(grid_metrics_per_mirror[(best_se, fixed_psf)][hid]["per_img_top1_rel"][idx]))
            elevs.append(float(cdata["cals"][idx]["sun_elevation"]))
            dates.append(cdata["cals"][idx]["datetime"][:10])
        corr_elev = float(np.corrcoef(chosen_se, elevs)[0, 1]) if np.std(chosen_se) > 1e-6 else 0.0
        per_image_report[hid] = {
            "fixed_psf_m": fixed_psf,
            "sigma_eff_mean_mrad": round(float(np.mean(chosen_se)), 2),
            "sigma_eff_std_mrad": round(float(np.std(chosen_se)), 2),
            "sigma_eff_min_max_mrad": [min(chosen_se), max(chosen_se)],
            "corr_with_sun_elevation": round(corr_elev, 3),
            "oracle_kl_mean": round(float(np.mean(chosen_kl)), 4),
            "oracle_top1_rel_err_pct": round(float(np.mean(chosen_top1)), 2),
            "per_image": [
                {"date": d, "elev_deg": round(e, 1), "best_se_mrad": se, "kl": round(kl, 4), "top1_err_pct": t1}
                for d, e, se, kl, t1 in zip(dates, elevs, chosen_se, chosen_kl, chosen_top1)
            ],
        }
        print(
            f"  {hid}: se_i = {np.mean(chosen_se):.2f} ± {np.std(chosen_se):.2f} mrad "
            f"(range {min(chosen_se):.2f}..{max(chosen_se):.2f}, corr_elev={corr_elev:+.2f}) | "
            f"Oracle Top1% Err={np.mean(chosen_top1):5.1f}% | Oracle KL={np.mean(chosen_kl):.4f} "
            f"(vs Global KL={grid_metrics_per_mirror[best_global][hid]['kl_mean']:.4f})"
        )

    out = {
        "n_rays": N_RAYS,
        "sigma_eff_grid_mrad": sigma_eff_grid,
        "sigma_psf_grid_m": sigma_psf_grid_m,
        "mode_abcd_default_2p09mrad": mode_abcd_summary,
        "best_global": {
            "sigma_eff_mrad": best_global[0],
            "sigma_psf_m": best_global[1],
            "per_mirror": {h: grid_metrics_per_mirror[best_global][h] for h in cache},
        },
        "lomo_global": lomo,
        "per_mirror_best": per_mirror_best,
        "per_image_oracle": per_image_report,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
