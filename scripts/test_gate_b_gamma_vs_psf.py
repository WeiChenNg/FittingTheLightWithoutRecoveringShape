"""Gate B: Disentangle soft-gamma compression (gamma < 1) vs larger target PSF (sigma_psf)
and check for flat-top saturation in measured PAINT -flux-centered.png images.

Compares on the 3 pilot mirrors (AA28 61m, AP35 104m, BA72 237m; 36 real images, n_rays=100):
  - H0: ARTIST default (sigma_eff=2.09 mrad, sigma_psf=0, gamma=1.0)
  - H1: Expanded pure Gaussian PSF (sigma_eff in [2.09..4.2], sigma_psf in [0..0.60m], gamma=1.0)
  - H2: Pure tone-curve gamma (sigma_eff in [2.09..4.2], sigma_psf=0, gamma in [0.45..1.0])
  - H3: Joint (sigma_eff, sigma_psf, gamma)
With Leave-One-Mirror-Out (LOMO) verification + measured PNG top-saturation & tail-quantile audit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from calibrate_forward_model_pilot import (
    CROP_M,
    N_RAYS,
    gaussian_blur_2d,
    robust_flux_metrics,
    trace_with_sigma,
)
from run_open3_demo import (
    MANIFEST_PATH,
    SEED,
    build_and_load_scenario,
    load_cal_tensors,
    normalize_density,
)

OUT_JSON = Path("data/pilot_open3/gate_b_gamma_vs_psf.json")


def apply_forward_optics(pred_raw: torch.Tensor, sigma_psf_m: float, gamma: float, px_per_m: float) -> torch.Tensor:
    x = gaussian_blur_2d(pred_raw, sigma_psf_m * px_per_m)
    if abs(gamma - 1.0) > 1e-6:
        # Normalize to max=1 before power law to keep numerical scale clean, then unit-integral norm happens in metrics/KL
        m = x.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
        x = (x / m).clamp(min=0.0) ** gamma
    return x


def check_gt_saturation_and_shape(gt: torch.Tensor) -> dict[str, float]:
    """Check if measured -flux-centered.png has flat-top saturation near 1.0 (=254/255)."""
    mx = gt.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    rel = gt / mx
    # Count pixels >= 98% of max and >= 90% of max
    f98 = (rel >= 0.98).float().mean(dim=(-2, -1)) * 100.0
    f90 = (rel >= 0.90).float().mean(dim=(-2, -1)) * 100.0
    f50 = (rel >= 0.50).float().mean(dim=(-2, -1)) * 100.0
    f10 = (rel >= 0.10).float().mean(dim=(-2, -1)) * 100.0
    return {
        "px_pct_ge98": round(float(f98.mean()), 3),
        "px_pct_ge90": round(float(f90.mean()), 3),
        "px_pct_ge50": round(float(f50.mean()), 3),
        "px_pct_ge10": round(float(f10.mean()), 3),
        "ratio_ge50_to_ge10": round(float((f50 / f10.clamp(min=1e-6)).mean()), 3),
    }


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cpu")
    manifest = json.loads(MANIFEST_PATH.read_text())
    tower_path = Path(manifest["tower_measurements"])
    px_per_m = 256.0 / CROP_M

    sigma_eff_grid = [2.09, 2.5, 2.9, 3.3, 3.8]
    sigma_psf_grid = [0.0, 0.15, 0.26, 0.36, 0.46, 0.56]
    gamma_grid = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]

    cache: dict[str, Any] = {}
    sat_audit: dict[str, Any] = {}

    print("=== 0. Measured -flux-centered.png Saturation & Contour Ratio Audit ===")
    for hid, hinfo in manifest["heliostats"].items():
        sc = build_and_load_scenario(hid, Path(hinfo["properties"]), tower_path, "defl_latest", 8, N_RAYS, Path(hinfo["deflectometry"][-1]["path"]), device)
        flux_c_gt, _, inc_dirs, _, _, tidx = load_cal_tensors(hid, hinfo["calibrations"], sc, "flux_centered", device)
        t_centers = sc.solar_tower.get_centers_of_target_areas(target_area_indices=tidx, device=device)
        sat_gt = check_gt_saturation_and_shape(flux_c_gt)
        preds_by_sigma = {se: trace_with_sigma(sc, inc_dirs, tidx, t_centers, se, device) for se in sigma_eff_grid}
        sat_pred_def = check_gt_saturation_and_shape(preds_by_sigma[2.09])
        sat_audit[hid] = {"gt": sat_gt, "pred_default_2p09": sat_pred_def}
        print(
            f"[{hid}] GT:   >=98%={sat_gt['px_pct_ge98']:.3f}% >=90%={sat_gt['px_pct_ge90']:.3f}% "
            f">=50%={sat_gt['px_pct_ge50']:.2f}% >=10%={sat_gt['px_pct_ge10']:.2f}% (A50/A10={sat_gt['ratio_ge50_to_ge10']:.3f})"
        )
        print(
            f"[{hid}] Pred: >=98%={sat_pred_def['px_pct_ge98']:.3f}% >=90%={sat_pred_def['px_pct_ge90']:.3f}% "
            f">=50%={sat_pred_def['px_pct_ge50']:.2f}% >=10%={sat_pred_def['px_pct_ge10']:.2f}% (A50/A10={sat_pred_def['ratio_ge50_to_ge10']:.3f})"
        )
        cache[hid] = {"gt": flux_c_gt, "preds_by_sigma": preds_by_sigma}

    # Evaluate 3D grid (sigma_eff, sigma_psf, gamma)
    results_grid: dict[tuple[float, float, float], dict[str, dict[str, Any]]] = {}
    for se in sigma_eff_grid:
        for sp in sigma_psf_grid:
            for gm in gamma_grid:
                # Skip irrelevant combos outside H1/H2/H3? Grid is only 5*6*6 = 180 combos, ~3s total!
                key = (se, sp, gm)
                results_grid[key] = {}
                for hid, cdata in cache.items():
                    pred = apply_forward_optics(cdata["preds_by_sigma"][se], sp, gm, px_per_m)
                    results_grid[key][hid] = robust_flux_metrics(pred, cdata["gt"], CROP_M, CROP_M)

    def pick_best(keys: list[tuple[float, float, float]], hids: list[str], obj: str = "kl_mean") -> tuple[float, float, float]:
        return min(keys, key=lambda k: np.mean([results_grid[k][h][obj] for h in hids]))

    all_hids = list(cache.keys())
    h0_key = (2.09, 0.0, 1.0)
    h1_keys = [k for k in results_grid if k[2] == 1.0]
    h2_keys = [k for k in results_grid if k[1] == 0.0]
    h3_keys = list(results_grid.keys())

    hyps = {
        "H0_default": [h0_key],
        "H1_expanded_PSF_only_gamma1": h1_keys,
        "H2_pure_gamma_psf0": h2_keys,
        "H3_joint_se_psf_gamma": h3_keys,
    }

    summary: dict[str, Any] = {"saturation_audit": sat_audit, "hypotheses": {}}
    print("\n=== 1. Hypothesis Comparison (Selected by Mean KL across 3 mirrors) ===")
    for hname, klist in hyps.items():
        bk = pick_best(klist, all_hids, "kl_mean")
        # Also evaluate LOMO
        lomo = {}
        for held in all_hids:
            tr = [h for h in all_hids if h != held]
            lk = pick_best(klist, tr, "kl_mean")
            lomo[held] = {"params": {"se": lk[0], "psf": lk[1], "gamma": lk[2]}, "metrics": results_grid[lk][held]}

        summary["hypotheses"][hname] = {
            "best_global_params": {"sigma_eff_mrad": bk[0], "sigma_psf_m": bk[1], "gamma": bk[2]},
            "per_mirror": results_grid[bk],
            "lomo": lomo,
        }
        print(f"\n[{hname}] best=(se={bk[0]:.2f} mrad, psf={bk[1]:.2f} m, gamma={bk[2]:.2f}):")
        for hid in all_hids:
            m = results_grid[bk][hid]
            ml = lomo[hid]["metrics"]
            lp = lomo[hid]["params"]
            print(
                f"  {hid} Global: Top1%={m['top1_rel_err_pct']:5.1f}% (bias {m['top1_bias_pct']:+6.1f}%) | "
                f"A50%={m['a50_rel_err_pct']:5.1f}% ({m['a50_pred_m2_mean']:.2f} vs {m['a50_gt_m2_mean']:.2f}) | "
                f"Acc={m['flux_acc_pct']:5.1f}% | KL={m['kl_mean']:.4f}"
            )
            print(
                f"  {hid} LOMO  : (se={lp['se']:.2f}, psf={lp['psf']:.2f}, gm={lp['gamma']:.2f}) -> "
                f"Top1%={ml['top1_rel_err_pct']:5.1f}% (bias {ml['top1_bias_pct']:+6.1f}%) | "
                f"A50%={ml['a50_rel_err_pct']:5.1f}% | Acc={ml['flux_acc_pct']:5.1f}% | KL={ml['kl_mean']:.4f}"
            )

    # Also check contour ratio of H1 vs H3 on AA28/AP35/BA72
    print("\n=== 2. Contour Check (A50/A10 ratio) for H1 vs H3 vs GT ===")
    for hname in ("H1_expanded_PSF_only_gamma1", "H2_pure_gamma_psf0", "H3_joint_se_psf_gamma"):
        p = summary["hypotheses"][hname]["best_global_params"]
        print(f"[{hname}] (se={p['sigma_eff_mrad']}, psf={p['sigma_psf_m']}, gm={p['gamma']}):")
        for hid in all_hids:
            pred = apply_forward_optics(cache[hid]["preds_by_sigma"][p["sigma_eff_mrad"]], p["sigma_psf_m"], p["gamma"], px_per_m)
            st = check_gt_saturation_and_shape(pred)
            gt_st = sat_audit[hid]["gt"]
            print(
                f"  {hid}: Pred >=50%={st['px_pct_ge50']:.2f}% >=10%={st['px_pct_ge10']:.2f}% (A50/A10={st['ratio_ge50_to_ge10']:.3f}) "
                f"| GT >=50%={gt_st['px_pct_ge50']:.2f}% >=10%={gt_st['px_pct_ge10']:.2f}% (A50/A10={gt_st['ratio_ge50_to_ge10']:.3f})"
            )

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
