"""Refined K=1, K=2 benchmark at tuned lr=1e-4 (evaluated at n_rays=100) + effective sunshape check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from artist.util import constants

from run_open3_demo import (
    MANIFEST_PATH,
    SEED,
    TEST_IDX,
    TRAIN_IDX_K1,
    TRAIN_IDX_K2,
    build_and_load_scenario,
    flux_metrics,
    forward_trace,
    load_cal_tensors,
    normal_error_mrad,
    reconstruct_surface_fewshot,
)

OUT_JSON = Path("data/pilot_open3/open3_refined_k12.json")


def eval_sun_sigma_sweep(
    hid: str,
    prop_path: Path,
    tower_path: Path,
    defl_path: Path,
    cals: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Check if increasing effective sun/optical Gaussian sigma (mrad) removes DeflRef peak bias."""
    sc = build_and_load_scenario(hid, prop_path, tower_path, "defl_latest", 8, 100, defl_path, device)
    flux_c_gt, _, inc_dirs, _, _, tidx = load_cal_tensors(hid, cals, sc, "flux_centered", device)
    t_centers = sc.solar_tower.get_centers_of_target_areas(target_area_indices=tidx, device=device)

    out = {}
    sun = sc.light_sources.light_source_list[0]
    for sigma_mrad in (2.09, 2.8, 3.3, 3.8):
        cov = (sigma_mrad * 1e-3) ** 2
        mean = torch.zeros(2, device=device)
        cov_mat = torch.tensor([[cov, 0.0], [0.0, cov]], device=device)
        sun.distribution = torch.distributions.MultivariateNormal(mean, cov_mat)
        with torch.no_grad():
            pred = forward_trace(sc, inc_dirs[TEST_IDX], tidx[TEST_IDX], "aim", aim_points=t_centers[TEST_IDX], crop_centered=True, device=device)
        m = flux_metrics(pred, flux_c_gt[TEST_IDX])
        out[f"sigma_{sigma_mrad:.2f}mrad"] = {
            "peak_rel_err_pct_mean": round(m["peak_rel_err_pct_mean"], 2),
            "peak_signed_bias_pct_mean": round(m["peak_signed_bias_pct_mean"], 2),
            "flux_acc_pct_mean": round(m["flux_acc_pct_mean"], 2),
            "kl_mean": round(m["kl_mean"], 4),
        }
    return out


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cpu")
    manifest = json.loads(MANIFEST_PATH.read_text())
    tower_path = Path(manifest["tower_measurements"])

    results: dict[str, Any] = {"lr": 1e-4, "train_rays": 20, "eval_rays": 100, "epochs": 80, "heliostats": {}}

    for hid, hinfo in manifest["heliostats"].items():
        prop_p = Path(hinfo["properties"])
        defl_p = Path(hinfo["deflectometry"][-1]["path"])
        cals = hinfo["calibrations"]

        sc_defl = build_and_load_scenario(hid, prop_p, tower_path, "defl_latest", 8, 100, defl_p, device)
        sc_ideal = build_and_load_scenario(hid, prop_p, tower_path, "ideal", 8, 100, None, device)
        sc_k1 = build_and_load_scenario(hid, prop_p, tower_path, "ref_k1", 8, 20, None, device)
        sc_k2 = build_and_load_scenario(hid, prop_p, tower_path, "ref_k2", 8, 20, None, device)

        flux_c_gt, _, inc_dirs, _, _, tidx = load_cal_tensors(hid, cals, sc_defl, "flux_centered", device)
        t_centers = sc_defl.solar_tower.get_centers_of_target_areas(target_area_indices=tidx, device=device)

        fit_k1 = reconstruct_surface_fewshot(
            sc_k1, flux_c_gt[TRAIN_IDX_K1], inc_dirs[TRAIN_IDX_K1], tidx[TRAIN_IDX_K1],
            epochs=80, lr=1e-4, weight_smooth=0.05, weight_ideal=0.01, device=device
        )
        fit_k2 = reconstruct_surface_fewshot(
            sc_k2, flux_c_gt[TRAIN_IDX_K2], inc_dirs[TRAIN_IDX_K2], tidx[TRAIN_IDX_K2],
            epochs=80, lr=1e-4, weight_smooth=0.05, weight_ideal=0.01, device=device
        )

        # Evaluate all 4 at n_rays=100 for low-variance peak flux metrics
        sc_k1.light_sources.light_source_list[0].number_of_rays = 100
        sc_k2.light_sources.light_source_list[0].number_of_rays = 100

        models = {
            "ideal": sc_ideal,
            "pure_artist_k1": sc_k1,
            "pure_artist_k2": sc_k2,
            "deflectometry_ref": sc_defl,
        }
        eval_res: dict[str, Any] = {}
        print(f"\n[{hid}] Tuned Pure ARTIST (lr=1e-4, 80 ep | K=1 {fit_k1['total_time_s']}s, K=2 {fit_k2['total_time_s']}s | eval n_rays=100):")
        for mname, sc_m in models.items():
            with torch.no_grad():
                pred = forward_trace(sc_m, inc_dirs[TEST_IDX], tidx[TEST_IDX], "aim", aim_points=t_centers[TEST_IDX], crop_centered=True, device=device)
            mc = flux_metrics(pred, flux_c_gt[TEST_IDX])
            ne = normal_error_mrad(sc_m, sc_defl)
            eval_res[mname] = {"centered_6m": mc, "normal_vs_defl": ne}
            print(
                f"  {mname:18s} | PeakErr={mc['peak_rel_err_pct_mean']:5.1f}% (bias {mc['peak_signed_bias_pct_mean']:+6.1f}%, med {mc['peak_rel_err_pct_median']:4.1f}%) "
                f"| Acc={mc['flux_acc_pct_mean']:5.1f}% | KL={mc['kl_mean']:.3f} | 3D NormalRMSE={ne['normal_rmse_mrad']:.2f} mrad"
            )

        sun_sweep = eval_sun_sigma_sweep(hid, prop_p, tower_path, defl_p, cals, device)
        print(f"  [Sun sigma sweep on DeflRef (unseen 10)]:")
        for sk, sv in sun_sweep.items():
            print(f"    {sk}: PeakErr={sv['peak_rel_err_pct_mean']:5.1f}% (bias {sv['peak_signed_bias_pct_mean']:+6.1f}%) Acc={sv['flux_acc_pct_mean']:5.1f}% KL={sv['kl_mean']:.4f}")

        results["heliostats"][hid] = {
            "fit_k1": fit_k1,
            "fit_k2": fit_k2,
            "eval_100rays": eval_res,
            "sun_sigma_sweep": sun_sweep,
        }

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
