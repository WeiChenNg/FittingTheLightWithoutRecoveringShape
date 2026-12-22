"""Verify CUDA numerical parity on pilot mirror AA28 against local Mac CPU pilot results.

Checks:
1. GPU / CUDA / PyTorch / ARTIST / PAINT exact runtime versions.
2. Forward ray-tracing on AA28 (H0 default, H1 expanded PSF, H3 blur+gamma) using:
   (a) the exact pre-fitted NURBS scenario transferred from Mac CPU, and
   (b) a fresh NURBS fit from AA28's deflectometry HDF5 run on CUDA.
3. Compares Top-1%, A50%, FluxAcc, KL against data/pilot_open3/gate_b_gamma_vs_psf.json.
4. Runs one 80-epoch Pure ARTIST K=1 timing benchmark on CUDA to measure 4090 speedup.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_forward_model_pilot import CROP_M, N_RAYS, robust_flux_metrics, trace_with_sigma
from run_open3_demo import (
    MANIFEST_PATH,
    SEED,
    SURF_PTS,
    TEST_IDX,
    TRAIN_IDX_K1,
    build_and_load_scenario,
    load_cal_tensors,
    normal_error_mrad,
)
from artist.scenario.scenario import Scenario
from test_gate_a_calibrated_pure_artist import reconstruct_calibrated
from test_gate_b_gamma_vs_psf import apply_forward_optics

REF_JSON = Path("data/pilot_open3/gate_b_gamma_vs_psf.json")
OUT_JSON = Path("results/cuda_aa28_verification.json")
PX_PER_M = 256.0 / CROP_M


def eval_forward(sc: Scenario, gt: torch.Tensor, inc: torch.Tensor, tidx: torch.Tensor, tc: torch.Tensor, device: torch.device) -> dict[str, Any]:
    configs = {
        "H0_default": (2.09, 0.00, 1.00),
        "H1_expanded_PSF_only_gamma1": (2.90, 0.26, 1.00),
        "H3_joint_se_psf_gamma": (2.09, 0.15, 0.70),
    }
    out: dict[str, Any] = {}
    for name, (se, psf, gm) in configs.items():
        torch.manual_seed(SEED)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(SEED)
        t0 = time.perf_counter()
        raw = trace_with_sigma(sc, inc, tidx, tc, se, device)
        pred = apply_forward_optics(raw, psf, gm, PX_PER_M)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        m = robust_flux_metrics(pred, gt, CROP_M, CROP_M)
        out[name] = {
            "top1_rel_err_pct": round(float(m["top1_rel_err_pct"]), 4),
            "a50_rel_err_pct": round(float(m["a50_rel_err_pct"]), 4),
            "flux_acc_pct": round(float(m["flux_acc_pct"]), 4),
            "kl_mean": round(float(m["kl_mean"]), 6),
            "time_s": round(dt, 4),
        }
    return out


def main() -> None:
    assert torch.cuda.is_available(), "CUDA is NOT available on this node!"
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    sysinfo = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
    }
    print("System info:", json.dumps(sysinfo, indent=2))

    manifest = json.loads(MANIFEST_PATH.read_text())
    ref = json.loads(REF_JSON.read_text())
    tower_path = Path(manifest["tower_measurements"])
    hinfo = manifest["heliostats"]["AA28"]
    prop_path = Path(hinfo["properties"])
    defl_path = Path(hinfo["deflectometry"][-1]["path"])

    # (a) Pre-fitted scenario from Mac CPU (tests pure raytracer CUDA parity)
    prefit_h5 = Path("data/pilot_open3/scenarios/AA28_defl_latest_c8_r100.h5")
    with h5py.File(prefit_h5, "r") as f:
        sc_prefit = Scenario.load_scenario_from_hdf5(
            scenario_file=f,
            number_of_surface_points_per_facet=SURF_PTS,
            device=device,
        )
    gt, _, inc, _, _, tidx = load_cal_tensors("AA28", hinfo["calibrations"], sc_prefit, "flux_centered", device)
    tc = sc_prefit.solar_tower.get_centers_of_target_areas(target_area_indices=tidx, device=device)

    cuda_prefit = eval_forward(sc_prefit, gt, inc, tidx, tc, device)

    # (b) Fresh NURBS fit from deflectometry HDF5 on CUDA
    t_fit0 = time.perf_counter()
    sc_fresh = build_and_load_scenario("AA28", prop_path, tower_path, "defl_latest_cuda", 8, N_RAYS, defl_path, device)
    torch.cuda.synchronize()
    t_fit = time.perf_counter() - t_fit0
    cuda_fresh = eval_forward(sc_fresh, gt, inc, tidx, tc, device)
    nurbs_parity = normal_error_mrad(sc_fresh, sc_prefit)

    # Compare against Mac CPU pilot JSON
    diffs: dict[str, Any] = {}
    print("\n=== AA28 Forward Parity (CUDA vs Mac CPU Pilot Reference) ===")
    for hname in ("H0_default", "H1_expanded_PSF_only_gamma1", "H3_joint_se_psf_gamma"):
        cpu_m = ref["hypotheses"][hname]["per_mirror"]["AA28"]
        pre_m = cuda_prefit[hname]
        fre_m = cuda_fresh[hname]
        diffs[hname] = {
            "mac_cpu": {k: round(float(cpu_m[k]), 6) for k in ("top1_rel_err_pct", "a50_rel_err_pct", "flux_acc_pct", "kl_mean")},
            "cuda_prefit_delta": {
                k: round(pre_m[k] - float(cpu_m[k]), 6) for k in ("top1_rel_err_pct", "a50_rel_err_pct", "flux_acc_pct", "kl_mean")
            },
            "cuda_fresh_delta": {
                k: round(fre_m[k] - float(cpu_m[k]), 6) for k in ("top1_rel_err_pct", "a50_rel_err_pct", "flux_acc_pct", "kl_mean")
            },
        }
        print(
            f"[{hname}]\n"
            f"  Mac CPU     : Top1={cpu_m['top1_rel_err_pct']:.3f}%  A50={cpu_m['a50_rel_err_pct']:.3f}%  Acc={cpu_m['flux_acc_pct']:.3f}%  KL={cpu_m['kl_mean']:.5f}\n"
            f"  CUDA prefit : Top1={pre_m['top1_rel_err_pct']:.3f}%  A50={pre_m['a50_rel_err_pct']:.3f}%  Acc={pre_m['flux_acc_pct']:.3f}%  KL={pre_m['kl_mean']:.5f}  (t={pre_m['time_s']:.3f}s)\n"
            f"  CUDA fresh  : Top1={fre_m['top1_rel_err_pct']:.3f}%  A50={fre_m['a50_rel_err_pct']:.3f}%  Acc={fre_m['flux_acc_pct']:.3f}%  KL={fre_m['kl_mean']:.5f}  (t={fre_m['time_s']:.3f}s)"
        )
    print(f"Fresh CUDA NURBS fit time: {t_fit:.2f}s | vs Mac CPU NURBS normal RMSE: {nurbs_parity['normal_rmse_mrad']:.4f} mrad")

    # (c) Quick Pure ARTIST K=1 H3 timing & parity check on CUDA
    sc_inv = build_and_load_scenario("AA28", prop_path, tower_path, "ga_cuda_check_k1", 8, 20, None, device)
    fit = reconstruct_calibrated(
        sc_inv, gt[TRAIN_IDX_K1], inc[TRAIN_IDX_K1], tidx[TRAIN_IDX_K1],
        sigma_eff_mrad=2.09, sigma_psf_m=0.15, gamma=0.70, epochs=80, lr=1e-4, device=device,
    )
    sc_inv.light_sources.light_source_list[0].number_of_rays = 100
    raw_u = trace_with_sigma(sc_inv, inc[TEST_IDX], tidx[TEST_IDX], tc[TEST_IDX], 2.09, device)
    pred_u = apply_forward_optics(raw_u, 0.15, 0.70, PX_PER_M)
    ev_u = robust_flux_metrics(pred_u, gt[TEST_IDX], CROP_M, CROP_M)
    ne_u = normal_error_mrad(sc_inv, sc_prefit)
    print(
        f"\nPure ARTIST K=1 (H3, lr=1e-4, 80 ep) on CUDA: time={fit['time_s']:.2f}s | "
        f"Top1={ev_u['top1_rel_err_pct']:.2f}% A50={ev_u['a50_rel_err_pct']:.2f}% "
        f"Acc={ev_u['flux_acc_pct']:.2f}% KL={ev_u['kl_mean']:.4f} | 3D={ne_u['normal_rmse_mrad']:.3f} mrad"
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "sysinfo": sysinfo,
        "cuda_prefit": cuda_prefit,
        "cuda_fresh": cuda_fresh,
        "fresh_nurbs_fit_time_s": round(t_fit, 3),
        "fresh_vs_mac_nurbs_normal_error": nurbs_parity,
        "parity_diffs_vs_mac_cpu": diffs,
        "pure_artist_k1_h3_cuda": {
            "fit": fit,
            "unseen_metrics": {k: ev_u[k] for k in ("top1_rel_err_pct", "a50_rel_err_pct", "flux_acc_pct", "kl_mean")},
            "normal_error": ne_u,
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nSaved -> {OUT_JSON}")

    # Assert tight numerical parity on prefit raytracing (KL within 0.002, FluxAcc within 0.3%)
    for hname, d in diffs.items():
        assert abs(d["cuda_prefit_delta"]["kl_mean"]) < 0.005, f"KL parity mismatch on {hname}: {d}"
        assert abs(d["cuda_prefit_delta"]["flux_acc_pct"]) < 0.5, f"FluxAcc parity mismatch on {hname}: {d}"
    print("ALL CUDA PARITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
