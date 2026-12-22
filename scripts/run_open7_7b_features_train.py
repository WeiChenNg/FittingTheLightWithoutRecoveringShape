"""Open #7 Train-only 7b feature extraction (X4): compute candidate photo scores F1–F4 on never-Val Train mirrors.

STRICT ANTI-LEAKAGE & SPLIT-ISOLATION GUARANTEES:
- Runs independently for each split S in (id_random, near_far, east_west).
- Operates ONLY on Train(S) \\ (Val(id_random) U Val(near_far) U Val(east_west)) (126 / 115 / 66 mirrors):
  ZERO Val mirrors from ANY split, ZERO Test mirrors, ZERO Pilot mirrors.
- Uses strictly split S's locked H6 parameters (results/gate_b_{S}.json) and leave-one-out Prior-Mean(S, -i)
  computed from Train(S) \\ AllVal (mirror i's own deflectometry NEVER enters its features).
- Computes all 4 base candidate score families from docs/SCREENING_PREREG_DRAFT.md §5 at K=10:
  - F1: 2nd-moment spot width (raw RMS radius, excess over Prior-Mean H6, ratio, major-axis width)
  - F2: 3rd-moment rotation-invariant skewness (raw and excess over Prior-Mean H6)
  - F3: real vs Prior-Mean H6 discrepancy (KL and L1)
  - F4: 4-facet relative tilt offset recovered by optimizing ONLY 8 zero-mean per-facet tilt slopes
        (6 inter-facet DOFs) under H6 on the mirror's K=10 real photos (RMS tilt mrad, projected
        inter-facet displacement m, and KL reduction).
- Also stores per-frame F1–F3 arrays and exact frame_ids so K=1,2,5 sub-draws are auditable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward_models as fm
import split_loader as sl
from artist.flux import bitmap
from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import create_nurbs_evaluation_grid
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from run_gate_b import MANIFEST_PATH, build_split_scenario, load_mirror_cal_batch, trace_one_mirror_in_group
from run_open7_7a_train import DEG3_CACHE_PATH, SPLITS, get_never_val_train_pools, require_hash_seed


def compute_spot_moments(flux: torch.Tensor, crop_m: float = fm.CROP_M) -> dict[str, torch.Tensor]:
    """Compute translation-invariant 2nd-moment widths (m) & rotation-invariant 3rd-moment skewness on [N, H, W]."""
    p = fm.normalize_density(flux.to(torch.float64))
    n, h, w = p.shape
    dev = p.device
    xs = torch.linspace(-0.5 * crop_m, 0.5 * crop_m, w, dtype=torch.float64, device=dev)[None, None, :]
    ys = torch.linspace(-0.5 * crop_m, 0.5 * crop_m, h, dtype=torch.float64, device=dev)[None, :, None]

    mx = (p * xs).sum(dim=(-2, -1), keepdim=True)
    my = (p * ys).sum(dim=(-2, -1), keepdim=True)
    dx = xs - mx
    dy = ys - my

    m20 = (p * dx * dx).sum(dim=(-2, -1))
    m02 = (p * dy * dy).sum(dim=(-2, -1))
    m11 = (p * dx * dy).sum(dim=(-2, -1))
    var_tot = (m20 + m02).clamp(min=1e-12)
    rms_r = torch.sqrt(var_tot)

    # Larger eigenvalue of 2x2 covariance matrix -> major-axis RMS width
    tr = m20 + m02
    disc = torch.sqrt(((m20 - m02) ** 2 + 4.0 * m11 * m11).clamp(min=0.0))
    major_r = torch.sqrt((0.5 * (tr + disc)).clamp(min=1e-12))

    # Rotation-invariant Frobenius norm of symmetric 3rd-order central moment tensor, normalized by rms_r^3
    m30 = (p * dx * dx * dx).sum(dim=(-2, -1))
    m21 = (p * dx * dx * dy).sum(dim=(-2, -1))
    m12 = (p * dx * dy * dy).sum(dim=(-2, -1))
    m03 = (p * dy * dy * dy).sum(dim=(-2, -1))
    skew3 = torch.sqrt((m30 ** 2 + 3.0 * (m21 ** 2) + 3.0 * (m12 ** 2) + m03 ** 2).clamp(min=0.0)) / (rms_r ** 3)

    return {
        "rms_r_m": rms_r,
        "major_r_m": major_r,
        "skew3": skew3,
    }


def _kl_per_image(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    p_hat = fm.normalize_density(pred)
    p_gt = fm.normalize_density(gt)
    eps = 1e-12
    return (p_gt * (torch.log(p_gt + eps) - torch.log(p_hat + eps))).sum(dim=(-2, -1))


def fit_f4_facet_tilts_batched(
    sc: Any,
    pm_cp: torch.Tensor,          # [M, 4, 8, 8, 3]
    gt_k: torch.Tensor,           # [M, K, H, W]
    inc_k: torch.Tensor,          # [M, K, 4]
    tidx_k: torch.Tensor,         # [M, K]
    aim_k: torch.Tensor,          # [M, K, 4]
    h6_cfg: dict[str, Any],
    device: torch.device,
    *,
    n_rays_opt: int = 20,
    steps: int = 60,
    lr: float = 3e-4,
    k_micro: int = 5,
    seed: int = fm.SEED,
) -> dict[str, np.ndarray]:
    """Recover 6 inter-facet relative tilt DOFs (4 facets x 2 slopes, zero-meaned) per mirror under H6."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    sc.light_sources.light_source_list[0].number_of_rays = int(n_rays_opt)
    fm.set_sun_distribution(sc, h6_cfg["sun_type"], h6_cfg["sun_params"], device)
    hg = sc.heliostat_field.heliostat_groups[0]

    m, k_shot = gt_k.shape[0], gt_k.shape[1]
    assert m == len(hg.names)
    pm_d = pm_cp.detach().to(device)
    cx = pm_d[..., 0]  # [M, 4, 8, 8]
    cy = pm_d[..., 1]  # [M, 4, 8, 8]
    base_xy = pm_d[..., :2]
    base_z = pm_d[..., 2]

    gt_d = gt_k.to(device)
    inc_d = inc_k.to(device)
    tidx_d = tidx_k.to(device)
    aim_d = aim_k.to(device)

    eval_pts_max = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(m * k_micro, hg.number_of_facets_per_heliostat, -1, -1)
    )
    bm_res_t = torch.tensor(fm.BITMAP_RES, device=device)

    raw_tilts = torch.zeros((m, 4, 2), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([raw_tilts], lr=lr)

    kl_start = None
    kl_end = None
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        kl_acc = torch.zeros(m, device=device)
        for k0 in range(0, k_shot, k_micro):
            k1 = min(k0 + k_micro, k_shot)
            kc = k1 - k0
            # Rebuild cp_cur inside micro-batch loop so each backward() has a fresh graph to raw_tilts
            tilts = raw_tilts - raw_tilts.mean(dim=1, keepdim=True)  # remove unobservable global tilt
            z_cur = base_z + tilts[:, :, 0:1, None] * cx + tilts[:, :, 1:2, None] * cy
            hg.nurbs_control_points = torch.cat([base_xy, z_cur.unsqueeze(-1)], dim=-1)

            mask = torch.full((m,), kc, dtype=torch.int32, device=device)
            inc_mb = inc_d[:, k0:k1].reshape(m * kc, 4)
            tidx_mb = tidx_d[:, k0:k1].reshape(m * kc)
            aim_mb = aim_d[:, k0:k1].reshape(m * kc, 4)
            gt_mb = gt_d[:, k0:k1].reshape(m * kc, gt_d.shape[-2], gt_d.shape[-1])

            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            nurbs = NURBSSurfaces(degrees=hg.nurbs_degrees, control_points=hg.active_nurbs_control_points, device=device)
            pts, nrms = nurbs.calculate_surface_points_and_normals(
                evaluation_points=eval_pts_max[: m * kc],
                canting=hg.active_canting,
                facet_translations=hg.active_facet_translations,
                device=device,
            )
            hg.active_surface_points = pts.reshape(m * kc, -1, 4)
            hg.active_surface_normals = nrms.reshape(m * kc, -1, 4)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=aim_mb,
                incident_ray_directions=inc_mb,
                active_heliostats_mask=mask,
                device=device,
            )
            rt = HeliostatRayTracer(
                scenario=sc,
                heliostat_group=hg,
                blocking_active=False,
                batch_size=min(m * kc, 64),
                random_seed=seed,
                bitmap_resolution=bm_res_t,
                dni=None,
            )
            pred_full, _, _, _ = rt.trace_rays(
                incident_ray_directions=inc_mb,
                active_heliostats_mask=mask,
                target_area_indices=tidx_mb,
                device=device,
            )
            pred_crop = bitmap.crop_flux_distributions_around_center(
                flux_distributions=pred_full,
                solar_tower=sc.solar_tower,
                target_area_indices=tidx_mb,
                device=device,
            )
            pred_opt = fm.apply_post_optics(pred_crop, "H6", h6_cfg["post_params"])
            kl_mb = _kl_per_image(pred_opt, gt_mb).reshape(m, kc).sum(dim=1) / float(k_shot)
            kl_mb.sum().backward()
            kl_acc += kl_mb.detach()

        if step == 0:
            kl_start = kl_acc.cpu().numpy()
        kl_end = kl_acc.cpu().numpy()
        torch.nn.utils.clip_grad_norm_([raw_tilts], max_norm=20.0)
        opt.step()

    with torch.no_grad():
        final_tilts = (raw_tilts - raw_tilts.mean(dim=1, keepdim=True)).to(torch.float64)  # [M, 4, 2] rad
        tilt_rms_mrad = torch.sqrt((final_tilts ** 2).sum(dim=-1).mean(dim=-1)) * 1000.0
        tilt_max_mrad = torch.sqrt((final_tilts ** 2).sum(dim=-1)).amax(dim=-1) * 1000.0

    assert kl_start is not None and kl_end is not None
    return {
        "f4_tilt_rms_mrad": tilt_rms_mrad.cpu().numpy(),
        "f4_tilt_max_mrad": tilt_max_mrad.cpu().numpy(),
        "f4_kl_start": kl_start,
        "f4_kl_end": kl_end,
        "f4_kl_drop": kl_start - kl_end,
    }


def run_split_features(
    split_name: sl.SplitName,
    mirror_ids: list[str],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    device: torch.device,
    f4_batch_size: int = 12,
    f4_steps: int = 60,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sl.assert_no_leakage(split_name, mirror_ids, allowed_roles=("train",), allow_test=False, apply_defl_qc=True)

    gate_b = json.loads(Path(f"results/gate_b_{split_name}.json").read_text())
    h6_cfg = gate_b["candidates"]["H6"]
    tbl = sl.load_split_table(split_name)

    # Leave-one-out Prior-Mean z_local strictly within split's never-Val Train pool
    z_all = torch.stack([cache["mirrors"][h]["z_local"].to(torch.float64) for h in mirror_ids], dim=0)  # [N, 4, 8, 8]
    z_sum = z_all.sum(dim=0, keepdim=True)
    n_m = len(mirror_ids)
    z_loo = ((z_sum - z_all) / float(n_m - 1)).to(torch.float32)  # [N, 4, 8, 8]

    # Build eval scenario (N_RAYS=100) for F1–F3 Prior-Mean rendering
    sc_eval = build_split_scenario(mirror_ids, manifest, cache, n_rays=100, device=device, use_fitted=False)
    fm.assert_cache_degrees_match(cache, sc_eval.heliostat_field.heliostat_groups[0].nurbs_degrees)
    hg = sc_eval.heliostat_field.heliostat_groups[0]
    hg_names = list(hg.names)
    idx_map = {h: i for i, h in enumerate(mirror_ids)}

    pm_cps = []
    for h in hg_names:
        cp = cache["mirrors"][h]["ideal_cp"].clone()
        cp[..., 2] = z_loo[idx_map[h]]
        pm_cps.append(cp)
    pm_cp_all = torch.stack(pm_cps, dim=0)  # [N, 4, 8, 8, 3]

    # Set LOO Prior-Mean surfaces on sc_eval
    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(n_m, hg.number_of_facets_per_heliostat, -1, -1)
    )
    with torch.no_grad():
        pts, nrms = NURBSSurfaces(hg.nurbs_degrees, pm_cp_all.to(device), device=device).calculate_surface_points_and_normals(
            eval_pts, canting=hg.canting, facet_translations=hg.facet_translations, device=device
        )
        hg.surface_points = pts.reshape(n_m, -1, 4)
        hg.surface_normals = nrms.reshape(n_m, -1, 4)

    cal_map: dict[str, dict[str, torch.Tensor]] = {}
    per_mirror: dict[str, dict[str, Any]] = {}
    print(f"[{split_name}] Extracting F1–F3 (N_RAYS=100, H6, LOO Prior-Mean) for {n_m} Train mirrors...")
    for vi, hid in enumerate(hg_names):
        hinfo = manifest["heliostats"][hid]
        best_dt = cache["mirrors"][hid]["best_defl_datetime"]
        sp = sl.build_paint_official_frame_splits(
            hid, hinfo["calibrations"], best_dt, split_type="balanced", window_days=180.0
        )
        tr_frames = sorted(sp["train"], key=lambda c: str(c["id"]))[:10]
        assert len(tr_frames) == 10, f"{split_name}/{hid}: expected 10 balanced train frames, got {len(tr_frames)}"
        fids = [str(c["id"]) for c in tr_frames]
        cd = load_mirror_cal_batch(hid, tr_frames, sc_eval, device)
        cal_map[hid] = cd

        with torch.no_grad():
            raw_pm = trace_one_mirror_in_group(
                sc_eval, vi, n_m, cd, h6_cfg["sun_type"], h6_cfg["sun_params"], device, seed=fm.SEED
            )
            pred_pm = fm.apply_post_optics(raw_pm, "H6", h6_cfg["post_params"])
            gt_dev = cd["gt"].to(device)

            mom_real = compute_spot_moments(gt_dev)
            mom_pm = compute_spot_moments(pred_pm)
            fmet = fm.compute_flux_metrics_per_image(pred_pm, gt_dev)

            w_real = mom_real["rms_r_m"].cpu().numpy()
            w_pm = mom_pm["rms_r_m"].cpu().numpy()
            maj_real = mom_real["major_r_m"].cpu().numpy()
            maj_pm = mom_pm["major_r_m"].cpu().numpy()
            sk_real = mom_real["skew3"].cpu().numpy()
            sk_pm = mom_pm["skew3"].cpu().numpy()
            kl_arr = fmet["kl"].cpu().numpy()
            l1_arr = (2.0 * (1.0 - fmet["flux_acc_pct"] / 100.0)).cpu().numpy()

        per_mirror[hid] = {
            "r_m": round(float(tbl[hid]["r_m"]), 3),
            "east_m": round(float(tbl[hid]["east_m"]), 3),
            "frame_ids": fids,
            "f1_raw_m": round(float(w_real.mean()), 6),
            "f1_pm_m": round(float(w_pm.mean()), 6),
            "f1_excess_pm_m": round(float((w_real - w_pm).mean()), 6),
            "f1_ratio_pm": round(float((w_real / np.maximum(w_pm, 1e-6)).mean()), 6),
            "f1_major_m": round(float(maj_real.mean()), 6),
            "f1_excess_major_m": round(float((maj_real - maj_pm).mean()), 6),
            "f2_skew_real": round(float(sk_real.mean()), 6),
            "f2_skew_excess_pm": round(float((sk_real - sk_pm).mean()), 6),
            "f3_kl_pm": round(float(kl_arr.mean()), 6),
            "f3_l1_pm": round(float(l1_arr.mean()), 6),
            "per_frame": {
                "f1_raw_m": [round(float(x), 5) for x in w_real],
                "f1_excess_pm_m": [round(float(x), 5) for x in (w_real - w_pm)],
                "f2_skew_real": [round(float(x), 5) for x in sk_real],
                "f3_kl_pm": [round(float(x), 5) for x in kl_arr],
                "f3_l1_pm": [round(float(x), 5) for x in l1_arr],
            },
        }

    del sc_eval
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # F4: batched 6-DOF inter-facet relative tilt fit under H6 (N_RAYS=20, 60 Adam steps)
    print(f"[{split_name}] Fitting F4 (4-facet relative tilt, {f4_steps} Adam steps, batch={f4_batch_size})...")
    t_f4 = time.perf_counter()
    for b0 in range(0, n_m, f4_batch_size):
        b1 = min(b0 + f4_batch_size, n_m)
        b_ids = hg_names[b0:b1]
        sc_b = build_split_scenario(b_ids, manifest, cache, n_rays=20, device=device, use_fitted=False)
        b_names = list(sc_b.heliostat_field.heliostat_groups[0].names)
        b_pm = torch.stack([pm_cp_all[hg_names.index(h)] for h in b_names], dim=0)
        gt_k = torch.stack([cal_map[h]["gt"] for h in b_names], dim=0)
        inc_k = torch.stack([cal_map[h]["inc"] for h in b_names], dim=0)
        tidx_k = torch.stack([cal_map[h]["tidx"] for h in b_names], dim=0)
        aim_k = torch.stack([cal_map[h]["tc"] for h in b_names], dim=0)

        f4_res = fit_f4_facet_tilts_batched(
            sc_b, b_pm, gt_k, inc_k, tidx_k, aim_k, h6_cfg, device,
            n_rays_opt=20, steps=f4_steps, lr=3e-4, k_micro=5, seed=fm.SEED,
        )
        for bi, hid in enumerate(b_names):
            r_m = float(tbl[hid]["r_m"])
            t_rms = float(f4_res["f4_tilt_rms_mrad"][bi])
            per_mirror[hid]["f4_tilt_rms_mrad"] = round(t_rms, 6)
            per_mirror[hid]["f4_tilt_max_mrad"] = round(float(f4_res["f4_tilt_max_mrad"][bi]), 6)
            per_mirror[hid]["f4_disp_m"] = round(2.0 * r_m * t_rms * 1e-3, 6)
            per_mirror[hid]["f4_kl_drop"] = round(float(f4_res["f4_kl_drop"][bi]), 6)
            per_mirror[hid]["f4_kl_end"] = round(float(f4_res["f4_kl_end"][bi]), 6)
        del sc_b
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [{split_name}] F4 batch {b0}..{b1}/{n_m} done ({time.perf_counter() - t_f4:.1f}s)")

    return {
        "split": split_name,
        "n_mirrors": n_m,
        "h6_cfg": {"sun_type": h6_cfg["sun_type"], "sun_params": h6_cfg["sun_params"], "post_params": h6_cfg["post_params"]},
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "per_mirror": per_mirror,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="results/open7_exploration/7b_train_features.json")
    parser.add_argument("--f4-batch-size", type=int, default=12)
    parser.add_argument("--f4-steps", type=int, default=60)
    args = parser.parse_args()

    hash_seed = require_hash_seed()
    device = torch.device(args.device)
    t_start = time.perf_counter()

    _, per_split, all_val = get_never_val_train_pools()
    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, (3, 3))

    splits_out: dict[str, Any] = {}
    for s in SPLITS:
        splits_out[s] = run_split_features(
            s, per_split[s], manifest, cache, device,
            f4_batch_size=args.f4_batch_size, f4_steps=args.f4_steps,
        )

    out = {
        "meta": {
            "pythonhashseed": hash_seed,
            "device": str(device),
            "torch_version": torch.__version__,
            "cache_path": str(DEG3_CACHE_PATH),
            "nurbs_degrees": cache["nurbs_degrees"],
            "n_rays_eval": 100,
            "f4_n_rays_opt": 20,
            "f4_steps": args.f4_steps,
            "f4_lr": 3e-4,
            "n_blocked_unique_val": len(all_val),
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        },
        "splits": splits_out,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} (total {out['meta']['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
