"""Open #9 Test runner for EP-4 (Open #7 7a + 7b + 6 sensitivities + E1 7a backfill, SEALED by default).

Implements protocol 9-2 / 9-3 EP-4 on Test mirrors without re-estimating any weight, standardizer, or AUROC
threshold:
  - Pure-physics convex-cylinder receiver (R=4.14m, H=5.229m, 60 deg, patch-center aim, N_RAYS=100,
    Klein 12d x 1h solar grid T=116, Gaussian 2.09 mrad, scales x1.00 / x0.75 / x1.25, Buie CSR=0.02/0.05).
  - Evaluates Ideal, Truth (deg-[3,3]), full-Train Prior-Mean, #4b MAP-300 K=10 (from run_open9_test_p1.py),
    R8 tilt_only/detilt_only (at x1.00), and E1 K=10 (a1_tuned, a2_tuned, a1_default from run_open9_test_e1.py).
  - Extracts 7b F1-F4 features on archived Test frame_ids (K=10 + K=1,2,5 subsets) under split-own frozen H6.
  - Supports --pack-r10-only (local Mac CPU with raw .h5) and --r10-pack (on remote 4090) for R10 sensitivity.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward_models as fm  # noqa: E402  (import first: artist-csp circular import)
import receiver_loss as rl  # noqa: E402
import run_open7_val as o7v  # noqa: E402
import run_open9_test_e1 as r9e1  # noqa: E402
import run_open9_test_p1 as r9  # noqa: E402
import run_open9_test_pillars_4bc as r94bc  # noqa: E402
import split_loader as sl  # noqa: E402
from artist.nurbs.surfaces import NURBSSurfaces  # noqa: E402
from artist.nurbs.utils import create_nurbs_evaluation_grid  # noqa: E402
from code_version import require_clean_tree  # noqa: E402
from run_audit_4b import SPLITS, require_hash_seed  # noqa: E402
from run_gate_b import build_split_scenario, load_mirror_cal_batch, trace_one_mirror_in_group  # noqa: E402
from run_open7_7a_prior_mean_train import SCALES  # noqa: E402
from run_open7_7a_train import GAUSS_H0  # noqa: E402
from run_open7_7b_features_train import compute_spot_moments, fit_f4_facet_tilts_batched  # noqa: E402


def load_e1_test_k10_cps(
    split: str,
    surf_dir: Path,
    hg_names: list[str],
    variants: tuple[str, ...] = r9e1.E1_TEST_VARIANTS,
) -> dict[str, torch.Tensor]:
    """Load saved 7x7 E1 Test K=10 surfaces aligned to hg_names."""
    out: dict[str, torch.Tensor] = {}
    for vname in variants:
        p = surf_dir / f"e1_{vname}_{split}_K10_test_cp.pt"
        if not p.exists():
            raise FileNotFoundError(f"Missing E1 Test K=10 surface file: {p}")
        sd = torch.load(p, map_location="cpu", weights_only=False)
        assert sd["split"] == split and int(sd["k_shot"]) == 10 and list(sd["nurbs_degrees"]) == [3, 3]
        s_ids = list(sd["mirror_ids"])
        idx = {h: i for i, h in enumerate(s_ids)}
        cp_t = sd["final_cp"] if "final_cp" in sd else sd["cp"]
        out[vname] = torch.stack([cp_t[idx[h], 0] for h in hg_names], dim=0)  # [M, 4, 7, 7, 3]
    return out


def run_split_open7_test(
    split: sl.SplitName,
    active_ids: list[str],
    train_fids: dict[str, list[str]],
    unseen_fids: dict[str, list[str]],
    k_draws: dict[str, dict[str, list[list[str]]]],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    grid: dict[str, Any],
    surf_dir: Path,
    device: torch.device,
    *,
    qc_path: Path = r9.TEST_QC_PATH,
    allow_test: bool = False,
    batch_size: int = 16,
    f4_batch_size: int = 12,
    f4_steps: int = 60,
    seed: int = fm.SEED,
    include_buie: bool = True,
    include_e1: bool = True,
    raw_defl_pack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full EP-4 (7a + 7b + sensitivities + E1 backfill) on one Test split."""
    r9.require_test_unsealed(allow_test, formal=False)
    train_ids = r9.assert_test_role_isolation(split, active_ids, allow_test=allow_test, qc_path=qc_path)
    fwd_h, h6_cfg, d_lat, beta, _ = r9.load_frozen_split_config(split)
    r9.verify_frozen_split_config(split, fwd_h, h6_cfg, d_lat, beta, n_train=len(train_ids))

    t_split = time.perf_counter()
    tbl = sl.load_split_table(split)
    z_pm_train = torch.stack([cache["mirrors"][h]["z_local"].to(torch.float64) for h in train_ids], dim=0).mean(dim=0).to(torch.float32)

    sc_7a = build_split_scenario(active_ids, manifest, cache, n_rays=100, device=device, use_fitted=True)
    deg = sc_7a.heliostat_field.heliostat_groups[0].nurbs_degrees
    fm.assert_cache_degrees_match(cache, deg)
    hg_names = list(sc_7a.heliostat_field.heliostat_groups[0].names)
    assert set(hg_names) == set(active_ids) and len(hg_names) == len(active_ids)

    cp_id = torch.stack([cache["mirrors"][h]["ideal_cp"] for h in hg_names], dim=0)
    cp_gt = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in hg_names], dim=0)
    cp_pm = o7v.build_prior_mean_cps_from_z(hg_names, cache, z_pm_train)
    cant = torch.stack([cache["mirrors"][h]["canting"] for h in hg_names], dim=0)
    trans = torch.stack([cache["mirrors"][h]["facet_translations"] for h in hg_names], dim=0)

    cp_map300, _ = r94bc.extract_p1_alpha1_surfaces(surf_dir / f"open9_p1_{split}_test_cp.pt", hg_names)
    e1_cps = load_e1_test_k10_cps(split, surf_dir, hg_names) if include_e1 else {}

    cp_tilt, cp_detilt = rl.decompose_facet_tilt_and_detilt(cp_gt, cp_id, deg, device)
    m3_full = fm.compute_surface_3d_metrics(cp_id, cp_gt, cant, trans, deg, device)
    m3_tilt = fm.compute_surface_3d_metrics(cp_id, cp_tilt, cant, trans, deg, device)

    base_h = float(sc_7a.solar_tower.target_areas[1].heights[0].item())
    base_a = float(sc_7a.solar_tower.target_areas[1].opening_angles[0].item())

    # 1. 7a receiver raytracing across scales {1.00, 0.75, 1.25}
    by_scale: dict[str, Any] = {}
    for scale in SCALES:
        t0 = time.perf_counter()
        s_key = f"{scale:.2f}"
        rl.set_receiver_aperture_scale(sc_7a, scale, base_height=base_h, base_opening_angle=base_a)
        cps_trace: dict[str, torch.Tensor] = {
            "ideal": cp_id, "truth": cp_gt, "prior_mean": cp_pm, "map300_k10": cp_map300,
        }
        if abs(scale - 1.0) < 1e-6:
            cps_trace["tilt_only"] = cp_tilt
            cps_trace["detilt_only"] = cp_detilt
            for vname, vcp in e1_cps.items():
                cps_trace[f"e1_{vname}"] = vcp

        tr = rl.trace_receiver_grid(
            sc_7a, cps_trace, grid, GAUSS_H0[0], GAUSS_H0[1], device,
            use_axis_center=False, batch_size=batch_size, seed=seed,
        )
        v = tr["variants"]
        per_m: dict[str, dict[str, Any]] = {}
        surf_keys = ["truth", "prior_mean", "map300_k10"]
        for i, h in enumerate(hg_names):
            eta_id_w = float(v["ideal"]["eta_weighted"][i])
            eta_id_u = float(v["ideal"]["eta_unweighted"][i])
            pk_id_w = float(v["ideal"]["peak_weighted"][i])
            pk_id_u = float(v["ideal"]["peak_unweighted"][i])
            row: dict[str, Any] = {
                "r_m": round(float(tbl[h]["r_m"]), 3),
                "east_m": round(float(tbl[h]["east_m"]), 3),
                "north_m": round(float(tbl[h]["north_m"]), 3),
                "eta_ideal_w": round(eta_id_w, 6),
                "eta_ideal_u": round(eta_id_u, 6),
                "one_minus_eta_ideal_w": round(1.0 - eta_id_w, 6),
                "peak_ideal_w": round(pk_id_w, 6),
                "peak_ideal_u": round(pk_id_u, 6),
            }
            for sk in surf_keys:
                eta_w = float(v[sk]["eta_weighted"][i])
                eta_u = float(v[sk]["eta_unweighted"][i])
                pk_w = float(v[sk]["peak_weighted"][i])
                pk_u = float(v[sk]["peak_unweighted"][i])
                tag = "pm" if sk == "prior_mean" else sk
                row[f"eta_{tag}_w"] = round(eta_w, 6)
                row[f"eta_{tag}_u"] = round(eta_u, 6)
                row[f"dl_{tag}_w"] = round(eta_id_w - eta_w, 6)
                row[f"dl_{tag}_u"] = round(eta_id_u - eta_u, 6)
                row[f"peak_{tag}_w"] = round(pk_w, 6)
                row[f"peak_{tag}_u"] = round(pk_u, 6)
                row[f"peak_rel_diff_{tag}_w"] = round((pk_w - pk_id_w) / max(pk_id_w, 1e-12), 6)
                row[f"peak_abs_rel_diff_{tag}_w"] = round(abs(pk_w - pk_id_w) / max(pk_id_w, 1e-12), 6)
                row[f"peak_drop_rel_{tag}_w"] = round((pk_id_w - pk_w) / max(pk_id_w, 1e-12), 6)
            row["one_minus_eta_pm_w"] = round(1.0 - float(v["prior_mean"]["eta_weighted"][i]), 6)
            row["one_minus_eta_pm_u"] = round(1.0 - float(v["prior_mean"]["eta_unweighted"][i]), 6)

            if abs(scale - 1.0) < 1e-6:
                eta_t_w = float(v["tilt_only"]["eta_weighted"][i])
                eta_d_w = float(v["detilt_only"]["eta_weighted"][i])
                dl_t_w, dl_d_w = eta_id_w - eta_t_w, eta_id_w - eta_d_w
                row.update({
                    "eta_tilt_w": round(eta_t_w, 6), "eta_detilt_w": round(eta_d_w, 6),
                    "dl_tilt_w": round(dl_t_w, 6), "dl_detilt_w": round(dl_d_w, 6),
                    "dl_tilt_u": round(eta_id_u - float(v["tilt_only"]["eta_unweighted"][i]), 6),
                    "dl_detilt_u": round(eta_id_u - float(v["detilt_only"]["eta_unweighted"][i]), 6),
                    "defect_type_binary": "tilt" if dl_t_w > dl_d_w else "detilt",
                    "warp_3d_mrad": round(float(m3_full["normal_rmse_mrad"][i]), 5),
                    "warp_detilt_mrad": round(float(m3_full["normal_rmse_detilt_mrad"][i]), 5),
                    "warp_tilt_mrad": round(float(m3_tilt["normal_rmse_mrad"][i]), 5),
                })
                for vname in e1_cps:
                    ev = v[f"e1_{vname}"]
                    ew = float(ev["eta_weighted"][i])
                    pw = float(ev["peak_weighted"][i])
                    row[f"eta_e1_{vname}_w"] = round(ew, 6)
                    row[f"dl_e1_{vname}_w"] = round(eta_id_w - ew, 6)
                    row[f"peak_rel_diff_e1_{vname}_w"] = round((pw - pk_id_w) / max(pk_id_w, 1e-12), 6)
                    row[f"peak_abs_rel_diff_e1_{vname}_w"] = round(abs(pw - pk_id_w) / max(pk_id_w, 1e-12), 6)
            per_m[h] = row

        dl_arr = np.array([per_m[h]["dl_truth_w"] for h in hg_names], dtype=np.float64)
        by_scale[s_key] = {
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "mean_dl_truth_w": round(float(dl_arr.mean()), 6),
            "median_dl_truth_w": round(float(np.median(dl_arr)), 6),
            "max_dl_truth_w": round(float(dl_arr.max()), 6),
            "per_mirror": per_m,
        }

    rl.set_receiver_aperture_scale(sc_7a, 1.0, base_height=base_h, base_opening_angle=base_a)

    # 2. Buie sunshape sensitivity at x1.00
    buie_out: dict[str, Any] = {}
    if include_buie:
        for b_tag, b_params in o7v.BUIE_SENSITIVITIES:
            tb0 = time.perf_counter()
            tr_b = rl.trace_receiver_grid(
                sc_7a, {"ideal": cp_id, "truth": cp_gt, "prior_mean": cp_pm},
                grid, "buie", b_params, device, use_axis_center=False, batch_size=batch_size, seed=seed,
            )
            vb = tr_b["variants"]
            pm_b = {}
            for i, h in enumerate(hg_names):
                e_id = float(vb["ideal"]["eta_weighted"][i])
                e_gt = float(vb["truth"]["eta_weighted"][i])
                e_pm = float(vb["prior_mean"]["eta_weighted"][i])
                pm_b[h] = {
                    "eta_ideal_w": round(e_id, 6), "eta_truth_w": round(e_gt, 6),
                    "dl_truth_w": round(e_id - e_gt, 6), "eta_pm_w": round(e_pm, 6),
                    "one_minus_eta_pm_w": round(1.0 - e_pm, 6),
                }
            buie_out[b_tag] = {"sun_params": b_params, "elapsed_s": round(time.perf_counter() - tb0, 2), "per_mirror": pm_b}

    # 3. Optional R10 raw deflectometry receiver trace
    r10_out: dict[str, Any] | None = None
    if raw_defl_pack is not None:
        tr10_0 = time.perf_counter()
        raw_pts = torch.stack([raw_defl_pack["points"][h] for h in hg_names], dim=0)
        raw_nrms = torch.stack([raw_defl_pack["normals"][h] for h in hg_names], dim=0)
        tr_r10 = o7v.trace_raw_deflectometry_receiver(
            sc_7a, cp_id, raw_pts, raw_nrms, grid, GAUSS_H0[0], GAUSS_H0[1], device, batch_size=batch_size, seed=seed,
        )
        vr = tr_r10["variants"]
        pm_r10 = {}
        for i, h in enumerate(hg_names):
            e_id, e_rd = float(vr["ideal"]["eta_weighted"][i]), float(vr["raw_defl"]["eta_weighted"][i])
            e_id_u, e_rd_u = float(vr["ideal"]["eta_unweighted"][i]), float(vr["raw_defl"]["eta_unweighted"][i])
            pk_id, pk_rd = float(vr["ideal"]["peak_weighted"][i]), float(vr["raw_defl"]["peak_weighted"][i])
            pm_r10[h] = {
                "eta_ideal_w": round(e_id, 6), "eta_raw_defl_w": round(e_rd, 6), "dl_raw_defl_w": round(e_id - e_rd, 6),
                "eta_ideal_u": round(e_id_u, 6), "eta_raw_defl_u": round(e_rd_u, 6), "dl_raw_defl_u": round(e_id_u - e_rd_u, 6),
                "peak_ideal_w": round(pk_id, 6), "peak_raw_defl_w": round(pk_rd, 6),
                "peak_rel_diff_raw_defl_w": round((pk_rd - pk_id) / max(pk_id, 1e-12), 6),
                "peak_abs_rel_diff_raw_defl_w": round(abs(pk_rd - pk_id) / max(pk_id, 1e-12), 6),
            }
        r10_out = {"method": raw_defl_pack["method"], "elapsed_s": round(time.perf_counter() - tr10_0, 2), "per_mirror": pm_r10}

    del sc_7a
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. 7b photo feature extraction (F1-F3 at N_RAYS=100 under H6 + F4 at N_RAYS=20)
    t_7b = time.perf_counter()
    sc_eval = build_split_scenario(active_ids, manifest, cache, n_rays=100, device=device, use_fitted=False)
    hg_e = sc_eval.heliostat_field.heliostat_groups[0]
    hg_e_names = list(hg_e.names)
    assert hg_e_names == hg_names
    n_m = len(hg_e_names)
    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0).unsqueeze(0).expand(n_m, hg_e.number_of_facets_per_heliostat, -1, -1)
    )
    with torch.no_grad():
        pts_pm, nrms_pm = NURBSSurfaces(hg_e.nurbs_degrees, cp_pm.to(device), device=device).calculate_surface_points_and_normals(
            eval_pts, canting=hg_e.canting, facet_translations=hg_e.facet_translations, device=device
        )
        hg_e.surface_points = pts_pm.reshape(n_m, -1, 4)
        hg_e.surface_normals = nrms_pm.reshape(n_m, -1, 4)

    cal_map: dict[str, dict[str, torch.Tensor]] = {}
    feats_per_m: dict[str, dict[str, Any]] = {}
    for vi, hid in enumerate(hg_e_names):
        cal_by_id = {str(c["id"]): c for c in manifest["heliostats"][hid]["calibrations"]}
        fids = train_fids[hid]
        cd = load_mirror_cal_batch(hid, [cal_by_id[fid] for fid in fids], sc_eval, device)
        cal_map[hid] = cd
        with torch.no_grad():
            raw_pm = trace_one_mirror_in_group(sc_eval, vi, n_m, cd, h6_cfg["sun_type"], h6_cfg["sun_params"], device, seed=seed)
            pred_pm = fm.apply_post_optics(raw_pm, "H6", h6_cfg["post_params"])
            gt_dev = cd["gt"].to(device)
            mom_real, mom_pm = compute_spot_moments(gt_dev), compute_spot_moments(pred_pm)
            fmet = fm.compute_flux_metrics_per_image(pred_pm, gt_dev)
            w_real = mom_real["rms_r_m"].cpu().numpy()
            w_pm = mom_pm["rms_r_m"].cpu().numpy()
            w_ex = w_real - w_pm
            maj_real, maj_pm = mom_real["major_r_m"].cpu().numpy(), mom_pm["major_r_m"].cpu().numpy()
            sk_real, sk_pm = mom_real["skew3"].cpu().numpy(), mom_pm["skew3"].cpu().numpy()
            kl_arr = fmet["kl"].cpu().numpy()
            l1_arr = (2.0 * (1.0 - fmet["flux_acc_pct"] / 100.0)).cpu().numpy()

        fid_to_idx = {fid: idx for idx, fid in enumerate(fids)}
        by_k_draws: dict[str, dict[str, list[float]]] = {}
        for k_str in ("1", "2", "5"):
            by_k_draws[k_str] = {k: [] for k in ("f1_raw_m", "f1_pm_m", "f1_excess_pm_m", "f2_skew_real", "f3_kl_pm", "f3_l1_pm")}
            for d_fids in k_draws[hid][k_str]:
                d_idx = [fid_to_idx[f] for f in d_fids]
                by_k_draws[k_str]["f1_raw_m"].append(round(float(w_real[d_idx].mean()), 6))
                by_k_draws[k_str]["f1_pm_m"].append(round(float(w_pm[d_idx].mean()), 6))
                by_k_draws[k_str]["f1_excess_pm_m"].append(round(float(w_ex[d_idx].mean()), 6))
                by_k_draws[k_str]["f2_skew_real"].append(round(float(sk_real[d_idx].mean()), 6))
                by_k_draws[k_str]["f3_kl_pm"].append(round(float(kl_arr[d_idx].mean()), 6))
                by_k_draws[k_str]["f3_l1_pm"].append(round(float(l1_arr[d_idx].mean()), 6))

        feats_per_m[hid] = {
            "r_m": round(float(tbl[hid]["r_m"]), 3),
            "east_m": round(float(tbl[hid]["east_m"]), 3),
            "north_m": round(float(tbl[hid]["north_m"]), 3),
            "frame_ids_k10": fids,
            "unseen_frame_ids": unseen_fids[hid],
            "k_draws": k_draws[hid],
            "f1_raw_m": round(float(w_real.mean()), 6),
            "f1_pm_m": round(float(w_pm.mean()), 6),
            "f1_excess_pm_m": round(float(w_ex.mean()), 6),
            "f1_ratio_pm": round(float((w_real / np.maximum(w_pm, 1e-6)).mean()), 6),
            "f1_major_m": round(float(maj_real.mean()), 6),
            "f1_excess_major_m": round(float((maj_real - maj_pm).mean()), 6),
            "f2_skew_real": round(float(sk_real.mean()), 6),
            "f2_skew_excess_pm": round(float((sk_real - sk_pm).mean()), 6),
            "f3_kl_pm": round(float(kl_arr.mean()), 6),
            "f3_l1_pm": round(float(l1_arr.mean()), 6),
            "by_k_draws": by_k_draws,
        }

    del sc_eval
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for b0 in range(0, n_m, f4_batch_size):
        b_ids = hg_e_names[b0 : min(b0 + f4_batch_size, n_m)]
        sc_b = build_split_scenario(b_ids, manifest, cache, n_rays=20, device=device, use_fitted=False)
        b_names = list(sc_b.heliostat_field.heliostat_groups[0].names)
        b_pm = torch.stack([cp_pm[hg_e_names.index(h)] for h in b_names], dim=0)
        f4_res = fit_f4_facet_tilts_batched(
            sc_b, b_pm,
            torch.stack([cal_map[h]["gt"] for h in b_names], dim=0),
            torch.stack([cal_map[h]["inc"] for h in b_names], dim=0),
            torch.stack([cal_map[h]["tidx"] for h in b_names], dim=0),
            torch.stack([cal_map[h]["tc"] for h in b_names], dim=0),
            h6_cfg, device, n_rays_opt=20, steps=f4_steps, lr=3e-4, k_micro=5, seed=seed,
        )
        for bi, hid in enumerate(b_names):
            r_m = float(tbl[hid]["r_m"])
            t_rms = float(f4_res["f4_tilt_rms_mrad"][bi])
            feats_per_m[hid].update({
                "f4_tilt_rms_mrad": round(t_rms, 6),
                "f4_tilt_max_mrad": round(float(f4_res["f4_tilt_max_mrad"][bi]), 6),
                "f4_disp_m": round(2.0 * r_m * t_rms * 1e-3, 6),
                "f4_kl_drop": round(float(f4_res["f4_kl_drop"][bi]), 6),
                "f4_kl_end": round(float(f4_res["f4_kl_end"][bi]), 6),
            })
        del sc_b
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "split": split,
        "roles": ["test"],
        "n_mirrors": len(hg_names),
        "mirror_ids": sorted(active_ids),
        "n_train_for_prior_mean": len(train_ids),
        "h6_cfg": {"sun_type": h6_cfg["sun_type"], "sun_params": h6_cfg["sun_params"], "post_params": h6_cfg["post_params"]},
        "elapsed_s": round(time.perf_counter() - t_split, 2),
        "receiver_7a": {
            "by_scale": by_scale,
            "buie_sensitivity": buie_out if include_buie else None,
            "r10_raw_defl": r10_out,
        },
        "features_7b": {"elapsed_s": round(time.perf_counter() - t_7b, 2), "per_mirror": feats_per_m},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Open #9 Test runner for EP-4 Open #7 (SEALED by default).")
    ap.add_argument("--allow-test", action="store_true", default=False)
    ap.add_argument("--prereg-ref", default=None)
    ap.add_argument("--frame-splits", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=r9.TEST_MANIFEST_PATH)
    ap.add_argument("--cache", type=Path, default=r9.TEST_CACHE_PATH)
    ap.add_argument("--qc-path", type=Path, default=r9.TEST_QC_PATH)
    ap.add_argument("--out-dir", type=Path, default=r9.OUT_DIR)
    ap.add_argument("--r10-pack", type=Path, default=None, help="Pre-packed local R10 raw deflectometry .pt")
    ap.add_argument("--pack-r10-only", action="store_true", help="Build compact Test R10 pack on local Mac and exit.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    formal = not args.smoke
    r9.require_test_unsealed(args.allow_test, formal=formal, prereg_ref=args.prereg_ref)
    hash_seed = require_hash_seed()
    code_ver = require_clean_tree(formal=formal)
    o7v.verify_prereg_params_consistency()

    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, [3, 3])

    if args.pack_r10_only:
        all_test = sorted(set().union(*(sl.get_split_ids(s, ("test",), allow_test=args.allow_test, qc_path=args.qc_path) for s in SPLITS)))
        pack = o7v.build_raw_defl_surface_pack(all_test, cache)
        out_p = args.r10_pack or (args.out_dir / "r10_test_pack.pt")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(pack, out_p)
        print(f"Saved Test R10 raw deflectometry pack ({len(all_test)} mirrors) -> {out_p}")
        return

    device = torch.device(args.device)
    torch.manual_seed(fm.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fm.SEED)
    np.random.seed(fm.SEED)

    manifest = json.loads(args.manifest.read_text())
    grid = rl.build_solar_grid(mode="12d", dt_hours=1.0, min_elev_deg=10.0)
    assert int(grid["n_times"]) == 116
    raw_pack = torch.load(args.r10_pack, map_location="cpu", weights_only=False) if (args.r10_pack and args.r10_pack.exists()) else None

    out: dict[str, Any] = {
        "experiment": "open9_test_ep4_open7",
        "protocol_doc": "docs/OPEN9_TEST_PREREG_DRAFT.md",
        "prereg_ref": args.prereg_ref,
        "code_version": code_ver,
        "pythonhashseed": hash_seed,
        "n_rays": 100,
        "solar_grid": {"mode": "12d", "dt_hours": 1.0, "min_elev_deg": 10.0, "n_times": 116},
        "prereg_main_score_params": o7v.PREREG_MAIN_SCORE_PARAMS,
        "prereg_auroc_thresholds": o7v.PREREG_AUROC_P80_THRESHOLDS,
        "splits": {},
    }
    for s in SPLITS:
        test_ids = sl.get_split_ids(s, ("test",), allow_test=args.allow_test, qc_path=args.qc_path)
        active_ids, train_fids, unseen_fids, k_draws, _ = r9.load_archived_frame_splits_full(args.frame_splits, test_ids)
        out["splits"][s] = run_split_open7_test(
            s, active_ids, train_fids, unseen_fids, k_draws, manifest, cache, grid,
            args.out_dir / "surfaces", device, qc_path=args.qc_path, allow_test=args.allow_test,
            include_buie=True, include_e1=True, raw_defl_pack=raw_pack,
        )

    out_path = args.out_dir / "ep4_open7_test_raw.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved EP-4 Open #7 Test raw -> {out_path}")


if __name__ == "__main__":
    main()
