"""Audit Step 3 (docs/AUDIT_PLAN_truth_degree.md): rebuild baselines, K=0 prior sampling, and H6 Gate B check.

Strictly enforces:
- Degree-[3,3] truth cache (data/clean_pool/nurbs_8x8_deg3_cache.pt) verified against Scenario nurbs_degrees.
- Explicit PYTHONHASHSEED required and logged.
- Split-isolated Train/Val only (Test sealed by split_loader.assert_no_leakage).
- Disjoint train/unseen frame_ids asserted and saved; reconstructed baseline surfaces saved (.pt).
- Legacy cache and legacy result JSONs untouched.
- H6 parameters read strictly from results/gate_b_{split}.json with ZERO recalibration (R4 check).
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
import pca_prior as pp
import posterior_samplers as ps
import split_loader as sl
from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import create_nurbs_evaluation_grid
from run_gate_a import MANIFEST_PATH, N_DRAWS, N_RAYS_EVAL
from run_gate_b import GATE_B_FRAMES, N_RAYS as GATE_B_N_RAYS, build_split_scenario, load_mirror_cal_batch, trace_one_mirror_in_group
from run_open4_val import evaluate_3d_uncertainty, summarize_open4_by_bin
from run_prior_mean_val import SPLITS, build_prior_mean_control_points, compute_split_prior_mean_z
from run_prior_sampling_k0 import N_PARTICLES, open4_source_path, sample_prior_particles_cp

DEG3_CACHE_PATH = Path("data/clean_pool/nurbs_8x8_deg3_cache.pt")
H0_CFG = {
    "tier": 0,
    "n_params": 0,
    "sun_type": "gaussian",
    "sun_params": {"sigma_eff_mrad": 2.09},
    "post_params": {},
}


def require_hash_seed() -> str:
    hs = os.environ.get("PYTHONHASHSEED")
    if hs is None or hs == "random":
        raise RuntimeError("PYTHONHASHSEED must be explicitly fixed (e.g. PYTHONHASHSEED=0) before running audit scripts.")
    return hs


def summarize_metrics_by_bin(per_mirror: dict[str, dict[str, float]], val_ids: list[str], split_table: dict[str, dict[str, Any]]) -> dict[str, Any]:
    bins: dict[str, list[str]] = {"all": list(val_ids)}
    for bname in ("near", "mid", "far"):
        b_ids = [h for h in val_ids if fm.distance_bin(split_table[h]["r_m"]) == bname]
        if b_ids:
            bins[bname] = b_ids

    out: dict[str, Any] = {}
    sample = per_mirror[val_ids[0]]
    for bname, b_ids in bins.items():
        row: dict[str, Any] = {"n_mirrors": len(b_ids)}
        for k in sample:
            vals = np.array([per_mirror[h][k] for h in b_ids], dtype=np.float64)
            row[f"{k}_mean"] = round(float(vals.mean()), 6)
            row[f"{k}_median"] = round(float(np.median(vals)), 6)
        out[bname] = row
    return out


def paired_tests_by_bin(
    pm_a: dict[str, dict[str, float]],
    pm_b: dict[str, dict[str, float]],
    val_ids: list[str],
    split_table: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    metrics = [
        ("normal_rmse_mrad", False),
        ("surf_z_mae_mm", False),
        ("normal_rmse_detilt_mrad", False),
        ("surf_z_mae_detilt_mm", False),
        ("normal_rmse_raw_defl_mrad", False),
        ("kl", False),
        ("flux_acc_pct", True),
        ("top1_rel_err_pct", False),
        ("a50_rel_err_pct", False),
    ]
    sample_a = pm_a[val_ids[0]]
    metrics = [(mk, hib) for mk, hib in metrics if mk in sample_a and np.isfinite(sample_a[mk])]
    bins: dict[str, list[str]] = {"all": list(val_ids)}
    for bname in ("near", "mid", "far"):
        b_ids = [h for h in val_ids if fm.distance_bin(split_table[h]["r_m"]) == bname]
        if b_ids:
            bins[bname] = b_ids
    out: dict[str, Any] = {}
    for bname, b_ids in bins.items():
        out[bname] = {}
        for mk, hib in metrics:
            a = np.array([pm_a[h][mk] for h in b_ids], dtype=np.float64)
            b = np.array([pm_b[h][mk] for h in b_ids], dtype=np.float64)
            out[bname][mk] = ps.paired_wilcoxon_directional(a, b, higher_is_better=hib)
    return out


def load_disjoint_balanced_unseen(
    split_name: sl.SplitName,
    val_ids: list[str],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    sc_eval: Any,
    device: torch.device,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, list[str]], dict[str, list[str]]]:
    """Load PAINT balanced unseen frames guaranteed disjoint from the saved #4b K=10 train frame_ids."""
    kcurve_ref_p = Path(f"results/kcurve_{split_name}_H6_deg3_map300.json")
    if not kcurve_ref_p.exists():
        kcurve_ref_p = Path(f"results/archive/2026-12_biased_truth/kcurve_{split_name}_H6_map300.json")
    kcurve_ref = json.loads(kcurve_ref_p.read_text())
    unseen_map: dict[str, dict[str, torch.Tensor]] = {}
    unseen_fids: dict[str, list[str]] = {}
    train10_fids: dict[str, list[str]] = {}

    for hid in val_ids:
        tr_ids = [str(fid) for fid in kcurve_ref["by_k"]["10"]["frame_ids"][hid][0]]
        tr_set = set(tr_ids)
        train10_fids[hid] = tr_ids

        hinfo = manifest["heliostats"][hid]
        best_dt = cache["mirrors"][hid]["best_defl_datetime"]
        sp = sl.build_paint_official_frame_splits(
            hid, hinfo["calibrations"], best_dt, split_type="balanced", window_days=180.0
        )
        te_frames = [c for c in sp["test"] if str(c["id"]) not in tr_set]
        te_frames = sorted(te_frames, key=lambda c: (float(c["sun_azimuth"]), float(c["sun_elevation"]), str(c["id"])))
        if len(te_frames) > 24:
            idxs = [round(i * (len(te_frames) - 1) / 23) for i in range(24)]
            te_frames = [te_frames[i] for i in idxs]
        u_ids = [str(c["id"]) for c in te_frames]
        fm.assert_disjoint_frame_ids(tr_ids, u_ids, label=f"{split_name}/{hid}")
        unseen_fids[hid] = u_ids
        unseen_map[hid] = load_mirror_cal_batch(hid, te_frames, sc_eval, device)
    return unseen_map, unseen_fids, train10_fids


def eval_surface_all_metrics(
    ctrl: torch.Tensor,
    val_ids: list[str],
    sc_eval: Any,
    unseen_map: dict[str, dict[str, torch.Tensor]],
    geom_3d: dict[str, np.ndarray],
    ctrl_z_mae: np.ndarray,
    raw_defl_rmse: np.ndarray,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    torch.manual_seed(fm.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fm.SEED)
    hg = sc_eval.heliostat_field.heliostat_groups[0]
    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(len(val_ids), hg.number_of_facets_per_heliostat, -1, -1)
    )
    out: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        pts, nrms = NURBSSurfaces(hg.nurbs_degrees, ctrl.to(device), device=device).calculate_surface_points_and_normals(
            eval_pts, canting=hg.canting, facet_translations=hg.facet_translations, device=device
        )
        hg.surface_points = pts.reshape(len(val_ids), -1, 4)
        hg.surface_normals = nrms.reshape(len(val_ids), -1, 4)
        for vi, hid in enumerate(val_ids):
            cd = unseen_map[hid]
            raw = trace_one_mirror_in_group(
                sc_eval, vi, len(val_ids), cd, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=fm.SEED
            )
            pred = fm.apply_post_optics(raw, fwd_h, fwd_cfg["post_params"])
            m = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred, cd["gt"].to(device)))
            m["normal_rmse_mrad"] = float(geom_3d["normal_rmse_mrad"][vi])
            m["surf_z_mae_mm"] = float(geom_3d["surf_z_mae_mm"][vi])
            m["ctrl_z_mae_mm"] = float(ctrl_z_mae[vi])
            m["normal_rmse_detilt_mrad"] = float(geom_3d["normal_rmse_detilt_mrad"][vi])
            m["surf_z_mae_detilt_mm"] = float(geom_3d["surf_z_mae_detilt_mm"][vi])
            m["normal_rmse_raw_defl_mrad"] = float(raw_defl_rmse[vi])
            out[hid] = m
    return out


def run_part_a_baselines(
    manifest: dict[str, Any],
    cache: dict[str, Any],
    device: torch.device,
    hash_seed: str,
    skip_raw_defl: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    splits_h6: dict[str, Any] = {}
    splits_h0: dict[str, Any] = {}
    surf_dir = Path("results/surfaces")
    surf_dir.mkdir(parents=True, exist_ok=True)

    for split_name in SPLITS:
        ts = time.perf_counter()
        gb_path = Path(f"results/gate_b_{split_name}.json")
        gb = json.loads(gb_path.read_text())
        assert gb["split"] == split_name
        h6_cfg = gb["candidates"]["H6"]

        train_ids, z_mean = compute_split_prior_mean_z(split_name, cache)
        val_ids = sl.get_split_ids(split_name, ("val",))
        sl.assert_no_leakage(split_name, val_ids, allowed_roles=("val",))
        assert not (set(train_ids) & set(val_ids)), f"Train/Val overlap in {split_name}"
        split_table = sl.load_split_table(split_name)

        sc_eval = build_split_scenario(val_ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=False)
        hg = sc_eval.heliostat_field.heliostat_groups[0]
        assert list(hg.names) == val_ids
        fm.assert_cache_degrees_match(cache, hg.nurbs_degrees)

        ideal_ctrl = torch.stack([cache["mirrors"][h]["ideal_cp"] for h in val_ids], dim=0).to(device)
        defl_ctrl = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in val_ids], dim=0).to(device)
        prior_ctrl = build_prior_mean_control_points(val_ids, z_mean, cache, device)

        # Save reconstructed baseline surfaces for full auditability (item 12)
        cp_out = surf_dir / f"audit_baselines_{split_name}_deg3_cp.pt"
        torch.save(
            {
                "split": split_name,
                "nurbs_degrees": hg.nurbs_degrees.detach().cpu().tolist(),
                "cache_path": str(DEG3_CACHE_PATH),
                "train_ids": train_ids,
                "val_ids": val_ids,
                "prior_mean_z_local": z_mean.cpu(),
                "ideal_cp": ideal_ctrl.cpu(),
                "prior_mean_cp": prior_ctrl.cpu(),
                "defl_ref_cp": defl_ctrl.cpu(),
            },
            cp_out,
        )

        # Unified 3D metrics (primary SURF_PTS=50 + R8 per-facet detilt + legacy ctrl_z_mae)
        g_ideal = fm.compute_surface_3d_metrics(ideal_ctrl, defl_ctrl, hg.canting, hg.facet_translations, hg.nurbs_degrees, device)
        g_prior = fm.compute_surface_3d_metrics(prior_ctrl, defl_ctrl, hg.canting, hg.facet_translations, hg.nurbs_degrees, device)
        g_defl = {k: np.zeros(len(val_ids), dtype=np.float64) for k in g_ideal}

        cz_ideal = ((ideal_ctrl[..., 2] - defl_ctrl[..., 2]).abs().mean(dim=(1, 2, 3)) * 1000.0).cpu().numpy()
        cz_prior = ((prior_ctrl[..., 2] - defl_ctrl[..., 2]).abs().mean(dim=(1, 2, 3)) * 1000.0).cpu().numpy()
        cz_defl = np.zeros(len(val_ids), dtype=np.float64)

        # R10 sensitivity: normal RMSE directly against raw deflectometry measurement points
        raw_ideal = np.full(len(val_ids), np.nan, dtype=np.float64)
        raw_prior = np.full(len(val_ids), np.nan, dtype=np.float64)
        raw_defl = np.full(len(val_ids), np.nan, dtype=np.float64)
        if not skip_raw_defl:
            for vi, hid in enumerate(val_ids):
                mrec = cache["mirrors"][hid]
                defl_path = Path(mrec["best_defl_path"])
                raw_ideal[vi] = fm.compute_normal_rmse_vs_raw_defl(
                    ideal_ctrl[vi].cpu(), mrec["ideal_cp"], mrec["canting"], mrec["facet_translations"], hg.nurbs_degrees.cpu(), defl_path
                )
                raw_prior[vi] = fm.compute_normal_rmse_vs_raw_defl(
                    prior_ctrl[vi].cpu(), mrec["ideal_cp"], mrec["canting"], mrec["facet_translations"], hg.nurbs_degrees.cpu(), defl_path
                )
                raw_defl[vi] = fm.compute_normal_rmse_vs_raw_defl(
                    defl_ctrl[vi].cpu(), mrec["ideal_cp"], mrec["canting"], mrec["facet_translations"], hg.nurbs_degrees.cpu(), defl_path
                )
                assert abs(raw_defl[vi] - mrec["fit_normal_rmse_mrad"]) < 1e-4, (hid, raw_defl[vi], mrec["fit_normal_rmse_mrad"])

        unseen_map, unseen_fids, train10_fids = load_disjoint_balanced_unseen(
            split_name, val_ids, manifest, cache, sc_eval, device
        )

        for label, fwd_h, fwd_cfg, bucket in (
            ("H6", "H6", h6_cfg, splits_h6),
            ("H0", "H0", H0_CFG, splits_h0),
        ):
            pm_prior = eval_surface_all_metrics(prior_ctrl, val_ids, sc_eval, unseen_map, g_prior, cz_prior, raw_prior, fwd_h, fwd_cfg, device)
            pm_ideal = eval_surface_all_metrics(ideal_ctrl, val_ids, sc_eval, unseen_map, g_ideal, cz_ideal, raw_ideal, fwd_h, fwd_cfg, device)
            pm_defl = eval_surface_all_metrics(defl_ctrl, val_ids, sc_eval, unseen_map, g_defl, cz_defl, raw_defl, fwd_h, fwd_cfg, device)

            sum_prior = summarize_metrics_by_bin(pm_prior, val_ids, split_table)
            sum_ideal = summarize_metrics_by_bin(pm_ideal, val_ids, split_table)
            sum_defl = summarize_metrics_by_bin(pm_defl, val_ids, split_table)

            bucket[split_name] = {
                "split": split_name,
                "n_train_mirrors": len(train_ids),
                "n_val_mirrors": len(val_ids),
                "nurbs_degrees": hg.nurbs_degrees.detach().cpu().tolist(),
                "cache_path": str(DEG3_CACHE_PATH),
                "surfaces_path": str(cp_out),
                "locked_forward_hypothesis": fwd_h,
                "locked_forward_config": fwd_cfg,
                "forward_config_source": str(gb_path) if fwd_h == "H6" else "ARTIST_H0_default",
                "train_k10_frame_ids_reference": train10_fids,
                "unseen_balanced_frame_ids": unseen_fids,
                "balanced": {
                    "prior_mean": {"summary_by_bin": sum_prior, "per_mirror": pm_prior},
                    "ideal": {"summary_by_bin": sum_ideal, "per_mirror": pm_ideal},
                    "defl_ref": {"summary_by_bin": sum_defl, "per_mirror": pm_defl},
                    "wilcoxon_prior_mean_vs_ideal": paired_tests_by_bin(pm_prior, pm_ideal, val_ids, split_table),
                    "wilcoxon_prior_mean_vs_defl_ref": paired_tests_by_bin(pm_prior, pm_defl, val_ids, split_table),
                },
                "elapsed_s": round(time.perf_counter() - ts, 2),
            }
            sp_all = sum_prior["all"]
            si_all = sum_ideal["all"]
            sd_all = sum_defl["all"]
            print(
                f"  [Part A | {split_name:9s} | {label}] "
                f"PM 3D={sp_all['normal_rmse_mrad_mean']:.4f} (detilt {sp_all['normal_rmse_detilt_mrad_mean']:.4f}, rawDefl {sp_all['normal_rmse_raw_defl_mrad_mean']:.4f}, surfZ {sp_all['surf_z_mae_mm_mean']:.4f}mm) | "
                f"Ideal 3D={si_all['normal_rmse_mrad_mean']:.4f} (rawDefl {si_all['normal_rmse_raw_defl_mrad_mean']:.4f}) | "
                f"KL: PM={sp_all['kl_mean']:.5f} Defl={sd_all['kl_mean']:.5f} Ideal={si_all['kl_mean']:.5f}",
                flush=True,
            )

    meta = {
        "cache_path": str(DEG3_CACHE_PATH),
        "nurbs_degrees": [3, 3],
        "pythonhashseed": hash_seed,
        "device": str(device),
        "seed": fm.SEED,
        "n_rays_eval": N_RAYS_EVAL,
        "torch_version": torch.__version__,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rep_h6 = {"description": "Rebuilt deg-[3,3] baselines (Ideal / Prior-Mean / DeflRef) under unified H6 (Audit Step 3)", "forward_override": "H6", **meta, "splits": splits_h6}
    rep_h0 = {"description": "Rebuilt deg-[3,3] baselines (Ideal / Prior-Mean / DeflRef) under original ARTIST H0 (Audit Step 3 / E1-A1)", "forward_override": "H0", **meta, "splits": splits_h0}

    Path("results/prior_mean_val_H6_deg3.json").write_text(json.dumps(rep_h6, indent=2))
    Path("results/prior_mean_val_H0_deg3.json").write_text(json.dumps(rep_h0, indent=2))
    print(f"Saved results/prior_mean_val_H6_deg3.json & H0_deg3.json ({meta['elapsed_s']:.1f}s)\n", flush=True)
    return rep_h6, rep_h0


def run_part_b_k0_prior_sampling(
    cache: dict[str, Any],
    rep_h6: dict[str, Any],
    device: torch.device,
    hash_seed: str,
    n_seeds_mc: int = 40,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    deg3 = torch.tensor([3, 3], dtype=torch.int32)
    fm.assert_cache_degrees_match(cache, deg3)
    pm_splits = rep_h6["splits"]

    # Match the registered latent dims (K1: 8/8/8, K2: 8/32/8) from Open #4 unified_H6
    by_k: dict[str, Any] = {}
    unique_dims: dict[sl.SplitName, list[int]] = {s: [] for s in SPLITS}
    for k_key in ("K1", "K2"):
        by_k[k_key] = {}
        for s in SPLITS:
            src_path = open4_source_path(s, "unified_H6")
            src = json.loads(src_path.read_text())
            assert src["split"] == s
            d_lat = int(src["selected_balanced"][k_key]["params"]["latent_dim"])
            if d_lat not in unique_dims[s]:
                unique_dims[s].append(d_lat)

            val_ids = sl.get_split_ids(s, ("val",))
            sl.assert_no_leakage(s, val_ids, allowed_roles=("val",))
            split_table = sl.load_split_table(s)

            prior = pp.fit_pca_prior(s, cache, d_lat, mode="pca")
            draw_seed = int(fm.SEED) + 100 * SPLITS.index(s) + d_lat
            cp = sample_prior_particles_cp(prior, val_ids, cache, n_draws=N_DRAWS, n_particles=N_PARTICLES, seed=draw_seed)
            per_mirror = evaluate_3d_uncertainty(cp, val_ids, cache, deg3, device)
            summary = summarize_open4_by_bin(per_mirror, val_ids, split_table)

            pm_pm = pm_splits[s]["balanced"]["prior_mean"]["per_mirror"]
            k0_crps_z = np.array([per_mirror[h]["crps_z_mm"] for h in val_ids], dtype=np.float64)
            pm_ctrl_z = np.array([pm_pm[h]["ctrl_z_mae_mm"] for h in val_ids], dtype=np.float64)
            k0_3d = np.array([per_mirror[h]["normal_rmse_mrad"] for h in val_ids], dtype=np.float64)
            pm_3d = np.array([pm_pm[h]["normal_rmse_mrad"] for h in val_ids], dtype=np.float64)
            crps_red = float((pm_ctrl_z.mean() - k0_crps_z.mean()) / pm_ctrl_z.mean() * 100.0)

            by_k[k_key][s] = {
                "split": s,
                "k_reference": k_key,
                "latent_dim": d_lat,
                "explained_variance_ratio": prior.explained_variance_ratio,
                "n_val_mirrors": len(val_ids),
                "n_draws": N_DRAWS,
                "n_particles": N_PARTICLES,
                "draw_seed": draw_seed,
                "summary_by_bin": summary,
                "prior_mean_reference": {
                    "normal_rmse_mrad_mean": round(float(pm_3d.mean()), 6),
                    "ctrl_z_mae_mm_mean": round(float(pm_ctrl_z.mean()), 6),
                    "surf_z_mae_mm_mean": pm_splits[s]["balanced"]["prior_mean"]["summary_by_bin"]["all"]["surf_z_mae_mm_mean"],
                },
                "crps_z_rel_reduction_vs_prior_mean_pct": round(crps_red, 4),
                "paired_tests": {
                    "crps_z_vs_prior_mean_ctrl_z_mae": ps.paired_wilcoxon_directional(k0_crps_z, pm_ctrl_z, higher_is_better=False),
                    "normal_rmse_vs_prior_mean": ps.paired_wilcoxon_directional(k0_3d, pm_3d, higher_is_better=False),
                },
                "per_mirror": per_mirror,
            }
            a = summary["all"]
            print(
                f"  [Part B K=0 | {k_key} | {s:9s} | d={d_lat:2d}] "
                f"3D={a['normal_rmse_mrad_mean']:.4f} (PM={pm_3d.mean():.4f}) | "
                f"Cov90-z(t)={a['cov90_z_t_pct_mean']:.1f}% | Cov90-sl(t)={a['cov90_slope_t_pct_mean']:.1f}% | "
                f"CRPS-z={a['crps_z_mm_mean']:.4f}mm (-{crps_red:.1f}%)",
                flush=True,
            )

    k0_rep = {
        "description": "Rebuilt deg-[3,3] zero-image (K=0) PCA prior sampling baseline (Audit Step 3, R2)",
        "cache_path": str(DEG3_CACHE_PATH),
        "nurbs_degrees": [3, 3],
        "pythonhashseed": hash_seed,
        "device": str(device),
        "seed": fm.SEED,
        "n_draws": N_DRAWS,
        "n_particles": N_PARTICLES,
        "torch_version": torch.__version__,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_k": by_k,
    }
    Path("results/prior_sampling_k0_deg3.json").write_text(json.dumps(k0_rep, indent=2))

    # 40-seed MC spread on deg-[3,3] cache
    t_mc = time.perf_counter()
    mc_entries: dict[str, Any] = {}
    for s in SPLITS:
        val_ids = sl.get_split_ids(s, ("val",))
        sl.assert_no_leakage(s, val_ids, allowed_roles=("val",))
        pm_pm = pm_splits[s]["balanced"]["prior_mean"]["per_mirror"]
        pm_ctrl_z_mean = float(np.mean([pm_pm[h]["ctrl_z_mae_mm"] for h in val_ids]))
        gt_z_mm = np.stack([cache["mirrors"][h]["fitted_cp"][..., 2].numpy().reshape(-1) * 1000.0 for h in val_ids], axis=0)
        for d_lat in sorted(unique_dims[s]):
            prior = pp.fit_pca_prior(s, cache, d_lat, mode="pca")
            cov_t_seeds, cov_emp_seeds, crps_seeds, red_seeds = [], [], [], []
            for si in range(n_seeds_mc):
                cp = sample_prior_particles_cp(prior, val_ids, cache, n_draws=N_DRAWS, n_particles=N_PARTICLES, seed=fm.SEED + si)
                z_mm = cp[..., 2].numpy().reshape(len(val_ids), N_DRAWS, N_PARTICLES, 256) * 1000.0
                m_ct, m_ce, m_cr = [], [], []
                for vi in range(len(val_ids)):
                    d_ct, d_ce, d_cr = [], [], []
                    for dr in range(N_DRAWS):
                        cov = ps.interval_coverage_90(z_mm[vi, dr], gt_z_mm[vi])
                        d_ct.append(float(cov["cov90_t"].mean() * 100.0))
                        d_ce.append(float(cov["cov90_emp"].mean() * 100.0))
                        d_cr.append(float(ps.ensemble_crps(z_mm[vi, dr], gt_z_mm[vi]).mean()))
                    m_ct.append(float(np.mean(d_ct)))
                    m_ce.append(float(np.mean(d_ce)))
                    m_cr.append(float(np.mean(d_cr)))
                cov_t_seeds.append(float(np.mean(m_ct)))
                cov_emp_seeds.append(float(np.mean(m_ce)))
                cr_mean = float(np.mean(m_cr))
                crps_seeds.append(cr_mean)
                red_seeds.append(float((pm_ctrl_z_mean - cr_mean) / pm_ctrl_z_mean * 100.0))

            def _st(vals: list[float]) -> dict[str, float]:
                arr = np.asarray(vals, dtype=np.float64)
                return {
                    "mean": round(float(arr.mean()), 4),
                    "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
                    "min": round(float(arr.min()), 4),
                    "max": round(float(arr.max()), 4),
                }

            key = f"{s}_d{d_lat}"
            mc_entries[key] = {
                "split": s,
                "latent_dim": d_lat,
                "n_val_mirrors": len(val_ids),
                "prior_mean_ctrl_z_mae_mm": round(pm_ctrl_z_mean, 6),
                "cov90_z_t_pct": _st(cov_t_seeds),
                "cov90_z_emp_pct": _st(cov_emp_seeds),
                "crps_z_mm": _st(crps_seeds),
                "crps_z_rel_reduction_vs_prior_mean_pct": _st(red_seeds),
            }
            print(
                f"  [Part B MC40 | {key:13s}] Cov90-z(t)={mc_entries[key]['cov90_z_t_pct']['mean']:.2f}% "
                f"+/- {mc_entries[key]['cov90_z_t_pct']['sd']:.2f}% | "
                f"CRPS-z={mc_entries[key]['crps_z_mm']['mean']:.4f}mm",
                flush=True,
            )

    mc_rep = {
        "description": "Rebuilt deg-[3,3] 40-seed MC spread for K=0 PCA prior sampling (Audit Step 3)",
        "cache_path": str(DEG3_CACHE_PATH),
        "nurbs_degrees": [3, 3],
        "pythonhashseed": hash_seed,
        "base_seed": fm.SEED,
        "n_seeds": n_seeds_mc,
        "n_draws": N_DRAWS,
        "n_particles": N_PARTICLES,
        "torch_version": torch.__version__,
        "elapsed_s": round(time.perf_counter() - t_mc, 2),
        "by_split_dim": mc_entries,
    }
    Path("results/prior_sampling_k0_mc_spread_deg3.json").write_text(json.dumps(mc_rep, indent=2))
    print(f"Saved results/prior_sampling_k0_deg3.json & mc_spread_deg3.json ({time.perf_counter()-t0:.1f}s)\n", flush=True)
    return k0_rep, mc_rep


def run_part_c_h6_gate_b_check(
    manifest: dict[str, Any],
    cache: dict[str, Any],
    device: torch.device,
    hash_seed: str,
) -> dict[str, Any]:
    """R4 mandatory pause gate: evaluate locked H6 params on new deg-[3,3] truth vs legacy deg-[2,2] Gate B Val."""
    t0 = time.perf_counter()
    splits_out: dict[str, Any] = {}

    for split_name in SPLITS:
        ts = time.perf_counter()
        gb_path = Path(f"results/gate_b_{split_name}.json")
        gb = json.loads(gb_path.read_text())
        assert gb["split"] == split_name
        h6_cfg = gb["candidates"]["H6"]
        old_val_sum = gb["val_summary"]["H6"]
        old_val_pm = gb["val_per_mirror"]["H6"]

        val_ids = sl.get_split_ids(split_name, ("val",))
        sl.assert_no_leakage(split_name, val_ids, allowed_roles=("val",))
        split_table = sl.load_split_table(split_name)

        sc_defl = build_split_scenario(val_ids, manifest, cache, GATE_B_N_RAYS, device, use_fitted=True)
        sc_ideal = build_split_scenario(val_ids, manifest, cache, GATE_B_N_RAYS, device, use_fitted=False)
        fm.assert_cache_degrees_match(cache, sc_defl.heliostat_field.heliostat_groups[0].nurbs_degrees)
        defl_idx = {h: i for i, h in enumerate(sc_defl.heliostat_field.heliostat_groups[0].names)}
        ideal_idx = {h: i for i, h in enumerate(sc_ideal.heliostat_field.heliostat_groups[0].names)}

        new_val_pm: dict[str, dict[str, float]] = {}
        floor_sig_pm: dict[str, dict[str, float]] = {}
        frame_ids_used: dict[str, list[str]] = {}

        for hid in val_ids:
            hinfo = manifest["heliostats"][hid]
            best_dt = cache["mirrors"][hid]["best_defl_datetime"]
            frames = sl.select_gate_b_frames(hinfo["calibrations"], best_dt, max_gap_days=30.0, target_n=GATE_B_FRAMES)
            frame_ids_used[hid] = [str(f["id"]) for f in frames]
            cd = load_mirror_cal_batch(hid, frames, sc_defl, device)

            raw_d = trace_one_mirror_in_group(
                sc_defl, defl_idx[hid], len(val_ids), cd, h6_cfg["sun_type"], h6_cfg["sun_params"], device, seed=fm.SEED
            )
            pred_d = fm.apply_post_optics(raw_d, "H6", h6_cfg["post_params"])
            gt = cd["gt"].to(device)
            new_val_pm[hid] = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred_d, gt))

            raw_i = trace_one_mirror_in_group(
                sc_ideal, ideal_idx[hid], len(val_ids), cd, h6_cfg["sun_type"], h6_cfg["sun_params"], device, seed=fm.SEED
            )
            pred_i = fm.apply_post_optics(raw_i, "H6", h6_cfg["post_params"])
            m_sig = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred_i, pred_d))
            floor_sig_pm[hid] = {
                "sim_floor_top1_pct": new_val_pm[hid]["top1_rel_err_pct"],
                "shape_signal_top1_pct": m_sig["top1_rel_err_pct"],
            }

        bins: dict[str, list[str]] = {"all": list(val_ids)}
        for bname in ("near", "mid", "far"):
            b_ids = [h for h in val_ids if fm.distance_bin(split_table[h]["r_m"]) == bname]
            if b_ids:
                bins[bname] = b_ids

        new_val_sum: dict[str, Any] = {}
        delta_vs_old: dict[str, Any] = {}
        floor_vs_sig_bin: dict[str, Any] = {}
        for bname, b_ids in bins.items():
            agg = {
                "n_mirrors": len(b_ids),
                "kl_mean": round(float(np.mean([new_val_pm[h]["kl"] for h in b_ids])), 6),
                "kl_median": round(float(np.median([new_val_pm[h]["kl"] for h in b_ids])), 6),
                "flux_acc_mean": round(float(np.mean([new_val_pm[h]["flux_acc_pct"] for h in b_ids])), 3),
                "top1_err_mean": round(float(np.mean([new_val_pm[h]["top1_rel_err_pct"] for h in b_ids])), 3),
                "top1_err_median": round(float(np.median([new_val_pm[h]["top1_rel_err_pct"] for h in b_ids])), 3),
                "a50_err_mean": round(float(np.mean([new_val_pm[h]["a50_rel_err_pct"] for h in b_ids])), 3),
                "a50_err_median": round(float(np.median([new_val_pm[h]["a50_rel_err_pct"] for h in b_ids])), 3),
                "a50_a10_pred_mean": round(float(np.mean([new_val_pm[h]["a50_a10_pred"] for h in b_ids])), 4),
                "a50_a10_gt_mean": round(float(np.mean([new_val_pm[h]["a50_a10_gt"] for h in b_ids])), 4),
            }
            new_val_sum[bname] = agg
            old_b = old_val_sum[bname]
            delta_vs_old[bname] = {
                "delta_kl_mean": round(agg["kl_mean"] - old_b["kl_mean"], 6),
                "delta_kl_median": round(agg["kl_median"] - old_b["kl_median"], 6),
                "delta_flux_acc_mean_pp": round(agg["flux_acc_mean"] - old_b["flux_acc_mean"], 3),
                "delta_top1_err_median_pp": round(agg["top1_err_median"] - old_b["top1_err_median"], 3),
                "delta_a50_err_median_pp": round(agg["a50_err_median"] - old_b["a50_err_median"], 3),
                "delta_a50_a10_pred_mean": round(agg["a50_a10_pred_mean"] - old_b["a50_a10_pred_mean"], 4),
            }
            fl_med = float(np.median([floor_sig_pm[h]["sim_floor_top1_pct"] for h in b_ids]))
            sg_med = float(np.median([floor_sig_pm[h]["shape_signal_top1_pct"] for h in b_ids]))
            floor_vs_sig_bin[bname] = {
                "sim_floor_top1_median_pct": round(fl_med, 3),
                "shape_signal_top1_median_pct": round(sg_med, 3),
                "top1_retained": bool(fl_med < sg_med),
            }

        paired_all = {
            "kl": ps.paired_wilcoxon_directional(
                np.array([new_val_pm[h]["kl"] for h in val_ids]),
                np.array([old_val_pm[h]["kl"] for h in val_ids]),
                higher_is_better=False,
            ),
            "flux_acc_pct": ps.paired_wilcoxon_directional(
                np.array([new_val_pm[h]["flux_acc_pct"] for h in val_ids]),
                np.array([old_val_pm[h]["flux_acc_pct"] for h in val_ids]),
                higher_is_better=True,
            ),
            "top1_rel_err_pct": ps.paired_wilcoxon_directional(
                np.array([new_val_pm[h]["top1_rel_err_pct"] for h in val_ids]),
                np.array([old_val_pm[h]["top1_rel_err_pct"] for h in val_ids]),
                higher_is_better=False,
            ),
            "a50_rel_err_pct": ps.paired_wilcoxon_directional(
                np.array([new_val_pm[h]["a50_rel_err_pct"] for h in val_ids]),
                np.array([old_val_pm[h]["a50_rel_err_pct"] for h in val_ids]),
                higher_is_better=False,
            ),
        }

        splits_out[split_name] = {
            "split": split_name,
            "n_val_mirrors": len(val_ids),
            "locked_h6_config": h6_cfg,
            "legacy_gate_b_source": str(gb_path),
            "gate_b_val_frame_ids": frame_ids_used,
            "legacy_deg2_cache_val_summary": old_val_sum,
            "new_deg3_cache_val_summary": new_val_sum,
            "delta_new_minus_old": delta_vs_old,
            "paired_wilcoxon_new_vs_old_all": paired_all,
            "floor_vs_signal_h6_deg3": floor_vs_sig_bin,
            "new_val_per_mirror": new_val_pm,
            "elapsed_s": round(time.perf_counter() - ts, 2),
        }
        na, oa, da = new_val_sum["all"], old_val_sum["all"], delta_vs_old["all"]
        print(
            f"  [Part C H6 Gate B | {split_name:9s}] "
            f"KL: {oa['kl_mean']:.5f} -> {na['kl_mean']:.5f} ({da['delta_kl_mean']:+.5f}, p={paired_all['kl']['p_two_sided']:.3g}) | "
            f"Acc: {oa['flux_acc_mean']:.2f}% -> {na['flux_acc_mean']:.2f}% ({da['delta_flux_acc_mean_pp']:+.2f}pp) | "
            f"Top1: {oa['top1_err_median']:.2f}% -> {na['top1_err_median']:.2f}% | "
            f"A50: {oa['a50_err_median']:.2f}% -> {na['a50_err_median']:.2f}% | "
            f"A50/A10: {oa['a50_a10_pred_mean']:.3f} -> {na['a50_a10_pred_mean']:.3f} (GT {na['a50_a10_gt_mean']:.3f})",
            flush=True,
        )

    report = {
        "description": "R4 mandatory descriptive check: locked Gate B H6 forward model evaluated with new degree-[3,3] truth cache vs legacy degree-[2,2] truth cache (ZERO recalibration).",
        "cache_path": str(DEG3_CACHE_PATH),
        "nurbs_degrees": [3, 3],
        "pythonhashseed": hash_seed,
        "device": str(device),
        "seed": fm.SEED,
        "n_rays": GATE_B_N_RAYS,
        "frames_per_mirror": GATE_B_FRAMES,
        "torch_version": torch.__version__,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "splits": splits_out,
    }
    Path("results/gate_b_h6_deg3_check.json").write_text(json.dumps(report, indent=2))
    print(f"Saved results/gate_b_h6_deg3_check.json ({report['elapsed_s']:.1f}s)\n", flush=True)
    return report


def patch_raw_defl_sensitivity_local(cache: dict[str, Any]) -> None:
    """Compute exact R10 normal_rmse_raw_defl_mrad locally from saved .pt surfaces and patch H6/H0 JSONs."""
    t0 = time.perf_counter()
    deg3 = torch.tensor([3, 3], dtype=torch.int32)
    fm.assert_cache_degrees_match(cache, deg3)

    computed: dict[str, dict[str, dict[str, float]]] = {}
    for s in SPLITS:
        surf = torch.load(Path(f"results/surfaces/audit_baselines_{s}_deg3_cp.pt"), map_location="cpu", weights_only=False)
        val_ids = surf["val_ids"]
        computed[s] = {"ideal": {}, "prior_mean": {}, "defl_ref": {}}
        for vi, hid in enumerate(val_ids):
            mrec = cache["mirrors"][hid]
            defl_path = Path(mrec["best_defl_path"])
            for key, cp_key in (("ideal", "ideal_cp"), ("prior_mean", "prior_mean_cp"), ("defl_ref", "defl_ref_cp")):
                val = fm.compute_normal_rmse_vs_raw_defl(
                    surf[cp_key][vi], mrec["ideal_cp"], mrec["canting"], mrec["facet_translations"], deg3, defl_path
                )
                computed[s][key][hid] = float(val)
            assert abs(computed[s]["defl_ref"][hid] - mrec["fit_normal_rmse_mrad"]) < 1e-4, hid
        print(
            f"  [R10 rawDefl | {s:9s}] Ideal={np.mean(list(computed[s]['ideal'].values())):.4f} | "
            f"PriorMean={np.mean(list(computed[s]['prior_mean'].values())):.4f} | "
            f"DeflRef={np.mean(list(computed[s]['defl_ref'].values())):.4f} mrad",
            flush=True,
        )

    for path in (Path("results/prior_mean_val_H6_deg3.json"), Path("results/prior_mean_val_H0_deg3.json")):
        rep = json.loads(path.read_text())
        for s in SPLITS:
            sp = rep["splits"][s]
            val_ids = list(sp["unseen_balanced_frame_ids"].keys())
            split_table = sl.load_split_table(s)
            bal = sp["balanced"]
            for key in ("ideal", "prior_mean", "defl_ref"):
                for hid in val_ids:
                    bal[key]["per_mirror"][hid]["normal_rmse_raw_defl_mrad"] = computed[s][key][hid]
                bal[key]["summary_by_bin"] = summarize_metrics_by_bin(bal[key]["per_mirror"], val_ids, split_table)
            bal["wilcoxon_prior_mean_vs_ideal"] = paired_tests_by_bin(
                bal["prior_mean"]["per_mirror"], bal["ideal"]["per_mirror"], val_ids, split_table
            )
            bal["wilcoxon_prior_mean_vs_defl_ref"] = paired_tests_by_bin(
                bal["prior_mean"]["per_mirror"], bal["defl_ref"]["per_mirror"], val_ids, split_table
            )
        rep["r10_raw_defl_patched_locally"] = True
        path.write_text(json.dumps(rep, indent=2))
    print(f"Patched R10 raw deflectometry sensitivity into H6 & H0 JSONs ({time.perf_counter()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-seeds-mc", type=int, default=40)
    ap.add_argument("--skip-raw-defl", action="store_true", help="Skip raw HDF5 R10 check on GPU host without Deflectometry/*.h5")
    ap.add_argument("--patch-raw-defl", action="store_true", help="Local-only pass: compute R10 raw deflectometry metrics and patch H6/H0 JSONs")
    args = ap.parse_args()

    hash_seed = require_hash_seed()
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, [3, 3])

    if args.patch_raw_defl:
        patch_raw_defl_sensitivity_local(cache)
        return

    device = torch.device(args.device)
    torch.manual_seed(fm.SEED)
    np.random.seed(fm.SEED)
    manifest = json.loads(MANIFEST_PATH.read_text())

    print("=== Audit Step 3A: Rebuilding deg-[3,3] baselines (H6 + H0) ===", flush=True)
    rep_h6, _ = run_part_a_baselines(manifest, cache, device, hash_seed, skip_raw_defl=args.skip_raw_defl)

    print("=== Audit Step 3B: Rebuilding deg-[3,3] K=0 PCA prior sampling (+ 40-seed MC spread) ===", flush=True)
    run_part_b_k0_prior_sampling(cache, rep_h6, device, hash_seed, n_seeds_mc=args.n_seeds_mc)

    print("=== Audit Step 3C: R4 Mandatory H6 Gate B Descriptive Check ===", flush=True)
    run_part_c_h6_gate_b_check(manifest, cache, device, hash_seed)

    print("=== AUDIT STEP 3 COMPLETE (PAUSE FOR RESEARCHER REVIEW OF R4 H6 GATE B CHECK) ===", flush=True)


if __name__ == "__main__":
    main()
