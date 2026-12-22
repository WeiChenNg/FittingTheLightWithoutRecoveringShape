"""Audited Open #4b K-curve rerun on deg-[3,3] truth cache (docs/AUDIT_PLAN_truth_degree.md Step 4).

Fixes all three audit findings in one clean run:
1. Degree-[3,3] truth cache (data/clean_pool/nurbs_8x8_deg3_cache.pt) verified against Scenario nurbs_degrees,
   with split-own Train PCA prior & Prior-Mean rebuilt on [3,3] (R2).
2. MAP and Langevin run in the SAME job on the EXACT SAME locked train frame_ids (read from
   results/kcurve_{split}_H6_map300.json) and exact disjoint unseen frame_ids (from Step 3
   results/prior_mean_val_H6_deg3.json), with explicit PYTHONHASHSEED and zero-overlap assertion.
3. Saves all reconstructed control points and latent theta to results/surfaces/kcurve_{split}_H6_deg3_map300_cp.pt.
4. R3 convergence observation: runs registered 300-step MAP as the primary audited result, AND continues
   any unconverged surface (||dtheta|| >= 1e-3) up to --max-conv-steps (default 2000) strictly as a
   descriptive convergence-step observation (never alters the 300-step primary verdict).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_kcurve as ak
import forward_models as fm
import pca_prior as pp
import posterior_samplers as ps
import split_loader as sl
from artist.nurbs.utils import create_nurbs_evaluation_grid
from artist.optim.loss import KLDivergenceLoss
from run_gate_a import MANIFEST_PATH, N_DRAWS, N_RAYS_OPT
from run_gate_b import build_split_scenario, load_mirror_cal_batch
from run_kcurve_val import CLIP, KS, LANGEVIN_ETA, LANGEVIN_STEPS, MAP_ETA, N_PARTICLES
from run_open4_val import (
    _slice_chunk_train_tensors,
    _trace_and_kl_per_particle,
    build_chunk_scenarios,
    evaluate_3d_uncertainty,
    evaluate_unseen_flux_and_uncertainty,
    run_pca_posterior_sampling,
    summarize_open4_by_bin,
)

DEG3_CACHE_PATH = Path("data/clean_pool/nurbs_8x8_deg3_cache.pt")
PRIOR_MEAN_H6_DEG3_PATH = Path("results/prior_mean_val_H6_deg3.json")
MAP_STEPS_PRIMARY = 300
CONV_TOL = 1e-3
MAX_CONV_STEPS = 2000
SPLITS: tuple[sl.SplitName, ...] = ("id_random", "near_far", "east_west")


def require_hash_seed() -> str:
    hs = os.environ.get("PYTHONHASHSEED")
    if hs is None or hs == "random":
        raise RuntimeError("PYTHONHASHSEED must be explicitly fixed (e.g. PYTHONHASHSEED=0).")
    return hs


def load_locked_train_tensors(
    val_ids: list[str],
    manifest: dict[str, Any],
    legacy_kcurve: dict[str, Any],
    sc_parse: Any,
    k: int,
    n_draws_use: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, list[list[str]]]]:
    """Load exact saved train frame_ids from results/kcurve_{split}_H6_map300.json (never re-split)."""
    batches: dict[str, list[torch.Tensor]] = {"gt": [], "inc": [], "tidx": [], "tc": []}
    frame_ids: dict[str, list[list[str]]] = {}
    saved_fids = legacy_kcurve["by_k"][str(k)]["frame_ids"]
    for hid in val_ids:
        cal_by_id = {str(c["id"]): c for c in manifest["heliostats"][hid]["calibrations"]}
        draws_fids = [[str(fid) for fid in d] for d in saved_fids[hid][:n_draws_use]]
        assert len(draws_fids) == n_draws_use, (hid, k, len(draws_fids), n_draws_use)
        for d in draws_fids:
            assert len(d) == k, (hid, k, len(d))
        frame_ids[hid] = draws_fids
        for d in draws_fids:
            frames = [cal_by_id[fid] for fid in d]
            cd = load_mirror_cal_batch(hid, frames, sc_parse, device)
            for key in batches:
                batches[key].append(cd[key])
    return {key: torch.cat(v, dim=0).to(device) for key, v in batches.items()}, frame_ids


def load_locked_unseen_tensors(
    val_ids: list[str],
    manifest: dict[str, Any],
    pm_split_data: dict[str, Any],
    legacy_kcurve: dict[str, Any],
    sc_parse: Any,
    device: torch.device,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, list[str]]]:
    """Load exact Step-3 disjoint unseen balanced frames and verify zero overlap with K=10 train."""
    unseen_fids_map: dict[str, list[str]] = pm_split_data["unseen_balanced_frame_ids"]
    saved_tr10 = legacy_kcurve["by_k"]["10"]["frame_ids"]
    unseen_cal: dict[str, dict[str, torch.Tensor]] = {}
    out_fids: dict[str, list[str]] = {}
    for hid in val_ids:
        cal_by_id = {str(c["id"]): c for c in manifest["heliostats"][hid]["calibrations"]}
        u_ids = [str(fid) for fid in unseen_fids_map[hid]]
        tr10_ids = [str(fid) for fid in saved_tr10[hid][0]]
        fm.assert_disjoint_frame_ids(tr10_ids, u_ids, label=f"4b/{hid}")
        out_fids[hid] = u_ids
        unseen_cal[hid] = load_mirror_cal_batch(hid, [cal_by_id[fid] for fid in u_ids], sc_parse, device)
    return unseen_cal, out_fids


def run_pca_map_with_conv(
    chunks: list[tuple[list[int], Any]],
    val_ids: list[str],
    cache: dict[str, Any],
    prior: pp.PCAGaussianPrior,
    train_k: dict[str, torch.Tensor],
    k_shot: int,
    n_draws_map: int,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    beta: float,
    primary_steps: int,
    max_conv_steps: int,
    eta: float,
    conv_tol: float,
    device: torch.device,
) -> dict[str, Any]:
    """Noise-free OU-MAP from theta=0: snapshots exact primary_steps (300) AND tracks convergence up to max_conv_steps (R3)."""
    t0 = time.perf_counter()
    prior_dev = prior.to(device)
    kl_loss_fn = KLDivergenceLoss()
    decay = math.exp(-0.5 * eta)

    cp_300 = torch.empty((len(val_ids), n_draws_map, 1, 4, 8, 8, 3), dtype=torch.float32)
    th_300 = torch.empty((len(val_ids), n_draws_map, prior.latent_dim), dtype=torch.float32)
    cp_conv = torch.empty((len(val_ids), n_draws_map, 1, 4, 8, 8, 3), dtype=torch.float32)
    th_conv = torch.empty((len(val_ids), n_draws_map, prior.latent_dim), dtype=torch.float32)

    last_step_300_per_m: dict[str, float] = {}
    last_step_conv_per_m: dict[str, float] = {}
    conv_step_per_m: dict[str, int | None] = {}
    total_steps_run_per_m: dict[str, int] = {}

    dt_300 = 0.0
    dt_extra = 0.0

    for v_indices, sc in chunks:
        c_len = len(v_indices)
        n_surf = c_len * n_draws_map
        sc.light_sources.light_source_list[0].number_of_rays = N_RAYS_OPT
        fm.set_sun_distribution(sc, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device)
        gt_tr, inc_tr, tidx_tr, aim_tr = _slice_chunk_train_tensors(train_k, v_indices, n_draws_map, 1, k_shot, device)
        ideal_xy = torch.stack(
            [cache["mirrors"][val_ids[vi]]["ideal_cp"][..., :2] for vi in v_indices for _ in range(n_draws_map)], dim=0
        ).to(device)
        hg = sc.heliostat_field.heliostat_groups[0]
        eval_pts = (
            create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
            .unsqueeze(0).unsqueeze(0)
            .expand(n_surf * k_shot, hg.number_of_facets_per_heliostat, -1, -1)
        )
        theta = torch.zeros((n_surf, 1, prior.latent_dim), dtype=torch.float32, device=device)
        first_conv_step = torch.full((n_surf,), -1, dtype=torch.int32, device=device)
        step_norms_last = torch.zeros((n_surf,), dtype=torch.float32, device=device)

        # Phase 1: registered primary_steps (300)
        t_p1 = time.perf_counter()
        for step_idx in range(1, primary_steps + 1):
            th = theta.detach().requires_grad_(True)
            ctrl = torch.cat([ideal_xy, prior_dev.decode(th).reshape(n_surf, 4, 8, 8, 1)], dim=-1)
            kl_sum = _trace_and_kl_per_particle(
                sc, ctrl, eval_pts, gt_tr, inc_tr, tidx_tr, aim_tr, k_shot, fwd_h, fwd_cfg, kl_loss_fn, device
            )
            (g,) = torch.autograd.grad((beta * kl_sum).sum(), th)
            new = decay * theta + (1.0 - decay) * ps.clip_score_per_particle(-g.detach(), CLIP)
            sn = (new - theta).norm(dim=-1).squeeze(-1)  # [n_surf]
            newly_conv = (first_conv_step < 0) & (sn < conv_tol)
            first_conv_step[newly_conv] = step_idx
            step_norms_last = sn
            theta = new
        dt_300 += time.perf_counter() - t_p1

        theta_snap_300 = theta.detach().clone()
        sn_snap_300 = step_norms_last.detach().clone()
        steps_run = primary_steps

        # Phase 2 (R3): continue unconverged chunk surfaces up to max_conv_steps (freeze already-converged ones)
        if max_conv_steps > primary_steps and bool((sn_snap_300 >= conv_tol).any()):
            t_p2 = time.perf_counter()
            active = (sn_snap_300 >= conv_tol)  # [n_surf] bool
            for step_idx in range(primary_steps + 1, max_conv_steps + 1):
                th = theta.detach().requires_grad_(True)
                ctrl = torch.cat([ideal_xy, prior_dev.decode(th).reshape(n_surf, 4, 8, 8, 1)], dim=-1)
                kl_sum = _trace_and_kl_per_particle(
                    sc, ctrl, eval_pts, gt_tr, inc_tr, tidx_tr, aim_tr, k_shot, fwd_h, fwd_cfg, kl_loss_fn, device
                )
                (g,) = torch.autograd.grad((beta * kl_sum).sum(), th)
                cand = decay * theta + (1.0 - decay) * ps.clip_score_per_particle(-g.detach(), CLIP)
                sn_cand = (cand - theta).norm(dim=-1).squeeze(-1)
                mask3 = active.view(n_surf, 1, 1)
                theta = torch.where(mask3, cand, theta)
                step_norms_last = torch.where(active, sn_cand, step_norms_last)
                newly_conv = active & (sn_cand < conv_tol)
                first_conv_step[newly_conv & (first_conv_step < 0)] = step_idx
                active = active & (~newly_conv)
                steps_run = step_idx
                if not bool(active.any()):
                    break
            dt_extra += time.perf_counter() - t_p2

        with torch.no_grad():
            z300 = prior_dev.decode(theta_snap_300).reshape(n_surf, 4, 8, 8, 1)
            c300 = torch.cat([ideal_xy, z300], dim=-1).reshape(c_len, n_draws_map, 1, 4, 8, 8, 3).cpu()
            t300 = theta_snap_300.reshape(c_len, n_draws_map, prior.latent_dim).cpu()

            zcv = prior_dev.decode(theta).reshape(n_surf, 4, 8, 8, 1)
            ccv = torch.cat([ideal_xy, zcv], dim=-1).reshape(c_len, n_draws_map, 1, 4, 8, 8, 3).cpu()
            tcv = theta.reshape(c_len, n_draws_map, prior.latent_dim).cpu()

            sn300_m = sn_snap_300.reshape(c_len, n_draws_map).cpu()
            sncv_m = step_norms_last.reshape(c_len, n_draws_map).cpu()
            fcs_m = first_conv_step.reshape(c_len, n_draws_map).cpu()

            for li, vi in enumerate(v_indices):
                hid = val_ids[vi]
                cp_300[vi] = c300[li]
                th_300[vi] = t300[li]
                cp_conv[vi] = ccv[li]
                th_conv[vi] = tcv[li]
                last_step_300_per_m[hid] = float(sn300_m[li].max().item())
                last_step_conv_per_m[hid] = float(sncv_m[li].max().item())
                vals_fc = fcs_m[li].tolist()
                conv_step_per_m[hid] = None if any(v < 0 for v in vals_fc) else int(max(vals_fc))
                total_steps_run_per_m[hid] = int(steps_run)

    return {
        "cp_300": cp_300,
        "theta_300": th_300,
        "cp_conv": cp_conv,
        "theta_conv": th_conv,
        "opt_time_300_s": round(dt_300, 1),
        "opt_time_extra_conv_s": round(dt_extra, 1),
        "opt_time_total_s": round(time.perf_counter() - t0, 1),
        "last_step_norm_max_300": float(max(last_step_300_per_m.values())),
        "last_step_norm_max_conv": float(max(last_step_conv_per_m.values())),
        "last_step_300_per_mirror": last_step_300_per_m,
        "last_step_conv_per_mirror": last_step_conv_per_m,
        "converged_step_per_mirror": conv_step_per_m,
        "total_steps_run_per_mirror": total_steps_run_per_m,
    }


def attach_unified_3d_metrics(
    cp: torch.Tensor,  # [N_val, D, 1, 4, 8, 8, 3]
    val_ids: list[str],
    cache: dict[str, Any],
    nurbs_degrees: torch.Tensor,
    per_mirror: dict[str, dict[str, float]],
    device: torch.device,
) -> None:
    """Attach SURF_PTS=50 surf_z_mae_mm and R8 detilted 3D metrics (averaged across draws)."""
    n_val, n_draws = cp.shape[0], cp.shape[1]
    gt_cp = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in val_ids], dim=0)
    cant = torch.stack([cache["mirrors"][h]["canting"] for h in val_ids], dim=0)
    tr = torch.stack([cache["mirrors"][h]["facet_translations"] for h in val_ids], dim=0)
    for vi, hid in enumerate(val_ids):
        rec_d = cp[vi, :, 0]  # [D, 4, 8, 8, 3]
        gt_d = gt_cp[vi : vi + 1].expand(n_draws, -1, -1, -1, -1)
        c_d = cant[vi : vi + 1].expand(n_draws, -1, -1, -1)
        t_d = tr[vi : vi + 1].expand(n_draws, -1, -1)
        m3 = fm.compute_surface_3d_metrics(rec_d, gt_d, c_d, t_d, nurbs_degrees, device)
        per_mirror[hid]["surf_z_mae_mm"] = float(np.mean(m3["surf_z_mae_mm"]))
        per_mirror[hid]["normal_rmse_detilt_mrad"] = float(np.mean(m3["normal_rmse_detilt_mrad"]))
        per_mirror[hid]["surf_z_mae_detilt_mm"] = float(np.mean(m3["surf_z_mae_detilt_mm"]))


def analyze_audited_kcurve(suffix: str = "_H6_deg3_map300") -> dict[str, Any]:
    """Run exact pre-registered 4b-5 verdict on audited deg-[3,3] #4b results (plus R8 detilt & R3 conv summary)."""
    pm_all = json.loads(PRIOR_MEAN_H6_DEG3_PATH.read_text())["splits"]
    out: dict[str, Any] = {
        "audit_truth_cache": str(DEG3_CACHE_PATH),
        "nurbs_degrees": [3, 3],
        "delta_min": ak.DELTA_MIN,
        "alpha": ak.ALPHA,
        "k_primary": ak.K_PRIMARY,
        "splits": {},
    }
    for split in SPLITS:
        r = json.loads(Path(f"results/kcurve_{split}{suffix}.json").read_text())
        assert r["forward_hypothesis"] == "H6" and r["nurbs_degrees"] == [3, 3]
        assert pm_all[split]["locked_forward_hypothesis"] == "H6"
        ids = r["val_ids"]
        pm_dict = pm_all[split]["balanced"]["prior_mean"]["per_mirror"]
        pm = np.array([pm_dict[h]["normal_rmse_mrad"] for h in ids])
        pm_dt = np.array([pm_dict[h]["normal_rmse_detilt_mrad"] for h in ids])
        pm_kl = np.array([pm_dict[h]["kl"] for h in ids])
        ks = sorted(int(k) for k in r["by_k"])

        err = {0: pm, **{k: np.array([r["by_k"][str(k)]["map"]["per_mirror"][h]["normal_rmse_mrad"] for h in ids]) for k in ks}}
        err_dt = {0: pm_dt, **{k: np.array([r["by_k"][str(k)]["map"]["per_mirror"][h]["normal_rmse_detilt_mrad"] for h in ids]) for k in ks}}
        err_conv10 = np.array([r["by_k"][str(ak.K_PRIMARY)]["map_converged_obs"]["per_mirror"][h]["normal_rmse_mrad"] for h in ids])

        res: dict[str, Any] = {
            "primary": ak.split_verdict(pm - err[ak.K_PRIMARY]),
            "sensitivity_detilt_r8": ak.split_verdict(pm_dt - err_dt[ak.K_PRIMARY]),
            "observation_map_converged_r3": ak.split_verdict(pm - err_conv10),
        }
        cols = sorted(err, reverse=True)
        res["page_trend_p"] = float(stats.page_trend_test(np.column_stack([err[k] for k in cols])).pvalue)

        # R10 raw deflectometry verdict if already patched locally
        if "normal_rmse_raw_defl_mrad" in r["by_k"][str(ak.K_PRIMARY)]["map"]["per_mirror"][ids[0]]:
            pm_raw = np.array([pm_dict[h]["normal_rmse_raw_defl_mrad"] for h in ids])
            err_raw = np.array([r["by_k"][str(ak.K_PRIMARY)]["map"]["per_mirror"][h]["normal_rmse_raw_defl_mrad"] for h in ids])
            res["sensitivity_raw_defl_r10"] = ak.split_verdict(pm_raw - err_raw)

        res["curve"] = {}
        for k in [0] + ks:
            row: dict[str, Any] = {"map_3d": float(err[k].mean()), "map_gain_mean": float((pm - err[k]).mean())}
            if k:
                bk = r["by_k"][str(k)]
                kl = np.array([bk["map"]["per_mirror"][h]["kl"] for h in ids])
                row["map_kl_minus_pm"] = float((kl - pm_kl).mean())
                row["map_last_step_300_max"] = float(bk["map"]["last_step_norm_max"])
                c_obs = bk["map_converged_obs"]
                steps_list = [v for v in c_obs["converged_step_per_mirror"].values() if v is not None]
                row["r3_n_converged_by_300"] = int(sum(1 for v in steps_list if v <= MAP_STEPS_PRIMARY))
                row["r3_n_converged_total"] = int(len(steps_list))
                row["r3_conv_step_median"] = float(np.median(steps_list)) if steps_list else None
                row["r3_conv_step_max"] = int(max(steps_list)) if steps_list else None
                row["r3_map_conv_3d"] = float(np.mean([c_obs["per_mirror"][h]["normal_rmse_mrad"] for h in ids]))
                if "langevin" in bk:
                    lp = bk["langevin"]["per_mirror"]
                    row["lang_3d"] = float(np.mean([lp[h]["normal_rmse_mrad"] for h in ids]))
                    row["lang_cov90_z_t"] = float(np.mean([lp[h]["cov90_z_t_pct"] for h in ids]))
                    row["lang_crps_z_mm"] = float(np.mean([lp[h]["crps_z_mm"] for h in ids]))
            res["curve"][k] = row

        lc = res["curve"][ak.K_PRIMARY].get("lang_cov90_z_t")
        res["coverage_alarm"] = None if lc is None else bool(lc < ak.COVERAGE_ALARM)
        out["splits"][split] = res
        p = res["primary"]
        print(
            f"[4b audited] {split:10s} K=10 gain={p['mean_gain']:+.4f} (med {p['median_gain']:+.4f}, {p['n_better']}/{p['n']}) "
            f"p(>0.05)={p['p_gain_above_delta']:.3g} p(<0.05)={p['p_gain_below_delta']:.3g} -> {p['verdict']} | "
            f"detilt->{res['sensitivity_detilt_r8']['verdict']} ({res['sensitivity_detilt_r8']['mean_gain']:+.4f}) | "
            f"convObs->{res['observation_map_converged_r3']['verdict']} ({res['observation_map_converged_r3']['mean_gain']:+.4f}) | "
            f"LangCov={lc:.1f}%",
            flush=True,
        )

    verdicts = [out["splits"][s]["primary"]["verdict"] for s in SPLITS]
    adj = ak.holm([out["splits"][s]["primary"]["p_gain_above_delta"] for s in SPLITS])
    for s, a in zip(SPLITS, adj):
        out["splits"][s]["primary"]["p_gain_above_delta_holm"] = a
    out["overall"] = ak.overall(verdicts)
    print(f"[4b audited] OVERALL: {out['overall']} (splits={verdicts}; Holm p(>0.05)={[round(a, 4) for a in adj]})", flush=True)
    Path(f"results/kcurve_verdict{suffix}.json").write_text(json.dumps(out, indent=2))
    return out


def patch_raw_defl_4b_local(suffix: str = "_H6_deg3_map300") -> None:
    """Compute exact R10 normal_rmse_raw_defl_mrad locally from saved #4b MAP-300 K=10 surfaces."""
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    deg3 = torch.tensor([3, 3], dtype=torch.int32)
    fm.assert_cache_degrees_match(cache, deg3)
    for split in SPLITS:
        r_path = Path(f"results/kcurve_{split}{suffix}.json")
        s_path = Path(f"results/surfaces/kcurve_{split}{suffix}_cp.pt")
        r = json.loads(r_path.read_text())
        surf = torch.load(s_path, map_location="cpu", weights_only=False)
        val_ids = r["val_ids"]
        cp10 = surf["by_k"]["10"]["map300_cp"]  # [N_val, D, 1, 4, 8, 8, 3]
        for vi, hid in enumerate(val_ids):
            mrec = cache["mirrors"][hid]
            defl_path = Path(mrec["best_defl_path"])
            vals = [
                fm.compute_normal_rmse_vs_raw_defl(
                    cp10[vi, dr, 0], mrec["ideal_cp"], mrec["canting"], mrec["facet_translations"], deg3, defl_path
                )
                for dr in range(cp10.shape[1])
            ]
            r["by_k"]["10"]["map"]["per_mirror"][hid]["normal_rmse_raw_defl_mrad"] = float(np.mean(vals))
        r["r10_raw_defl_k10_patched_locally"] = True
        r_path.write_text(json.dumps(r, indent=2))
    analyze_audited_kcurve(suffix)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=SPLITS, default=None)
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS))
    ap.add_argument("--map-steps", type=int, default=MAP_STEPS_PRIMARY)
    ap.add_argument("--max-conv-steps", type=int, default=MAX_CONV_STEPS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--analyze", action="store_true", help="Run pre-registered verdict aggregation across all 3 splits")
    ap.add_argument("--patch-raw-defl", action="store_true", help="Local-only R10 raw deflectometry patch + verdict")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    hash_seed = require_hash_seed()
    if args.patch_raw_defl:
        patch_raw_defl_4b_local()
        return
    if args.analyze:
        analyze_audited_kcurve()
        return
    if args.split is None:
        raise ValueError("--split is required unless --analyze or --patch-raw-defl is set")

    device = torch.device(args.device)
    torch.manual_seed(fm.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fm.SEED)
    np.random.seed(fm.SEED)

    gb = json.loads(Path(f"results/gate_b_{args.split}.json").read_text())
    assert gb["split"] == args.split
    use_h6_file = gb["selected_hypothesis"] != "H6"
    src_name = f"open4_pca_langevin_{args.split}{'_H6' if use_h6_file else ''}.json"
    src_path = Path("results") / src_name
    if not src_path.exists():
        src_path = Path("results/archive/2026-12_biased_truth") / src_name
    src = json.loads(src_path.read_text())
    fwd_h, fwd_cfg = src["forward_hypothesis"], src["forward_config"]
    assert fwd_h == "H6" and fwd_cfg == gb["candidates"]["H6"]
    sel = src["selected_balanced"]["K2"]["params"]
    d_lat, beta = int(sel["latent_dim"]), float(sel["beta"])

    val_ids = sl.get_split_ids(args.split, ("val",))
    sl.assert_no_leakage(args.split, val_ids, allowed_roles=("val",))
    legacy_4b_path = Path(f"results/archive/2026-12_biased_truth/kcurve_{args.split}_H6_map300.json")
    if not legacy_4b_path.exists():
        legacy_4b_path = Path(f"results/kcurve_{args.split}_H6_map300.json")
    legacy_4b = json.loads(legacy_4b_path.read_text())
    assert legacy_4b["val_ids"] == val_ids

    pm_deg3 = json.loads(PRIOR_MEAN_H6_DEG3_PATH.read_text())["splits"][args.split]
    if args.smoke:
        val_ids = val_ids[:2]
    map_steps = 5 if args.smoke else args.map_steps
    max_conv = 10 if args.smoke else args.max_conv_steps
    lang_steps = 5 if args.smoke else LANGEVIN_STEPS

    split_table = sl.load_split_table(args.split)
    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, [3, 3])
    prior = pp.fit_pca_prior(args.split, cache, d_lat, mode="pca")

    tag = "_smoke" if args.smoke else ""
    out_path = Path(f"results/kcurve_{args.split}_H6_deg3_map{map_steps}{tag}.json")
    surf_path = Path(f"results/surfaces/kcurve_{args.split}_H6_deg3_map{map_steps}{tag}_cp.pt")
    surf_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Audited #4b [{args.split} | deg=[3,3] | H6 | d={d_lat} beta={beta} | "
        f"MAP={map_steps} (R3 max_conv={max_conv}) | Lang={lang_steps}] Val={len(val_ids)} ===",
        flush=True,
    )

    sc_parse = build_split_scenario(val_ids, manifest, cache, N_RAYS_OPT, device, use_fitted=False)
    nurbs_degrees = sc_parse.heliostat_field.heliostat_groups[0].nurbs_degrees.detach().clone()
    fm.assert_cache_degrees_match(cache, nurbs_degrees)

    unseen_bal, unseen_fids = load_locked_unseen_tensors(val_ids, manifest, pm_deg3, legacy_4b, sc_parse, device)
    chunks_map_d5 = build_chunk_scenarios(val_ids, 3, N_DRAWS, 1, manifest, N_RAYS_OPT, device)
    chunks_map_d1 = build_chunk_scenarios(val_ids, 3, 1, 1, manifest, N_RAYS_OPT, device)
    chunks_lang_cache: tuple[int, list] | None = None

    report: dict[str, Any] = {
        "audit_version": "deg3_audit_step4",
        "cache_path": str(DEG3_CACHE_PATH),
        "nurbs_degrees": nurbs_degrees.detach().cpu().tolist(),
        "pythonhashseed": hash_seed,
        "split": args.split,
        "forward_hypothesis": fwd_h,
        "forward_config": fwd_cfg,
        "config_source": str(src_path),
        "train_frame_ids_source": str(legacy_4b_path),
        "unseen_frame_ids_source": str(PRIOR_MEAN_H6_DEG3_PATH),
        "surfaces_path": str(surf_path),
        "latent_dim": d_lat,
        "beta": beta,
        "map_steps": map_steps,
        "max_conv_steps": max_conv,
        "conv_tol": CONV_TOL,
        "map_eta": MAP_ETA,
        "langevin_steps": lang_steps,
        "langevin_eta": LANGEVIN_ETA,
        "n_particles": N_PARTICLES,
        "n_draws_sub": N_DRAWS,
        "n_draws_k10_map": 1,
        "n_draws_k10_langevin": N_DRAWS,
        "seed": fm.SEED,
        "torch_version": torch.__version__,
        "device": str(device),
        "smoke": args.smoke,
        "val_ids": val_ids,
        "unseen_frame_ids": unseen_fids,
        "by_k": {},
    }
    surf_store: dict[str, Any] = {
        "split": args.split,
        "nurbs_degrees": nurbs_degrees.detach().cpu().tolist(),
        "val_ids": val_ids,
        "by_k": {},
    }
    if not args.smoke and out_path.exists() and surf_path.exists():
        prev = json.loads(out_path.read_text())
        if prev.get("split") == args.split and prev.get("nurbs_degrees") == [3, 3] and prev.get("val_ids") == val_ids:
            report["by_k"] = prev.get("by_k", {})
            surf_store = torch.load(surf_path, map_location="cpu", weights_only=False)
            print(f"  Resuming checkpoint: completed Ks={sorted(report['by_k'], key=int)}", flush=True)

    t_all = time.perf_counter()
    for k in args.ks:
        if str(k) in report["by_k"] and "langevin" in report["by_k"][str(k)] and str(k) in surf_store["by_k"]:
            print(f"  [K={k:2d}] SKIP (already complete in checkpoint)", flush=True)
            continue

        # Load full N_DRAWS train tensors for Langevin; MAP uses 1 draw at K=10 (deterministic identical pool)
        train_k_full, fids_full = load_locked_train_tensors(val_ids, manifest, legacy_4b, sc_parse, k, N_DRAWS, device)
        if k == 10:
            train_k_map, fids_map = load_locked_train_tensors(val_ids, manifest, legacy_4b, sc_parse, k, 1, device)
            ch_map, nd_map = chunks_map_d1, 1
        else:
            train_k_map, fids_map = train_k_full, fids_full
            ch_map, nd_map = chunks_map_d5, N_DRAWS

        if args.smoke and k == args.ks[0]:
            res0 = run_pca_map_with_conv(
                ch_map, val_ids, cache, prior, train_k_map, k, nd_map, fwd_h, fwd_cfg, 0.0, 3, 3, MAP_ETA, CONV_TOL, device
            )
            g0 = evaluate_3d_uncertainty(res0["cp_300"], val_ids, cache, nurbs_degrees, device)
            pm_ref = pm_deg3["balanced"]["prior_mean"]["per_mirror"]
            for hid in val_ids:
                assert abs(g0[hid]["normal_rmse_mrad"] - pm_ref[hid]["normal_rmse_mrad"]) < 1e-4, (hid, g0[hid], pm_ref[hid])
            print("  self-check OK: beta=0 deg3 MAP == deg3 Prior-Mean", flush=True)

        # 1) MAP 300-step primary + R3 convergence continuation
        mres = run_pca_map_with_conv(
            ch_map, val_ids, cache, prior, train_k_map, k, nd_map, fwd_h, fwd_cfg, beta, map_steps, max_conv, MAP_ETA, CONV_TOL, device
        )
        g300 = evaluate_3d_uncertainty(mres["cp_300"], val_ids, cache, nurbs_degrees, device)
        f300 = evaluate_unseen_flux_and_uncertainty(mres["cp_300"], ch_map, val_ids, unseen_bal, g300, fwd_h, fwd_cfg, device)
        attach_unified_3d_metrics(mres["cp_300"], val_ids, cache, nurbs_degrees, f300, device)
        s300 = summarize_open4_by_bin(f300, val_ids, split_table)["all"]

        gcv = evaluate_3d_uncertainty(mres["cp_conv"], val_ids, cache, nurbs_degrees, device)
        fcv = evaluate_unseen_flux_and_uncertainty(mres["cp_conv"], ch_map, val_ids, unseen_bal, gcv, fwd_h, fwd_cfg, device)
        attach_unified_3d_metrics(mres["cp_conv"], val_ids, cache, nurbs_degrees, fcv, device)
        scv = summarize_open4_by_bin(fcv, val_ids, split_table)["all"]

        conv_steps_vals = [v for v in mres["converged_step_per_mirror"].values() if v is not None]
        print(
            f"  [K={k:2d} MAP-300] 3D={s300['normal_rmse_mrad_mean']:.4f} KL={s300['kl_mean']:.5f} "
            f"last|dth|={mres['last_step_norm_max_300']:.2e} ({mres['opt_time_300_s']:.0f}s) | "
            f"R3-conv: 3D={scv['normal_rmse_mrad_mean']:.4f} conv={len(conv_steps_vals)}/{len(val_ids)} "
            f"max_step={max(conv_steps_vals) if conv_steps_vals else None} (+{mres['opt_time_extra_conv_s']:.0f}s)",
            flush=True,
        )

        # 2) Langevin in the EXACT SAME run on the EXACT SAME frame_ids
        c_sz = 3 if k <= 2 else 1
        if chunks_lang_cache is None or chunks_lang_cache[0] != c_sz:
            chunks_lang_cache = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            chunks_lang_cache = (c_sz, build_chunk_scenarios(val_ids, c_sz, N_DRAWS, N_PARTICLES, manifest, N_RAYS_OPT, device))
        ch_lang = chunks_lang_cache[1]
        cp_lang, dt_lang = run_pca_posterior_sampling(
            chunks=ch_lang, val_ids=val_ids, split_table=split_table, cache=cache, prior=prior, train_k=train_k_full,
            k_shot=k, n_draws=N_DRAWS, n_particles=N_PARTICLES, fwd_h=fwd_h, fwd_cfg=fwd_cfg,
            sampler_kind="langevin", beta=beta, n_steps=lang_steps, step_lr=LANGEVIN_ETA, device=device,
        )
        glang = evaluate_3d_uncertainty(cp_lang, val_ids, cache, nurbs_degrees, device)
        flang = evaluate_unseen_flux_and_uncertainty(cp_lang, ch_lang, val_ids, unseen_bal, glang, fwd_h, fwd_cfg, device)
        slang = summarize_open4_by_bin(flang, val_ids, split_table)["all"]
        print(
            f"  [K={k:2d} Langevin] 3D={slang['normal_rmse_mrad_mean']:.4f} cov90_z(t)={slang['cov90_z_t_pct_mean']:.1f}% "
            f"CRPS-z={slang['crps_z_mm_mean']:.4f}mm KL={slang['kl_mean']:.5f} ({dt_lang:.0f}s)",
            flush=True,
        )

        report["by_k"][str(k)] = {
            "frame_ids": fids_full,
            "map_frame_ids": fids_map,
            "map": {
                "opt_time_s": mres["opt_time_300_s"],
                "last_step_norm_max": mres["last_step_norm_max_300"],
                "last_step_per_mirror": mres["last_step_300_per_mirror"],
                "per_mirror": f300,
            },
            "map_converged_obs": {
                "opt_time_extra_s": mres["opt_time_extra_conv_s"],
                "last_step_norm_max": mres["last_step_norm_max_conv"],
                "last_step_per_mirror": mres["last_step_conv_per_mirror"],
                "converged_step_per_mirror": mres["converged_step_per_mirror"],
                "total_steps_run_per_mirror": mres["total_steps_run_per_mirror"],
                "per_mirror": fcv,
            },
            "langevin": {
                "opt_time_s": round(dt_lang, 1),
                "per_mirror": flang,
            },
        }
        surf_store["by_k"][str(k)] = {
            "map300_cp": mres["cp_300"],
            "map300_theta": mres["theta_300"],
            "map_conv_cp": mres["cp_conv"],
            "map_conv_theta": mres["theta_conv"],
            "langevin_cp": cp_lang,
        }

        report["elapsed_s"] = round(time.perf_counter() - t_all, 1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        torch.save(surf_store, surf_path)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"Saved audited #4b -> {out_path} & {surf_path} ({report['elapsed_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
