"""Open #4c sim-to-sim control on Val (LEDGER.md v6.7, formally pre-registered 2026-12-10).

Identical to Open #4b 300-step H6 PCA-MAP (same Val mirrors, PAINT balanced sun angles & K-shot draw seeds,
split-own H6 forward model, standard PCA prior, locked d/beta, 300-step noise-free OU-MAP, eta=0.08, clip=20.0),
except real flux observations are replaced by observation-noise-free synthetic flux rendered from each Val
mirror's deflectometry truth (fitted_cp) through the same split-own H6 at N_RAYS_EVAL=100.

Strict 3-seed isolation (LEDGER.md v6.7 4c-4 #1):
  OPT_SEED   = fm.SEED (42)  -- used inside run_pca_map (N_RAYS_OPT=20), identical to Open #4b
  SYNTH_SEED = 10042         -- used to render synthetic observations from fitted_cp (N_RAYS_EVAL=100)
  DIAG_SEED  = 20042         -- common-random-numbers seed for J(theta*) vs J(theta_MAP) & synthetic train KL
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

# Import forward_models first (artist-csp 2.0 circular import), same as run_kcurve_val.py
import forward_models as fm
import pca_prior as pp
import split_loader as sl
from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import create_nurbs_evaluation_grid
from artist.optim.loss import KLDivergenceLoss
from run_gate_a import MANIFEST_PATH, N_DRAWS, N_RAYS_EVAL, N_RAYS_OPT, NURBS_CACHE_PATH
from run_gate_b import build_split_scenario, load_mirror_cal_batch, trace_one_mirror_in_group
from run_kcurve_val import CLIP, KS, MAP_ETA, run_pca_map
from run_open4_val import (
    build_chunk_scenarios,
    evaluate_3d_uncertainty,
    evaluate_unseen_flux_and_uncertainty,
    summarize_open4_by_bin,
)

MAP_STEPS_4C = 300
OPT_SEED = fm.SEED        # 42: exact Open #4b optimization ray seed
SYNTH_SEED = 10042        # independent fixed seed for synthetic observation rendering
DIAG_SEED = 20042         # third independent fixed seed (CRN) for J(theta*) vs J(theta_MAP)

assert len({OPT_SEED, SYNTH_SEED, DIAG_SEED}) == 3, "Seeds must be pairwise distinct!"


def map_objective_value(kl_sum: float, theta: torch.Tensor, beta: float) -> float:
    """Exact MAP objective J(theta) = beta * sum_k KL_k(theta) + 0.5 * ||theta||_2^2.

    Matches the unclipped fixed point of run_pca_map:
      theta = -beta * grad_theta(sum_k KL_k)  <=>  grad_theta J(theta) = 0.
    """
    prior_term = 0.5 * float((theta.detach().to(torch.float64) ** 2).sum().item())
    return float(beta) * float(kl_sum) + prior_term


def _set_single_mirror_surface(
    sc: Any, mirror_idx: int, cp_one: torch.Tensor, device: torch.device
) -> None:
    """Update mirror_idx's surface points and normals in a single-copy Scenario."""
    hg = sc.heliostat_field.heliostat_groups[0]
    eval_pts_1 = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0).unsqueeze(0)
        .expand(1, hg.number_of_facets_per_heliostat, -1, -1)
    )
    with torch.no_grad():
        pts, nrms = NURBSSurfaces(hg.nurbs_degrees, cp_one.to(device), device=device).calculate_surface_points_and_normals(
            eval_pts_1,
            canting=hg.canting[mirror_idx : mirror_idx + 1],
            facet_translations=hg.facet_translations[mirror_idx : mirror_idx + 1],
            device=device,
        )
        hg.surface_points[mirror_idx : mirror_idx + 1] = pts.reshape(1, -1, 4)
        hg.surface_normals[mirror_idx : mirror_idx + 1] = nrms.reshape(1, -1, 4)


def render_synthetic_pools(
    val_ids: list[str],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    real_4b: dict[str, Any],
    sc_synth: Any,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, torch.Tensor]], float]:
    """Render observation-noise-free synthetic flux for each mirror's exact Open #4b train (10) & unseen pools.

    Reuses exact saved K=10 frame_ids from results/kcurve_{split}_H6_map300.json instead of re-calling
    PAINT's DatasetSplitter._get_balanced_splits for train, because PAINT calls random.shuffle(list(set))
    which varies across processes due to PYTHONHASHSEED.
    """
    train_pools: dict[str, dict[str, Any]] = {}
    unseen_pools: dict[str, dict[str, torch.Tensor]] = {}
    kl_loss_fn = KLDivergenceLoss()
    self_check_kl = -1.0

    with torch.no_grad():
        for vi, hid in enumerate(val_ids):
            cal_by_id = {str(c["id"]): c for c in manifest["heliostats"][hid]["calibrations"]}
            tr_ids_10 = list(real_4b["by_k"]["10"]["frame_ids"][hid][0])
            tr_frames = [cal_by_id[fid] for fid in tr_ids_10]
            tr_id_set = set(tr_ids_10)

            sp = sl.build_paint_official_frame_splits(
                hid, manifest["heliostats"][hid]["calibrations"], cache["mirrors"][hid]["best_defl_datetime"],
                split_type="balanced", window_days=180.0,
            )
            te_frames = [c for c in sp["test"] if str(c["id"]) not in tr_id_set]
            assert len(te_frames) > 0, f"No disjoint unseen test frames for {hid}"

            cd_tr = load_mirror_cal_batch(hid, tr_frames, sc_synth, device)
            raw_tr = trace_one_mirror_in_group(
                sc_synth, vi, len(val_ids), cd_tr, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=SYNTH_SEED
            )
            synth_tr = fm.apply_post_optics(raw_tr, fwd_h, fwd_cfg["post_params"]).cpu()

            # Mandatory self-check on mirror 0:
            # (1) re-tracing fitted_cp with SYNTH_SEED must give KL ~ 0
            # (2) re-tracing fitted_cp with DIAG_SEED must give small positive ray-sampling KL (distinct ray stream)
            if vi == 0:
                raw_chk = trace_one_mirror_in_group(
                    sc_synth, vi, len(val_ids), cd_tr, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=SYNTH_SEED
                )
                pred_chk = fm.apply_post_optics(raw_chk, fwd_h, fwd_cfg["post_params"])
                self_check_kl = float(
                    kl_loss_fn(prediction=pred_chk, ground_truth=synth_tr.to(device), reduction_dimensions=(1, 2)).mean().item()
                )
                assert self_check_kl < 1e-6, f"Synthetic rendering self-check failed: KL={self_check_kl}"
                raw_diag_chk = trace_one_mirror_in_group(
                    sc_synth, vi, len(val_ids), cd_tr, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=DIAG_SEED
                )
                pred_diag_chk = fm.apply_post_optics(raw_diag_chk, fwd_h, fwd_cfg["post_params"])
                diag_chk_kl = float(
                    kl_loss_fn(prediction=pred_diag_chk, ground_truth=synth_tr.to(device), reduction_dimensions=(1, 2)).mean().item()
                )
                assert 0.0 < diag_chk_kl < 0.05, f"DIAG_SEED ray independence self-check unexpected: KL={diag_chk_kl}"

            cd_te = load_mirror_cal_batch(hid, te_frames, sc_synth, device)
            raw_te = trace_one_mirror_in_group(
                sc_synth, vi, len(val_ids), cd_te, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=SYNTH_SEED
            )
            synth_te = fm.apply_post_optics(raw_te, fwd_h, fwd_cfg["post_params"]).cpu()

            train_pools[hid] = {
                "frames": tr_frames,
                "id_to_idx": {str(c["id"]): i for i, c in enumerate(tr_frames)},
                "gt": synth_tr,
                "inc": cd_tr["inc"],
                "tidx": cd_tr["tidx"],
                "tc": cd_tr["tc"],
            }
            unseen_pools[hid] = {
                "gt": synth_te,
                "inc": cd_te["inc"],
                "tidx": cd_te["tidx"],
                "tc": cd_te["tc"],
            }
    return train_pools, unseen_pools, self_check_kl


def build_synthetic_k_tensors(
    val_ids: list[str],
    train_pools: dict[str, dict[str, Any]],
    real_4b: dict[str, Any],
    k: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, list[list[str]]]]:
    """Assemble K-shot synthetic train batches using the exact saved frame_ids from Open #4b."""
    batches: dict[str, list[torch.Tensor]] = {"gt": [], "inc": [], "tidx": [], "tc": []}
    frame_ids: dict[str, list[list[str]]] = {}
    saved_fids = real_4b["by_k"][str(k)]["frame_ids"]
    for hid in val_ids:
        tp = train_pools[hid]
        draws = [list(d) for d in saved_fids[hid]]
        assert len(draws) == N_DRAWS and all(len(d) == k for d in draws), (hid, k, draws)
        frame_ids[hid] = draws
        for d_fids in draws:
            idx = [tp["id_to_idx"][fid] for fid in d_fids]
            for key in batches:
                batches[key].append(tp[key][idx])
    return {key: torch.cat(v, dim=0).to(device) for key, v in batches.items()}, frame_ids


def evaluate_train_kl_synth(
    cp_all: torch.Tensor,            # [N_val, D, 1, 4, 8, 8, 3] CPU
    val_ids: list[str],
    train_pools: dict[str, dict[str, Any]],
    frame_ids: dict[str, list[list[str]]],
    sc_diag: Any,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    """Compute per-mirror mean synthetic training KL (averaged over D draws) under DIAG_SEED at N_RAYS_EVAL."""
    kl_loss_fn = KLDivergenceLoss()
    per_mirror_kl: dict[str, float] = {}
    with torch.no_grad():
        for vi, hid in enumerate(val_ids):
            tp = train_pools[hid]
            draw_kls = []
            for d, fids in enumerate(frame_ids[hid]):
                idx = [tp["id_to_idx"][fid] for fid in fids]
                cd = {key: tp[key][idx] for key in ("inc", "tidx", "tc")}
                gt_sub = tp["gt"][idx].to(device)
                _set_single_mirror_surface(sc_diag, vi, cp_all[vi, d, 0 : 1], device)
                raw = trace_one_mirror_in_group(
                    sc_diag, vi, len(val_ids), cd, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=DIAG_SEED
                )
                pred = fm.apply_post_optics(raw, fwd_h, fwd_cfg["post_params"])
                kl_val = float(kl_loss_fn(prediction=pred, ground_truth=gt_sub, reduction_dimensions=(1, 2)).mean().item())
                draw_kls.append(kl_val)
            per_mirror_kl[hid] = round(float(np.mean(draw_kls)), 6)
    return per_mirror_kl


def evaluate_k10_optimizer_diagnostic(
    cp_k10: torch.Tensor,            # [N_val, D, 1, 4, 8, 8, 3] CPU
    val_ids: list[str],
    cache: dict[str, Any],
    prior: pp.PCAGaussianPrior,
    train_pools: dict[str, dict[str, Any]],
    sc_diag: Any,
    nurbs_degrees: torch.Tensor,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    beta: float,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """LEDGER.md v6.7 4c-4 #1: CRN comparison of J(theta*) vs J(theta_MAP) at K=10 under DIAG_SEED."""
    kl_loss_fn = KLDivergenceLoss()
    n_val = len(val_ids)
    star_cp = torch.empty((n_val, 1, 1, 4, 8, 8, 3), dtype=torch.float32)
    theta_stars: dict[str, torch.Tensor] = {}

    for vi, hid in enumerate(val_ids):
        m_cache = cache["mirrors"][hid]
        th_star = prior.encode(m_cache["z_local"].to(torch.float32))
        theta_stars[hid] = th_star
        z_star = prior.decode(th_star).reshape(4, 8, 8, 1)
        star_cp[vi, 0, 0] = torch.cat([m_cache["ideal_cp"][..., :2], z_star], dim=-1)

    # Exact PCA projection ceiling 3D normal RMSE for every Val mirror
    ceiling_geom = evaluate_3d_uncertainty(star_cp, val_ids, cache, nurbs_degrees, device)

    diag: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for vi, hid in enumerate(val_ids):
            tp = train_pools[hid]
            sorted_idx = [tp["id_to_idx"][str(c["id"])] for c in sorted(tp["frames"], key=lambda c: str(c["id"]))]
            cd10 = {key: tp[key][sorted_idx] for key in ("inc", "tidx", "tc")}
            gt10 = tp["gt"][sorted_idx].to(device)
            k_n = int(gt10.shape[0])

            # 1) Evaluate J(theta*) under DIAG_SEED
            th_star = theta_stars[hid]
            _set_single_mirror_surface(sc_diag, vi, star_cp[vi, 0, 0 : 1], device)
            raw_star = trace_one_mirror_in_group(
                sc_diag, vi, n_val, cd10, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=DIAG_SEED
            )
            pred_star = fm.apply_post_optics(raw_star, fwd_h, fwd_cfg["post_params"])
            kl_sum_star = float(kl_loss_fn(prediction=pred_star, ground_truth=gt10, reduction_dimensions=(1, 2)).sum().item())
            prior_star = 0.5 * float((th_star.to(torch.float64) ** 2).sum().item())
            j_star = map_objective_value(kl_sum_star, th_star, beta)

            # 2) Evaluate J(theta_MAP) across all N_DRAWS under the SAME DIAG_SEED (CRN)
            j_maps, kl_sum_maps, prior_maps, norm_maps = [], [], [], []
            for d in range(N_DRAWS):
                cp_d = cp_k10[vi, d, 0]
                th_d = prior.encode(cp_d[..., 2])
                _set_single_mirror_surface(sc_diag, vi, cp_d.unsqueeze(0), device)
                raw_d = trace_one_mirror_in_group(
                    sc_diag, vi, n_val, cd10, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=DIAG_SEED
                )
                pred_d = fm.apply_post_optics(raw_d, fwd_h, fwd_cfg["post_params"])
                kl_sum_d = float(kl_loss_fn(prediction=pred_d, ground_truth=gt10, reduction_dimensions=(1, 2)).sum().item())
                j_maps.append(map_objective_value(kl_sum_d, th_d, beta))
                kl_sum_maps.append(kl_sum_d)
                prior_maps.append(0.5 * float((th_d.to(torch.float64) ** 2).sum().item()))
                norm_maps.append(float(th_d.norm().item()))

            j_map_mean = float(np.mean(j_maps))
            diag[hid] = {
                "ceiling_3d_mrad": ceiling_geom[hid]["normal_rmse_mrad"],
                "ceiling_z_mae_mm": ceiling_geom[hid]["z_mae_mm"],
                "theta_star_norm": round(float(th_star.norm().item()), 6),
                "theta_map_norm_mean": round(float(np.mean(norm_maps)), 6),
                "kl_sum_star": round(kl_sum_star, 6),
                "kl_mean_star": round(kl_sum_star / float(k_n), 6),
                "prior_term_star": round(prior_star, 6),
                "j_star": round(j_star, 6),
                "kl_sum_map_mean": round(float(np.mean(kl_sum_maps)), 6),
                "kl_mean_map_mean": round(float(np.mean(kl_sum_maps)) / float(k_n), 6),
                "prior_term_map_mean": round(float(np.mean(prior_maps)), 6),
                "j_map_mean": round(j_map_mean, 6),
                "j_map_per_draw": [round(x, 6) for x in j_maps],
                "j_diff_map_minus_star": round(j_map_mean - j_star, 6),
                "optimizer_not_reached": bool(j_map_mean > j_star),
            }
    return diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("id_random", "near_far", "east_west"), required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS))
    ap.add_argument("--map-steps", type=int, default=MAP_STEPS_4C)
    ap.add_argument("--smoke", action="store_true", help="2 mirrors, few steps, plus synthetic KL~0 & beta=0 self-checks")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(OPT_SEED)
    np.random.seed(OPT_SEED)

    gb = json.loads(Path(f"results/gate_b_{args.split}.json").read_text())
    assert gb["split"] == args.split
    use_h6_file = gb["selected_hypothesis"] != "H6"
    src_path = Path(f"results/open4_pca_langevin_{args.split}{'_H6' if use_h6_file else ''}.json")
    src = json.loads(src_path.read_text())
    fwd_h, fwd_cfg = src["forward_hypothesis"], src["forward_config"]
    assert fwd_h == "H6", f"Open #4c requires H6, got {fwd_h} from {src_path}"
    sel = src["selected_balanced"]["K2"]["params"]
    d_lat, beta = int(sel["latent_dim"]), float(sel["beta"])

    val_ids = sl.get_split_ids(args.split, ("val",))
    sl.assert_no_leakage(args.split, val_ids, allowed_roles=("val",))
    real_4b_path = Path(f"results/kcurve_{args.split}_H6_map300.json")
    real_4b = json.loads(real_4b_path.read_text())
    assert real_4b["split"] == args.split and real_4b["forward_hypothesis"] == "H6"
    assert real_4b["val_ids"] == val_ids, "Open #4b val_ids mismatch!"

    map_steps = 5 if args.smoke else args.map_steps
    if args.smoke:
        val_ids = val_ids[:2]
    split_table = sl.load_split_table(args.split)
    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(NURBS_CACHE_PATH, map_location="cpu", weights_only=False)
    prior = pp.fit_pca_prior(args.split, cache, d_lat, mode="pca")
    out_path = args.out or Path(f"results/sim2sim_{args.split}_H6_map{map_steps}{'_smoke' if args.smoke else ''}.json")
    print(
        f"=== Open #4c Sim-to-Sim [{args.split} | Fwd={fwd_h} | d={d_lat} beta={beta} | steps={map_steps} "
        f"| seeds opt={OPT_SEED} synth={SYNTH_SEED} diag={DIAG_SEED}] Val={len(val_ids)} Ks={args.ks} ===",
        flush=True,
    )

    t_all = time.perf_counter()
    sc_synth = build_split_scenario(val_ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=True)
    assert list(sc_synth.heliostat_field.heliostat_groups[0].names) == list(val_ids), "sc_synth order mismatch"
    nurbs_degrees = sc_synth.heliostat_field.heliostat_groups[0].nurbs_degrees.detach().clone()
    train_pools, unseen_synth, self_check_kl = render_synthetic_pools(
        val_ids, manifest, cache, real_4b, sc_synth, fwd_h, fwd_cfg, device
    )
    print(f"  Synthetic pools rendered ({time.perf_counter() - t_all:.1f}s) | self-check fitted_cp KL={self_check_kl:.2e}", flush=True)

    sc_diag = build_split_scenario(val_ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=False)
    assert list(sc_diag.heliostat_field.heliostat_groups[0].names) == list(val_ids), "sc_diag order mismatch"
    chunks_map = build_chunk_scenarios(val_ids, 3, N_DRAWS, 1, manifest, N_RAYS_OPT, device)

    report: dict[str, Any] = {
        "experiment": "open4c_sim2sim",
        "ledger_version": "v6.7",
        "split": args.split,
        "forward_hypothesis": fwd_h,
        "forward_config": fwd_cfg,
        "config_source": str(src_path),
        "latent_dim": d_lat,
        "beta": beta,
        "map_steps": map_steps,
        "map_eta": MAP_ETA,
        "grad_clip": CLIP,
        "n_rays_opt": N_RAYS_OPT,
        "n_rays_eval": N_RAYS_EVAL,
        "n_draws": N_DRAWS,
        "opt_seed": OPT_SEED,
        "synth_seed": SYNTH_SEED,
        "diag_seed": DIAG_SEED,
        "self_check_fitted_cp_kl": self_check_kl,
        "torch_version": torch.__version__,
        "device": str(device),
        "smoke": args.smoke,
        "val_ids": val_ids,
        "by_k": {},
    }
    if not args.smoke and out_path.exists():
        prev = json.loads(out_path.read_text())
        if (
            prev.get("split") == args.split
            and prev.get("forward_hypothesis") == fwd_h
            and prev.get("latent_dim") == d_lat
            and prev.get("beta") == beta
            and prev.get("map_steps") == map_steps
            and prev.get("synth_seed") == SYNTH_SEED
            and prev.get("diag_seed") == DIAG_SEED
            and prev.get("val_ids") == val_ids
            and not prev.get("smoke")
        ):
            report["by_k"] = prev.get("by_k", {})
            if "k10_optimizer_diagnostic" in prev:
                report["k10_optimizer_diagnostic"] = prev["k10_optimizer_diagnostic"]
            if report["by_k"]:
                print(f"  Resuming from checkpoint {out_path}: completed Ks={sorted(report['by_k'], key=int)}", flush=True)

    for k in args.ks:
        if str(k) in report["by_k"] and (k != 10 or "k10_optimizer_diagnostic" in report):
            print(f"  [K={k:2d}] SKIP (already complete in checkpoint)", flush=True)
            continue

        train_k, frame_ids = build_synthetic_k_tensors(val_ids, train_pools, real_4b, k, device)
        if args.smoke and k == args.ks[0]:
            cp0, _, _ = run_pca_map(chunks_map, val_ids, cache, prior, train_k, k, fwd_h, fwd_cfg, 0.0, 3, MAP_ETA, device)
            g0 = evaluate_3d_uncertainty(cp0, val_ids, cache, nurbs_degrees, device)
            pm = json.loads(Path("results/prior_mean_val.json").read_text())["splits"][args.split]["balanced"]["prior_mean"]["per_mirror"]
            for hid in val_ids:
                assert abs(g0[hid]["normal_rmse_mrad"] - pm[hid]["normal_rmse_mrad"]) < 1e-4, (hid, g0[hid], pm[hid])
            print("  self-check OK: beta=0 MAP == Prior-Mean", flush=True)

        cp, dt, last_step = run_pca_map(chunks_map, val_ids, cache, prior, train_k, k, fwd_h, fwd_cfg, beta, map_steps, MAP_ETA, device)
        geom = evaluate_3d_uncertainty(cp, val_ids, cache, nurbs_degrees, device)
        full = evaluate_unseen_flux_and_uncertainty(cp, chunks_map, val_ids, unseen_synth, geom, fwd_h, fwd_cfg, device)
        tr_kl = evaluate_train_kl_synth(cp, val_ids, train_pools, frame_ids, sc_diag, fwd_h, fwd_cfg, device)
        for hid in val_ids:
            full[hid]["train_kl_synth"] = tr_kl[hid]
        s = summarize_open4_by_bin(full, val_ids, split_table)["all"]
        tr_kl_mean = float(np.mean(list(tr_kl.values())))
        report["by_k"][str(k)] = {
            "frame_ids": frame_ids,
            "map": {
                "opt_time_s": round(dt, 1),
                "last_step_norm_max": last_step,
                "train_kl_synth_mean": round(tr_kl_mean, 6),
                "per_mirror": full,
            },
        }
        print(
            f"  [K={k:2d} MAP-sim] 3D={s['normal_rmse_mrad_mean']:.4f} unseen_KL={s['kl_mean']:.5f} "
            f"train_KL={tr_kl_mean:.5f} last|dtheta|={last_step:.2e} ({dt:.0f}s)",
            flush=True,
        )

        if k == 10:
            diag = evaluate_k10_optimizer_diagnostic(
                cp, val_ids, cache, prior, train_pools, sc_diag, nurbs_degrees, fwd_h, fwd_cfg, beta, device
            )
            n_not = sum(1 for v in diag.values() if v["optimizer_not_reached"])
            report["k10_optimizer_diagnostic"] = diag
            print(
                f"  [K=10 CRN diag] J(theta_MAP)>J(theta*): {n_not}/{len(val_ids)} "
                f"| mean J*={np.mean([v['j_star'] for v in diag.values()]):.4f} "
                f"vs J_MAP={np.mean([v['j_map_mean'] for v in diag.values()]):.4f}",
                flush=True,
            )

        report["elapsed_s"] = round(time.perf_counter() - t_all, 1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"Saved -> {out_path} ({report['elapsed_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
