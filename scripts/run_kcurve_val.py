"""K-curve on Val (LEDGER.md v6.5, Open #4b): does 3D error fall below Prior-Mean as K grows 1 -> 2 -> 5 -> 10?

Primary estimator: PCA-MAP = the OU-Langevin integrator with its noise switched off, started at theta = 0.
With no images it never moves, so K=0 is exactly the Prior-Mean Mirror and the curve is anchored there.
Secondary: PCA + OU-Langevin (P=12), unchanged from Open #4, for coverage / CRPS along K.
d and beta are copied from the split's K=2 Langevin Val-3D selection under the same forward model: no retuning.
Pre-registered decision rule lives in scripts/analyze_kcurve.py.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Import forward_models first (artist-csp 2.0 circular import), same as run_open4_val.py
import forward_models as fm
import pca_prior as pp
import posterior_samplers as ps
import split_loader as sl
from artist.nurbs.utils import create_nurbs_evaluation_grid
from artist.optim.loss import KLDivergenceLoss
from run_gate_a import MANIFEST_PATH, N_DRAWS, NURBS_CACHE_PATH, N_RAYS_OPT, prepare_paint_split_tensors
from run_gate_b import build_split_scenario, load_mirror_cal_batch
from run_open4_val import (
    _slice_chunk_train_tensors,
    _trace_and_kl_per_particle,
    build_chunk_scenarios,
    evaluate_3d_uncertainty,
    evaluate_unseen_flux_and_uncertainty,
    run_pca_posterior_sampling,
    summarize_open4_by_bin,
)

KS = (1, 2, 5, 10)
MAP_STEPS = 300          # superseded by scripts/run_audit_4b.py (deg-[3,3] audit); legacy 150/300 outputs archived under results/archive/2026-12_biased_truth/
MAP_ETA = 0.08           # same step size as Open #4 Langevin
LANGEVIN_STEPS = 50
LANGEVIN_ETA = 0.08
N_PARTICLES = 12
CLIP = 20.0              # = posterior_samplers.ou_langevin_step default


def build_k_tensors(val_ids, manifest, cache, sc_parse, k, device):
    """K-shot input tensors from each mirror's PAINT 'balanced' train pool (10 frames, disjoint from unseen test)."""
    batches: dict[str, list[torch.Tensor]] = {"gt": [], "inc": [], "tidx": [], "tc": []}
    frame_ids: dict[str, list[list[str]]] = {}
    for vi, hid in enumerate(val_ids):
        sp = sl.build_paint_official_frame_splits(
            hid, manifest["heliostats"][hid]["calibrations"], cache["mirrors"][hid]["best_defl_datetime"],
            split_type="balanced", window_days=180.0,
        )
        pool = sp["train"]
        if k == len(pool):
            # Only one K-subset exists: Langevin draws then differ only in particle init; MAP draws are identical.
            draws = [sorted(pool, key=lambda c: str(c["id"]))] * N_DRAWS
        else:
            # Same seed rule as run_gate_a.prepare_paint_split_tensors, so K=1,2 reuse the registered draws.
            draws = sl.sample_k_shot_draws(pool, k=k, n_draws=N_DRAWS, seed=fm.SEED + vi * 10 + k)
        frame_ids[hid] = [[str(c["id"]) for c in d] for d in draws]
        for d_frames in draws:
            cd = load_mirror_cal_batch(hid, d_frames, sc_parse, device)
            for key in batches:
                batches[key].append(cd[key])
    return {key: torch.cat(v, dim=0).to(device) for key, v in batches.items()}, frame_ids


def run_pca_map(chunks, val_ids, cache, prior, train_k, k_shot, fwd_h, fwd_cfg, beta, n_steps, eta, device):
    """Noise-free OU integrator from theta=0. Fixed point: clip(grad log lik) = theta, i.e. grad log posterior = 0."""
    t0 = time.perf_counter()
    prior_dev = prior.to(device)
    kl_loss_fn = KLDivergenceLoss()
    decay = math.exp(-0.5 * eta)
    all_cp = torch.empty((len(val_ids), N_DRAWS, 1, 4, 8, 8, 3), dtype=torch.float32)
    last_step_norm = 0.0
    for v_indices, sc in chunks:
        c_len = len(v_indices)
        n_surf = c_len * N_DRAWS
        sc.light_sources.light_source_list[0].number_of_rays = N_RAYS_OPT
        fm.set_sun_distribution(sc, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device)
        gt_tr, inc_tr, tidx_tr, aim_tr = _slice_chunk_train_tensors(train_k, v_indices, N_DRAWS, 1, k_shot, device)
        ideal_xy = torch.stack(
            [cache["mirrors"][val_ids[vi]]["ideal_cp"][..., :2] for vi in v_indices for _ in range(N_DRAWS)], dim=0
        ).to(device)
        hg = sc.heliostat_field.heliostat_groups[0]
        eval_pts = (
            create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
            .unsqueeze(0).unsqueeze(0)
            .expand(n_surf * k_shot, hg.number_of_facets_per_heliostat, -1, -1)
        )
        theta = torch.zeros((n_surf, 1, prior.latent_dim), dtype=torch.float32, device=device)
        for _ in range(n_steps):
            th = theta.detach().requires_grad_(True)
            ctrl = torch.cat([ideal_xy, prior_dev.decode(th).reshape(n_surf, 4, 8, 8, 1)], dim=-1)
            kl_sum = _trace_and_kl_per_particle(
                sc, ctrl, eval_pts, gt_tr, inc_tr, tidx_tr, aim_tr, k_shot, fwd_h, fwd_cfg, kl_loss_fn, device
            )
            (g,) = torch.autograd.grad((beta * kl_sum).sum(), th)
            new = decay * theta + (1.0 - decay) * ps.clip_score_per_particle(-g.detach(), CLIP)
            step_norm = float((new - theta).norm(dim=-1).max())
            theta = new
        last_step_norm = max(last_step_norm, step_norm)
        with torch.no_grad():
            z = prior_dev.decode(theta).reshape(n_surf, 4, 8, 8, 1)
            cp = torch.cat([ideal_xy, z], dim=-1).reshape(c_len, N_DRAWS, 1, 4, 8, 8, 3).cpu()
            for li, vi in enumerate(v_indices):
                all_cp[vi] = cp[li]
    return all_cp, time.perf_counter() - t0, last_step_norm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("id_random", "near_far", "east_west"), required=True)
    ap.add_argument("--forward-override", choices=("none", "H6"), default="H6")
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS))
    ap.add_argument("--map-steps", type=int, default=MAP_STEPS)
    ap.add_argument("--skip-langevin", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="2 mirrors, few steps, plus the beta=0 -> Prior-Mean self-check")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(fm.SEED)
    np.random.seed(fm.SEED)

    gb = json.loads(Path(f"results/gate_b_{args.split}.json").read_text())
    assert gb["split"] == args.split
    use_h6_file = args.forward_override == "H6" and gb["selected_hypothesis"] != "H6"
    src_name = f"open4_pca_langevin_{args.split}{'_H6' if use_h6_file else ''}.json"
    src_path = Path("results") / src_name
    if not src_path.exists():
        src_path = Path("results/archive/2026-12_biased_truth") / src_name
    src = json.loads(src_path.read_text())
    fwd_h, fwd_cfg = src["forward_hypothesis"], src["forward_config"]
    assert fwd_h == ("H6" if args.forward_override == "H6" else gb["selected_hypothesis"]), (fwd_h, src_path)
    sel = src["selected_balanced"]["K2"]["params"]
    d_lat, beta = int(sel["latent_dim"]), float(sel["beta"])

    val_ids = sl.get_split_ids(args.split, ("val",))
    sl.assert_no_leakage(args.split, val_ids, allowed_roles=("val",))
    map_steps, lang_steps = (args.map_steps, LANGEVIN_STEPS) if not args.smoke else (5, 5)
    if args.smoke:
        val_ids = val_ids[:2]
    split_table = sl.load_split_table(args.split)
    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(NURBS_CACHE_PATH, map_location="cpu", weights_only=False)
    prior = pp.fit_pca_prior(args.split, cache, d_lat, mode="pca")
    suffix = "_H6" if args.forward_override == "H6" else ""
    out_path = args.out or Path(f"results/kcurve_{args.split}{suffix}_map{map_steps}{'_smoke' if args.smoke else ''}.json")
    print(f"=== K-curve [{args.split} | Fwd={fwd_h} | d={d_lat} beta={beta} from {src_path}] Val={len(val_ids)} Ks={args.ks} ===", flush=True)

    sc_parse = build_split_scenario(val_ids, manifest, cache, N_RAYS_OPT, device, use_fitted=False)
    nurbs_degrees = sc_parse.heliostat_field.heliostat_groups[0].nurbs_degrees.detach().clone()
    unseen_bal, _ = prepare_paint_split_tensors(val_ids, manifest, cache, sc_parse, "balanced", device)
    chunks_map = build_chunk_scenarios(val_ids, 3, N_DRAWS, 1, manifest, N_RAYS_OPT, device)
    chunks_lang_cache: tuple[int, list] | None = None

    report: dict[str, Any] = {
        "split": args.split, "forward_hypothesis": fwd_h, "forward_config": fwd_cfg, "config_source": str(src_path),
        "latent_dim": d_lat, "beta": beta, "map_steps": map_steps, "map_eta": MAP_ETA,
        "langevin_steps": lang_steps, "langevin_eta": LANGEVIN_ETA, "n_particles": N_PARTICLES, "n_draws": N_DRAWS,
        "seed": fm.SEED, "torch_version": torch.__version__, "device": str(device), "smoke": args.smoke,
        "val_ids": val_ids, "by_k": {},
    }
    if not args.smoke and out_path.exists():
        prev = json.loads(out_path.read_text())
        if (prev.get("split") == args.split and prev.get("forward_hypothesis") == fwd_h
                and prev.get("latent_dim") == d_lat and prev.get("beta") == beta
                and prev.get("map_steps") == map_steps
                and prev.get("val_ids") == val_ids and not prev.get("smoke")):
            report["by_k"] = prev.get("by_k", {})
            if report["by_k"]:
                print(f"  Resuming from checkpoint {out_path}: completed Ks={sorted(report['by_k'], key=int)}", flush=True)
    t_all = time.perf_counter()

    for k in args.ks:
        prev_entry = report["by_k"].get(str(k))
        if prev_entry is not None and "map" in prev_entry and (args.skip_langevin or "langevin" in prev_entry):
            print(f"  [K={k:2d}] SKIP (already complete in checkpoint)", flush=True)
            continue
        train_k, frame_ids = build_k_tensors(val_ids, manifest, cache, sc_parse, k, device)
        entry: dict[str, Any] = {"frame_ids": frame_ids}

        if args.smoke and k == args.ks[0]:
            # Self-check: with beta=0 the MAP never moves, so its 3D must equal the Prior-Mean Mirror exactly.
            cp0, _, _ = run_pca_map(chunks_map, val_ids, cache, prior, train_k, k, fwd_h, fwd_cfg, 0.0, 3, MAP_ETA, device)
            g0 = evaluate_3d_uncertainty(cp0, val_ids, cache, nurbs_degrees, device)
            pm = json.loads(Path("results/prior_mean_val.json").read_text())["splits"][args.split]["balanced"]["prior_mean"]["per_mirror"]
            for hid in val_ids:
                assert abs(g0[hid]["normal_rmse_mrad"] - pm[hid]["normal_rmse_mrad"]) < 1e-4, (hid, g0[hid], pm[hid])
            print("  self-check OK: beta=0 MAP == Prior-Mean", flush=True)

        cp, dt, last_step = run_pca_map(chunks_map, val_ids, cache, prior, train_k, k, fwd_h, fwd_cfg, beta, map_steps, MAP_ETA, device)
        geom = evaluate_3d_uncertainty(cp, val_ids, cache, nurbs_degrees, device)
        full = evaluate_unseen_flux_and_uncertainty(cp, chunks_map, val_ids, unseen_bal, geom, fwd_h, fwd_cfg, device)
        s = summarize_open4_by_bin(full, val_ids, split_table)["all"]
        entry["map"] = {"opt_time_s": round(dt, 1), "last_step_norm_max": last_step, "per_mirror": full}
        print(f"  [K={k:2d} MAP] 3D={s['normal_rmse_mrad_mean']:.4f} KL={s['kl_mean']:.5f} last|dtheta|={last_step:.2e} ({dt:.0f}s)", flush=True)

        if not args.skip_langevin:
            c_sz = 3 if k <= 2 else 1
            if chunks_lang_cache is None or chunks_lang_cache[0] != c_sz:
                chunks_lang_cache = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                chunks_lang_cache = (c_sz, build_chunk_scenarios(val_ids, c_sz, N_DRAWS, N_PARTICLES, manifest, N_RAYS_OPT, device))
            ch = chunks_lang_cache[1]
            cp, dt = run_pca_posterior_sampling(
                chunks=ch, val_ids=val_ids, split_table=split_table, cache=cache, prior=prior, train_k=train_k,
                k_shot=k, n_draws=N_DRAWS, n_particles=N_PARTICLES, fwd_h=fwd_h, fwd_cfg=fwd_cfg,
                sampler_kind="langevin", beta=beta, n_steps=lang_steps, step_lr=LANGEVIN_ETA, device=device,
            )
            geom = evaluate_3d_uncertainty(cp, val_ids, cache, nurbs_degrees, device)
            full = evaluate_unseen_flux_and_uncertainty(cp, ch, val_ids, unseen_bal, geom, fwd_h, fwd_cfg, device)
            s = summarize_open4_by_bin(full, val_ids, split_table)["all"]
            entry["langevin"] = {"opt_time_s": round(dt, 1), "per_mirror": full}
            print(f"  [K={k:2d} Langevin] 3D={s['normal_rmse_mrad_mean']:.4f} cov90_z(t)={s['cov90_z_t_pct_mean']:.1f}% KL={s['kl_mean']:.5f} ({dt:.0f}s)", flush=True)

        report["by_k"][str(k)] = entry
        report["elapsed_s"] = round(time.perf_counter() - t_all, 1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))  # checkpoint after every K
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"Saved -> {out_path} ({report['elapsed_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
