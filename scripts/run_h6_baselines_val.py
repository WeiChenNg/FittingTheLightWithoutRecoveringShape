"""Unified H6 sensitivity baselines (Ideal, DeflRef, Prior-Mean, Pure ARTIST Val-3D) on a single split.

Uses THAT split's own Gate B Train-fitted H6 candidate (results/gate_b_<split>.json['candidates']['H6'])
so the mandatory LEDGER v6.3/v6.4 unified-H6 sensitivity analysis has 100% apples-to-apples baselines
on id_random and east_west (near_far already uses H6 as its primary Gate B winner).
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
import forward_models as fm
import split_loader as sl
from run_gate_a import (
    EPOCH_SNAPSHOTS,
    LR_GRID,
    MANIFEST_PATH,
    N_DRAWS,
    N_RAYS_EVAL,
    N_RAYS_OPT,
    NURBS_CACHE_PATH,
    REG_GRID,
    build_replicated_val_scenario,
    compute_normal_and_z_errors,
    eval_batched_reconstructions,
    prepare_paint_split_tensors,
    run_batched_pure_artist,
    summarize_by_bin,
)
from run_gate_b import build_split_scenario
from run_prior_mean_val import build_prior_mean_control_points, compute_split_prior_mean_z, eval_fixed_surface


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("id_random", "east_west"), required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(fm.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fm.SEED)
    np.random.seed(fm.SEED)

    gb_path = Path(f"results/gate_b_{args.split}.json")
    gb = json.loads(gb_path.read_text())
    assert gb["split"] == args.split, f"CROSS-SPLIT LEAKAGE BLOCKED: {gb_path} is for {gb['split']!r}"
    h6_cfg = gb["candidates"]["H6"]

    out_path = args.out or Path(f"results/h6_baselines_{args.split}.json")
    train_ids, z_mean = compute_split_prior_mean_z(args.split, torch.load(NURBS_CACHE_PATH, map_location="cpu", weights_only=False))
    val_ids = sl.get_split_ids(args.split, ("val",))
    sl.assert_no_leakage(args.split, val_ids, allowed_roles=("val",))
    assert not (set(train_ids) & set(val_ids))

    split_table = sl.load_split_table(args.split)
    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(NURBS_CACHE_PATH, map_location="cpu", weights_only=False)
    t0 = time.perf_counter()

    print(f"=== Unified H6 Baselines [{args.split}] on {device}: Val={len(val_ids)}, H6={h6_cfg['sun_params']} {h6_cfg['post_params']} ===", flush=True)

    sc_eval = build_split_scenario(val_ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=False)
    sc_rep = build_replicated_val_scenario(val_ids, N_DRAWS, manifest, cache, N_RAYS_OPT, device)
    hg_ev = sc_eval.heliostat_field.heliostat_groups[0]
    hg_rep = sc_rep.heliostat_field.heliostat_groups[0]

    unseen_bal, train_bal = prepare_paint_split_tensors(val_ids, manifest, cache, sc_eval, "balanced", device)

    ideal_ctrl = torch.stack([cache["mirrors"][h]["ideal_cp"] for h in val_ids], dim=0).to(device)
    defl_ctrl = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in val_ids], dim=0).to(device)
    prior_ctrl = build_prior_mean_control_points(val_ids, z_mean, cache, device)

    ideal_rmse, ideal_zmae = compute_normal_and_z_errors(ideal_ctrl, defl_ctrl, hg_ev.canting, hg_ev.facet_translations, hg_ev.nurbs_degrees, device)
    prior_rmse, prior_zmae = compute_normal_and_z_errors(prior_ctrl, defl_ctrl, hg_ev.canting, hg_ev.facet_translations, hg_ev.nurbs_degrees, device)

    ideal_pm = eval_fixed_surface(ideal_ctrl, val_ids, sc_eval, unseen_bal, ideal_rmse, ideal_zmae, "H6", h6_cfg, device)
    defl_pm = eval_fixed_surface(defl_ctrl, val_ids, sc_eval, unseen_bal, np.zeros(len(val_ids)), np.zeros(len(val_ids)), "H6", h6_cfg, device)
    prior_pm = eval_fixed_surface(prior_ctrl, val_ids, sc_eval, unseen_bal, prior_rmse, prior_zmae, "H6", h6_cfg, device)

    orig_ctrl = torch.stack([cache["mirrors"][h]["ideal_cp"] for h in val_ids for _ in range(N_DRAWS)], dim=0).to(device)
    gt_ctrl_rep = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in val_ids for _ in range(N_DRAWS)], dim=0).to(device)

    # Sweep Gate A's Val-3D-relevant grid (24 configs -> select strictly by Val 3D normal RMSE, evaluate 100-ray flux on winner)
    pure_artist_h6: dict[str, Any] = {}
    for k_shot in (1, 2):
        k_key = f"K{k_shot}"
        bt = train_bal[k_shot]
        best_cid = None
        best_rmse = float("inf")
        best_snap = None
        best_params = None
        grid_3d = {}

        for lr in LR_GRID:
            for ws, wi in REG_GRID:
                snaps, dt = run_batched_pure_artist(
                    sc_rep=sc_rep,
                    orig_ctrl=orig_ctrl,
                    gt_train=bt["gt"],
                    inc_train=bt["inc"],
                    tidx_train=bt["tidx"],
                    aim_train=bt["tc"],
                    k_shot=k_shot,
                    winner_h="H6",
                    winner_cfg=h6_cfg,
                    lr=lr,
                    weight_smooth=ws,
                    weight_ideal=wi,
                    epoch_snapshots=EPOCH_SNAPSHOTS,
                    device=device,
                )
                for ep in EPOCH_SNAPSHOTS:
                    cid = f"lr{lr:.0e}_ep{ep}_ws{ws}_wi{wi}"
                    rmse_arr, _ = compute_normal_and_z_errors(
                        snaps[ep], gt_ctrl_rep, hg_rep.canting, hg_rep.facet_translations, hg_rep.nurbs_degrees, device
                    )
                    rmse_mean = float(rmse_arr.reshape(len(val_ids), N_DRAWS).mean(axis=1).mean())
                    grid_3d[cid] = round(rmse_mean, 4)
                    if rmse_mean < best_rmse:
                        best_rmse = rmse_mean
                        best_cid = cid
                        best_snap = snaps[ep].clone()
                        best_params = {"lr": lr, "epochs": ep, "weight_smooth": ws, "weight_ideal": wi}
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        assert best_snap is not None and best_cid is not None
        pm = eval_batched_reconstructions(
            best_snap, val_ids, N_DRAWS, sc_eval, unseen_bal,
            gt_ctrl_rep, hg_rep.canting, hg_rep.facet_translations,
            "H6", h6_cfg, device,
        )
        sb = summarize_by_bin(pm, val_ids, split_table)
        print(
            f"  [H6 Pure ARTIST {k_key} Val-3D winner={best_cid}] 3D={sb['all']['normal_rmse_mrad_mean']:.4f} mrad | "
            f"KL={sb['all']['kl_mean']:.5f} | Acc={sb['all']['flux_acc_mean']:.2f}% | Top1={sb['all']['top1_err_median']:.2f}%",
            flush=True,
        )
        pure_artist_h6[k_key] = {
            "config_id": best_cid,
            "params": best_params,
            "grid_3d_rmse": grid_3d,
            "summary_by_bin": sb,
            "per_mirror": pm,
        }

    report = {
        "split": args.split,
        "forward_hypothesis": "H6",
        "forward_config": h6_cfg,
        "device": str(device),
        "seed": fm.SEED,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "baselines_balanced": {
            "ideal": {"summary_by_bin": summarize_by_bin(ideal_pm, val_ids, split_table), "per_mirror": ideal_pm},
            "defl_ref": {"summary_by_bin": summarize_by_bin(defl_pm, val_ids, split_table), "per_mirror": defl_pm},
            "prior_mean": {"summary_by_bin": summarize_by_bin(prior_pm, val_ids, split_table), "per_mirror": prior_pm},
        },
        "pure_artist_val3d_balanced": pure_artist_h6,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved H6 baselines -> {out_path} ({report['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
