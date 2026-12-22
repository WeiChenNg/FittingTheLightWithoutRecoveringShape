"""E1 (Open #6) tuning, Val runner, Stage-1 never-Val dry-run, and local R10 patcher.

Faithful reproduction of Peer A (Pargmann et al., Nature Communications 2024) per LEDGER.md v6.9 Open #6:
- 7x7 cubic [3,3] NURBS initialized flat, Adam on local z only, zero-mean intensity-normalized L1 flux loss,
  L1 planar reg w_reg * sum(|z|), Mode D ideal alignment + 6m x 6m centroid crop, deg-[3,3] truth cache.
- A1 (primary): H0 (Gaussian 2.09 mrad, no PSF/clip).
- A2 (sensitivity): split-own calibrated H6 (reuses A1's train-subset selected config per R11/R14).
- Tuning (R6 + 2026-12-13 never-Val pool decision): 3x3 grid {3e-5,1e-4,3e-4} x {0.05,0.2,0.8} at K=10 on
  each split's never-Val training subset (32 / 30 / 23 drawn from Train(S) \\ AllVal = 126 / 115 / 66),
  selecting by lowest 3D normal RMSE (SURF_PTS=50). Never tunes on Val.
- Val: strictly gated behind --confirm-val-release; 100% reuses audited #4b frame_ids & unseen_frame_ids
  with zero-overlap assertion; K in {1,2,5} (5 draws) and K=10 (1 draw); N_RAYS_OPT=100 (primary) plus
  N_RAYS_OPT=1500 K=10 sensitivity; convergence criterion rel_dloss_100 < 0.1% AND max_dz_100 < 0.1 mm;
  tier continuation 2500 -> 5000 -> 10000 when >10% unconverged, resuming exact Adam state.
- Test set remains permanently sealed (allow_test=False everywhere).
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
import e1_peer_a as e1
import forward_models as fm
import split_loader as sl
from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import create_nurbs_evaluation_grid
from run_gate_a import MANIFEST_PATH, N_RAYS_EVAL
from run_gate_b import load_mirror_cal_batch, trace_one_mirror_in_group
from run_open7_7a_train import get_never_val_train_pools

DEG3_CACHE_PATH = Path("data/clean_pool/nurbs_8x8_deg3_cache.pt")
PRIOR_MEAN_H0_PATH = Path("results/prior_mean_val_H0_deg3.json")
PRIOR_MEAN_H6_PATH = Path("results/prior_mean_val_H6_deg3.json")
TRAIN_7B_FEATURES_PATH = Path("results/open7_exploration/7b_train_features.json")

SPLITS: tuple[sl.SplitName, ...] = ("id_random", "near_far", "east_west")
KS_ALL: tuple[int, ...] = (1, 2, 5, 10)
K_PRIMARY = 10
N_DRAWS_SUB = 5
N_DRAWS_K10 = 1

TUNE_GRID_LR: tuple[float, ...] = (3e-5, 1e-4, 3e-4)
TUNE_GRID_WREG: tuple[float, ...] = (0.05, 0.2, 0.8)
TUNE_GRID: tuple[tuple[float, float], ...] = tuple(
    (lr, w) for lr in TUNE_GRID_LR for w in TUNE_GRID_WREG
)
DEFAULT_LR = 1e-4
DEFAULT_WREG = 0.2
DEFAULT_CFG_IDX = TUNE_GRID.index((DEFAULT_LR, DEFAULT_WREG))  # 4

N_RAYS_OPT_PRIMARY = 100
N_RAYS_OPT_SENS1500 = 1500
TAU_CP_M = 1e-4          # 0.1 mm per 100-epoch window (locked after smoke, 6-1)
LOSS_REL_TOL = 1e-3      # 0.1% relative training loss change per 100 epochs
LOG_EVERY = 100
EPOCH_TIERS: tuple[int, ...] = (2500, 5000, 10000)
UNCONVERGED_TRIGGER_FRAC = 0.10

VARIANTS: tuple[str, ...] = ("a1_tuned", "a1_default", "a2_tuned", "a2_default", "a1_rays1500")
DRY_RUN_ANCHORS_ID: tuple[str, ...] = ("AA36", "AM35", "BD73")


def require_hash_seed() -> str:
    hs = os.environ.get("PYTHONHASHSEED")
    if hs is None or hs == "random":
        raise RuntimeError("PYTHONHASHSEED must be explicitly fixed (e.g. PYTHONHASHSEED=0).")
    return hs


def enforce_val_release_gate(mode: str, confirm_val_release: bool) -> None:
    """Hard gate: Val mode is physically blocked until researcher explicitly approves Stage 2."""
    if mode == "val" and not confirm_val_release:
        raise PermissionError(
            "E1 Val release gate locked: --mode val requires --confirm-val-release "
            "(only after researcher signs off Stage 1 report & unregistered choices)."
        )


def assert_never_val_mirrors(split: sl.SplitName, mirror_ids: list[str]) -> set[str]:
    """Hard guard: mirror_ids must belong to QC-passed Train(split) AND have ZERO overlap with ALL 70 Val, Pilot, or Test."""
    _, per_split_nv, all_val = get_never_val_train_pools()
    sl.assert_no_leakage(split, mirror_ids, allowed_roles=("train",), allow_test=False, apply_defl_qc=True)
    nv_set = set(per_split_nv[split])
    bad = sorted(set(mirror_ids) - nv_set)
    if bad:
        raise AssertionError(f"LEAKAGE BLOCKED [{split}]: mirrors outside never-Val train pool: {bad}")
    val_hit = sorted(set(mirror_ids) & all_val)
    if val_hit:
        raise AssertionError(f"LEAKAGE BLOCKED [{split}]: Val mirrors found in never-Val set: {val_hit}")
    pilot_hit = sorted(set(mirror_ids) & sl.PILOT_MIRRORS)
    if pilot_hit:
        raise AssertionError(f"LEAKAGE BLOCKED [{split}]: Pilot mirrors found in never-Val set: {pilot_hit}")
    return all_val


def should_continue_epochs(
    unconverged_flags: list[bool],
    current_max_epochs: int,
    *,
    epoch_tiers: tuple[int, ...] = EPOCH_TIERS,
    trigger_frac: float = UNCONVERGED_TRIGGER_FRAC,
) -> int | None:
    """Return next epoch tier (2500 -> 5000 -> 10000) iff unconverged fraction strictly exceeds trigger_frac (10%)."""
    if not unconverged_flags:
        return None
    frac = float(sum(1 for u in unconverged_flags if u)) / float(len(unconverged_flags))
    if frac <= float(trigger_frac):
        return None
    for tier in sorted(epoch_tiers):
        if tier > int(current_max_epochs):
            return int(tier)
    return None


def compute_unconverged_mirror_flags(
    mirror_ids: list[str],
    per_mirror_draws_conv: dict[str, list[int | None]],
    *,
    unit: str = "mirror_any",
) -> list[bool]:
    """Compute boolean unconverged flags for continuation triggering.

    - mirror_any (default, conservative): a mirror is unconverged if ANY of its draws did not converge.
    - surface: each (mirror, draw) surface counts individually.
    """
    if unit == "mirror_any":
        return [any(ep is None for ep in per_mirror_draws_conv[h]) for h in mirror_ids]
    if unit == "surface":
        return [ep is None for h in mirror_ids for ep in per_mirror_draws_conv[h]]
    raise ValueError(f"Unknown continuation unit={unit!r}")


def select_never_val_tuning_subset(
    split: sl.SplitName,
    *,
    strategy: str = "stratified_r",
    seed: int = fm.SEED,
    n_override: int | None = None,
) -> list[str]:
    """Deterministically sample a Val-sized subset (32 / 30 / 23) from split's never-Val training pool."""
    _, per_split_nv, _ = get_never_val_train_pools()
    pool = list(per_split_nv[split])
    val_n = len(sl.get_split_ids(split, ("val",), allow_test=False))
    n_target = int(n_override) if n_override is not None else val_n
    assert 0 < n_target <= len(pool), (split, n_target, len(pool))

    split_offset = {"id_random": 0, "near_far": 100, "east_west": 200}[split]
    rng = np.random.default_rng(int(seed) + split_offset)

    if strategy == "uniform":
        idxs = sorted(int(i) for i in rng.choice(len(pool), size=n_target, replace=False))
        chosen = sorted(pool[i] for i in idxs)
    elif strategy == "stratified_r":
        tbl = sl.load_split_table(split)
        ordered = sorted(pool, key=lambda h: (float(tbl[h]["r_m"]), h))
        # Partition sorted pool into n_target equal-quantile strata and draw 1 mirror per stratum
        edges = np.linspace(0, len(ordered), n_target + 1)
        chosen = []
        for b in range(n_target):
            lo = int(np.floor(edges[b]))
            hi = max(lo + 1, int(np.floor(edges[b + 1])))
            stratum = ordered[lo:hi]
            chosen.append(str(stratum[int(rng.integers(0, len(stratum)))]))
        chosen.sort()
    else:
        raise ValueError(f"Unknown tuning subset strategy={strategy!r}")

    assert len(chosen) == len(set(chosen)) == n_target, (split, len(chosen), n_target)
    assert_never_val_mirrors(split, chosen)
    return chosen


def load_h6_config_for_split(split: sl.SplitName) -> dict[str, Any]:
    """Load split-own locked H6 forward config and verify exact parity with Gate B."""
    pm6 = json.loads(PRIOR_MEAN_H6_PATH.read_text())["splits"][split]
    assert pm6["split"] == split and pm6["locked_forward_hypothesis"] == "H6"
    cfg = pm6["locked_forward_config"]
    gb_path = Path(f"results/gate_b_{split}.json")
    if gb_path.exists():
        gb = json.loads(gb_path.read_text())
        assert gb["split"] == split
        assert gb["candidates"]["H6"]["sun_params"] == cfg["sun_params"]
        assert gb["candidates"]["H6"]["post_params"] == cfg["post_params"]
    return {
        "sun_type": cfg["sun_type"],
        "sun_params": dict(cfg["sun_params"]),
        "post_params": dict(cfg["post_params"]),
    }


def load_train_mirror_frame_pools(
    split: sl.SplitName,
    mirror_ids: list[str],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    *,
    ks: tuple[int, ...] = (10,),
) -> tuple[dict[str, dict[str, list[list[str]]]], dict[str, list[str]]]:
    """Build deterministic K-shot train draws & disjoint unseen frames for never-Val train mirrors."""
    f7b_split: dict[str, Any] | None = None
    if TRAIN_7B_FEATURES_PATH.exists():
        f7b_all = json.loads(TRAIN_7B_FEATURES_PATH.read_text())
        f7b_split = f7b_all["splits"][split]["per_mirror"]

    draws_by_k: dict[str, dict[str, list[list[str]]]] = {str(k): {} for k in ks}
    unseen_by_m: dict[str, list[str]] = {}
    for hid in mirror_ids:
        hinfo = manifest["heliostats"][hid]
        best_dt = cache["mirrors"][hid]["best_defl_datetime"]
        sp = sl.build_paint_official_frame_splits(
            hid, hinfo["calibrations"], best_dt, split_type="balanced", window_days=180.0
        )
        tr_frames = sorted(sp["train"], key=lambda c: str(c["id"]))[:10]
        assert len(tr_frames) == 10, (hid, len(tr_frames))
        t10_ids = [str(c["id"]) for c in tr_frames]
        if f7b_split is not None and hid in f7b_split:
            ref_ids = [str(x) for x in f7b_split[hid]["frame_ids"]]
            assert sorted(t10_ids) == sorted(ref_ids), f"Frame parity mismatch vs 7b_train_features for {split}/{hid}"

        t_set = set(t10_ids)
        te_frames = [c for c in sp["test"] if str(c["id"]) not in t_set]
        te_frames = sorted(te_frames, key=lambda c: (float(c["sun_azimuth"]), float(c["sun_elevation"]), str(c["id"])))
        u_ids = [str(c["id"]) for c in te_frames]
        fm.assert_disjoint_frame_ids(t10_ids, u_ids, label=f"e1_train/{split}/{hid}")
        unseen_by_m[hid] = u_ids

        for k in ks:
            if k == 10:
                draws_by_k["10"][hid] = [t10_ids]
            else:
                # Same seed rule as run_gate_a / run_kcurve_val
                sub_draws = sl.sample_k_shot_draws(tr_frames, k=k, n_draws=N_DRAWS_SUB, seed=fm.SEED)
                draws_by_k[str(k)][hid] = [[str(c["id"]) for c in d] for d in sub_draws]
                for d_ids in draws_by_k[str(k)][hid]:
                    fm.assert_disjoint_frame_ids(d_ids, u_ids, label=f"e1_train/{split}/{hid}/K{k}")
    return draws_by_k, unseen_by_m


def load_val_locked_frame_pools(
    split: sl.SplitName,
    val_ids: list[str],
    ks: tuple[int, ...],
) -> tuple[dict[str, dict[str, list[list[str]]]], dict[str, list[str]], str]:
    """100% reuse audited #4b saved frame_ids & unseen_frame_ids for Val mirrors (R7)."""
    kc_path = Path(f"results/kcurve_{split}_H6_deg3_map300.json")
    kc = json.loads(kc_path.read_text())
    assert kc["split"] == split and kc["val_ids"] == val_ids, (split, kc_path)

    pm0 = json.loads(PRIOR_MEAN_H0_PATH.read_text())["splits"][split]
    pm6 = json.loads(PRIOR_MEAN_H6_PATH.read_text())["splits"][split]
    assert pm0["unseen_balanced_frame_ids"] == pm6["unseen_balanced_frame_ids"] == kc["unseen_frame_ids"]

    unseen_by_m = {h: [str(fid) for fid in kc["unseen_frame_ids"][h]] for h in val_ids}
    draws_by_k: dict[str, dict[str, list[list[str]]]] = {}
    for k in ks:
        bk = kc["by_k"][str(k)]
        draws_k: dict[str, list[list[str]]] = {}
        for hid in val_ids:
            if k == 10:
                raw_draws = bk.get("map_frame_ids", bk["frame_ids"])[hid][:1]
            else:
                raw_draws = bk["frame_ids"][hid][:N_DRAWS_SUB]
            draws = [[str(fid) for fid in d] for d in raw_draws]
            expected_n = N_DRAWS_K10 if k == 10 else N_DRAWS_SUB
            assert len(draws) == expected_n, (split, hid, k, len(draws), expected_n)
            for d in draws:
                assert len(d) == k, (split, hid, k, len(d))
                fm.assert_disjoint_frame_ids(d, unseen_by_m[hid], label=f"e1_val/{split}/{hid}/K{k}")
            draws_k[hid] = draws
        draws_by_k[str(k)] = draws_k
    return draws_by_k, unseen_by_m, str(kc_path)


def build_tune_subsets_manifest(
    out_path: Path,
    manifest: dict[str, Any],
    cache: dict[str, Any],
    *,
    strategy: str = "stratified_r",
    seed: int = fm.SEED,
) -> dict[str, Any]:
    """Build and persist the locked never-Val tuning subsets (32 / 30 / 23) for all 3 splits."""
    _, per_split_nv, all_val = get_never_val_train_pools()
    doc: dict[str, Any] = {
        "pythonhashseed": require_hash_seed(),
        "sampling_strategy": strategy,
        "seed": int(seed),
        "n_unique_val_blocked": len(all_val),
        "splits": {},
    }
    for split in SPLITS:
        mids = select_never_val_tuning_subset(split, strategy=strategy, seed=seed)
        draws_by_k, unseen_by_m = load_train_mirror_frame_pools(split, mids, manifest, cache, ks=(10,))
        tbl = sl.load_split_table(split)
        doc["splits"][split] = {
            "never_val_pool_size": len(per_split_nv[split]),
            "target_subset_size": len(mids),
            "mirror_ids": mids,
            "r_m_by_mirror": {h: round(float(tbl[h]["r_m"]), 2) for h in mids},
            "train_k10_frame_ids": {h: draws_by_k["10"][h][0] for h in mids},
            "unseen_frame_ids": unseen_by_m,
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2))
    return doc


def eval_surfaces_3d_and_flux(
    cps: torch.Tensor,                      # [M, 4, 7, 7, 3] CPU
    surf_mirror_ids: list[str],             # length M
    cache: dict[str, Any],
    sc_eval: Any | None,
    unseen_cal_map: dict[str, dict[str, torch.Tensor]] | None,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    device: torch.device,
    *,
    full_flux_metrics: bool = True,
) -> list[dict[str, float]]:
    """Evaluate unified SURF_PTS=50 3D metrics (primary + R8 detilt) and optional same-model unseen flux."""
    m = len(surf_mirror_ids)
    deg = torch.tensor(e1.E1_DEGREES, dtype=torch.int32, device=device)
    gt_cp = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in surf_mirror_ids], dim=0)
    cant = torch.stack([cache["mirrors"][h]["canting"] for h in surf_mirror_ids], dim=0)
    tr = torch.stack([cache["mirrors"][h]["facet_translations"] for h in surf_mirror_ids], dim=0)
    m3 = fm.compute_surface_3d_metrics(cps, gt_cp, cant, tr, deg, device)

    rows: list[dict[str, float]] = [
        {
            "normal_rmse_mrad": round(float(m3["normal_rmse_mrad"][i]), 6),
            "surf_z_mae_mm": round(float(m3["surf_z_mae_mm"][i]), 6),
            "normal_rmse_detilt_mrad": round(float(m3["normal_rmse_detilt_mrad"][i]), 6),
            "surf_z_mae_detilt_mm": round(float(m3["surf_z_mae_detilt_mm"][i]), 6),
        }
        for i in range(m)
    ]

    if sc_eval is None or unseen_cal_map is None:
        return rows

    hg = sc_eval.heliostat_field.heliostat_groups[0]
    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0).unsqueeze(0)
        .expand(m, hg.number_of_facets_per_heliostat, -1, -1)
    )
    with torch.no_grad():
        pts, nrms = NURBSSurfaces(hg.nurbs_degrees, cps.to(device), device=device).calculate_surface_points_and_normals(
            eval_pts, canting=hg.canting, facet_translations=hg.facet_translations, device=device
        )
        hg.surface_points = pts.reshape(m, -1, 4)
        hg.surface_normals = nrms.reshape(m, -1, 4)
        for i, hid in enumerate(surf_mirror_ids):
            cd = unseen_cal_map[hid]
            raw = trace_one_mirror_in_group(
                sc_eval, i, m, cd, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=fm.SEED
            )
            pred = fm.apply_post_optics(raw, fwd_h, fwd_cfg["post_params"])
            gt_t = cd["gt"].to(device)
            fl = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred, gt_t))
            l1_unseen = float(e1.peer_a_l1_loss(pred, gt_t).mean().item())
            if full_flux_metrics:
                rows[i].update(fl)
                rows[i]["unseen_l1"] = round(l1_unseen, 6)
            else:
                rows[i]["kl"] = round(float(fl["kl"]), 6)
                rows[i]["flux_acc_pct"] = round(float(fl["flux_acc_pct"]), 4)
                rows[i]["unseen_l1"] = round(l1_unseen, 6)
    return rows


def _extract_single_surface_resume_state(full_state: dict[str, Any], idx: int) -> dict[str, Any]:
    """Slice one surface i from a batched resume_state for per-mirror atomic checkpointing."""
    st_opt = full_state["opt_state"]
    opt_single_state: dict[int, dict[str, Any]] = {}
    for k, v in st_opt["state"].items():
        opt_single_state[k] = {
            sk: (
                sv[idx : idx + 1].clone()
                if isinstance(sv, torch.Tensor) and sv.ndim >= 1 and sv.shape[0] > idx
                else (sv.clone() if isinstance(sv, torch.Tensor) else sv)
            )
            for sk, sv in v.items()
        }
    return {
        "z_ctrl": full_state["z_ctrl"][idx : idx + 1].clone(),
        "opt_state": {"param_groups": st_opt["param_groups"], "state": opt_single_state},
        "epochs_run": int(full_state["epochs_run"]),
        "active": full_state["active"][idx : idx + 1].clone(),
        "converged_epoch": [full_state["converged_epoch"][idx]],
        "prev_win_loss": None if full_state["prev_win_loss"] is None else full_state["prev_win_loss"][idx : idx + 1].clone(),
        "prev_win_z": full_state["prev_win_z"][idx : idx + 1].clone(),
        "last_l1_vec": full_state["last_l1_vec"][idx : idx + 1].clone(),
        "trajectory": [
            {
                "epoch": rec["epoch"],
                "elapsed_s": rec["elapsed_s"],
                "l1_flux_loss": [rec["l1_flux_loss"][idx]],
                "l1_reg_term": [rec["l1_reg_term"][idx]],
                "total_loss": [rec["total_loss"][idx]],
                "rel_loss_change_100": [rec["rel_loss_change_100"][idx]],
                "max_dz_100_mm": [rec["max_dz_100_mm"][idx]],
                "max_dz_step_mm": [rec["max_dz_step_mm"][idx]],
                **({"eval": [rec["eval"][idx]]} if "eval" in rec else {}),
            }
            for rec in full_state["trajectory"]
        ],
    }


def _collate_resume_states(single_states: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine M single-surface resume states into one batched init_state for continuation."""
    ref_ep = int(single_states[0]["epochs_run"])
    assert all(int(s["epochs_run"]) == ref_ep for s in single_states), "Mismatched epochs_run across resume batch"
    opt_state_merged: dict[int, dict[str, Any]] = {}
    for k, v0 in single_states[0]["opt_state"]["state"].items():
        merged_v: dict[str, Any] = {}
        for sk, sv0 in v0.items():
            if isinstance(sv0, torch.Tensor) and sv0.ndim >= 1:
                merged_v[sk] = torch.cat([s["opt_state"]["state"][k][sk] for s in single_states], dim=0)
            elif isinstance(sv0, torch.Tensor):
                merged_v[sk] = sv0.clone()
            else:
                merged_v[sk] = sv0
        opt_state_merged[k] = merged_v

    n_traj = len(single_states[0]["trajectory"])
    merged_traj: list[dict[str, Any]] = []
    for ti in range(n_traj):
        t0 = single_states[0]["trajectory"][ti]
        row: dict[str, Any] = {
            "epoch": t0["epoch"],
            "elapsed_s": t0["elapsed_s"],
            "l1_flux_loss": [s["trajectory"][ti]["l1_flux_loss"][0] for s in single_states],
            "l1_reg_term": [s["trajectory"][ti]["l1_reg_term"][0] for s in single_states],
            "total_loss": [s["trajectory"][ti]["total_loss"][0] for s in single_states],
            "rel_loss_change_100": [s["trajectory"][ti]["rel_loss_change_100"][0] for s in single_states],
            "max_dz_100_mm": [s["trajectory"][ti]["max_dz_100_mm"][0] for s in single_states],
            "max_dz_step_mm": [s["trajectory"][ti]["max_dz_step_mm"][0] for s in single_states],
        }
        if "eval" in t0:
            row["eval"] = [s["trajectory"][ti]["eval"][0] for s in single_states]
        merged_traj.append(row)

    has_pwl = single_states[0]["prev_win_loss"] is not None
    return {
        "z_ctrl": torch.cat([s["z_ctrl"] for s in single_states], dim=0),
        "opt_state": {"param_groups": single_states[0]["opt_state"]["param_groups"], "state": opt_state_merged},
        "epochs_run": ref_ep,
        "active": torch.cat([s["active"] for s in single_states], dim=0),
        "converged_epoch": [s["converged_epoch"][0] for s in single_states],
        "prev_win_loss": torch.cat([s["prev_win_loss"] for s in single_states], dim=0) if has_pwl else None,
        "prev_win_z": torch.cat([s["prev_win_z"] for s in single_states], dim=0),
        "last_l1_vec": torch.cat([s["last_l1_vec"] for s in single_states], dim=0),
        "trajectory": merged_traj,
    }


def _compact_mirror_trajectory(single_state_traj: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten single-element lists in a single surface's trajectory into clean scalar JSON dicts."""
    out = []
    for rec in single_state_traj:
        row: dict[str, Any] = {
            "epoch": int(rec["epoch"]),
            "elapsed_s": rec["elapsed_s"],
            "l1_flux_loss": rec["l1_flux_loss"][0],
            "l1_reg_term": rec["l1_reg_term"][0],
            "total_loss": rec["total_loss"][0],
            "rel_loss_change_100": rec["rel_loss_change_100"][0],
            "max_dz_100_mm": rec["max_dz_100_mm"][0],
            "max_dz_step_mm": rec["max_dz_step_mm"][0],
        }
        if "eval" in rec:
            row["eval"] = rec["eval"][0]
        out.append(row)
    return out


def _choose_chunk_mirrors(n_rays_opt: int, k_shot: int, n_draws: int, override: int | None) -> int:
    if override is not None:
        return max(1, int(override))
    if n_rays_opt >= 1000:
        return 1
    # Target ~16-20 surfaces per batch (VRAM ~4-5 GB on RTX 4090)
    return max(1, min(16, 16 // max(1, n_draws)))


def run_mirror_shard_tier(
    *,
    mirror_ids: list[str],
    draws_by_m: dict[str, list[list[str]]],
    unseen_by_m: dict[str, list[str]],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    n_rays_opt: int,
    lr: float,
    w_reg: float,
    target_epochs: int,
    shard_dir: Path,
    device: torch.device,
    eval_traj_unseen: bool,
    eval_final_unseen: bool,
    log_every: int = LOG_EVERY,
    tau_cp_m: float | None = TAU_CP_M,
    chunk_mirrors: int | None = None,
    skip_converged_in_trace: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run or resume E1 optimization up to target_epochs for mirror_ids, checkpointing per mirror atomically."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_draws = len(draws_by_m[mirror_ids[0]])
    k_shot = len(draws_by_m[mirror_ids[0]][0])
    c_mirrors = _choose_chunk_mirrors(n_rays_opt, k_shot, n_draws, chunk_mirrors)

    # Identify mirrors that still need fresh run or continuation to target_epochs
    pending: list[str] = []
    loaded_records: dict[str, dict[str, Any]] = {}
    for hid in mirror_ids:
        p_pt = shard_dir / f"mirror_{hid}.pt"
        if p_pt.exists():
            rec = torch.load(p_pt, map_location="cpu", weights_only=False)
            assert rec["heliostat_id"] == hid and rec["k_shot"] == k_shot and rec["n_draws"] == n_draws
            all_done = all(
                (rs["converged_epoch"][0] is not None) or (int(rs["epochs_run"]) >= int(target_epochs))
                for rs in rec["draw_resume_states"]
            )
            loaded_records[hid] = rec
            if all_done:
                continue
        pending.append(hid)

    if not pending:
        return loaded_records

    # Process pending mirrors in GPU-safe chunks; fresh vs resume mirrors separated so epochs_run aligns per batch
    fresh_ids = [h for h in pending if h not in loaded_records]
    resume_ids = [h for h in pending if h in loaded_records]

    def _run_group_batch(grp: list[str], is_resume: bool) -> None:
        # Collect only surfaces needing stepping when resuming, or all draws when fresh
        tasks: list[tuple[str, int, dict[str, Any] | None]] = []
        for hid in grp:
            for d_idx in range(n_draws):
                if is_resume:
                    rs = loaded_records[hid]["draw_resume_states"][d_idx]
                    if (rs["converged_epoch"][0] is not None) or (int(rs["epochs_run"]) >= int(target_epochs)):
                        continue
                    tasks.append((hid, d_idx, rs))
                else:
                    tasks.append((hid, d_idx, None))
        if not tasks:
            return

        # Group tasks by start_epoch so batched resume_state aligns cleanly
        by_start: dict[int, list[tuple[str, int, dict[str, Any] | None]]] = {}
        for t in tasks:
            se = 0 if t[2] is None else int(t[2]["epochs_run"])
            by_start.setdefault(se, []).append(t)

        for start_ep, sub_tasks in by_start.items():
            surf_hids = [t[0] for t in sub_tasks]
            m_surf = len(sub_tasks)
            # Build unique-named Scenario with one slot per surface (prevents H5ScenarioGenerator dedup bug)
            unique_names_paths = []
            tower_path = Path(manifest["tower_measurements"])
            from artist.io.paint_scenario_parser import (
                extract_paint_heliostats_ideal_surface,
                extract_paint_tower_measurements,
            )
            from artist.scenario.h5_scenario_generator import H5ScenarioGenerator
            from artist.scenario.scenario import Scenario
            from artist.util import constants, indices
            from artist.util.config import LightSourceConfig, LightSourceListConfig
            import tempfile, h5py

            pp_cfg, planar_cfg, cyl_cfg = extract_paint_tower_measurements(tower_path, device=device)
            for ti, (hid, d_idx, _) in enumerate(sub_tasks):
                unique_names_paths.append((f"{hid}_d{d_idx}_i{ti}", Path(manifest["heliostats"][hid]["properties"])))

            def _build_custom_sc(n_rays_val: int) -> tuple[Scenario, torch.Tensor]:
                hlist, proto = extract_paint_heliostats_ideal_surface(
                    paths=unique_names_paths,
                    power_plant_position=pp_cfg.power_plant_position,
                    number_of_nurbs_control_points=torch.tensor([e1.E1_N_CTRL, e1.E1_N_CTRL], device=device),
                    device=device,
                )
                ls_cfg = LightSourceListConfig([
                    LightSourceConfig(
                        light_source_key="sun_1",
                        light_source_type=constants.sun_key,
                        number_of_rays=int(n_rays_val),
                        distribution_type=constants.light_source_distribution_is_normal,
                        mean=0.0,
                        covariance=4.3681e-06,
                    )
                ])
                with tempfile.TemporaryDirectory() as td:
                    hp = Path(td) / "e1_chunk.h5"
                    H5ScenarioGenerator(hp, pp_cfg, planar_cfg, cyl_cfg, ls_cfg, hlist, proto).generate_scenario()
                    with h5py.File(hp, "r") as f:
                        sc_loc = Scenario.load_scenario_from_hdf5(
                            scenario_file=f,
                            number_of_surface_points_per_facet=torch.tensor(fm.SURF_PTS, device=device),
                            device=device,
                        )
                hg = sc_loc.heliostat_field.heliostat_groups[0]
                assert hg.nurbs_degrees.detach().cpu().tolist() == list(e1.E1_DEGREES)
                act = hg.kinematics.actuators
                act.non_optimizable_parameters[:, indices.actuator_min_motor_position] = -1e6
                act.non_optimizable_parameters[:, indices.actuator_max_motor_position] = 1e6
                return sc_loc, hg.nurbs_control_points.detach().clone()

            sc_opt, ideal_cp = _build_custom_sc(n_rays_opt)
            sc_ev = _build_custom_sc(N_RAYS_EVAL)[0] if (eval_traj_unseen or eval_final_unseen) else None

            # Load train tensors [M, K, ...] using exact Scenario slot_name (prevents silent empty parse)
            gt_list, inc_list, tidx_list, aim_list = [], [], [], []
            first_slot_by_hid: dict[str, str] = {}
            for ti, (hid, d_idx, _) in enumerate(sub_tasks):
                slot_name = unique_names_paths[ti][0]
                first_slot_by_hid.setdefault(hid, slot_name)
                cal_by_id = {str(c["id"]): c for c in manifest["heliostats"][hid]["calibrations"]}
                frames = [cal_by_id[fid] for fid in draws_by_m[hid][d_idx]]
                cd = load_mirror_cal_batch(slot_name, frames, sc_opt, device)
                assert cd["gt"].shape[0] == len(frames) and len(frames) > 0, (
                    f"Calibration parse returned {cd['gt'].shape[0]} frames (expected {len(frames)}) for {slot_name}"
                )
                gt_list.append(cd["gt"])
                inc_list.append(cd["inc"])
                tidx_list.append(cd["tidx"])
                aim_list.append(cd["tc"])
            gt_k = torch.stack(gt_list, dim=0)
            inc_k = torch.stack(inc_list, dim=0)
            tidx_k = torch.stack(tidx_list, dim=0)
            aim_k = torch.stack(aim_list, dim=0)

            unseen_cal_map: dict[str, dict[str, torch.Tensor]] | None = None
            if sc_ev is not None:
                unseen_cal_map = {}
                for hid in sorted(set(surf_hids)):
                    cal_by_id = {str(c["id"]): c for c in manifest["heliostats"][hid]["calibrations"]}
                    u_frames = [cal_by_id[fid] for fid in unseen_by_m[hid]]
                    u_cd = load_mirror_cal_batch(first_slot_by_hid[hid], u_frames, sc_ev, device)
                    assert u_cd["gt"].shape[0] == len(u_frames) and len(u_frames) > 0, (
                        f"Unseen parse returned {u_cd['gt'].shape[0]} frames (expected {len(u_frames)}) for {hid}"
                    )
                    unseen_cal_map[hid] = u_cd

            # Cached eval_cb: frozen surfaces do not change cp, so reuse cached eval without re-raytracing
            eval_cache_cp: list[torch.Tensor | None] = [None] * m_surf
            eval_cache_res: list[dict[str, float] | None] = [None] * m_surf

            def _eval_cb(ep: int, snap_cp: torch.Tensor) -> list[dict[str, float]]:
                changed = [i for i in range(m_surf) if eval_cache_cp[i] is None or not torch.equal(snap_cp[i], eval_cache_cp[i])]
                if changed:
                    if len(changed) == m_surf:
                        ev_all = eval_surfaces_3d_and_flux(
                            snap_cp, surf_hids, cache, sc_ev if eval_traj_unseen else None,
                            unseen_cal_map if eval_traj_unseen else None, fwd_h, fwd_cfg, device, full_flux_metrics=False,
                        )
                        for i in range(m_surf):
                            eval_cache_cp[i] = snap_cp[i].clone()
                            eval_cache_res[i] = ev_all[i]
                    else:
                        # Compute 3D for changed subset, and unseen flux for changed subset via sc_ev full group
                        ev_all = eval_surfaces_3d_and_flux(
                            snap_cp, surf_hids, cache, None, None, fwd_h, fwd_cfg, device, full_flux_metrics=False
                        )
                        if eval_traj_unseen and sc_ev is not None and unseen_cal_map is not None:
                            hg_e = sc_ev.heliostat_field.heliostat_groups[0]
                            ev_pts_1 = (
                                create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
                                .unsqueeze(0).unsqueeze(0)
                                .expand(m_surf, hg_e.number_of_facets_per_heliostat, -1, -1)
                            )
                            with torch.no_grad():
                                pts_e, nrms_e = NURBSSurfaces(
                                    hg_e.nurbs_degrees, snap_cp.to(device), device=device
                                ).calculate_surface_points_and_normals(
                                    ev_pts_1, canting=hg_e.canting, facet_translations=hg_e.facet_translations, device=device
                                )
                                hg_e.surface_points = pts_e.reshape(m_surf, -1, 4)
                                hg_e.surface_normals = nrms_e.reshape(m_surf, -1, 4)
                                for i in changed:
                                    cd = unseen_cal_map[surf_hids[i]]
                                    raw = trace_one_mirror_in_group(
                                        sc_ev, i, m_surf, cd, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=fm.SEED
                                    )
                                    pred = fm.apply_post_optics(raw, fwd_h, fwd_cfg["post_params"])
                                    gt_t = cd["gt"].to(device)
                                    fl = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred, gt_t))
                                    ev_all[i]["kl"] = round(float(fl["kl"]), 6)
                                    ev_all[i]["flux_acc_pct"] = round(float(fl["flux_acc_pct"]), 4)
                                    ev_all[i]["unseen_l1"] = round(float(e1.peer_a_l1_loss(pred, gt_t).mean().item()), 6)
                        for i in changed:
                            eval_cache_cp[i] = snap_cp[i].clone()
                            eval_cache_res[i] = ev_all[i]
                return [dict(eval_cache_res[i]) for i in range(m_surf)]  # type: ignore[arg-type]

            init_st = _collate_resume_states([t[2] for t in sub_tasks]) if is_resume else None  # type: ignore[misc]
            run = e1.run_peer_a_batched(
                sc_opt, ideal_cp, gt_k, inc_k, tidx_k, aim_k, fwd_h, fwd_cfg,
                n_rays_opt=n_rays_opt, lr=lr, w_reg=w_reg, max_epochs=target_epochs,
                log_every=log_every, loss_rel_tol=LOSS_REL_TOL, tau_cp_m=tau_cp_m,
                seed=fm.SEED, eval_cb=_eval_cb if eval_traj_unseen else None,
                device=device, init_state=init_st, skip_converged_in_trace=skip_converged_in_trace,
            )

            # Final full 3D + full unseen flux evaluation
            final_metrics = eval_surfaces_3d_and_flux(
                run["final_cp"], surf_hids, cache, sc_ev if eval_final_unseen else None,
                unseen_cal_map if eval_final_unseen else None, fwd_h, fwd_cfg, device, full_flux_metrics=True,
            )

            # Update per-mirror records and persist atomically
            touched_hids: set[str] = set()
            for si, (hid, d_idx, _) in enumerate(sub_tasks):
                if hid not in loaded_records:
                    loaded_records[hid] = {
                        "heliostat_id": hid,
                        "k_shot": k_shot,
                        "n_draws": n_draws,
                        "n_rays_opt": int(n_rays_opt),
                        "fwd_h": fwd_h,
                        "lr": float(lr),
                        "w_reg": float(w_reg),
                        "train_frame_ids": draws_by_m[hid],
                        "unseen_frame_ids": unseen_by_m[hid],
                        "final_cp": torch.empty((n_draws, 4, e1.E1_N_CTRL, e1.E1_N_CTRL, 3), dtype=torch.float32),
                        "draw_metrics": [None] * n_draws,
                        "draw_resume_states": [None] * n_draws,
                        "elapsed_s": 0.0,
                        "peak_vram_gb": 0.0,
                    }
                rec = loaded_records[hid]
                rec["final_cp"][d_idx] = run["final_cp"][si].cpu()
                rec["draw_metrics"][d_idx] = final_metrics[si]
                rec["draw_resume_states"][d_idx] = _extract_single_surface_resume_state(run["resume_state"], si)
                rec["elapsed_s"] = round(float(rec["elapsed_s"]) + float(run["elapsed_s"]) / float(m_surf), 2)
                rec["peak_vram_gb"] = max(float(rec["peak_vram_gb"]), float(run["peak_vram_gb"]))
                touched_hids.add(hid)

            for hid in sorted(touched_hids):
                rec = loaded_records[hid]
                assert all(x is not None for x in rec["draw_metrics"]), hid
                tmp_pt = shard_dir / f".tmp_mirror_{hid}.pt"
                dst_pt = shard_dir / f"mirror_{hid}.pt"
                torch.save(rec, tmp_pt)
                tmp_pt.replace(dst_pt)
                dm = rec["draw_metrics"]
                mean_3d = float(np.mean([m["normal_rmse_mrad"] for m in dm]))
                convs = [rs["converged_epoch"][0] for rs in rec["draw_resume_states"]]
                eps_run = [int(rs["epochs_run"]) for rs in rec["draw_resume_states"]]
                kl_str = f" KL={np.mean([m['kl'] for m in dm]):.5f}" if "kl" in dm[0] else ""
                print(
                    f"  [{hid} | {fwd_h} K={k_shot} rays={n_rays_opt} lr={lr:g} w={w_reg:g}] "
                    f"3D={mean_3d:.4f}{kl_str} conv={convs} ep={eps_run} "
                    f"(~{rec['elapsed_s']:.1f}s VRAM={rec['peak_vram_gb']:.2f}GB)",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.empty_cache()

    for ids_batch, is_res in ((fresh_ids, False), (resume_ids, True)):
        for i0 in range(0, len(ids_batch), c_mirrors):
            _run_group_batch(ids_batch[i0 : i0 + c_mirrors], is_resume=is_res)

    return loaded_records


def aggregate_shards_to_report(
    *,
    split: sl.SplitName,
    variant: str,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    n_rays_opt: int,
    lr: float,
    w_reg: float,
    k_shot: int,
    mirror_ids: list[str],
    shard_dir: Path,
    out_json: Path,
    out_surf_pt: Path,
    frame_source: str,
    config_source: str,
    continuation_unit: str = "mirror_any",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge per-mirror shard checkpoints into canonical JSON report + saved 7x7 .pt surfaces."""
    per_mirror: dict[str, dict[str, Any]] = {}
    per_mirror_draws: dict[str, list[dict[str, Any]]] = {}
    per_mirror_conv: dict[str, list[int | None]] = {}
    per_mirror_eps: dict[str, list[int]] = {}
    per_mirror_traj: dict[str, list[list[dict[str, Any]]]] = {}
    train_fids: dict[str, list[list[str]]] = {}
    unseen_fids: dict[str, list[str]] = {}
    cps_list: list[torch.Tensor] = []

    for hid in mirror_ids:
        p_pt = shard_dir / f"mirror_{hid}.pt"
        if not p_pt.exists():
            raise FileNotFoundError(f"Missing mirror shard {p_pt} while merging {variant}/{split}/K{k_shot}")
        rec = torch.load(p_pt, map_location="cpu", weights_only=False)
        dm: list[dict[str, float]] = rec["draw_metrics"]
        keys = list(dm[0].keys())
        avg = {k: round(float(np.mean([d[k] for d in dm])), 6) for k in keys}
        convs = [rs["converged_epoch"][0] for rs in rec["draw_resume_states"]]
        eps = [int(rs["epochs_run"]) for rs in rec["draw_resume_states"]]
        avg["n_draws"] = len(dm)
        avg["converged_all_draws"] = all(c is not None for c in convs)
        avg["converged_epochs"] = convs
        avg["epochs_run"] = eps
        per_mirror[hid] = avg
        per_mirror_draws[hid] = dm
        per_mirror_conv[hid] = convs
        per_mirror_eps[hid] = eps
        per_mirror_traj[hid] = [_compact_mirror_trajectory(rs["trajectory"]) for rs in rec["draw_resume_states"]]
        train_fids[hid] = rec["train_frame_ids"]
        unseen_fids[hid] = rec["unseen_frame_ids"]
        cps_list.append(rec["final_cp"])  # [D, 4, 7, 7, 3]

    unconv_flags = compute_unconverged_mirror_flags(mirror_ids, per_mirror_conv, unit=continuation_unit)
    n_unconv = int(sum(1 for u in unconv_flags if u))
    max_ep_reached = max(ep for eps in per_mirror_eps.values() for ep in eps)

    report: dict[str, Any] = {
        "experiment": "Open6_E1",
        "pythonhashseed": require_hash_seed(),
        "torch_version": torch.__version__,
        "nurbs_n_ctrl": e1.E1_N_CTRL,
        "nurbs_degrees": list(e1.E1_DEGREES),
        "cache_path": str(DEG3_CACHE_PATH),
        "split": split,
        "variant": variant,
        "forward_hypothesis": fwd_h,
        "forward_config": fwd_cfg,
        "n_rays_opt": int(n_rays_opt),
        "n_rays_eval": int(N_RAYS_EVAL),
        "lr": float(lr),
        "w_reg": float(w_reg),
        "tau_cp_mm": round(TAU_CP_M * 1000.0, 4),
        "loss_rel_tol": LOSS_REL_TOL,
        "k_shot": int(k_shot),
        "mirror_ids": mirror_ids,
        "n_mirrors": len(mirror_ids),
        "frame_source": frame_source,
        "config_source": config_source,
        "surfaces_path": str(out_surf_pt),
        "continuation_unit": continuation_unit,
        "max_epoch_reached": int(max_ep_reached),
        "n_unconverged": n_unconv,
        "unconverged_frac": round(float(n_unconv) / float(len(unconv_flags)), 6),
        "unconverged_mirrors": [h for h in mirror_ids if any(c is None for c in per_mirror_conv[h])],
        "summary": {
            "normal_rmse_mrad_mean": round(float(np.mean([per_mirror[h]["normal_rmse_mrad"] for h in mirror_ids])), 6),
            "surf_z_mae_mm_mean": round(float(np.mean([per_mirror[h]["surf_z_mae_mm"] for h in mirror_ids])), 6),
            "normal_rmse_detilt_mrad_mean": round(float(np.mean([per_mirror[h]["normal_rmse_detilt_mrad"] for h in mirror_ids])), 6),
            **({"kl_mean": round(float(np.mean([per_mirror[h]["kl"] for h in mirror_ids])), 6)} if "kl" in per_mirror[mirror_ids[0]] else {}),
            **({"flux_acc_pct_mean": round(float(np.mean([per_mirror[h]["flux_acc_pct"] for h in mirror_ids])), 4)} if "flux_acc_pct" in per_mirror[mirror_ids[0]] else {}),
        },
        "train_frame_ids": train_fids,
        "unseen_frame_ids": unseen_fids,
        "per_mirror": per_mirror,
        "per_mirror_draws": per_mirror_draws,
        "per_mirror_trajectory": per_mirror_traj,
    }
    if extra_meta:
        report.update(extra_meta)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_surf_pt.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    torch.save(
        {
            "split": split,
            "variant": variant,
            "k_shot": int(k_shot),
            "n_rays_opt": int(n_rays_opt),
            "nurbs_degrees": list(e1.E1_DEGREES),
            "mirror_ids": mirror_ids,
            "final_cp": torch.stack(cps_list, dim=0),  # [N, D, 4, 7, 7, 3]
        },
        out_surf_pt,
    )
    return report


def finalize_split_tuning(split: sl.SplitName, tune_dir: Path, subsets_doc: dict[str, Any]) -> dict[str, Any]:
    """Select the single best (lr, w_reg) on split's never-Val tuning subset by lowest mean 3D normal RMSE."""
    expected_mids = subsets_doc["splits"][split]["mirror_ids"]
    assert_never_val_mirrors(split, expected_mids)
    rows: list[dict[str, Any]] = []
    for ci, (lr, w_reg) in enumerate(TUNE_GRID):
        p = tune_dir / split / f"cfg{ci}_lr{lr:g}_w{w_reg:g}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing tuning config {ci} for {split}: {p}")
        r = json.loads(p.read_text())
        assert r["split"] == split and r["mirror_ids"] == expected_mids, (split, ci)
        rows.append({
            "cfg_idx": ci,
            "lr": lr,
            "w_reg": w_reg,
            "mean_normal_rmse_mrad": float(r["summary"]["normal_rmse_mrad_mean"]),
            "mean_surf_z_mae_mm": float(r["summary"]["surf_z_mae_mm_mean"]),
            "mean_detilt_mrad": float(r["summary"]["normal_rmse_detilt_mrad_mean"]),
            "n_unconverged": int(r["n_unconverged"]),
            "unconverged_frac": float(r["unconverged_frac"]),
            "max_epoch_reached": int(r["max_epoch_reached"]),
            "source_json": str(p),
        })

    # Deterministic tie-break: lowest 3D RMSE -> Peer A default -> lower lr -> lower w_reg
    best = min(
        rows,
        key=lambda x: (
            round(x["mean_normal_rmse_mrad"], 8),
            0 if (abs(x["lr"] - DEFAULT_LR) < 1e-12 and abs(x["w_reg"] - DEFAULT_WREG) < 1e-12) else 1,
            x["lr"],
            x["w_reg"],
        ),
    )
    is_def = abs(best["lr"] - DEFAULT_LR) < 1e-12 and abs(best["w_reg"] - DEFAULT_WREG) < 1e-12
    sel = {
        "split": split,
        "selection_criterion": "lowest_mean_3d_normal_rmse_mrad_on_never_val_train_subset_K10",
        "n_tune_mirrors": len(expected_mids),
        "tune_mirror_ids": expected_mids,
        "selected_cfg_idx": int(best["cfg_idx"]),
        "selected_lr": float(best["lr"]),
        "selected_w_reg": float(best["w_reg"]),
        "is_peer_a_default": bool(is_def),
        "all_configs": rows,
    }
    out_p = tune_dir / f"e1_tune_selected_{split}.json"
    out_p.write_text(json.dumps(sel, indent=2))
    return sel


def parse_slice(spec: str | None, n_total: int) -> tuple[int, int]:
    if not spec:
        return 0, n_total
    parts = spec.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid --mirror-slice {spec!r}; expected 'start:end'")
    lo = int(parts[0]) if parts[0] else 0
    hi = int(parts[1]) if parts[1] else n_total
    assert 0 <= lo < hi <= n_total, (lo, hi, n_total)
    return lo, hi


def compute_dryrun_baselines(
    split: sl.SplitName,
    dry_ids: list[str],
    unseen_by_m: dict[str, list[str]],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Compute H0 and H6 Ideal / Prior-Mean / DeflRef baselines on never-Val dry-run mirrors for analyzer E2E test."""
    from run_gate_b import build_split_scenario

    # Full Train(S) Prior-Mean z (strictly excluding Val/Test/Pilot)
    train_ids = sl.get_split_ids(split, ("train",), allow_test=False)
    pm_z = torch.stack([cache["mirrors"][h]["z_local"] for h in train_ids], dim=0).mean(dim=0)

    sc_ev = build_split_scenario(dry_ids, manifest, cache, n_rays=N_RAYS_EVAL, device=device, use_fitted=False)
    hg = sc_ev.heliostat_field.heliostat_groups[0]
    deg = hg.nurbs_degrees
    gt_cp = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in dry_ids], dim=0)
    id_cp = torch.stack([cache["mirrors"][h]["ideal_cp"] for h in dry_ids], dim=0)
    pm_cp = id_cp.clone()
    pm_cp[..., 2] = pm_z.unsqueeze(0)
    cant = torch.stack([cache["mirrors"][h]["canting"] for h in dry_ids], dim=0)
    tr = torch.stack([cache["mirrors"][h]["facet_translations"] for h in dry_ids], dim=0)

    unseen_cal = {
        h: load_mirror_cal_batch(
            h, [{str(c["id"]): c for c in manifest["heliostats"][h]["calibrations"]}[fid] for fid in unseen_by_m[h]],
            sc_ev, device,
        )
        for h in dry_ids
    }

    h6_cfg = load_h6_config_for_split(split)
    out: dict[str, dict[str, Any]] = {}
    for fwd_h, fwd_cfg in (("H0", e1.H0_CFG), ("H6", h6_cfg)):
        bal: dict[str, Any] = {}
        for name, cp_t in (("ideal", id_cp), ("prior_mean", pm_cp), ("defl_ref", gt_cp)):
            m3 = fm.compute_surface_3d_metrics(cp_t, gt_cp, cant, tr, deg, device)
            eval_pts = (
                create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
                .unsqueeze(0).unsqueeze(0).expand(len(dry_ids), 4, -1, -1)
            )
            pm_dict: dict[str, dict[str, float]] = {}
            with torch.no_grad():
                pts, nrms = NURBSSurfaces(deg, cp_t.to(device), device=device).calculate_surface_points_and_normals(
                    eval_pts, canting=hg.canting, facet_translations=hg.facet_translations, device=device
                )
                hg.surface_points = pts.reshape(len(dry_ids), -1, 4)
                hg.surface_normals = nrms.reshape(len(dry_ids), -1, 4)
                for i, hid in enumerate(dry_ids):
                    cd = unseen_cal[hid]
                    raw = trace_one_mirror_in_group(
                        sc_ev, i, len(dry_ids), cd, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=fm.SEED
                    )
                    pred = fm.apply_post_optics(raw, fwd_h, fwd_cfg["post_params"])
                    fl = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred, cd["gt"].to(device)))
                    pm_dict[hid] = {
                        **fl,
                        "normal_rmse_mrad": round(float(m3["normal_rmse_mrad"][i]), 6),
                        "surf_z_mae_mm": round(float(m3["surf_z_mae_mm"][i]), 6),
                        "normal_rmse_detilt_mrad": round(float(m3["normal_rmse_detilt_mrad"][i]), 6),
                        "surf_z_mae_detilt_mm": round(float(m3["surf_z_mae_detilt_mm"][i]), 6),
                    }
            bal[name] = {"per_mirror": pm_dict}
        out[fwd_h] = {
            "split": split,
            "locked_forward_hypothesis": fwd_h,
            "locked_forward_config": fwd_cfg,
            "mirror_ids": dry_ids,
            "unseen_balanced_frame_ids": unseen_by_m,
            "balanced": bal,
            "surfaces_cp": {"ideal": id_cp.cpu(), "prior_mean": pm_cp.cpu(), "defl_ref": gt_cp.cpu()},
        }
    return out


def patch_raw_defl_local(out_dir: Path, *, include_dryrun_baselines: bool = False) -> list[str]:
    """Local Mac CPU step: compute R10 normal_rmse_raw_defl_mrad from saved 7x7 .pt surfaces against raw .h5."""
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    deg3 = torch.tensor([3, 3], dtype=torch.int32)
    fm.assert_cache_degrees_match(cache, deg3)
    patched: list[str] = []

    for jp in sorted(out_dir.glob("e1_*.json")):
        if "verdict" in jp.name or "baseline" in jp.name or "subsets" in jp.name or "selected" in jp.name:
            continue
        r = json.loads(jp.read_text())
        if "surfaces_path" not in r or "per_mirror" not in r:
            continue
        sp = Path(r["surfaces_path"])
        if not sp.exists():
            continue
        surf = torch.load(sp, map_location="cpu", weights_only=False)
        mids = r["mirror_ids"]
        cp_all = surf["final_cp"]  # [N, D, 4, 7, 7, 3]
        for i, hid in enumerate(mids):
            mrec = cache["mirrors"][hid]
            defl_path = Path(mrec["best_defl_path"])
            vals = [
                fm.compute_normal_rmse_vs_raw_defl(
                    cp_all[i, d], mrec["ideal_cp"], mrec["canting"], mrec["facet_translations"], deg3, defl_path
                )
                for d in range(cp_all.shape[1])
            ]
            r["per_mirror"][hid]["normal_rmse_raw_defl_mrad"] = round(float(np.mean(vals)), 6)
            for d, v in enumerate(vals):
                r["per_mirror_draws"][hid][d]["normal_rmse_raw_defl_mrad"] = round(float(v), 6)
        r["summary"]["normal_rmse_raw_defl_mrad_mean"] = round(
            float(np.mean([r["per_mirror"][h]["normal_rmse_raw_defl_mrad"] for h in mids])), 6
        )
        r["r10_raw_defl_patched_locally"] = True
        jp.write_text(json.dumps(r, indent=2))
        patched.append(str(jp))

    if include_dryrun_baselines:
        for fwd_h in ("H0", "H6"):
            bp = out_dir / f"dryrun_baselines_{fwd_h}.json"
            bsp = out_dir / f"dryrun_baselines_{fwd_h}_cp.pt"
            if not (bp.exists() and bsp.exists()):
                continue
            bdoc = json.loads(bp.read_text())
            bsurf = torch.load(bsp, map_location="cpu", weights_only=False)
            for split, srec in bdoc["splits"].items():
                mids = srec["mirror_ids"]
                for name in ("ideal", "prior_mean", "defl_ref"):
                    cp_t = bsurf[split][name]
                    for i, hid in enumerate(mids):
                        mrec = cache["mirrors"][hid]
                        val = fm.compute_normal_rmse_vs_raw_defl(
                            cp_t[i], mrec["ideal_cp"], mrec["canting"], mrec["facet_translations"],
                            deg3, Path(mrec["best_defl_path"]),
                        )
                        srec["balanced"][name]["per_mirror"][hid]["normal_rmse_raw_defl_mrad"] = round(float(val), 6)
            bp.write_text(json.dumps(bdoc, indent=2))
            patched.append(str(bp))
    return patched


def run_stage1_dryrun(out_dir: Path, manifest: dict[str, Any], cache: dict[str, Any], device: torch.device) -> None:
    """Complete Stage-1 E2E dry-run strictly on never-Val Train mirrors (ZERO Val, ZERO Pilot, ZERO Test)."""
    t0 = time.perf_counter()
    print("=== E1 STAGE-1 DRY-RUN (STRICTLY NEVER-VAL TRAIN MIRRORS ONLY) ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Build & verify full never-Val tuning subset manifest (32 / 30 / 23)
    subsets_path = out_dir / "tuning" / "e1_tune_subsets.json"
    subsets_doc = build_tune_subsets_manifest(subsets_path, manifest, cache, strategy="stratified_r", seed=fm.SEED)
    print(
        "  Built locked never-Val tuning subsets: "
        + ", ".join(f"{s}={subsets_doc['splits'][s]['target_subset_size']}/{subsets_doc['splits'][s]['never_val_pool_size']}" for s in SPLITS),
        flush=True,
    )

    # 2) Choose 3 never-Val dry-run mirrors per split (id_random includes smoke anchors AA36, AM35, BD73)
    dry_ids_by_split: dict[str, list[str]] = {}
    for split in SPLITS:
        if split == "id_random":
            mids = sorted(DRY_RUN_ANCHORS_ID)
            assert_never_val_mirrors(split, mids)
        else:
            mids = select_never_val_tuning_subset(split, strategy="stratified_r", seed=fm.SEED + 7, n_override=3)
        dry_ids_by_split[split] = mids
        print(f"  Dry-run mirrors [{split}]: {mids}", flush=True)

    # 3) Real 2500-epoch LR oscillation & smoke-parity probe on id_random 3 anchors (lr in {3e-5, 1e-4, 3e-4}, w_reg=0.2)
    id_mids = dry_ids_by_split["id_random"]
    id_draws, id_unseen = load_train_mirror_frame_pools("id_random", id_mids, manifest, cache, ks=KS_ALL)
    lr_probe_summary: dict[str, Any] = {}
    for lr_val in TUNE_GRID_LR:
        print(f"\n--- Stage-1 LR Convergence Probe [id_random 3 anchors | H0 K=10 | lr={lr_val:g} w=0.2 | 2500ep] ---", flush=True)
        sd = out_dir / "lr_probe" / f"lr{lr_val:g}_w0.2"
        recs = run_mirror_shard_tier(
            mirror_ids=id_mids, draws_by_m=id_draws["10"], unseen_by_m=id_unseen,
            manifest=manifest, cache=cache, fwd_h="H0", fwd_cfg=e1.H0_CFG,
            n_rays_opt=N_RAYS_OPT_PRIMARY, lr=lr_val, w_reg=DEFAULT_WREG,
            target_epochs=2500, shard_dir=sd, device=device,
            eval_traj_unseen=False, eval_final_unseen=True, tau_cp_m=TAU_CP_M,
        )
        per_m = {}
        for h in id_mids:
            rs = recs[h]["draw_resume_states"][0]
            last_t = rs["trajectory"][-1]
            per_m[h] = {
                "converged_epoch": rs["converged_epoch"][0],
                "epochs_run": int(rs["epochs_run"]),
                "final_l1_flux": last_t["l1_flux_loss"][0],
                "final_rel_dloss_100": last_t["rel_loss_change_100"][0],
                "final_max_dz_100_mm": last_t["max_dz_100_mm"][0],
                "final_max_dz_step_mm": last_t["max_dz_step_mm"][0],
                "normal_rmse_mrad": recs[h]["draw_metrics"][0]["normal_rmse_mrad"],
                "normal_rmse_detilt_mrad": recs[h]["draw_metrics"][0]["normal_rmse_detilt_mrad"],
                "kl": recs[h]["draw_metrics"][0]["kl"],
                "elapsed_s": recs[h]["elapsed_s"],
                "peak_vram_gb": recs[h]["peak_vram_gb"],
            }
        lr_probe_summary[f"lr_{lr_val:g}"] = per_m

    # Test exact continuation 2500 -> 3000 on lr=1e-4 unconverged mirror (expected: BD73)
    print("\n--- Stage-1 Continuation Resume Check [lr=1e-4 | 2500 -> 3000 epochs] ---", flush=True)
    sd_cont = out_dir / "lr_probe" / "lr0.0001_w0.2"
    recs_cont = run_mirror_shard_tier(
        mirror_ids=id_mids, draws_by_m=id_draws["10"], unseen_by_m=id_unseen,
        manifest=manifest, cache=cache, fwd_h="H0", fwd_cfg=e1.H0_CFG,
        n_rays_opt=N_RAYS_OPT_PRIMARY, lr=DEFAULT_LR, w_reg=DEFAULT_WREG,
        target_epochs=3000, shard_dir=sd_cont, device=device,
        eval_traj_unseen=False, eval_final_unseen=True, tau_cp_m=TAU_CP_M,
    )
    cont_check = {
        h: {
            "converged_epoch": recs_cont[h]["draw_resume_states"][0]["converged_epoch"][0],
            "epochs_run": int(recs_cont[h]["draw_resume_states"][0]["epochs_run"]),
            "final_max_dz_100_mm": recs_cont[h]["draw_resume_states"][0]["trajectory"][-1]["max_dz_100_mm"][0],
            "normal_rmse_mrad": recs_cont[h]["draw_metrics"][0]["normal_rmse_mrad"],
        }
        for h in id_mids
    }
    (out_dir / "lr_probe_summary.json").write_text(
        json.dumps({"lr_probe_2500ep": lr_probe_summary, "continuation_check_3000ep": cont_check}, indent=2)
    )

    # 4) Full E2E Val-pipeline dry-run across all 3 splits x 3 never-Val mirrors (fast 300ep to test every branch)
    dry_base_h0: dict[str, Any] = {"splits": {}}
    dry_base_h6: dict[str, Any] = {"splits": {}}
    dry_base_cp_h0: dict[str, Any] = {}
    dry_base_cp_h6: dict[str, Any] = {}

    for split in SPLITS:
        mids = dry_ids_by_split[split]
        draws_by_k, unseen_by_m = load_train_mirror_frame_pools(split, mids, manifest, cache, ks=KS_ALL)
        b_res = compute_dryrun_baselines(split, mids, unseen_by_m, manifest, cache, device)
        dry_base_cp_h0[split] = b_res["H0"].pop("surfaces_cp")
        dry_base_cp_h6[split] = b_res["H6"].pop("surfaces_cp")
        dry_base_h0["splits"][split] = b_res["H0"]
        dry_base_h6["splits"][split] = b_res["H6"]

        h6_cfg = load_h6_config_for_split(split)
        # Exercise A1_tuned across K=1,2,5,10 (300ep fast dry-run) + A1_default (K=10) + A2_tuned/default (K=10)
        for k in KS_ALL:
            sd = out_dir / "shards" / f"a1_tuned_{split}_K{k}"
            run_mirror_shard_tier(
                mirror_ids=mids, draws_by_m=draws_by_k[str(k)], unseen_by_m=unseen_by_m,
                manifest=manifest, cache=cache, fwd_h="H0", fwd_cfg=e1.H0_CFG,
                n_rays_opt=N_RAYS_OPT_PRIMARY, lr=3e-5, w_reg=0.8, target_epochs=300,
                shard_dir=sd, device=device, eval_traj_unseen=(k == 10), eval_final_unseen=True,
                tau_cp_m=TAU_CP_M,
            )
            aggregate_shards_to_report(
                split=split, variant="a1_tuned", fwd_h="H0", fwd_cfg=e1.H0_CFG,
                n_rays_opt=N_RAYS_OPT_PRIMARY, lr=3e-5, w_reg=0.8, k_shot=k,
                mirror_ids=mids, shard_dir=sd,
                out_json=out_dir / f"e1_a1_tuned_{split}_K{k}.json",
                out_surf_pt=out_dir / "surfaces" / f"e1_a1_tuned_{split}_K{k}_cp.pt",
                frame_source="dry_run_never_val_balanced", config_source="dry_run_synthetic_lr3e-5_w0.8",
            )

        for variant, fwd_h, fwd_cfg, lr_v, w_v, nr in (
            ("a1_default", "H0", e1.H0_CFG, DEFAULT_LR, DEFAULT_WREG, N_RAYS_OPT_PRIMARY),
            ("a2_tuned", "H6", h6_cfg, 3e-5, 0.8, N_RAYS_OPT_PRIMARY),
            ("a2_default", "H6", h6_cfg, DEFAULT_LR, DEFAULT_WREG, N_RAYS_OPT_PRIMARY),
            ("a1_rays1500", "H0", e1.H0_CFG, 3e-5, 0.8, N_RAYS_OPT_SENS1500),
        ):
            ep_v = 100 if nr >= 1000 else 300
            sd = out_dir / "shards" / f"{variant}_{split}_K10"
            run_mirror_shard_tier(
                mirror_ids=mids, draws_by_m=draws_by_k["10"], unseen_by_m=unseen_by_m,
                manifest=manifest, cache=cache, fwd_h=fwd_h, fwd_cfg=fwd_cfg,
                n_rays_opt=nr, lr=lr_v, w_reg=w_v, target_epochs=ep_v,
                shard_dir=sd, device=device, eval_traj_unseen=False, eval_final_unseen=True,
                tau_cp_m=TAU_CP_M,
            )
            aggregate_shards_to_report(
                split=split, variant=variant, fwd_h=fwd_h, fwd_cfg=fwd_cfg,
                n_rays_opt=nr, lr=lr_v, w_reg=w_v, k_shot=10,
                mirror_ids=mids, shard_dir=sd,
                out_json=out_dir / f"e1_{variant}_{split}_K10.json",
                out_surf_pt=out_dir / "surfaces" / f"e1_{variant}_{split}_K10_cp.pt",
                frame_source="dry_run_never_val_balanced", config_source=f"dry_run_{variant}",
            )

    (out_dir / "dryrun_baselines_H0.json").write_text(json.dumps(dry_base_h0, indent=2))
    (out_dir / "dryrun_baselines_H6.json").write_text(json.dumps(dry_base_h6, indent=2))
    torch.save(dry_base_cp_h0, out_dir / "dryrun_baselines_H0_cp.pt")
    torch.save(dry_base_cp_h6, out_dir / "dryrun_baselines_H6_cp.pt")
    print(f"\n=== E1 STAGE-1 DRY-RUN COMPLETE ({time.perf_counter() - t0:.1f}s) ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="E1 (Open #6) tuning, Val runner, and Stage-1 dry-run")
    ap.add_argument("--mode", choices=("dry_run_train", "tune", "val", "patch_raw_defl"), default="dry_run_train")
    ap.add_argument("--confirm-val-release", action="store_true", help="Required explicit gate for --mode val")
    ap.add_argument("--split", choices=SPLITS, default=None)
    ap.add_argument("--variant", choices=VARIANTS, default="a1_tuned")
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS_ALL))
    ap.add_argument("--config-indices", type=int, nargs="+", default=list(range(len(TUNE_GRID))))
    ap.add_argument("--finalize-tuning", action="store_true")
    ap.add_argument("--subset-strategy", choices=("stratified_r", "uniform"), default="stratified_r")
    ap.add_argument("--mirror-slice", type=str, default=None, help="Shard slice 'start:end' over split mirrors")
    ap.add_argument("--merge-shards", action="store_true", help="Merge completed mirror shards without running GPU")
    ap.add_argument("--epoch-tiers", type=int, nargs="+", default=list(EPOCH_TIERS))
    ap.add_argument("--continuation-unit", choices=("mirror_any", "surface"), default="mirror_any")
    ap.add_argument("--chunk-mirrors", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--include-dryrun-baselines", action="store_true")
    args = ap.parse_args()

    require_hash_seed()
    enforce_val_release_gate(args.mode, args.confirm_val_release)

    out_dir = args.out_dir or (Path("results/e1/stage1_dryrun") if args.mode == "dry_run_train" else Path("results/e1"))

    if args.mode == "patch_raw_defl":
        patched = patch_raw_defl_local(out_dir, include_dryrun_baselines=args.include_dryrun_baselines)
        print(f"Patched R10 raw deflectometry on {len(patched)} files under {out_dir}")
        return

    device = torch.device(args.device)
    torch.manual_seed(fm.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fm.SEED)
    np.random.seed(fm.SEED)

    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, [3, 3])

    if args.mode == "dry_run_train":
        run_stage1_dryrun(out_dir, manifest, cache, device)
        return

    if args.split is None:
        raise ValueError("--split is required for --mode tune or --mode val")
    split: sl.SplitName = args.split
    epoch_tiers = tuple(sorted(int(x) for x in args.epoch_tiers))

    if args.mode == "tune":
        tune_dir = out_dir / "tuning"
        subsets_path = tune_dir / "e1_tune_subsets.json"
        if subsets_path.exists():
            subsets_doc = json.loads(subsets_path.read_text())
        else:
            subsets_doc = build_tune_subsets_manifest(subsets_path, manifest, cache, strategy=args.subset_strategy, seed=fm.SEED)

        srec = subsets_doc["splits"][split]
        tune_ids = list(srec["mirror_ids"])
        assert_never_val_mirrors(split, tune_ids)
        draws_k10 = {h: [srec["train_k10_frame_ids"][h]] for h in tune_ids}
        unseen_by_m = srec["unseen_frame_ids"]

        if args.finalize_tuning:
            sel = finalize_split_tuning(split, tune_dir, subsets_doc)
            print(f"[{split}] Selected E1 config: lr={sel['selected_lr']:g}, w_reg={sel['selected_w_reg']:g} (default={sel['is_peer_a_default']})", flush=True)
            return

        lo, hi = parse_slice(args.mirror_slice, len(tune_ids))
        slice_ids = tune_ids[lo:hi]
        for ci in args.config_indices:
            lr_v, w_v = TUNE_GRID[ci]
            sd = tune_dir / split / "shards" / f"cfg{ci}_lr{lr_v:g}_w{w_v:g}"
            print(f"\n=== E1 Tuning [{split} | cfg{ci} lr={lr_v:g} w={w_v:g} | H0 K=10 | slice {lo}:{hi}/{len(tune_ids)}] ===", flush=True)
            if not args.merge_shards:
                cur_tier = epoch_tiers[0]
                while True:
                    recs = run_mirror_shard_tier(
                        mirror_ids=slice_ids, draws_by_m=draws_k10, unseen_by_m=unseen_by_m,
                        manifest=manifest, cache=cache, fwd_h="H0", fwd_cfg=e1.H0_CFG,
                        n_rays_opt=N_RAYS_OPT_PRIMARY, lr=lr_v, w_reg=w_v,
                        target_epochs=cur_tier, shard_dir=sd, device=device,
                        eval_traj_unseen=False, eval_final_unseen=False, tau_cp_m=TAU_CP_M,
                        chunk_mirrors=args.chunk_mirrors,
                    )
                    if lo == 0 and hi == len(tune_ids):
                        conv_map = {h: [rs["converged_epoch"][0] for rs in recs[h]["draw_resume_states"]] for h in tune_ids}
                        nxt = should_continue_epochs(
                            compute_unconverged_mirror_flags(tune_ids, conv_map, unit=args.continuation_unit),
                            cur_tier, epoch_tiers=epoch_tiers,
                        )
                        if nxt is not None:
                            print(f"  [Continuation] >10% unconverged at {cur_tier}ep -> continuing to {nxt}ep", flush=True)
                            cur_tier = nxt
                            continue
                    break

            if all((sd / f"mirror_{h}.pt").exists() for h in tune_ids):
                aggregate_shards_to_report(
                    split=split, variant=f"tune_cfg{ci}", fwd_h="H0", fwd_cfg=e1.H0_CFG,
                    n_rays_opt=N_RAYS_OPT_PRIMARY, lr=lr_v, w_reg=w_v, k_shot=10,
                    mirror_ids=tune_ids, shard_dir=sd,
                    out_json=tune_dir / split / f"cfg{ci}_lr{lr_v:g}_w{w_v:g}.json",
                    out_surf_pt=tune_dir / split / f"cfg{ci}_lr{lr_v:g}_w{w_v:g}_cp.pt",
                    frame_source=str(subsets_path), config_source=f"tune_grid_idx_{ci}",
                    continuation_unit=args.continuation_unit,
                )
        return

    # --- MODE VAL (only reached when --confirm-val-release was explicitly passed) ---
    val_ids = sl.get_split_ids(split, ("val",), allow_test=False)
    sl.assert_no_leakage(split, val_ids, allowed_roles=("val",), allow_test=False, apply_defl_qc=True)

    variant = args.variant
    ks = tuple(int(k) for k in args.ks)
    if variant == "a1_rays1500":
        assert ks == (10,), f"Sensitivity 4 (1500 rays) is registered for K=10 only, got {ks}"

    fwd_h = "H0" if variant.startswith("a1") else "H6"
    fwd_cfg = e1.H0_CFG if fwd_h == "H0" else load_h6_config_for_split(split)
    n_rays_opt = N_RAYS_OPT_SENS1500 if variant == "a1_rays1500" else N_RAYS_OPT_PRIMARY

    sel_path = out_dir / "tuning" / f"e1_tune_selected_{split}.json"
    if variant in ("a1_tuned", "a2_tuned", "a1_rays1500"):
        if not sel_path.exists():
            raise FileNotFoundError(f"Missing split-own tuning selection {sel_path}; complete tuning first.")
        sel = json.loads(sel_path.read_text())
        assert sel["split"] == split, f"CROSS-SPLIT ISOLATION BLOCKED: {sel['split']} != {split}"
        lr_v, w_v = float(sel["selected_lr"]), float(sel["selected_w_reg"])
        cfg_src = str(sel_path)
    else:
        lr_v, w_v = DEFAULT_LR, DEFAULT_WREG
        cfg_src = "peer_a_code_default"
        # Per 6-7: if split's tuned config IS Peer A default, reuse tuned output directly without re-running
        if sel_path.exists():
            sel = json.loads(sel_path.read_text())
            assert sel["split"] == split
            if sel.get("is_peer_a_default"):
                tuned_var = "a1_tuned" if variant == "a1_default" else "a2_tuned"
                reused_any = False
                for k in ks:
                    src_j = out_dir / f"e1_{tuned_var}_{split}_K{k}.json"
                    src_s = out_dir / "surfaces" / f"e1_{tuned_var}_{split}_K{k}_cp.pt"
                    if src_j.exists() and src_s.exists():
                        doc = json.loads(src_j.read_text())
                        doc["variant"] = variant
                        doc["reused_from"] = tuned_var
                        dst_j = out_dir / f"e1_{variant}_{split}_K{k}.json"
                        dst_s = out_dir / "surfaces" / f"e1_{variant}_{split}_K{k}_cp.pt"
                        doc["surfaces_path"] = str(dst_s)
                        dst_j.write_text(json.dumps(doc, indent=2))
                        dst_s.parent.mkdir(parents=True, exist_ok=True)
                        dst_s.write_bytes(src_s.read_bytes())
                        print(f"[{split} | {variant} K={k}] Reused identical {tuned_var} (tuned == Peer A default)", flush=True)
                        reused_any = True
                if reused_any and all((out_dir / f"e1_{variant}_{split}_K{k}.json").exists() for k in ks):
                    return

    draws_by_k, unseen_by_m, frame_src = load_val_locked_frame_pools(split, val_ids, ks)
    lo, hi = parse_slice(args.mirror_slice, len(val_ids))
    slice_ids = val_ids[lo:hi]

    for k in ks:
        sd = out_dir / "shards" / f"{variant}_{split}_K{k}"
        print(
            f"\n=== E1 Val [{split} | {variant} | {fwd_h} K={k} rays={n_rays_opt} lr={lr_v:g} w={w_v:g} | "
            f"slice {lo}:{hi}/{len(val_ids)}] ===",
            flush=True,
        )
        if not args.merge_shards:
            cur_tier = epoch_tiers[0]
            while True:
                recs = run_mirror_shard_tier(
                    mirror_ids=slice_ids, draws_by_m=draws_by_k[str(k)], unseen_by_m=unseen_by_m,
                    manifest=manifest, cache=cache, fwd_h=fwd_h, fwd_cfg=fwd_cfg,
                    n_rays_opt=n_rays_opt, lr=lr_v, w_reg=w_v,
                    target_epochs=cur_tier, shard_dir=sd, device=device,
                    eval_traj_unseen=True, eval_final_unseen=True, tau_cp_m=TAU_CP_M,
                    chunk_mirrors=args.chunk_mirrors,
                )
                # Trigger split-level >10% continuation only when this job owns the full split
                if lo == 0 and hi == len(val_ids):
                    conv_map = {h: [rs["converged_epoch"][0] for rs in recs[h]["draw_resume_states"]] for h in val_ids}
                    nxt = should_continue_epochs(
                        compute_unconverged_mirror_flags(val_ids, conv_map, unit=args.continuation_unit),
                        cur_tier, epoch_tiers=epoch_tiers,
                    )
                    if nxt is not None:
                        print(f"  [Continuation] >10% unconverged at {cur_tier}ep -> continuing to {nxt}ep", flush=True)
                        cur_tier = nxt
                        continue
                break

        if all((sd / f"mirror_{h}.pt").exists() for h in val_ids):
            rep = aggregate_shards_to_report(
                split=split, variant=variant, fwd_h=fwd_h, fwd_cfg=fwd_cfg,
                n_rays_opt=n_rays_opt, lr=lr_v, w_reg=w_v, k_shot=k,
                mirror_ids=val_ids, shard_dir=sd,
                out_json=out_dir / f"e1_{variant}_{split}_K{k}.json",
                out_surf_pt=out_dir / "surfaces" / f"e1_{variant}_{split}_K{k}_cp.pt",
                frame_source=frame_src, config_source=cfg_src,
                continuation_unit=args.continuation_unit,
            )
            nxt_chk = should_continue_epochs(
                [not rep["per_mirror"][h]["converged_all_draws"] for h in val_ids]
                if args.continuation_unit == "mirror_any"
                else [ep is None for h in val_ids for ep in rep["per_mirror"][h]["converged_epochs"]],
                rep["max_epoch_reached"],
                epoch_tiers=epoch_tiers,
            )
            if nxt_chk is not None:
                print(
                    f"  [NOTICE] {split}/{variant}/K={k}: unconverged_frac={rep['unconverged_frac']:.3f} > 0.10 "
                    f"at {rep['max_epoch_reached']}ep -> run continuation with --epoch-tiers {nxt_chk}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
