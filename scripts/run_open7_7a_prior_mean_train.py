"""Open #7 Train-only 7a Prior-Mean baseline (X8): annual receiver intercept losses for LOO Prior-Mean.

STRICT ANTI-LEAKAGE & SPLIT-ISOLATION GUARANTEES:
- Runs independently for each split S in (id_random, near_far, east_west) strictly on its never-Val
  Train pool Train(S) \\ (Val(id_random) U Val(near_far) U Val(east_west)) (126 / 115 / 66 mirrors).
- Hard runtime assertions block ALL 70 unique Val mirrors across the 3 splits, ALL Pilot mirrors,
  and ALL Test mirrors, and verify exact mirror-ID match with 7a_train_losses.json meta.per_split_ids.
- Leave-one-out Prior-Mean z_local is averaged strictly within split S's never-Val Train pool
  (excluding mirror i itself), matching scripts/run_open7_7b_features_train.py lines 235-255 bit-for-bit.
- Exact X3 rendering settings: native convex cylinder 'receiver', patch_center aim point, N_RAYS=100,
  Klein 12d x 1h solar grid (el>=10 deg, T=116), ARTIST Gaussian 2.09 mrad sun, degree-[3,3] cache,
  PYTHONHASHSEED=0, seed=42, aperture sensitivity x1.00 / x0.75 / x1.25.
- Verifies per-mirror eta_ideal parity against results/open7_exploration/7a_train_losses.json.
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
import receiver_loss as rl
import split_loader as sl
from run_gate_b import MANIFEST_PATH, build_split_scenario
from run_open7_7a_train import (
    DEG3_CACHE_PATH,
    GAUSS_H0,
    SPLITS,
    get_never_val_train_pools,
    require_hash_seed,
)

SCALES: tuple[float, ...] = (1.0, 0.75, 1.25)


def compute_loo_prior_mean_cps(
    mirror_ids: list[str],
    hg_names: list[str],
    cache: dict[str, Any],
) -> torch.Tensor:
    """Compute leave-one-out Prior-Mean NURBS control points strictly within split's never-Val pool.

    Matches scripts/run_open7_7b_features_train.py lines 235-253 bit-for-bit.
    """
    n_m = len(mirror_ids)
    assert n_m >= 2, f"Need at least 2 mirrors for LOO Prior-Mean, got {n_m}"
    assert set(mirror_ids) == set(hg_names) and len(hg_names) == n_m, "Scenario mirror set mismatch"

    z_all = torch.stack([cache["mirrors"][h]["z_local"].to(torch.float64) for h in mirror_ids], dim=0)  # [N, 4, 8, 8]
    z_sum = z_all.sum(dim=0, keepdim=True)
    z_loo = ((z_sum - z_all) / float(n_m - 1)).to(torch.float32)  # [N, 4, 8, 8]

    idx_map = {h: i for i, h in enumerate(mirror_ids)}
    pm_cps = []
    for h in hg_names:
        cp = cache["mirrors"][h]["ideal_cp"].clone()
        cp[..., 2] = z_loo[idx_map[h]]
        pm_cps.append(cp)
    return torch.stack(pm_cps, dim=0)  # [N, 4, 8, 8, 3]


def summarize_eta_ideal_parity(
    per_mirror: dict[str, dict[str, Any]],
    ref_per_mirror: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare freshly traced eta_ideal_{w,u} against stored 7a_train_losses.json per mirror."""
    diffs_w: list[tuple[float, str]] = []
    diffs_u: list[tuple[float, str]] = []
    for h, row in per_mirror.items():
        ref = ref_per_mirror[h]
        diffs_w.append((abs(float(row["eta_ideal_w"]) - float(ref["eta_ideal_w"])), h))
        diffs_u.append((abs(float(row["eta_ideal_u"]) - float(ref["eta_ideal_u"])), h))

    arr_w = np.array([d for d, _ in diffs_w], dtype=np.float64)
    arr_u = np.array([d for d, _ in diffs_u], dtype=np.float64)
    max_w, worst_w = max(diffs_w, key=lambda x: x[0])
    max_u, worst_u = max(diffs_u, key=lambda x: x[0])
    return {
        "n_mirrors": len(per_mirror),
        "max_abs_diff_w": round(float(max_w), 6),
        "mean_abs_diff_w": round(float(arr_w.mean()), 6),
        "rmse_w": round(float(np.sqrt(np.mean(arr_w ** 2))), 6),
        "worst_mirror_w": worst_w,
        "max_abs_diff_u": round(float(max_u), 6),
        "mean_abs_diff_u": round(float(arr_u.mean()), 6),
        "rmse_u": round(float(np.sqrt(np.mean(arr_u ** 2))), 6),
        "worst_mirror_u": worst_u,
    }


def run_split_prior_mean(
    split_name: sl.SplitName,
    mirror_ids: list[str],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    ref_by_scale: dict[str, Any],
    grid: dict[str, Any],
    device: torch.device,
    *,
    batch_size: int = 16,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t_split = time.perf_counter()
    sl.assert_no_leakage(split_name, mirror_ids, allowed_roles=("train",), allow_test=False, apply_defl_qc=True)
    tbl = sl.load_split_table(split_name)

    sc = build_split_scenario(mirror_ids, manifest, cache, n_rays=100, device=device, use_fitted=False)
    fm.assert_cache_degrees_match(cache, sc.heliostat_field.heliostat_groups[0].nurbs_degrees)
    hg_names = list(sc.heliostat_field.heliostat_groups[0].names)
    assert set(hg_names) == set(mirror_ids)

    cp_id = torch.stack([cache["mirrors"][h]["ideal_cp"] for h in hg_names], dim=0)
    cp_pm = compute_loo_prior_mean_cps(mirror_ids, hg_names, cache)

    base_h = float(sc.solar_tower.target_areas[1].heights[0].item())
    base_a = float(sc.solar_tower.target_areas[1].opening_angles[0].item())

    by_scale: dict[str, Any] = {}
    parity_by_scale: dict[str, Any] = {}
    for scale in SCALES:
        t0 = time.perf_counter()
        s_key = f"{scale:.2f}"
        rl.set_receiver_aperture_scale(sc, scale, base_height=base_h, base_opening_angle=base_a)
        tr = rl.trace_receiver_grid(
            sc,
            {"ideal": cp_id, "prior_mean": cp_pm},
            grid,
            GAUSS_H0[0],
            GAUSS_H0[1],
            device,
            use_axis_center=False,
            batch_size=batch_size,
            seed=seed,
        )
        el_s = round(time.perf_counter() - t0, 2)
        v = tr["variants"]

        per_m: dict[str, dict[str, Any]] = {}
        for i, h in enumerate(hg_names):
            eta_id_w = float(v["ideal"]["eta_weighted"][i])
            eta_pm_w = float(v["prior_mean"]["eta_weighted"][i])
            eta_id_u = float(v["ideal"]["eta_unweighted"][i])
            eta_pm_u = float(v["prior_mean"]["eta_unweighted"][i])
            pk_id_w = float(v["ideal"]["peak_weighted"][i])
            pk_pm_w = float(v["prior_mean"]["peak_weighted"][i])
            per_m[h] = {
                "r_m": round(float(tbl[h]["r_m"]), 3),
                "east_m": round(float(tbl[h]["east_m"]), 3),
                "north_m": round(float(tbl[h]["north_m"]), 3),
                "eta_ideal_w": round(eta_id_w, 6),
                "eta_pm_w": round(eta_pm_w, 6),
                "dl_pm_w": round(eta_id_w - eta_pm_w, 6),
                "one_minus_eta_pm_w": round(1.0 - eta_pm_w, 6),
                "eta_ideal_u": round(eta_id_u, 6),
                "eta_pm_u": round(eta_pm_u, 6),
                "dl_pm_u": round(eta_id_u - eta_pm_u, 6),
                "one_minus_eta_pm_u": round(1.0 - eta_pm_u, 6),
                "peak_ideal_w": round(pk_id_w, 6),
                "peak_pm_w": round(pk_pm_w, 6),
            }

        parity = summarize_eta_ideal_parity(per_m, ref_by_scale[s_key]["per_mirror"])
        parity_by_scale[s_key] = parity

        dl_arr = np.array([per_m[h]["dl_pm_w"] for h in hg_names], dtype=np.float64)
        om_arr = np.array([per_m[h]["one_minus_eta_pm_w"] for h in hg_names], dtype=np.float64)
        by_scale[s_key] = {
            "elapsed_s": el_s,
            "height_m": round(float(sc.solar_tower.target_areas[1].heights[0].item()), 5),
            "opening_angle_deg": round(float(torch.rad2deg(sc.solar_tower.target_areas[1].opening_angles[0]).item()), 4),
            "radius_m": round(float(sc.solar_tower.target_areas[1].radii[0].item()), 5),
            "mean_dl_pm_w": round(float(dl_arr.mean()), 6),
            "median_dl_pm_w": round(float(np.median(dl_arr)), 6),
            "max_dl_pm_w": round(float(dl_arr.max()), 6),
            "mean_one_minus_eta_pm_w": round(float(om_arr.mean()), 6),
            "median_one_minus_eta_pm_w": round(float(np.median(om_arr)), 6),
            "max_one_minus_eta_pm_w": round(float(om_arr.max()), 6),
            "per_mirror": per_m,
        }
        print(
            f"  [{split_name}] scale={s_key} ({el_s:.1f}s): "
            f"mean_dl_pm_w={dl_arr.mean():.5f}, mean_1-eta_pm_w={om_arr.mean():.5f}, "
            f"eta_ideal_parity max_w={parity['max_abs_diff_w']:.6f} ({parity['worst_mirror_w']})"
        )

    rl.set_receiver_aperture_scale(sc, 1.0, base_height=base_h, base_opening_angle=base_a)
    del sc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    split_out = {
        "split": split_name,
        "n_mirrors": len(hg_names),
        "elapsed_s": round(time.perf_counter() - t_split, 2),
        "by_scale": by_scale,
    }
    return split_out, parity_by_scale


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ref-7a", default="results/open7_exploration/7a_train_losses.json")
    parser.add_argument("--out", default="results/open7_exploration/7a_train_prior_mean_losses.json")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    hash_seed = require_hash_seed()
    device = torch.device(args.device)
    t_start = time.perf_counter()

    union_ids, per_split, all_val = get_never_val_train_pools()
    ref_7a = json.loads(Path(args.ref_7a).read_text())
    ref_per_split = ref_7a["meta"]["per_split_ids"]
    for s in SPLITS:
        assert per_split[s] == ref_per_split[s], f"per_split_ids mismatch for {s} vs {args.ref_7a}"
        assert not (set(per_split[s]) & all_val), f"Val mirror leaked into {s}"
        assert not (set(per_split[s]) & sl.PILOT_MIRRORS), f"Pilot mirror leaked into {s}"
    print(
        f"Verified never-Val Train pools match {args.ref_7a}: "
        f"{ {s: len(per_split[s]) for s in SPLITS} } (blocked {len(all_val)} Val mirrors)"
    )

    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, (3, 3))
    grid = rl.build_solar_grid("12d", dt_hours=1.0, min_elev_deg=10.0)

    splits_out: dict[str, Any] = {}
    parity_out: dict[str, Any] = {}
    for s in SPLITS:
        splits_out[s], parity_out[s] = run_split_prior_mean(
            s,
            per_split[s],
            manifest,
            cache,
            ref_7a["by_scale"],
            grid,
            device,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    all_max_w = max(parity_out[s][f"{sc:.2f}"]["max_abs_diff_w"] for s in SPLITS for sc in SCALES)
    all_max_u = max(parity_out[s][f"{sc:.2f}"]["max_abs_diff_u"] for s in SPLITS for sc in SCALES)
    parity_out["overall_max_abs_diff_w"] = round(float(all_max_w), 6)
    parity_out["overall_max_abs_diff_u"] = round(float(all_max_u), 6)

    out = {
        "meta": {
            "experiment_id": "X8",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "node": os.environ.get("SLURMD_NODENAME", "local"),
            "pythonhashseed": hash_seed,
            "seed": int(args.seed),
            "device": str(device),
            "torch_version": torch.__version__,
            "cache_path": str(DEG3_CACHE_PATH),
            "ref_7a_path": str(args.ref_7a),
            "nurbs_degrees": cache["nurbs_degrees"],
            "n_rays": 100,
            "sun_type": GAUSS_H0[0],
            "sun_params": GAUSS_H0[1],
            "solar_grid": {"mode": "12d", "dt_hours": 1.0, "min_elev_deg": 10.0, "n_times": grid["n_times"]},
            "receiver_target": rl.RECEIVER_KEY,
            "aim_point_mode": "patch_center",
            "scales": list(SCALES),
            "prior_mean_mode": "leave_one_out_within_split_never_val_pool",
            "n_unique_never_val_train": len(union_ids),
            "n_blocked_unique_val": len(all_val),
            "per_split_ids": per_split,
            "eta_ideal_parity_vs_7a": parity_out,
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        },
        "splits": splits_out,
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(
        f"Saved {out_p} (total {out['meta']['total_elapsed_s']:.1f}s, "
        f"overall eta_ideal max_abs_diff w={all_max_w:.6f}, u={all_max_u:.6f})"
    )


if __name__ == "__main__":
    main()
