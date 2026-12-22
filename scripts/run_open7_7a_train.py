"""Open #7 Train-only 7a exploration (X3): compute annual receiver intercept losses on never-Val Train mirrors.

STRICT ANTI-LEAKAGE GUARD:
- Computes losses ONLY on the union of Train(S) \\ (Val(id_random) U Val(near_far) U Val(east_west))
  across the 3 splits (138 unique mirrors).
- Hard runtime assertion verifies ZERO overlap with ANY of the 70 unique Val mirrors across all 3 splits,
  ZERO Pilot mirrors, and ZERO triple-Test mirrors.
- Uses smoke-locked X2 settings: native convex cylinder 'receiver', patch_center aim point,
  N_RAYS=100, Klein 12d x 1h symmetric solar grid (el>=10 deg, T=116), ARTIST Gaussian 2.09 mrad sun,
  degree-[3,3] truth cache.
- Computes scale=1.00 (ideal, truth, tilt_only, detilt_only) plus scale=0.75 and 1.25 (ideal, truth).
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

DEG3_CACHE_PATH = Path("data/clean_pool/nurbs_8x8_deg3_cache.pt")
SPLITS: tuple[sl.SplitName, ...] = ("id_random", "near_far", "east_west")
GAUSS_H0 = ("gaussian", {"sigma_eff_mrad": 2.09})


def require_hash_seed() -> str:
    hs = os.environ.get("PYTHONHASHSEED")
    if hs is None or hs == "random":
        raise RuntimeError("PYTHONHASHSEED must be explicitly fixed (e.g. PYTHONHASHSEED=0).")
    return hs


def get_never_val_train_pools() -> tuple[list[str], dict[str, list[str]], set[str]]:
    """Return (union_138_ids, per_split_never_val_train_ids, all_70_val_ids) with hard leakage guards."""
    all_val: set[str] = set()
    for s in SPLITS:
        all_val |= set(sl.get_split_ids(s, ("val",)))
    assert len(all_val) == 70, f"Expected 70 unique Val mirrors across 3 splits, got {len(all_val)}"

    per_split: dict[str, list[str]] = {}
    union_set: set[str] = set()
    for s in SPLITS:
        t_ids = sl.get_split_ids(s, ("train",))
        nv_ids = sorted(h for h in t_ids if h not in all_val)
        sl.assert_no_leakage(s, nv_ids, allowed_roles=("train",), allow_test=False, apply_defl_qc=True)
        assert not (set(nv_ids) & all_val), f"Val mirror leaked into {s} exploration pool!"
        assert not (set(nv_ids) & sl.PILOT_MIRRORS), f"Pilot mirror leaked into {s} exploration pool!"
        per_split[s] = nv_ids
        union_set |= set(nv_ids)

    union_ids = sorted(union_set)
    assert not (set(union_ids) & all_val), "Val mirror leaked into union exploration pool!"
    assert not (set(union_ids) & sl.PILOT_MIRRORS), "Pilot mirror leaked into union exploration pool!"
    return union_ids, per_split, all_val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="results/open7_exploration/7a_train_losses.json")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    hash_seed = require_hash_seed()
    device = torch.device(args.device)
    t_start = time.perf_counter()

    union_ids, per_split, all_val = get_never_val_train_pools()
    print(f"Never-Val Train exploration pool: union={len(union_ids)}, per_split={{k: len(v) for k, v in per_split.items()}} (blocked {len(all_val)} Val mirrors)")

    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, (3, 3))

    sc = build_split_scenario(union_ids, manifest, cache, n_rays=100, device=device, use_fitted=True)
    fm.assert_cache_degrees_match(cache, sc.heliostat_field.heliostat_groups[0].nurbs_degrees)
    hg_names = list(sc.heliostat_field.heliostat_groups[0].names)
    assert set(hg_names) == set(union_ids)

    cp_id = torch.stack([cache["mirrors"][h]["ideal_cp"] for h in hg_names], dim=0)
    cp_gt = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in hg_names], dim=0)
    cant = torch.stack([cache["mirrors"][h]["canting"] for h in hg_names], dim=0)
    trans = torch.stack([cache["mirrors"][h]["facet_translations"] for h in hg_names], dim=0)
    deg = sc.heliostat_field.heliostat_groups[0].nurbs_degrees
    cp_tilt, cp_detilt = rl.decompose_facet_tilt_and_detilt(cp_gt, cp_id, deg, device)

    # 3D warp stats relative to Ideal (strictly Train mirrors, for diagnostic understanding of 7a)
    m3_full = fm.compute_surface_3d_metrics(cp_id, cp_gt, cant, trans, deg, device)
    m3_tilt = fm.compute_surface_3d_metrics(cp_id, cp_tilt, cant, trans, deg, device)

    grid = rl.build_solar_grid("12d", dt_hours=1.0, min_elev_deg=10.0)
    base_h = float(sc.solar_tower.target_areas[1].heights[0].item())
    base_a = float(sc.solar_tower.target_areas[1].opening_angles[0].item())

    # Mirror metadata from id_random split table (contains all clean-pool mirror positions)
    tbl = sl.load_split_table("id_random")

    scales_out: dict[str, Any] = {}
    for scale in (1.0, 0.75, 1.25):
        t0 = time.perf_counter()
        rl.set_receiver_aperture_scale(sc, scale, base_height=base_h, base_opening_angle=base_a)
        cps = {"ideal": cp_id, "truth": cp_gt}
        if abs(scale - 1.0) < 1e-6:
            cps["tilt_only"] = cp_tilt
            cps["detilt_only"] = cp_detilt
        tr = rl.trace_receiver_grid(
            sc, cps, grid, GAUSS_H0[0], GAUSS_H0[1], device,
            use_axis_center=False, batch_size=args.batch_size, seed=42,
        )
        el_s = round(time.perf_counter() - t0, 2)
        v = tr["variants"]
        per_m: dict[str, dict[str, Any]] = {}
        for i, h in enumerate(hg_names):
            eta_id_w = float(v["ideal"]["eta_weighted"][i])
            eta_gt_w = float(v["truth"]["eta_weighted"][i])
            eta_id_u = float(v["ideal"]["eta_unweighted"][i])
            eta_gt_u = float(v["truth"]["eta_unweighted"][i])
            pk_id_w = float(v["ideal"]["peak_weighted"][i])
            pk_gt_w = float(v["truth"]["peak_weighted"][i])
            row: dict[str, Any] = {
                "r_m": round(float(tbl[h]["r_m"]), 3),
                "east_m": round(float(tbl[h]["east_m"]), 3),
                "north_m": round(float(tbl[h]["north_m"]), 3),
                "eta_ideal_w": round(eta_id_w, 6),
                "eta_truth_w": round(eta_gt_w, 6),
                "dl_truth_w": round(eta_id_w - eta_gt_w, 6),
                "eta_ideal_u": round(eta_id_u, 6),
                "eta_truth_u": round(eta_gt_u, 6),
                "dl_truth_u": round(eta_id_u - eta_gt_u, 6),
                "peak_ideal_w": round(pk_id_w, 6),
                "peak_truth_w": round(pk_gt_w, 6),
                "peak_rel_diff_w": round((pk_gt_w - pk_id_w) / max(pk_id_w, 1e-12), 6),
                "peak_abs_rel_diff_w": round(abs(pk_gt_w - pk_id_w) / max(pk_id_w, 1e-12), 6),
            }
            if abs(scale - 1.0) < 1e-6:
                row["dl_tilt_w"] = round(eta_id_w - float(v["tilt_only"]["eta_weighted"][i]), 6)
                row["dl_detilt_w"] = round(eta_id_w - float(v["detilt_only"]["eta_weighted"][i]), 6)
                row["dl_tilt_u"] = round(eta_id_u - float(v["tilt_only"]["eta_unweighted"][i]), 6)
                row["dl_detilt_u"] = round(eta_id_u - float(v["detilt_only"]["eta_unweighted"][i]), 6)
                row["warp_3d_mrad"] = round(float(m3_full["normal_rmse_mrad"][i]), 5)
                row["warp_detilt_mrad"] = round(float(m3_full["normal_rmse_detilt_mrad"][i]), 5)
                row["warp_tilt_mrad"] = round(float(m3_tilt["normal_rmse_mrad"][i]), 5)
            per_m[h] = row
        dl_arr = np.array([per_m[h]["dl_truth_w"] for h in hg_names], dtype=np.float64)
        scales_out[f"{scale:.2f}"] = {
            "elapsed_s": el_s,
            "height_m": round(float(sc.solar_tower.target_areas[1].heights[0].item()), 5),
            "opening_angle_deg": round(float(torch.rad2deg(sc.solar_tower.target_areas[1].opening_angles[0]).item()), 4),
            "radius_m": round(float(sc.solar_tower.target_areas[1].radii[0].item()), 5),
            "mean_dl_w": round(float(dl_arr.mean()), 6),
            "median_dl_w": round(float(np.median(dl_arr)), 6),
            "p80_dl_w": round(float(np.quantile(dl_arr, 0.80)), 6),
            "max_dl_w": round(float(dl_arr.max()), 6),
            "per_mirror": per_m,
        }
        print(
            f"  scale={scale:.2f} ({el_s:.1f}s): mean_dL={dl_arr.mean():.5f}, "
            f"med={np.median(dl_arr):.5f}, p80={np.quantile(dl_arr, 0.80):.5f}, max={dl_arr.max():.5f}"
        )

    rl.set_receiver_aperture_scale(sc, 1.0, base_height=base_h, base_opening_angle=base_a)
    out = {
        "meta": {
            "pythonhashseed": hash_seed,
            "device": str(device),
            "torch_version": torch.__version__,
            "cache_path": str(DEG3_CACHE_PATH),
            "nurbs_degrees": cache["nurbs_degrees"],
            "n_rays": 100,
            "sun_type": GAUSS_H0[0],
            "sun_params": GAUSS_H0[1],
            "solar_grid": {"mode": "12d", "dt_hours": 1.0, "min_elev_deg": 10.0, "n_times": grid["n_times"]},
            "seed": 42,
            "n_unique_never_val_train": len(union_ids),
            "n_blocked_unique_val": len(all_val),
            "per_split_ids": per_split,
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        },
        "by_scale": scales_out,
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} (total {out['meta']['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
