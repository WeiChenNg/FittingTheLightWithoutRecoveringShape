"""Open #7 Step 1 (7a Smoke Test): aim point, ray-count convergence, solar grid, sunshape, & aperture scaling.

STRICTLY PURE-TRAIN ONLY:
- Uses 12 stratified pure-Train mirrors (never Val, Test, or Pilot in ANY of the 3 main splits),
  spanning 25.3 m to 257.3 m and East/West azimuths.
- Saves complete raw outputs to results/open7_exploration/7a_smoke.json so every decision for
  docs/SCREENING_PREREG_DRAFT.md §2, §3, §12 is auditable.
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
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward_models as fm
import receiver_loss as rl
from run_gate_b import MANIFEST_PATH, build_split_scenario

DEG3_CACHE_PATH = Path("data/clean_pool/nurbs_8x8_deg3_cache.pt")
SMOKE_MIRRORS_12 = (
    "AA36", "AE36", "AF31", "AE44", "AC24", "AK34",
    "AK30", "AK27", "AK23", "AO27", "AP47", "BD73",
)
GAUSS_H0 = ("gaussian", {"sigma_eff_mrad": 2.09})


def require_hash_seed() -> str:
    hs = os.environ.get("PYTHONHASHSEED")
    if hs is None or hs == "random":
        raise RuntimeError("PYTHONHASHSEED must be explicitly fixed (e.g. PYTHONHASHSEED=0).")
    return hs


def _dl_stats(ref: np.ndarray, cur: np.ndarray) -> dict[str, float]:
    diff = np.abs(cur - ref)
    rho = float(stats.spearmanr(ref, cur).statistic) if np.std(ref) > 1e-12 and np.std(cur) > 1e-12 else float("nan")
    return {
        "max_abs_diff": round(float(diff.max()), 6),
        "mean_abs_diff": round(float(diff.mean()), 6),
        "rmse_diff": round(float(np.sqrt((diff ** 2).mean())), 6),
        "spearman_r": round(rho, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="results/open7_exploration/7a_smoke.json")
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()

    hash_seed = require_hash_seed()
    device = torch.device(args.device)
    t_start = time.perf_counter()

    m_ids = list(SMOKE_MIRRORS_12)
    m_meta = rl.assert_pure_train_mirrors(m_ids)
    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, (3, 3))

    # Build one reusable scenario at n_rays=100; rebuild only when n_rays changes
    def make_sc(n_rays: int) -> Any:
        sc = build_split_scenario(m_ids, manifest, cache, n_rays=n_rays, device=device, use_fitted=True)
        fm.assert_cache_degrees_match(cache, sc.heliostat_field.heliostat_groups[0].nurbs_degrees)
        return sc

    sc100 = make_sc(100)
    hg_names = list(sc100.heliostat_field.heliostat_groups[0].names)
    cp_id = torch.stack([cache["mirrors"][h]["ideal_cp"] for h in hg_names], dim=0)
    cp_gt = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in hg_names], dim=0)
    cp_tilt, cp_detilt = rl.decompose_facet_tilt_and_detilt(
        cp_gt, cp_id, sc100.heliostat_field.heliostat_groups[0].nurbs_degrees, device
    )

    out: dict[str, Any] = {
        "meta": {
            "pythonhashseed": hash_seed,
            "device": str(device),
            "torch_version": torch.__version__,
            "cache_path": str(DEG3_CACHE_PATH),
            "nurbs_degrees": cache["nurbs_degrees"],
            "mirror_ids": hg_names,
            "mirror_meta": m_meta,
            "receiver_geometry": {
                "radius_m": round(float(sc100.solar_tower.target_areas[1].radii[0].item()), 6),
                "height_m": round(float(sc100.solar_tower.target_areas[1].heights[0].item()), 6),
                "opening_angle_deg": round(float(torch.rad2deg(sc100.solar_tower.target_areas[1].opening_angles[0]).item()), 6),
                "patch_center_enu": [round(x, 6) for x in rl.get_receiver_aim_point(sc100, use_axis_center=False).cpu().tolist()],
                "axis_center_enu": [round(x, 6) for x in rl.get_receiver_aim_point(sc100, use_axis_center=True).cpu().tolist()],
            },
        }
    }

    # --- 1. Aim-point check: patch center vs cylinder axis center ---
    print("[1/5] Aim-point verification (patch_center vs axis_center)...")
    g_12x2 = rl.build_solar_grid("12d", dt_hours=2.0, min_elev_deg=10.0)
    aim_res: dict[str, Any] = {"grid": {"mode": "12d", "dt_hours": 2.0, "n_times": g_12x2["n_times"]}, "n_rays": 100}
    for label, use_axis in (("patch_center", False), ("axis_center", True)):
        t0 = time.perf_counter()
        tr = rl.trace_receiver_grid(
            sc100, {"ideal": cp_id, "truth": cp_gt}, g_12x2, GAUSS_H0[0], GAUSS_H0[1], device,
            use_axis_center=use_axis, batch_size=args.batch_size, seed=42, track_centroids=True,
        )
        eta_id = tr["variants"]["ideal"]["eta_weighted"]
        eta_gt = tr["variants"]["truth"]["eta_weighted"]
        dl = eta_id - eta_gt
        aim_res[label] = {
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "per_mirror": {
                h: {
                    "r_m": m_meta[h]["r_m"],
                    "eta_ideal": round(float(eta_id[i]), 6),
                    "eta_truth": round(float(eta_gt[i]), 6),
                    "delta_L_int": round(float(dl[i]), 6),
                    "ideal_centroid_e": round(float(tr["variants"]["ideal"]["centroid_e_mean"][i]), 5),
                    "ideal_centroid_u": round(float(tr["variants"]["ideal"]["centroid_u_mean"][i]), 5),
                }
                for i, h in enumerate(hg_names)
            },
            "mean_eta_ideal": round(float(eta_id.mean()), 6),
            "mean_eta_truth": round(float(eta_gt.mean()), 6),
            "mean_delta_L_int": round(float(dl.mean()), 6),
            "mean_abs_centroid_e_err": round(float(np.abs(tr["variants"]["ideal"]["centroid_e_mean"] - 0.5).mean()), 5),
            "mean_abs_centroid_u_err": round(float(np.abs(tr["variants"]["ideal"]["centroid_u_mean"] - 0.5).mean()), 5),
        }
        print(
            f"  {label}: eta_ideal={aim_res[label]['mean_eta_ideal']:.4f}, "
            f"dL={aim_res[label]['mean_delta_L_int']:.4f}, "
            f"centroid_err=({aim_res[label]['mean_abs_centroid_e_err']:.4f}, {aim_res[label]['mean_abs_centroid_u_err']:.4f})"
        )
    out["aim_point_check"] = aim_res

    # --- 2. Ray-count convergence across {20, 50, 100, 200, 500} x 3 seeds ---
    print("[2/5] Ray-count convergence (20, 50, 100, 200, 500 x 3 seeds)...")
    ray_levels = [20, 50, 100, 200, 500]
    seeds = [42, 1042, 2042]
    ray_raw: dict[int, dict[str, Any]] = {}
    for nr in ray_levels:
        sc_r = sc100 if nr == 100 else make_sc(nr)
        dl_seeds = []
        eta_id_seeds = []
        t0 = time.perf_counter()
        for sd in seeds:
            tr = rl.trace_receiver_grid(
                sc_r, {"ideal": cp_id, "truth": cp_gt}, g_12x2, GAUSS_H0[0], GAUSS_H0[1], device,
                use_axis_center=False, batch_size=min(args.batch_size, 6 if nr >= 500 else 12), seed=sd,
            )
            eta_id_seeds.append(tr["variants"]["ideal"]["eta_weighted"])
            dl_seeds.append(tr["variants"]["ideal"]["eta_weighted"] - tr["variants"]["truth"]["eta_weighted"])
        elapsed = time.perf_counter() - t0
        dl_arr = np.stack(dl_seeds, axis=0)      # [3, M]
        eta_arr = np.stack(eta_id_seeds, axis=0) # [3, M]
        ray_raw[nr] = {
            "dl_arr": dl_arr,
            "eta_arr": eta_arr,
            "elapsed_s_per_seed": round(elapsed / len(seeds), 2),
        }
        print(
            f"  N_RAYS={nr:3d}: {elapsed/len(seeds):.2f}s/seed, "
            f"max_seed_sd(dL)={dl_arr.std(axis=0, ddof=1).max():.6f}, "
            f"max_seed_sd(eta_id)={eta_arr.std(axis=0, ddof=1).max():.6f}"
        )
        if sc_r is not sc100:
            del sc_r
            if device.type == "cuda":
                torch.cuda.empty_cache()

    ref_dl = ray_raw[500]["dl_arr"].mean(axis=0)
    ref_eta = ray_raw[500]["eta_arr"].mean(axis=0)
    ray_res: dict[str, Any] = {"grid": {"mode": "12d", "dt_hours": 2.0, "n_times": g_12x2["n_times"]}, "seeds": seeds, "by_n_rays": {}}
    for nr in ray_levels:
        dl_arr = ray_raw[nr]["dl_arr"]
        eta_arr = ray_raw[nr]["eta_arr"]
        ray_res["by_n_rays"][str(nr)] = {
            "elapsed_s_per_seed": ray_raw[nr]["elapsed_s_per_seed"],
            "dl_seed0_vs_500mean": _dl_stats(ref_dl, dl_arr[0]),
            "dl_mean_vs_500mean": _dl_stats(ref_dl, dl_arr.mean(axis=0)),
            "eta_ideal_seed0_vs_500mean": _dl_stats(ref_eta, eta_arr[0]),
            "dl_cross_seed_sd_max": round(float(dl_arr.std(axis=0, ddof=1).max()), 6),
            "dl_cross_seed_sd_mean": round(float(dl_arr.std(axis=0, ddof=1).mean()), 6),
            "per_mirror_dl_seed0": {h: round(float(dl_arr[0, i]), 6) for i, h in enumerate(hg_names)},
        }
    out["ray_convergence"] = ray_res

    # --- 3. Solar time grid convergence ---
    print("[3/5] Solar time grid convergence (4d/12d/24d x 2h/1h/0.5h at N_RAYS=100)...")
    grid_specs = [
        ("4d_2h", "4d", 2.0),
        ("4d_1h", "4d", 1.0),
        ("12d_2h", "12d", 2.0),
        ("12d_1h", "12d", 1.0),
        ("12d_0.5h", "12d", 0.5),
        ("24d_0.5h", "24d", 0.5),
    ]
    grid_raw: dict[str, dict[str, Any]] = {}
    for gname, gmode, gdt in grid_specs:
        g = rl.build_solar_grid(gmode, dt_hours=gdt, min_elev_deg=10.0)
        t0 = time.perf_counter()
        tr = rl.trace_receiver_grid(
            sc100, {"ideal": cp_id, "truth": cp_gt}, g, GAUSS_H0[0], GAUSS_H0[1], device,
            use_axis_center=False, batch_size=args.batch_size, seed=42,
        )
        el_s = time.perf_counter() - t0
        dl_w = tr["variants"]["ideal"]["eta_weighted"] - tr["variants"]["truth"]["eta_weighted"]
        dl_u = tr["variants"]["ideal"]["eta_unweighted"] - tr["variants"]["truth"]["eta_unweighted"]
        grid_raw[gname] = {
            "mode": gmode,
            "dt_hours": gdt,
            "n_times": g["n_times"],
            "elapsed_s": round(el_s, 2),
            "dl_w": dl_w,
            "dl_u": dl_u,
            "eta_id_w": tr["variants"]["ideal"]["eta_weighted"],
        }
        print(f"  {gname:8s} (T={g['n_times']:3d}): {el_s:.2f}s, mean_dL_w={dl_w.mean():.5f}, mean_dL_u={dl_u.mean():.5f}")

    ref_grid = grid_raw["24d_0.5h"]["dl_w"]
    grid_res: dict[str, Any] = {"n_rays": 100, "reference": "24d_0.5h", "by_grid": {}}
    for gname, row in grid_raw.items():
        grid_res["by_grid"][gname] = {
            "mode": row["mode"],
            "dt_hours": row["dt_hours"],
            "n_times": row["n_times"],
            "elapsed_s": row["elapsed_s"],
            "vs_ref_weighted": _dl_stats(ref_grid, row["dl_w"]),
            "weighted_vs_unweighted": _dl_stats(row["dl_w"], row["dl_u"]),
            "mean_eta_ideal_w": round(float(row["eta_id_w"].mean()), 6),
            "mean_dl_w": round(float(row["dl_w"].mean()), 6),
            "per_mirror_dl_w": {h: round(float(row["dl_w"][i]), 6) for i, h in enumerate(hg_names)},
        }
    out["solar_grid_convergence"] = grid_res

    # --- 4. Pure-physics sunshape comparison on 12d_1h, N_RAYS=100 ---
    print("[4/5] Pure-physics sunshape check (Gaussian 2.09 vs Buie CSR=0.02/0.05)...")
    g_12x1 = rl.build_solar_grid("12d", dt_hours=1.0, min_elev_deg=10.0)
    sun_models = [
        ("gaussian_2.09", "gaussian", {"sigma_eff_mrad": 2.09}),
        ("buie_csr0.02_s0", "buie", {"csr": 0.02, "sigma_slope_mrad": 0.0}),
        ("buie_csr0.05_s0", "buie", {"csr": 0.05, "sigma_slope_mrad": 0.0}),
    ]
    sun_raw: dict[str, np.ndarray] = {}
    sun_res: dict[str, Any] = {"grid": "12d_1h", "n_rays": 100, "by_sunshape": {}}
    for sname, stype, sparams in sun_models:
        t0 = time.perf_counter()
        tr = rl.trace_receiver_grid(
            sc100, {"ideal": cp_id, "truth": cp_gt}, g_12x1, stype, sparams, device,
            use_axis_center=False, batch_size=args.batch_size, seed=42,
        )
        dl_w = tr["variants"]["ideal"]["eta_weighted"] - tr["variants"]["truth"]["eta_weighted"]
        sun_raw[sname] = dl_w
        sun_res["by_sunshape"][sname] = {
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "mean_eta_ideal": round(float(tr["variants"]["ideal"]["eta_weighted"].mean()), 6),
            "mean_eta_truth": round(float(tr["variants"]["truth"]["eta_weighted"].mean()), 6),
            "mean_dl": round(float(dl_w.mean()), 6),
            "per_mirror_dl": {h: round(float(dl_w[i]), 6) for i, h in enumerate(hg_names)},
        }
        print(f"  {sname:16s}: eta_id={sun_res['by_sunshape'][sname]['mean_eta_ideal']:.4f}, mean_dL={dl_w.mean():.5f}")
    for sname in ("buie_csr0.02_s0", "buie_csr0.05_s0"):
        sun_res["by_sunshape"][sname]["vs_gaussian_2.09"] = _dl_stats(sun_raw["gaussian_2.09"], sun_raw[sname])
    out["sunshape_sensitivity"] = sun_res

    # --- 5. Aperture scaling {0.75, 1.0, 1.25} & tilt/detilt decomposition preview ---
    print("[5/5] Aperture scaling (0.75/1.0/1.25) & tilt/detilt decomposition preview...")
    base_h = float(sc100.solar_tower.target_areas[1].heights[0].item())
    base_a = float(sc100.solar_tower.target_areas[1].opening_angles[0].item())
    scale_res: dict[str, Any] = {"grid": "12d_1h", "n_rays": 100, "by_scale": {}}
    for scale in (0.75, 1.0, 1.25):
        rl.set_receiver_aperture_scale(sc100, scale, base_height=base_h, base_opening_angle=base_a)
        cps = {"ideal": cp_id, "truth": cp_gt}
        if abs(scale - 1.0) < 1e-6:
            cps["tilt_only"] = cp_tilt
            cps["detilt_only"] = cp_detilt
        tr = rl.trace_receiver_grid(
            sc100, cps, g_12x1, GAUSS_H0[0], GAUSS_H0[1], device,
            use_axis_center=False, batch_size=args.batch_size, seed=42,
        )
        eta_id = tr["variants"]["ideal"]["eta_weighted"]
        eta_gt = tr["variants"]["truth"]["eta_weighted"]
        dl_gt = eta_id - eta_gt
        entry: dict[str, Any] = {
            "height_m": round(float(sc100.solar_tower.target_areas[1].heights[0].item()), 5),
            "opening_angle_deg": round(float(torch.rad2deg(sc100.solar_tower.target_areas[1].opening_angles[0]).item()), 4),
            "radius_m": round(float(sc100.solar_tower.target_areas[1].radii[0].item()), 5),
            "mean_eta_ideal": round(float(eta_id.mean()), 6),
            "mean_eta_truth": round(float(eta_gt.mean()), 6),
            "mean_dl": round(float(dl_gt.mean()), 6),
            "per_mirror": {
                h: {
                    "r_m": m_meta[h]["r_m"],
                    "eta_ideal": round(float(eta_id[i]), 6),
                    "eta_truth": round(float(eta_gt[i]), 6),
                    "dl_truth": round(float(dl_gt[i]), 6),
                }
                for i, h in enumerate(hg_names)
            },
        }
        if abs(scale - 1.0) < 1e-6:
            dl_tilt = eta_id - tr["variants"]["tilt_only"]["eta_weighted"]
            dl_detilt = eta_id - tr["variants"]["detilt_only"]["eta_weighted"]
            pk_id = tr["variants"]["ideal"]["peak_weighted"]
            pk_gt = tr["variants"]["truth"]["peak_weighted"]
            for i, h in enumerate(hg_names):
                entry["per_mirror"][h]["dl_tilt"] = round(float(dl_tilt[i]), 6)
                entry["per_mirror"][h]["dl_detilt"] = round(float(dl_detilt[i]), 6)
                entry["per_mirror"][h]["peak_rel_diff"] = round(float((pk_gt[i] - pk_id[i]) / max(pk_id[i], 1e-12)), 6)
            entry["mean_dl_tilt"] = round(float(dl_tilt.mean()), 6)
            entry["mean_dl_detilt"] = round(float(dl_detilt.mean()), 6)
        scale_res["by_scale"][f"{scale:.2f}"] = entry
        print(f"  scale={scale:.2f}: eta_id={eta_id.mean():.4f}, eta_gt={eta_gt.mean():.4f}, mean_dL={dl_gt.mean():.5f}")

    # Restore scale=1.0
    rl.set_receiver_aperture_scale(sc100, 1.0, base_height=base_h, base_opening_angle=base_a)
    out["aperture_and_decomp"] = scale_res
    out["meta"]["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} (total {out['meta']['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
