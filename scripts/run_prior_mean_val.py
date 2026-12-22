"""Prior-Mean Mirror zero-image baseline across all 3 independent splits (LEDGER Settled #9, v6.3).

For each split (id_random, near_far, east_west) independently:
- Computes the mean 8x8 local NURBS z_local control grid over THAT split's QC-passed Train mirrors only.
- Evaluates that fixed zero-image Prior-Mean surface on THAT split's Val mirrors using THAT split's
  locked Gate B forward model (H5 / H6 / H4) on PAINT official balanced (primary), azimuth, and
  high_variance unseen-angle test pools.
- Computes exact float64 atan2 3D normal RMSE, NURBS z MAE, and unseen-angle flux metrics.
- Runs per-mirror paired Wilcoxon tests against Ideal Mirror (required), DeflRef, and Gate A Pure ARTIST.
- Verifies strict parity against Gate A's Ideal Mirror baseline and saves results/prior_mean_val.json.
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
from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import create_nurbs_evaluation_grid
from run_gate_a import (
    MANIFEST_PATH,
    N_RAYS_EVAL,
    NURBS_CACHE_PATH,
    compare_vs_ideal_by_bin,
    compute_normal_and_z_errors,
    summarize_by_bin,
)
from run_gate_b import build_split_scenario, load_mirror_cal_batch, trace_one_mirror_in_group

SPLITS: tuple[sl.SplitName, ...] = ("id_random", "near_far", "east_west")
PAINT_SPLITS: tuple[str, ...] = ("balanced", "azimuth", "high_variance")


def compute_split_prior_mean_z(
    split_name: sl.SplitName,
    cache: dict[str, Any],
) -> tuple[list[str], torch.Tensor]:
    """Compute [4, 8, 8] float32 mean z_local strictly from QC-passed Train mirrors of split_name."""
    train_ids = sl.get_split_ids(split_name, ("train",))
    sl.assert_no_leakage(split_name, train_ids, allowed_roles=("train",))
    z_stack = torch.stack(
        [cache["mirrors"][hid]["z_local"].to(torch.float64) for hid in train_ids],
        dim=0,
    )
    assert z_stack.shape == (len(train_ids), 4, 8, 8), f"Unexpected z_local shape: {tuple(z_stack.shape)}"
    z_mean = z_stack.mean(dim=0).to(torch.float32)
    assert torch.isfinite(z_mean).all(), f"Non-finite prior mean z_local in {split_name}"
    return train_ids, z_mean


def build_prior_mean_control_points(
    val_ids: list[str],
    z_mean: torch.Tensor,
    cache: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    """Replace each Val mirror's local z with z_mean while keeping its own ideal (x, y) grid."""
    cps = []
    for hid in val_ids:
        cp = cache["mirrors"][hid]["ideal_cp"].clone()
        cp[..., 2] = z_mean
        cps.append(cp)
    return torch.stack(cps, dim=0).to(device)


def load_unseen_frames_for_paint_split(
    val_ids: list[str],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    sc_eval: Any,
    paint_split_type: str,
    device: torch.device,
) -> dict[str, dict[str, torch.Tensor]]:
    """Exact unseen-angle PAINT test pool matching scripts/run_gate_a.py::prepare_paint_split_tensors."""
    unseen_cal: dict[str, dict[str, torch.Tensor]] = {}
    for hid in val_ids:
        hinfo = manifest["heliostats"][hid]
        best_dt = cache["mirrors"][hid]["best_defl_datetime"]
        sp = sl.build_paint_official_frame_splits(
            hid, hinfo["calibrations"], best_dt, split_type=paint_split_type, window_days=180.0
        )
        te_frames = sorted(sp["test"], key=lambda c: (float(c["sun_azimuth"]), float(c["sun_elevation"]), str(c["id"])))
        if len(te_frames) > 24:
            idxs = [round(i * (len(te_frames) - 1) / 23) for i in range(24)]
            te_frames = [te_frames[i] for i in idxs]
        unseen_cal[hid] = load_mirror_cal_batch(hid, te_frames, sc_eval, device)
    return unseen_cal


def eval_fixed_surface(
    ctrl_1: torch.Tensor,
    val_ids: list[str],
    sc_eval: Any,
    unseen_map: dict[str, dict[str, torch.Tensor]],
    rmse_arr: np.ndarray,
    zmae_arr: np.ndarray,
    winner_h: str,
    winner_cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    # Common Random Numbers across fixed surfaces (Ideal / DeflRef / Prior-Mean) to eliminate MC ray jitter in paired tests
    torch.manual_seed(fm.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fm.SEED)
    hg_ev = sc_eval.heliostat_field.heliostat_groups[0]
    eval_pts_1 = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(len(val_ids), hg_ev.number_of_facets_per_heliostat, -1, -1)
    )
    out_pm: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        pts, nrms = NURBSSurfaces(hg_ev.nurbs_degrees, ctrl_1, device=device).calculate_surface_points_and_normals(
            eval_pts_1, canting=hg_ev.canting, facet_translations=hg_ev.facet_translations, device=device
        )
        hg_ev.surface_points = pts.reshape(len(val_ids), -1, 4)
        hg_ev.surface_normals = nrms.reshape(len(val_ids), -1, 4)
        for vi, hid in enumerate(val_ids):
            cd = unseen_map[hid]
            raw = trace_one_mirror_in_group(
                sc_eval, vi, len(val_ids), cd, winner_cfg["sun_type"], winner_cfg["sun_params"], device
            )
            pred = fm.apply_post_optics(raw, winner_h, winner_cfg["post_params"])
            m = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred, cd["gt"].to(device)))
            m["normal_rmse_mrad"] = float(rmse_arr[vi])
            m["z_mae_mm"] = float(zmae_arr[vi])
            out_pm[hid] = m
    return out_pm


def evaluate_split(
    split_name: sl.SplitName,
    manifest: dict[str, Any],
    cache: dict[str, Any],
    device: torch.device,
    forward_override: str = "none",
    paint_splits: tuple[str, ...] = PAINT_SPLITS,
    max_mirrors: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(fm.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fm.SEED)
    np.random.seed(fm.SEED)

    gb_path = Path(f"results/gate_b_{split_name}.json")
    ga_path = Path(f"results/gate_a_{split_name}.json")
    gb = json.loads(gb_path.read_text())
    assert gb["split"] == split_name, f"CROSS-SPLIT LEAKAGE BLOCKED: {gb_path} is for {gb['split']!r}"
    if forward_override == "H6":
        use_h6_file = gb["selected_hypothesis"] != "H6"
        src_path = Path(f"results/open4_pca_langevin_{split_name}{'_H6' if use_h6_file else ''}.json")
        src = json.loads(src_path.read_text())
        assert src["split"] == split_name, f"CROSS-SPLIT LEAKAGE BLOCKED: {src_path} is for {src['split']!r}"
        winner_h = src["forward_hypothesis"]
        winner_cfg = src["forward_config"]
        assert winner_h == "H6", (winner_h, src_path)
        gb_h6 = gb["selected_config"] if not use_h6_file else gb["candidates"]["H6"]
        assert winner_cfg == gb_h6, f"H6 config mismatch between {src_path} and {gb_path}"
        fwd_source = str(src_path)
    else:
        winner_h = gb["selected_hypothesis"]
        winner_cfg = gb["selected_config"]
        fwd_source = str(gb_path)

    train_ids, z_mean = compute_split_prior_mean_z(split_name, cache)
    val_ids = sl.get_split_ids(split_name, ("val",))
    sl.assert_no_leakage(split_name, val_ids, allowed_roles=("val",))
    assert not (set(train_ids) & set(val_ids)), f"Train/Val overlap in {split_name}"
    if max_mirrors is not None:
        val_ids = val_ids[:max_mirrors]
    split_table = sl.load_split_table(split_name)

    print(
        f"\n=== Prior-Mean Mirror [{split_name}] on {device}: "
        f"Train={len(train_ids)}, Val={len(val_ids)}, Fwd={winner_h} ({fwd_source}) ===",
        flush=True,
    )

    sc_eval = build_split_scenario(val_ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=False)
    hg_ev = sc_eval.heliostat_field.heliostat_groups[0]
    assert list(hg_ev.names) == val_ids, "Eval Scenario ordering mismatch"

    ideal_ctrl = torch.stack([cache["mirrors"][hid]["ideal_cp"] for hid in val_ids], dim=0).to(device)
    defl_ctrl = torch.stack([cache["mirrors"][hid]["fitted_cp"] for hid in val_ids], dim=0).to(device)
    prior_ctrl = build_prior_mean_control_points(val_ids, z_mean, cache, device)

    ideal_rmse, ideal_zmae = compute_normal_and_z_errors(
        ideal_ctrl, defl_ctrl, hg_ev.canting, hg_ev.facet_translations, hg_ev.nurbs_degrees, device
    )
    prior_rmse, prior_zmae = compute_normal_and_z_errors(
        prior_ctrl, defl_ctrl, hg_ev.canting, hg_ev.facet_translations, hg_ev.nurbs_degrees, device
    )

    paint_results: dict[str, Any] = {}
    for paint_st in paint_splits:
        unseen_map = load_unseen_frames_for_paint_split(val_ids, manifest, cache, sc_eval, paint_st, device)
        pm_prior = eval_fixed_surface(
            prior_ctrl, val_ids, sc_eval, unseen_map, prior_rmse, prior_zmae, winner_h, winner_cfg, device
        )
        pm_ideal = eval_fixed_surface(
            ideal_ctrl, val_ids, sc_eval, unseen_map, ideal_rmse, ideal_zmae, winner_h, winner_cfg, device
        )
        pm_defl = eval_fixed_surface(
            defl_ctrl, val_ids, sc_eval, unseen_map, np.zeros(len(val_ids)), np.zeros(len(val_ids)),
            winner_h, winner_cfg, device,
        )
        sum_prior = summarize_by_bin(pm_prior, val_ids, split_table)
        sum_ideal = summarize_by_bin(pm_ideal, val_ids, split_table)
        sum_defl = summarize_by_bin(pm_defl, val_ids, split_table)
        wilc_vs_ideal = compare_vs_ideal_by_bin(pm_prior, pm_ideal, val_ids, split_table)
        wilc_vs_defl = compare_vs_ideal_by_bin(pm_prior, pm_defl, val_ids, split_table)

        paint_results[paint_st] = {
            "prior_mean": {"summary_by_bin": sum_prior, "per_mirror": pm_prior},
            "ideal": {"summary_by_bin": sum_ideal, "per_mirror": pm_ideal},
            "defl_ref": {"summary_by_bin": sum_defl, "per_mirror": pm_defl},
            "wilcoxon_prior_mean_vs_ideal": wilc_vs_ideal,
            "wilcoxon_prior_mean_vs_defl_ref": wilc_vs_defl,
        }
        print(
            f"  [{paint_st:13s}] PriorMean: 3D={sum_prior['all']['normal_rmse_mrad_mean']:.4f} mrad "
            f"(vs Ideal {sum_ideal['all']['normal_rmse_mrad_mean']:.4f}, "
            f"wins={wilc_vs_ideal['all']['normal_rmse_mrad']['n_a_better']}/{len(val_ids)}, "
            f"p={wilc_vs_ideal['all']['normal_rmse_mrad']['p_two_sided']:.4g}) | "
            f"KL={sum_prior['all']['kl_mean']:.5f} (vs Ideal {sum_ideal['all']['kl_mean']:.5f}, "
            f"p={wilc_vs_ideal['all']['kl']['p_two_sided']:.4g}) | "
            f"Acc={sum_prior['all']['flux_acc_mean']:.2f}% | "
            f"Top1={sum_prior['all']['top1_err_median']:.2f}% | "
            f"A50={sum_prior['all']['a50_err_median']:.2f}%",
            flush=True,
        )

    # Parity check vs Gate A Ideal & comparison vs Gate A Pure ARTIST (Val-3D and KL-sel) on balanced
    parity_check: dict[str, Any] = {}
    vs_pure_artist: dict[str, Any] = {}
    same_fwd_as_gate_a = winner_h == gb["selected_hypothesis"]
    if ga_path.exists() and "balanced" in paint_results and max_mirrors is None:
        ga = json.loads(ga_path.read_text())
        assert ga["split"] == split_name
        ga_ideal_pm = ga["baselines_balanced"]["ideal"]["per_mirror"]
        bal_ideal_pm = paint_results["balanced"]["ideal"]["per_mirror"]
        bal_prior_pm = paint_results["balanced"]["prior_mean"]["per_mirror"]
        max_3d_diff = max(abs(bal_ideal_pm[h]["normal_rmse_mrad"] - ga_ideal_pm[h]["normal_rmse_mrad"]) for h in val_ids)
        assert max_3d_diff < 1e-4, f"3D parity mismatch vs Gate A: {max_3d_diff}"
        if same_fwd_as_gate_a:
            max_kl_diff = max(abs(bal_ideal_pm[h]["kl"] - ga_ideal_pm[h]["kl"]) for h in val_ids)
            mean_kl_diff = abs(
                float(np.mean([bal_ideal_pm[h]["kl"] for h in val_ids]))
                - float(np.mean([ga_ideal_pm[h]["kl"] for h in val_ids]))
            )
            parity_check = {
                "gate_a_source": str(ga_path),
                "max_abs_ideal_3d_diff_mrad": round(float(max_3d_diff), 8),
                "mean_abs_ideal_kl_diff": round(float(mean_kl_diff), 8),
                "max_abs_ideal_kl_diff": round(float(max_kl_diff), 8),
            }
            assert mean_kl_diff < 1e-3, f"Mean KL parity mismatch vs Gate A: {mean_kl_diff}"
            for k_key in ("K1", "K2"):
                vs_pure_artist[k_key] = {}
                for sel_key, label in (
                    ("oracle_best_3d_reference", "val3d_selected"),
                    ("selected_by_val_unseen_kl", "kl_selected"),
                ):
                    cid = ga["selected_configs_balanced"][k_key][sel_key]["config_id"]
                    pa_pm = ga["grid_results_balanced"][k_key][cid]["per_mirror"]
                    vs_pure_artist[k_key][label] = {
                        "config_id": cid,
                        "wilcoxon_prior_mean_vs_pure_artist": compare_vs_ideal_by_bin(
                            bal_prior_pm, pa_pm, val_ids, split_table
                        ),
                    }
        else:
            parity_check = {
                "gate_a_source": str(ga_path),
                "max_abs_ideal_3d_diff_mrad": round(float(max_3d_diff), 8),
                "kl_vs_gate_a_skipped_reason": f"forward_override={winner_h} != gate_b={gb['selected_hypothesis']}",
            }
            h6_base_path = Path(f"results/h6_baselines_{split_name}.json")
            if winner_h == "H6" and h6_base_path.exists():
                hb = json.loads(h6_base_path.read_text())
                assert hb["split"] == split_name
                hb_pm = hb["baselines_balanced"]["prior_mean"]["per_mirror"]
                mean_pm_kl_diff = abs(
                    float(np.mean([bal_prior_pm[h]["kl"] for h in val_ids]))
                    - float(np.mean([hb_pm[h]["kl"] for h in val_ids]))
                )
                parity_check["h6_baselines_source"] = str(h6_base_path)
                parity_check["mean_abs_prior_mean_kl_diff_vs_h6_baselines"] = round(float(mean_pm_kl_diff), 8)
                assert mean_pm_kl_diff < 1e-3, f"H6 Prior-Mean KL mismatch vs {h6_base_path}: {mean_pm_kl_diff}"

    # Self-check vs original results/prior_mean_val.json (3D exact parity + near_far H6 KL parity)
    orig_pm_path = Path("results/prior_mean_val.json")
    if forward_override == "H6" and orig_pm_path.exists() and "balanced" in paint_results:
        orig_sp = json.loads(orig_pm_path.read_text())["splits"][split_name]
        orig_pm = orig_sp["balanced"]["prior_mean"]["per_mirror"]
        cur_pm = paint_results["balanced"]["prior_mean"]["per_mirror"]
        max_pm_3d_diff = max(abs(cur_pm[h]["normal_rmse_mrad"] - orig_pm[h]["normal_rmse_mrad"]) for h in val_ids)
        parity_check["max_abs_prior_mean_3d_diff_vs_orig_mrad"] = round(float(max_pm_3d_diff), 8)
        assert max_pm_3d_diff < 1e-4, f"Prior-Mean 3D mismatch vs {orig_pm_path}: {max_pm_3d_diff}"
        if orig_sp["locked_forward_hypothesis"] == "H6":
            mean_orig_kl_diff = abs(
                float(np.mean([cur_pm[h]["kl"] for h in val_ids]))
                - float(np.mean([orig_pm[h]["kl"] for h in val_ids]))
            )
            max_orig_kl_diff = max(abs(cur_pm[h]["kl"] - orig_pm[h]["kl"]) for h in val_ids)
            parity_check["mean_abs_prior_mean_kl_diff_vs_orig"] = round(float(mean_orig_kl_diff), 8)
            parity_check["max_abs_prior_mean_kl_diff_vs_orig"] = round(float(max_orig_kl_diff), 8)
            assert mean_orig_kl_diff < 1e-3, f"Same-H6 Prior-Mean KL mismatch vs {orig_pm_path}: {mean_orig_kl_diff}"

    z_mm = z_mean.cpu().numpy() * 1000.0
    return {
        "split": split_name,
        "n_train_mirrors": len(train_ids),
        "n_val_mirrors": len(val_ids),
        "locked_gate_b_source": fwd_source,
        "locked_forward_hypothesis": winner_h,
        "locked_forward_config": winner_cfg,
        "prior_mean_z_stats_mm": {
            "mean": round(float(z_mm.mean()), 4),
            "std": round(float(z_mm.std()), 4),
            "min": round(float(z_mm.min()), 4),
            "max": round(float(z_mm.max()), 4),
            "l2_norm": round(float(np.linalg.norm(z_mm)), 4),
        },
        "parity_check_vs_gate_a_ideal": parity_check,
        "balanced": paint_results.get("balanced"),
        "cross_angle": {
            k: paint_results[k] for k in ("azimuth", "high_variance") if k in paint_results
        },
        "vs_gate_a_pure_artist_balanced": vs_pure_artist,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    ap.add_argument("--forward-override", choices=("none", "H6"), default="none")
    ap.add_argument("--paint-splits", nargs="+", choices=PAINT_SPLITS, default=list(PAINT_SPLITS))
    ap.add_argument("--smoke", action="store_true", help="2 mirrors per split on balanced only")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.out is None:
        base = "results/prior_mean_val_H6" if args.forward_override == "H6" else "results/prior_mean_val"
        args.out = Path(f"{base}{'_smoke' if args.smoke else ''}.json")
    if args.forward_override == "H6" and args.out.resolve() == Path("results/prior_mean_val.json").resolve():
        raise ValueError("Refusing to overwrite results/prior_mean_val.json when --forward-override H6 is set")

    device = torch.device(args.device)
    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(NURBS_CACHE_PATH, map_location="cpu", weights_only=False)
    paint_splits = ("balanced",) if args.smoke else tuple(args.paint_splits)
    max_mirrors = 2 if args.smoke else None

    t_all = time.perf_counter()
    splits_out: dict[str, Any] = {}
    for s in args.splits:
        splits_out[s] = evaluate_split(
            s, manifest, cache, device,
            forward_override=args.forward_override,
            paint_splits=paint_splits,
            max_mirrors=max_mirrors,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "description": (
            f"Prior-Mean Mirror zero-image baseline across independent splits "
            f"(forward_override={args.forward_override}; LEDGER Settled #9)"
        ),
        "forward_override": args.forward_override,
        "device": str(device),
        "seed": fm.SEED,
        "n_rays_eval": N_RAYS_EVAL,
        "torch_version": torch.__version__,
        "smoke": args.smoke,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "splits": splits_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Prior-Mean Val report -> {args.out} ({report['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
