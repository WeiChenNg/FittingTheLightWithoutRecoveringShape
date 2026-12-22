"""Gate A: Full Val-set Pure ARTIST (K=1, 2) counterfactual benchmark vs Ideal Mirror & DeflRef.

Strictly obeys LEDGER.md Open #2 (v6 + v6.1):
- Runs independently inside a single split (--split id_random or --split near_far).
- Loads THAT split's locked Gate B forward optics winner from results/gate_b_<split>.json.
- Hard runtime leakage assertion via split_loader.assert_no_leakage().
- Aligns Val frames with PAINT official DatasetSplitter (balanced primary; azimuth & high_variance
  breakdowns reported for the selected Pure ARTIST configuration).
- Draws 5 unique deterministic K=1 and K=2 subsets per Val mirror from PAINT train pool,
  evaluates strictly on PAINT test pool (unseen solar angles) + 3D normal RMSE / NURBS z MAE.
- Sweeps the pre-registered 24-config grid:
    lr in {5e-5, 1e-4, 3e-4, 1e-3} x epochs in {60, 120} x (ws, wi) in {(0.01,0.002), (0.05,0.01), (0.20,0.05)}
  using batched GPU optimization (all 35 Val mirrors x 5 draws = 175 surfaces in parallel with exact
  per-surface loss/regularizer scaling, zero cross-surface coupling).
- Reports BOTH Val-unseen-KL-selected Pure ARTIST AND Oracle-3D-selected Pure ARTIST vs Ideal Mirror
  with per-mirror paired Wilcoxon tests overall and by distance bin (near / mid / far).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from artist.flux import bitmap
from artist.io.paint_calibration_parser import PaintCalibrationDataParser
from artist.io.paint_scenario_parser import (
    extract_paint_heliostats_ideal_surface,
    extract_paint_tower_measurements,
)
from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import create_nurbs_evaluation_grid
from artist.optim.loss import KLDivergenceLoss
from artist.optim.regularizers import IdealSurfaceRegularizer, SmoothnessRegularizer
from artist.optim.surface_reconstructor import SurfaceReconstructor
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from artist.scenario.h5_scenario_generator import H5ScenarioGenerator
from artist.scenario.scenario import Scenario
from artist.util import constants, indices
from artist.util.config import LightSourceConfig, LightSourceListConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward_models as fm
import split_loader as sl
from run_gate_b import build_split_scenario, load_mirror_cal_batch, paired_wilcoxon, trace_one_mirror_in_group

MANIFEST_PATH = Path("data/clean_pool/manifest.json")
NURBS_CACHE_PATH = Path("data/clean_pool/nurbs_8x8_cache.pt")

N_RAYS_OPT = 20
N_RAYS_EVAL = 100
N_DRAWS = 5
EPOCH_SNAPSHOTS = (60, 120)
LR_GRID = (5e-5, 1e-4, 3e-4, 1e-3)
REG_GRID = ((0.01, 0.002), (0.05, 0.01), (0.20, 0.05))


def build_replicated_val_scenario(
    val_ids: list[str],
    n_draws: int,
    manifest: dict[str, Any],
    cache: dict[str, Any],
    n_rays: int,
    device: torch.device,
) -> Scenario:
    """Build ONE Scenario with each Val mirror replicated n_draws times (M = len(val_ids) * n_draws)."""
    tower_path = Path(manifest["tower_measurements"])
    pp_cfg, planar_cfg, cyl_cfg = extract_paint_tower_measurements(tower_path, device=device)
    paths = []
    for hid in val_ids:
        pp = Path(manifest["heliostats"][hid]["properties"])
        for d in range(n_draws):
            paths.append((f"{hid}_d{d}", pp))
    hlist, proto = extract_paint_heliostats_ideal_surface(
        paths=paths,
        power_plant_position=pp_cfg.power_plant_position,
        number_of_nurbs_control_points=torch.tensor([8, 8], device=device),
        device=device,
    )
    ls_cfg = LightSourceListConfig([
        LightSourceConfig(
            light_source_key="sun_1",
            light_source_type=constants.sun_key,
            number_of_rays=n_rays,
            distribution_type=constants.light_source_distribution_is_normal,
            mean=0.0,
            covariance=4.3681e-06,
        )
    ])
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "val_rep.h5"
        H5ScenarioGenerator(hp, pp_cfg, planar_cfg, cyl_cfg, ls_cfg, hlist, proto).generate_scenario()
        with h5py.File(hp, "r") as f:
            sc = Scenario.load_scenario_from_hdf5(
                scenario_file=f,
                number_of_surface_points_per_facet=torch.tensor(fm.SURF_PTS, device=device),
                device=device,
            )
    act = sc.heliostat_field.heliostat_groups[0].kinematics.actuators
    act.non_optimizable_parameters[:, indices.actuator_min_motor_position] = -1e6
    act.non_optimizable_parameters[:, indices.actuator_max_motor_position] = 1e6
    return sc


def compute_normal_and_z_errors(
    ctrl_rec: torch.Tensor,          # [M, 4, 8, 8, 3]
    ctrl_gt: torch.Tensor,           # [M, 4, 8, 8, 3]
    canting: torch.Tensor,           # [M, 4, 2, 4]
    trans: torch.Tensor,             # [M, 4, 4]
    degrees: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-surface 3D normal RMSE (mrad) and 8x8 NURBS z MAE (mm)."""
    m = ctrl_rec.shape[0]
    with torch.no_grad():
        eval_pts = (
            create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(m, ctrl_rec.shape[1], -1, -1)
        )
        _, n_rec = NURBSSurfaces(degrees, ctrl_rec, device=device).calculate_surface_points_and_normals(
            eval_pts, canting=canting, facet_translations=trans, device=device
        )
        _, n_gt = NURBSSurfaces(degrees, ctrl_gt, device=device).calculate_surface_points_and_normals(
            eval_pts, canting=canting, facet_translations=trans, device=device
        )
        nr = n_rec.reshape(m, -1, 4)[..., :3]
        ng = n_gt.reshape(m, -1, 4)[..., :3]
        ang = fm.angular_error_mrad(nr, ng)  # [M, 10000], float64 exact
        rmse = torch.sqrt((ang ** 2).mean(dim=-1)).cpu().numpy()
        z_mae = ((ctrl_rec[..., 2] - ctrl_gt[..., 2]).abs().mean(dim=(1, 2, 3)) * 1000.0).cpu().numpy()
    return rmse, z_mae


def eval_batched_reconstructions(
    ctrl_snapshots: torch.Tensor,    # [M, 4, 8, 8, 3] where M = n_val * n_draws
    val_ids: list[str],
    n_draws: int,
    sc_eval: Scenario,               # single-copy Scenario of len(val_ids), n_rays=100
    unseen_cal: dict[str, dict[str, torch.Tensor]],
    gt_ctrl_rep: torch.Tensor,       # [M, 4, 8, 8, 3]
    canting_rep: torch.Tensor,
    trans_rep: torch.Tensor,
    winner_h: str,
    winner_cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Evaluate all M = len(val_ids) * n_draws reconstructed surfaces on unseen angles + 3D geometry."""
    hg_ev = sc_eval.heliostat_field.heliostat_groups[0]
    rmse_all, zmae_all = compute_normal_and_z_errors(
        ctrl_snapshots, gt_ctrl_rep, canting_rep, trans_rep, hg_ev.nurbs_degrees, device
    )

    n_val = len(val_ids)
    eval_pts_1 = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(1, hg_ev.number_of_facets_per_heliostat, -1, -1)
    )
    per_mirror: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for vi, hid in enumerate(val_ids):
            cd = unseen_cal[hid]
            gt_flux = cd["gt"].to(device)
            draw_metrics = []
            for d in range(n_draws):
                slot = vi * n_draws + d
                cp_one = ctrl_snapshots[slot : slot + 1]
                # Sync surface points/normals for mirror vi in sc_eval
                nb = NURBSSurfaces(hg_ev.nurbs_degrees, cp_one, device=device)
                pts, nrms = nb.calculate_surface_points_and_normals(
                    eval_pts_1,
                    canting=hg_ev.canting[vi : vi + 1],
                    facet_translations=hg_ev.facet_translations[vi : vi + 1],
                    device=device,
                )
                hg_ev.surface_points[vi : vi + 1] = pts.reshape(1, -1, 4)
                hg_ev.surface_normals[vi : vi + 1] = nrms.reshape(1, -1, 4)

                raw = trace_one_mirror_in_group(
                    sc_eval, vi, n_val, cd, winner_cfg["sun_type"], winner_cfg["sun_params"], device
                )
                pred = fm.apply_post_optics(raw, winner_h, winner_cfg["post_params"])
                m = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred, gt_flux))
                m["normal_rmse_mrad"] = float(rmse_all[slot])
                m["z_mae_mm"] = float(zmae_all[slot])
                draw_metrics.append(m)

            # Average across the 5 random K-shot draws per mirror (Settled #6)
            keys = draw_metrics[0].keys()
            per_mirror[hid] = {k: round(float(np.mean([dm[k] for dm in draw_metrics])), 6) for k in keys}
    return per_mirror


def run_batched_pure_artist(
    sc_rep: Scenario,
    orig_ctrl: torch.Tensor,
    gt_train: torch.Tensor,          # [M*K, 256, 256]
    inc_train: torch.Tensor,         # [M*K, 4]
    tidx_train: torch.Tensor,        # [M*K]
    aim_train: torch.Tensor,         # [M*K, 4]
    k_shot: int,
    winner_h: str,
    winner_cfg: dict[str, Any],
    lr: float,
    weight_smooth: float,
    weight_ideal: float,
    epoch_snapshots: tuple[int, ...],
    device: torch.device,
) -> tuple[dict[int, torch.Tensor], float]:
    """Optimize all M = n_val * n_draws surfaces in parallel with exact per-surface loss scaling."""
    fm.set_sun_distribution(sc_rep, winner_cfg["sun_type"], winner_cfg["sun_params"], device)
    hg = sc_rep.heliostat_field.heliostat_groups[0]
    m_surf = orig_ctrl.shape[0]
    mask = torch.full((m_surf,), k_shot, dtype=torch.int32, device=device)

    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(m_surf * k_shot, hg.number_of_facets_per_heliostat, -1, -1)
    )

    with torch.no_grad():
        hg.nurbs_control_points = orig_ctrl.clone().detach().to(device)
    hg.nurbs_control_points.requires_grad_(True)

    opt = torch.optim.Adam([hg.nurbs_control_points], lr=lr)
    kl_loss_fn = KLDivergenceLoss()
    smooth_reg = SmoothnessRegularizer(reduction_dimensions=(1,))
    ideal_reg = IdealSurfaceRegularizer(reduction_dimensions=(1,))

    max_ep = max(epoch_snapshots)
    snap_set = set(epoch_snapshots)
    snapshots: dict[int, torch.Tensor] = {}

    t0 = time.perf_counter()
    for ep in range(1, max_ep + 1):
        opt.zero_grad()
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        nurbs = NURBSSurfaces(degrees=hg.nurbs_degrees, control_points=hg.active_nurbs_control_points, device=device)
        pts, nrms = nurbs.calculate_surface_points_and_normals(
            evaluation_points=eval_pts,
            canting=hg.active_canting,
            facet_translations=hg.active_facet_translations,
            device=device,
        )
        hg.active_surface_points = pts.reshape(m_surf * k_shot, -1, 4)
        hg.active_surface_normals = nrms.reshape(m_surf * k_shot, -1, 4)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_train,
            incident_ray_directions=inc_train,
            active_heliostats_mask=mask,
            device=device,
        )
        rt = HeliostatRayTracer(
            scenario=sc_rep,
            heliostat_group=hg,
            blocking_active=False,
            batch_size=min(m_surf * k_shot, 64),
            random_seed=fm.SEED,
            bitmap_resolution=torch.tensor(fm.BITMAP_RES, device=device),
            dni=None,
        )
        pred_full, _, _, _ = rt.trace_rays(
            incident_ray_directions=inc_train,
            active_heliostats_mask=mask,
            target_area_indices=tidx_train,
            device=device,
        )
        pred_crop = bitmap.crop_flux_distributions_around_center(
            flux_distributions=pred_full,
            solar_tower=sc_rep.solar_tower,
            target_area_indices=tidx_train,
            device=device,
        )
        pred_opt = fm.apply_post_optics(pred_crop, winner_h, winner_cfg["post_params"])

        # Per-surface KL loss [M] and exact per-surface adaptive regularizer weights [M]
        fl_vec = kl_loss_fn(prediction=pred_opt, ground_truth=gt_train, reduction_dimensions=(1, 2)).reshape(m_surf, k_shot).mean(dim=1)
        s_vec = smooth_reg(current_control_points=hg.nurbs_control_points, original_control_points=orig_ctrl, device=device)
        i_vec = ideal_reg(current_control_points=hg.nurbs_control_points, original_control_points=orig_ctrl, device=device)
        eps = 1e-12
        alpha = weight_smooth * fl_vec.detach() / (s_vec.detach() + eps)
        beta = weight_ideal * fl_vec.detach() / (i_vec.detach() + eps)
        total = (fl_vec + alpha * s_vec + beta * i_vec).sum()
        total.backward()
        hg.nurbs_control_points.grad = SurfaceReconstructor.lock_control_points_on_outer_edges(
            gradients=hg.nurbs_control_points.grad, device=device
        )
        opt.step()

        if ep in snap_set:
            snapshots[ep] = hg.nurbs_control_points.detach().clone()

    if device.type == "cuda":
        torch.cuda.synchronize()
    return snapshots, time.perf_counter() - t0


def summarize_by_bin(
    per_mirror: dict[str, dict[str, float]],
    val_ids: list[str],
    split_table: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bname in ("all", "near", "mid", "far"):
        b_ids = val_ids if bname == "all" else [h for h in val_ids if fm.distance_bin(split_table[h]["r_m"]) == bname]
        if not b_ids:
            continue
        out[bname] = {
            "n_mirrors": len(b_ids),
            "normal_rmse_mrad_mean": round(float(np.mean([per_mirror[h]["normal_rmse_mrad"] for h in b_ids])), 4),
            "normal_rmse_mrad_median": round(float(np.median([per_mirror[h]["normal_rmse_mrad"] for h in b_ids])), 4),
            "z_mae_mm_mean": round(float(np.mean([per_mirror[h]["z_mae_mm"] for h in b_ids])), 4),
            "kl_mean": round(float(np.mean([per_mirror[h]["kl"] for h in b_ids])), 6),
            "kl_median": round(float(np.median([per_mirror[h]["kl"] for h in b_ids])), 6),
            "flux_acc_mean": round(float(np.mean([per_mirror[h]["flux_acc_pct"] for h in b_ids])), 3),
            "top1_err_mean": round(float(np.mean([per_mirror[h]["top1_rel_err_pct"] for h in b_ids])), 3),
            "top1_err_median": round(float(np.median([per_mirror[h]["top1_rel_err_pct"] for h in b_ids])), 3),
            "a50_err_mean": round(float(np.mean([per_mirror[h]["a50_rel_err_pct"] for h in b_ids])), 3),
            "a50_err_median": round(float(np.median([per_mirror[h]["a50_rel_err_pct"] for h in b_ids])), 3),
        }
    return out


def compare_vs_ideal_by_bin(
    cand_pm: dict[str, dict[str, float]],
    ideal_pm: dict[str, dict[str, float]],
    val_ids: list[str],
    split_table: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bname in ("all", "near", "mid", "far"):
        b_ids = val_ids if bname == "all" else [h for h in val_ids if fm.distance_bin(split_table[h]["r_m"]) == bname]
        if not b_ids:
            continue
        out[bname] = {
            metric: paired_wilcoxon([cand_pm[h][metric] for h in b_ids], [ideal_pm[h][metric] for h in b_ids])
            for metric in ("normal_rmse_mrad", "kl", "a50_rel_err_pct", "top1_rel_err_pct", "flux_acc_pct")
        }
    return out


def prepare_paint_split_tensors(
    val_ids: list[str],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    sc_eval: Scenario,
    paint_split_type: str,
    device: torch.device,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[int, dict[str, torch.Tensor]]]:
    """Build unseen-angle evaluation tensors and batched K=1,2 training draw tensors for a PAINT split."""
    unseen_cal: dict[str, dict[str, torch.Tensor]] = {}
    k_batches: dict[int, dict[str, list[torch.Tensor]]] = {
        1: {"gt": [], "inc": [], "tidx": [], "tc": []},
        2: {"gt": [], "inc": [], "tidx": [], "tc": []},
    }
    for vi, hid in enumerate(val_ids):
        hinfo = manifest["heliostats"][hid]
        best_dt = cache["mirrors"][hid]["best_defl_datetime"]
        sp = sl.build_paint_official_frame_splits(
            hid, hinfo["calibrations"], best_dt, split_type=paint_split_type, window_days=180.0
        )
        # Unseen angles = PAINT test pool (cap at 24 azimuth-stratified if > 24 for speed & equal weight)
        te_frames = sorted(sp["test"], key=lambda c: (float(c["sun_azimuth"]), float(c["sun_elevation"]), str(c["id"])))
        if len(te_frames) > 24:
            idxs = [round(i * (len(te_frames) - 1) / 23) for i in range(24)]
            te_frames = [te_frames[i] for i in idxs]
        unseen_cal[hid] = load_mirror_cal_batch(hid, te_frames, sc_eval, device)

        # K=1 and K=2: 5 unique deterministic draws per mirror from PAINT train pool
        for k in (1, 2):
            draws = sl.sample_k_shot_draws(sp["train"], k=k, n_draws=N_DRAWS, seed=fm.SEED + vi * 10 + k)
            for d_frames in draws:
                cd = load_mirror_cal_batch(hid, d_frames, sc_eval, device)
                k_batches[k]["gt"].append(cd["gt"])
                k_batches[k]["inc"].append(cd["inc"])
                k_batches[k]["tidx"].append(cd["tidx"])
                k_batches[k]["tc"].append(cd["tc"])

    batched_train = {
        k: {key: torch.cat(vals, dim=0).to(device) for key, vals in k_batches[k].items()}
        for k in (1, 2)
    }
    return unseen_cal, batched_train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("id_random", "near_far", "east_west"), required=True)
    ap.add_argument("--gate-b-json", type=Path, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(fm.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fm.SEED)
    np.random.seed(fm.SEED)

    gb_path = args.gate_b_json or Path(f"results/gate_b_{args.split}.json")
    out_path = args.out or Path(f"results/gate_a_{args.split}.json")
    gb = json.loads(gb_path.read_text())
    assert gb["split"] == args.split, f"CROSS-SPLIT LEAKAGE BLOCKED: Gate B file is for {gb['split']!r}, not {args.split!r}!"

    winner_h = gb["selected_hypothesis"]
    winner_cfg = gb["selected_config"]

    val_ids = sl.get_split_ids(args.split, ("val",))
    sl.assert_no_leakage(args.split, val_ids, allowed_roles=("val",))
    split_table = sl.load_split_table(args.split)

    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(NURBS_CACHE_PATH, map_location="cpu", weights_only=False)
    t0 = time.perf_counter()

    print(
        f"=== Gate A [{args.split}] on {device}: Val={len(val_ids)} mirrors, "
        f"locked Gate B={winner_h} ({winner_cfg['sun_params']} {winner_cfg['post_params']}) ===",
        flush=True,
    )

    sc_eval = build_split_scenario(val_ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=False)
    sc_rep = build_replicated_val_scenario(val_ids, N_DRAWS, manifest, cache, N_RAYS_OPT, device)
    hg_rep = sc_rep.heliostat_field.heliostat_groups[0]
    expected_rep_names = [f"{hid}_d{d}" for hid in val_ids for d in range(N_DRAWS)]
    assert list(hg_rep.names) == expected_rep_names, f"Replicated Scenario ordering mismatch: {list(hg_rep.names)[:10]}"
    assert list(sc_eval.heliostat_field.heliostat_groups[0].names) == val_ids, "Eval Scenario ordering mismatch!"

    orig_ctrl = torch.stack(
        [cache["mirrors"][hid]["ideal_cp"] for hid in val_ids for _ in range(N_DRAWS)], dim=0
    ).to(device)
    gt_ctrl_rep = torch.stack(
        [cache["mirrors"][hid]["fitted_cp"] for hid in val_ids for _ in range(N_DRAWS)], dim=0
    ).to(device)

    # Prepare PAINT official 'balanced' split tensors for primary Val grid tuning
    unseen_bal, train_bal = prepare_paint_split_tensors(val_ids, manifest, cache, sc_eval, "balanced", device)

    # Evaluate Ideal Mirror and DeflRef baselines on balanced unseen angles
    ideal_ctrl_1 = torch.stack([cache["mirrors"][hid]["ideal_cp"] for hid in val_ids], dim=0).to(device)
    defl_ctrl_1 = torch.stack([cache["mirrors"][hid]["fitted_cp"] for hid in val_ids], dim=0).to(device)
    hg_ev = sc_eval.heliostat_field.heliostat_groups[0]
    ideal_rmse, ideal_zmae = compute_normal_and_z_errors(
        ideal_ctrl_1, defl_ctrl_1, hg_ev.canting, hg_ev.facet_translations, hg_ev.nurbs_degrees, device
    )

    def eval_fixed_baseline(ctrl_1: torch.Tensor, unseen_map: dict[str, dict[str, torch.Tensor]], rmse_arr: np.ndarray, zmae_arr: np.ndarray) -> dict[str, dict[str, float]]:
        out_pm = {}
        eval_pts_1 = (
            create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
            .unsqueeze(0).unsqueeze(0).expand(len(val_ids), hg_ev.number_of_facets_per_heliostat, -1, -1)
        )
        with torch.no_grad():
            pts, nrms = NURBSSurfaces(hg_ev.nurbs_degrees, ctrl_1, device=device).calculate_surface_points_and_normals(
                eval_pts_1, canting=hg_ev.canting, facet_translations=hg_ev.facet_translations, device=device
            )
            hg_ev.surface_points = pts.reshape(len(val_ids), -1, 4)
            hg_ev.surface_normals = nrms.reshape(len(val_ids), -1, 4)
            for vi, hid in enumerate(val_ids):
                cd = unseen_map[hid]
                raw = trace_one_mirror_in_group(sc_eval, vi, len(val_ids), cd, winner_cfg["sun_type"], winner_cfg["sun_params"], device)
                pred = fm.apply_post_optics(raw, winner_h, winner_cfg["post_params"])
                m = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred, cd["gt"].to(device)))
                m["normal_rmse_mrad"] = float(rmse_arr[vi])
                m["z_mae_mm"] = float(zmae_arr[vi])
                out_pm[hid] = m
        return out_pm

    ideal_bal_pm = eval_fixed_baseline(ideal_ctrl_1, unseen_bal, ideal_rmse, ideal_zmae)
    defl_bal_pm = eval_fixed_baseline(defl_ctrl_1, unseen_bal, np.zeros(len(val_ids)), np.zeros(len(val_ids)))
    ideal_bal_sum = summarize_by_bin(ideal_bal_pm, val_ids, split_table)
    defl_bal_sum = summarize_by_bin(defl_bal_pm, val_ids, split_table)
    print(
        f"[Baselines | balanced] Ideal: 3D={ideal_bal_sum['all']['normal_rmse_mrad_mean']:.3f} mrad "
        f"(med {ideal_bal_sum['all']['normal_rmse_mrad_median']:.3f}), KL={ideal_bal_sum['all']['kl_mean']:.5f}, "
        f"Acc={ideal_bal_sum['all']['flux_acc_mean']:.2f}%, A50={ideal_bal_sum['all']['a50_err_median']:.2f}%",
        flush=True,
    )
    print(
        f"[Baselines | balanced] DeflR: 3D=0.000 mrad, KL={defl_bal_sum['all']['kl_mean']:.5f}, "
        f"Acc={defl_bal_sum['all']['flux_acc_mean']:.2f}%, A50={defl_bal_sum['all']['a50_err_median']:.2f}%",
        flush=True,
    )

    # Sweep pre-registered 24-config grid on PAINT balanced split for K=1 and K=2
    grid_results: dict[str, dict[str, Any]] = {"K1": {}, "K2": {}}
    selected_configs: dict[str, Any] = {}

    for k_shot in (1, 2):
        k_key = f"K{k_shot}"
        bt = train_bal[k_shot]
        print(f"\n--- Grid Sweep [{args.split} | {k_key} | PAINT balanced] ---", flush=True)
        for lr in LR_GRID:
            for ws, wi in REG_GRID:
                snaps, dt_opt = run_batched_pure_artist(
                    sc_rep=sc_rep,
                    orig_ctrl=orig_ctrl,
                    gt_train=bt["gt"],
                    inc_train=bt["inc"],
                    tidx_train=bt["tidx"],
                    aim_train=bt["tc"],
                    k_shot=k_shot,
                    winner_h=winner_h,
                    winner_cfg=winner_cfg,
                    lr=lr,
                    weight_smooth=ws,
                    weight_ideal=wi,
                    epoch_snapshots=EPOCH_SNAPSHOTS,
                    device=device,
                )
                for ep in EPOCH_SNAPSHOTS:
                    cfg_id = f"lr{lr:.0e}_ep{ep}_ws{ws}_wi{wi}"
                    pm = eval_batched_reconstructions(
                        snaps[ep], val_ids, N_DRAWS, sc_eval, unseen_bal,
                        gt_ctrl_rep, hg_rep.canting, hg_rep.facet_translations,
                        winner_h, winner_cfg, device,
                    )
                    sb = summarize_by_bin(pm, val_ids, split_table)
                    wilc = compare_vs_ideal_by_bin(pm, ideal_bal_pm, val_ids, split_table)
                    grid_results[k_key][cfg_id] = {
                        "params": {"lr": lr, "epochs": ep, "weight_smooth": ws, "weight_ideal": wi},
                        "opt_time_s": round(dt_opt, 2),
                        "summary_by_bin": sb,
                        "wilcoxon_vs_ideal": wilc,
                        "per_mirror": pm,
                    }
                    print(
                        f"  [{k_key} {cfg_id:28s}] 3D={sb['all']['normal_rmse_mrad_mean']:.3f} mrad "
                        f"(vs Ideal p={wilc['all']['normal_rmse_mrad']['p_two_sided']:.3g}) | "
                        f"KL={sb['all']['kl_mean']:.5f} (p={wilc['all']['kl']['p_two_sided']:.3g}) | "
                        f"Acc={sb['all']['flux_acc_mean']:.2f}% A50={sb['all']['a50_err_median']:.2f}% ({dt_opt:.1f}s)",
                        flush=True,
                    )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        best_kl_id = min(grid_results[k_key], key=lambda cid: grid_results[k_key][cid]["summary_by_bin"]["all"]["kl_mean"])
        best_3d_id = min(grid_results[k_key], key=lambda cid: grid_results[k_key][cid]["summary_by_bin"]["all"]["normal_rmse_mrad_mean"])
        selected_configs[k_key] = {
            "selected_by_val_unseen_kl": {
                "config_id": best_kl_id,
                "params": grid_results[k_key][best_kl_id]["params"],
                "summary_by_bin": grid_results[k_key][best_kl_id]["summary_by_bin"],
                "wilcoxon_vs_ideal": grid_results[k_key][best_kl_id]["wilcoxon_vs_ideal"],
            },
            "oracle_best_3d_reference": {
                "config_id": best_3d_id,
                "params": grid_results[k_key][best_3d_id]["params"],
                "summary_by_bin": grid_results[k_key][best_3d_id]["summary_by_bin"],
                "wilcoxon_vs_ideal": grid_results[k_key][best_3d_id]["wilcoxon_vs_ideal"],
            },
        }
        print(
            f">>> [{k_key}] KL-selected={best_kl_id} (3D={grid_results[k_key][best_kl_id]['summary_by_bin']['all']['normal_rmse_mrad_mean']:.3f}, "
            f"KL={grid_results[k_key][best_kl_id]['summary_by_bin']['all']['kl_mean']:.5f}) | "
            f"Oracle-3D={best_3d_id} (3D={grid_results[k_key][best_3d_id]['summary_by_bin']['all']['normal_rmse_mrad_mean']:.3f})",
            flush=True,
        )

    # Extra cross-angle diagnostics: evaluate KL-selected Pure ARTIST on PAINT azimuth & high_variance splits
    cross_angle_eval: dict[str, Any] = {}
    for paint_st in ("azimuth", "high_variance"):
        print(f"\n--- Cross-Angle Breakdown [{args.split} | PAINT {paint_st}] ---", flush=True)
        unseen_st, train_st = prepare_paint_split_tensors(val_ids, manifest, cache, sc_eval, paint_st, device)
        ideal_st_pm = eval_fixed_baseline(ideal_ctrl_1, unseen_st, ideal_rmse, ideal_zmae)
        defl_st_pm = eval_fixed_baseline(defl_ctrl_1, unseen_st, np.zeros(len(val_ids)), np.zeros(len(val_ids)))
        cross_angle_eval[paint_st] = {
            "ideal": summarize_by_bin(ideal_st_pm, val_ids, split_table),
            "defl_ref": summarize_by_bin(defl_st_pm, val_ids, split_table),
        }
        for k_shot in (1, 2):
            k_key = f"K{k_shot}"
            p = selected_configs[k_key]["selected_by_val_unseen_kl"]["params"]
            snaps, _ = run_batched_pure_artist(
                sc_rep=sc_rep,
                orig_ctrl=orig_ctrl,
                gt_train=train_st[k_shot]["gt"],
                inc_train=train_st[k_shot]["inc"],
                tidx_train=train_st[k_shot]["tidx"],
                aim_train=train_st[k_shot]["tc"],
                k_shot=k_shot,
                winner_h=winner_h,
                winner_cfg=winner_cfg,
                lr=p["lr"],
                weight_smooth=p["weight_smooth"],
                weight_ideal=p["weight_ideal"],
                epoch_snapshots=(p["epochs"],),
                device=device,
            )
            pm = eval_batched_reconstructions(
                snaps[p["epochs"]], val_ids, N_DRAWS, sc_eval, unseen_st,
                gt_ctrl_rep, hg_rep.canting, hg_rep.facet_translations,
                winner_h, winner_cfg, device,
            )
            sb = summarize_by_bin(pm, val_ids, split_table)
            wilc = compare_vs_ideal_by_bin(pm, ideal_st_pm, val_ids, split_table)
            cross_angle_eval[paint_st][k_key] = {
                "config_id": selected_configs[k_key]["selected_by_val_unseen_kl"]["config_id"],
                "summary_by_bin": sb,
                "wilcoxon_vs_ideal": wilc,
            }
            print(
                f"  [{paint_st:13s} {k_key}] 3D={sb['all']['normal_rmse_mrad_mean']:.3f} mrad | "
                f"KL={sb['all']['kl_mean']:.5f} vs Ideal {cross_angle_eval[paint_st]['ideal']['all']['kl_mean']:.5f} "
                f"(p={wilc['all']['kl']['p_two_sided']:.3g}) | Acc={sb['all']['flux_acc_mean']:.2f}%",
                flush=True,
            )

    report = {
        "split": args.split,
        "device": str(device),
        "seed": fm.SEED,
        "n_val_mirrors": len(val_ids),
        "n_draws_per_mirror": N_DRAWS,
        "locked_gate_b_source": str(gb_path),
        "locked_forward_hypothesis": winner_h,
        "locked_forward_config": winner_cfg,
        "hyperparam_grid": {
            "lr": list(LR_GRID),
            "epochs": list(EPOCH_SNAPSHOTS),
            "reg_pairs_ws_wi": [list(r) for r in REG_GRID],
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "baselines_balanced": {
            "ideal": {"summary_by_bin": ideal_bal_sum, "per_mirror": ideal_bal_pm},
            "defl_ref": {"summary_by_bin": defl_bal_sum, "per_mirror": defl_bal_pm},
        },
        "selected_configs_balanced": selected_configs,
        "grid_results_balanced": grid_results,
        "cross_angle_eval": cross_angle_eval,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Gate A report -> {out_path} ({report['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
