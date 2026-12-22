"""Gate B: Full Train->Val forward optics selection (H0, H1, H3, H4, H5 Buie, H6 hard-clip+smooth).

Strictly obeys LEDGER.md Open #1 (v6 + v6.1):
- Runs independently inside a single split (--split id_random or --split near_far); NEVER shares params across splits.
- Hard runtime leakage assertion via split_loader.assert_no_leakage().
- Fits one global parameter set per hypothesis strictly on Train mirrors (24 time-proximal frames/mirror).
- Automatically expands any non-physical search-grid boundary hit and refines locally on Train.
- Evaluates locked Train params on independent Val mirrors (35 mirrors), selects by Val mean KL with
  complexity-gated paired Wilcoxon (p < 0.05), computes per-distance-bin simulator floor vs shape signal
  for Top-1% demotion, and tests per-image +/-0.5 mrad weather/CSR jitter marginalization.
"""

from __future__ import annotations

import argparse
import json
import math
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
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from artist.scenario.h5_scenario_generator import H5ScenarioGenerator
from artist.scenario.scenario import Scenario
from artist.util import constants, indices
from artist.util.config import LightSourceConfig, LightSourceListConfig
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward_models as fm
import split_loader as sl

MANIFEST_PATH = Path("data/clean_pool/manifest.json")
NURBS_CACHE_PATH = Path("data/clean_pool/nurbs_8x8_cache.pt")
N_RAYS = 100
GATE_B_FRAMES = 24


def build_split_scenario(
    mirror_ids: list[str],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    n_rays: int,
    device: torch.device,
    use_fitted: bool = True,
) -> Scenario:
    """Build ONE multi-heliostat Scenario containing all mirror_ids with fitted or ideal 8x8 NURBS."""
    tower_path = Path(manifest["tower_measurements"])
    pp_cfg, planar_cfg, cyl_cfg = extract_paint_tower_measurements(tower_path, device=device)
    paths = [(hid, Path(manifest["heliostats"][hid]["properties"])) for hid in mirror_ids]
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
        hp = Path(td) / "split_scenario.h5"
        H5ScenarioGenerator(hp, pp_cfg, planar_cfg, cyl_cfg, ls_cfg, hlist, proto).generate_scenario()
        with h5py.File(hp, "r") as f:
            sc = Scenario.load_scenario_from_hdf5(
                scenario_file=f,
                number_of_surface_points_per_facet=torch.tensor(fm.SURF_PTS, device=device),
                device=device,
            )

    hg = sc.heliostat_field.heliostat_groups[0]
    hg_names = list(hg.names)
    assert set(hg_names) == set(mirror_ids) and len(hg_names) == len(mirror_ids), "Scenario heliostat set mismatch!"
    cp_key = "fitted_cp" if use_fitted else "ideal_cp"
    cp = torch.stack([cache["mirrors"][hid][cp_key] for hid in hg_names], dim=0).to(device)
    hg.nurbs_control_points = cp
    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(len(mirror_ids), hg.number_of_facets_per_heliostat, -1, -1)
    )
    nurbs = NURBSSurfaces(degrees=hg.nurbs_degrees, control_points=hg.nurbs_control_points, device=device)
    pts, nrms = nurbs.calculate_surface_points_and_normals(
        evaluation_points=eval_pts,
        canting=hg.canting,
        facet_translations=hg.facet_translations,
        device=device,
    )
    hg.surface_points = pts.reshape(len(mirror_ids), -1, 4)
    hg.surface_normals = nrms.reshape(len(mirror_ids), -1, 4)
    # Prevent ARTIST rigid-body kinematics from flipping to invalid branch-2 (zero flux)
    # when nominal uncalibrated (rot_dev=0) motor stroke is slightly exceeded at extreme azimuths.
    act = hg.kinematics.actuators
    act.non_optimizable_parameters[:, indices.actuator_min_motor_position] = -1e6
    act.non_optimizable_parameters[:, indices.actuator_max_motor_position] = 1e6
    return sc


def load_mirror_cal_batch(
    hid: str,
    cal_entries: list[dict[str, Any]],
    scenario: Scenario,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Load centered flux bitmaps and solar geometry onto CPU (moved to GPU per mirror during trace)."""
    parser = PaintCalibrationDataParser()
    hg = scenario.heliostat_field.heliostat_groups[0]
    prop_paths = [Path(c["properties"]) for c in cal_entries]
    img_paths = [Path(c["flux_centered"]) for c in cal_entries]
    (gt_flux, _, incident_ray_directions, _, _, target_indices) = parser.parse_data_for_reconstruction(
        heliostat_data_mapping=[(hid, prop_paths, img_paths)],
        heliostat_group=hg,
        scenario=scenario,
        bitmap_resolution=torch.tensor(fm.BITMAP_RES, device=device),
        device=device,
    )
    target_centers = scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=target_indices, device=device
    )
    return {
        "gt": gt_flux.cpu(),
        "inc": incident_ray_directions.cpu(),
        "tidx": target_indices.cpu(),
        "tc": target_centers.cpu(),
    }


def trace_one_mirror_in_group(
    sc: Scenario,
    mirror_idx: int,
    n_total: int,
    cal_data: dict[str, torch.Tensor],
    sun_type: str,
    sun_params: dict[str, float],
    device: torch.device,
    seed: int = fm.SEED,
) -> torch.Tensor:
    """Ray-trace mirror_idx in multi-heliostat Scenario across its calibration frames."""
    fm.set_sun_distribution(sc, sun_type, sun_params, device)
    hg = sc.heliostat_field.heliostat_groups[0]
    inc = cal_data["inc"].to(device)
    tidx = cal_data["tidx"].to(device)
    tc = cal_data["tc"].to(device)
    n = inc.shape[0]
    mask = torch.zeros(n_total, dtype=torch.int32, device=device)
    mask[mirror_idx] = n
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=tc,
            incident_ray_directions=inc,
            active_heliostats_mask=mask,
            device=device,
        )
        rt = HeliostatRayTracer(
            scenario=sc,
            heliostat_group=hg,
            blocking_active=False,
            batch_size=n,
            random_seed=seed,
            bitmap_resolution=torch.tensor(fm.BITMAP_RES, device=device),
            dni=None,
        )
        pred_full, _, _, _ = rt.trace_rays(
            incident_ray_directions=inc,
            active_heliostats_mask=mask,
            target_area_indices=tidx,
            device=device,
        )
        pred_crop = bitmap.crop_flux_distributions_around_center(
            flux_distributions=pred_full,
            solar_tower=sc.solar_tower,
            target_area_indices=tidx,
            device=device,
        )
    assert (pred_crop.sum(dim=(-2, -1)) > 0).all(), (
        f"Zero-flux raytrace detected for mirror_idx={mirror_idx} (frames={(pred_crop.sum(dim=(-2,-1))<=0).nonzero().flatten().tolist()})"
    )
    return pred_crop


def fast_kl_mean(pred: torch.Tensor, p_gt: torch.Tensor, log_p_gt: torch.Tensor) -> float:
    """Fast mean KL(p_gt || p_pred) on [N, H, W] GPU tensor."""
    p_hat = pred / pred.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    kl = (p_gt * (log_p_gt - torch.log(p_hat + 1e-12))).sum(dim=(-2, -1))
    return float(kl.mean().item())


def is_interior(val: float, grid: list[float], *, allow_low_zero: bool = False, allow_high_one: bool = False) -> tuple[bool, str]:
    s = sorted(grid)
    if val <= s[0] + 1e-9:
        if allow_low_zero and abs(val) <= 1e-9:
            return True, "physical_zero_bound"
        return False, "hit_lower_bound"
    if val >= s[-1] - 1e-9:
        if allow_high_one and abs(val - 1.0) <= 1e-9:
            return True, "physical_one_bound"
        return False, "hit_upper_bound"
    return True, "interior"


def paired_wilcoxon(a: list[float], b: list[float]) -> dict[str, Any]:
    """Two-sided paired Wilcoxon test on (a - b); negative diff means a < b (better for error/KL)."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    n_nz = int(np.sum(np.abs(diff) > 1e-12))
    if n_nz == 0:
        return {"n": len(a), "mean_diff": 0.0, "median_diff": 0.0, "stat": 0.0, "p_two_sided": 1.0}
    res = stats.wilcoxon(arr_a, arr_b, alternative="two-sided", zero_method="wilcox")
    return {
        "n": len(a),
        "mean_diff": round(float(diff.mean()), 6),
        "median_diff": round(float(np.median(diff)), 6),
        "n_a_better": int(np.sum(diff < 0)),
        "stat": round(float(res.statistic), 4),
        "p_two_sided": float(res.pvalue),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("id_random", "near_far", "east_west"), required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(fm.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fm.SEED)
    np.random.seed(fm.SEED)

    out_path = args.out or Path(f"results/gate_b_{args.split}.json")
    t0 = time.perf_counter()

    # 1. Hard split isolation
    train_ids = sl.get_split_ids(args.split, ("train",))
    val_ids = sl.get_split_ids(args.split, ("val",))
    sl.assert_no_leakage(args.split, train_ids, allowed_roles=("train",))
    sl.assert_no_leakage(args.split, val_ids, allowed_roles=("val",))
    all_ids = sorted(train_ids + val_ids)
    split_table = sl.load_split_table(args.split)

    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(NURBS_CACHE_PATH, map_location="cpu", weights_only=False)
    print(f"=== Gate B [{args.split}] on {device}: Train={len(train_ids)}, Val={len(val_ids)} ===", flush=True)

    # 2. Build multi-heliostat Scenario (fitted deflectometry + ideal mirror for floor-vs-signal)
    sc_defl = build_split_scenario(all_ids, manifest, cache, N_RAYS, device, use_fitted=True)
    sc_ideal = build_split_scenario(val_ids, manifest, cache, N_RAYS, device, use_fitted=False)
    id_to_idx = {h: i for i, h in enumerate(sc_defl.heliostat_field.heliostat_groups[0].names)}
    val_to_ideal_idx = {h: i for i, h in enumerate(sc_ideal.heliostat_field.heliostat_groups[0].names)}

    # 3. Load time-proximal Gate B frames (24 frames/mirror)
    cal_data: dict[str, dict[str, torch.Tensor]] = {}
    gap_stats = {"train": [], "val": []}
    for hid in all_ids:
        hinfo = manifest["heliostats"][hid]
        best_dt = cache["mirrors"][hid]["best_defl_datetime"]
        frames = sl.select_gate_b_frames(hinfo["calibrations"], best_dt, max_gap_days=30.0, target_n=GATE_B_FRAMES)
        cal_data[hid] = load_mirror_cal_batch(hid, frames, sc_defl, device)
        role = "train" if hid in set(train_ids) else "val"
        gap_stats[role].append(float(np.median([f["abs_gap_days"] for f in frames])))
    print(
        f"Loaded {len(all_ids)} mirrors x {GATE_B_FRAMES} frames in {time.perf_counter()-t0:.1f}s | "
        f"median frame gap: train={np.median(gap_stats['train']):.1f}d, val={np.median(gap_stats['val']):.1f}d",
        flush=True,
    )

    # Pre-registered coarse grids (LEDGER.md v6.1)
    se_grid = [1.2, 1.5, 1.8, 2.09, 2.5, 2.9, 3.4, 4.0, 4.8]
    psf_grid = [0.00, 0.06, 0.12, 0.18, 0.24, 0.32, 0.42, 0.54]
    gamma_grid = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.15]
    alpha_grid = [0.0, 0.3, 0.7, 1.2, 2.0, 3.2, 5.0, 8.0, 12.0]
    clip_c_grid = [0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 0.95, 1.00]
    post_grid = [0.00, 0.04, 0.08, 0.14, 0.22, 0.32]

    csr_grid = [0.00, 0.02, 0.05, 0.10, 0.20]
    slope_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 2.6, 3.2]
    h5_psf_grid = [0.00, 0.06, 0.12, 0.18, 0.24, 0.32, 0.42]

    # Helper: evaluate Gaussian-based hypotheses (H1, H3, H4, H6) on Train for given grids
    def eval_gaussian_train(
        ses: list[float],
        psfs: list[float],
        gammas: list[float],
        alphas: list[float],
        clips: list[float],
        posts: list[float],
        scores_h1: dict[tuple[float, float], float],
        scores_h3: dict[tuple[float, float, float], float],
        scores_h4: dict[tuple[float, float, float], float],
        scores_h6: dict[tuple[float, float, float, float], float],
    ) -> None:
        n_tr = len(train_ids)
        for se in ses:
            t_se = time.perf_counter()
            acc_h1 = {sp: 0.0 for sp in psfs if (se, sp) not in scores_h1}
            acc_h3 = {(sp, g): 0.0 for sp in psfs for g in gammas if (se, sp, g) not in scores_h3}
            acc_h4 = {(sp, a): 0.0 for sp in psfs for a in alphas if (se, sp, a) not in scores_h4}
            acc_h6 = {
                (sp, c, po): 0.0
                for sp in psfs for c in clips for po in posts
                if (se, sp, c, po) not in scores_h6
            }
            if not (acc_h1 or acc_h3 or acc_h4 or acc_h6):
                continue

            active_psfs = sorted({sp for sp in psfs if sp in acc_h1 or any(k[0] == sp for k in acc_h3) or any(k[0] == sp for k in acc_h4) or any(k[0] == sp for k in acc_h6)})
            for hid in train_ids:
                cd = cal_data[hid]
                raw = trace_one_mirror_in_group(sc_defl, id_to_idx[hid], len(all_ids), cd, "gaussian", {"sigma_eff_mrad": se}, device)
                gt = cd["gt"].to(device)
                p_gt = fm.normalize_density(gt)
                log_p_gt = torch.log(p_gt + 1e-12)

                for sp in active_psfs:
                    blurred = fm.gaussian_blur_2d(raw, sp * fm.PX_PER_M)
                    if sp in acc_h1:
                        acc_h1[sp] += fast_kl_mean(blurred, p_gt, log_p_gt)
                    mx = blurred.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
                    xn = (blurred / mx).clamp(min=0.0)
                    xn_safe = xn.clamp(min=1e-12)

                    for g in gammas:
                        if (sp, g) in acc_h3:
                            y = xn if abs(g - 1.0) <= 1e-6 else torch.where(xn > 0.0, xn_safe ** g, torch.zeros_like(xn))
                            acc_h3[(sp, g)] += fast_kl_mean(y, p_gt, log_p_gt)

                    for a in alphas:
                        if (sp, a) in acc_h4:
                            y = xn / (1.0 + a * xn)
                            acc_h4[(sp, a)] += fast_kl_mean(y, p_gt, log_p_gt)

                    for c in clips:
                        need_posts = [po for po in posts if (sp, c, po) in acc_h6]
                        if not need_posts:
                            continue
                        xc = torch.clamp(xn, max=c)
                        for po in need_posts:
                            y = fm.gaussian_blur_2d(xc, po * fm.PX_PER_M)
                            acc_h6[(sp, c, po)] += fast_kl_mean(y, p_gt, log_p_gt)

            for sp, v in acc_h1.items():
                scores_h1[(se, sp)] = v / n_tr
            for (sp, g), v in acc_h3.items():
                scores_h3[(se, sp, g)] = v / n_tr
            for (sp, a), v in acc_h4.items():
                scores_h4[(se, sp, a)] = v / n_tr
            for (sp, c, po), v in acc_h6.items():
                scores_h6[(se, sp, c, po)] = v / n_tr
            print(f"  [Train sweep] se={se:.2f} mrad done in {time.perf_counter()-t_se:.1f}s", flush=True)

    # Helper: evaluate H5 (Buie sunshape + PSF) on Train
    def eval_buie_train(
        csrs: list[float],
        slopes: list[float],
        psfs: list[float],
        scores_h5: dict[tuple[float, float, float], float],
    ) -> None:
        n_tr = len(train_ids)
        for csr in csrs:
            for slp in slopes:
                need_psfs = [sp for sp in psfs if (csr, slp, sp) not in scores_h5]
                if not need_psfs:
                    continue
                t_b = time.perf_counter()
                acc = {sp: 0.0 for sp in need_psfs}
                for hid in train_ids:
                    cd = cal_data[hid]
                    raw = trace_one_mirror_in_group(
                        sc_defl, id_to_idx[hid], len(all_ids), cd, "buie", {"csr": csr, "sigma_slope_mrad": slp}, device
                    )
                    gt = cd["gt"].to(device)
                    p_gt = fm.normalize_density(gt)
                    log_p_gt = torch.log(p_gt + 1e-12)
                    for sp in need_psfs:
                        y = fm.gaussian_blur_2d(raw, sp * fm.PX_PER_M)
                        acc[sp] += fast_kl_mean(y, p_gt, log_p_gt)
                for sp, v in acc.items():
                    scores_h5[(csr, slp, sp)] = v / n_tr
                print(
                    f"  [Train H5 Buie] csr={csr:.3f}, slope={slp:.2f} -> best KL={min(acc.values())/n_tr:.5f} ({time.perf_counter()-t_b:.1f}s)",
                    flush=True,
                )

    scores_h1: dict[tuple[float, float], float] = {}
    scores_h3: dict[tuple[float, float, float], float] = {}
    scores_h4: dict[tuple[float, float, float], float] = {}
    scores_h6: dict[tuple[float, float, float, float], float] = {}
    scores_h5: dict[tuple[float, float, float], float] = {}

    print("\n--- Phase 1: Coarse Train Sweep (H1, H3, H4, H6) ---", flush=True)
    eval_gaussian_train(se_grid, psf_grid, gamma_grid, alpha_grid, clip_c_grid, post_grid, scores_h1, scores_h3, scores_h4, scores_h6)

    print("\n--- Phase 2: Coarse Train Sweep (H5 Buie Sunshape) ---", flush=True)
    eval_buie_train(csr_grid, slope_grid, h5_psf_grid, scores_h5)

    # Phase 3: Automatic boundary expansion (strictly on Train) if any optimum lands on a non-physical edge
    for expand_round in range(2):
        b_h1 = min(scores_h1, key=scores_h1.get)
        b_h3 = min(scores_h3, key=scores_h3.get)
        b_h4 = min(scores_h4, key=scores_h4.get)
        b_h6 = min(scores_h6, key=scores_h6.get)
        b_h5 = min(scores_h5, key=scores_h5.get)

        expanded = False
        new_se = set(se_grid)
        new_psf = set(psf_grid)
        new_gamma = set(gamma_grid)
        new_alpha = set(alpha_grid)
        new_clip = set(clip_c_grid)
        new_post = set(post_grid)

        for se_opt in (b_h1[0], b_h3[0], b_h4[0], b_h6[0]):
            if se_opt <= min(se_grid) + 1e-9 and min(se_grid) > 0.4:
                new_se.update([round(min(se_grid) * 0.75, 2), round(min(se_grid) * 0.55, 2)])
                expanded = True
            if se_opt >= max(se_grid) - 1e-9:
                new_se.update([round(max(se_grid) * 1.2, 2), round(max(se_grid) * 1.45, 2)])
                expanded = True
        for sp_opt in (b_h1[1], b_h3[1], b_h4[1], b_h6[1]):
            if sp_opt >= max(psf_grid) - 1e-9:
                new_psf.update([round(max(psf_grid) + 0.14, 2), round(max(psf_grid) + 0.30, 2)])
                expanded = True
        if b_h3[2] <= min(gamma_grid) + 1e-9:
            new_gamma.update([round(min(gamma_grid) - 0.10, 2), round(max(0.15, min(gamma_grid) - 0.20), 2)])
            expanded = True
        if b_h3[2] >= max(gamma_grid) - 1e-9:
            new_gamma.update([round(max(gamma_grid) + 0.15, 2), round(max(gamma_grid) + 0.30, 2)])
            expanded = True
        if b_h4[2] >= max(alpha_grid) - 1e-9:
            new_alpha.update([round(max(alpha_grid) * 1.5, 1), round(max(alpha_grid) * 2.2, 1)])
            expanded = True
        if b_h6[2] <= min(clip_c_grid) + 1e-9 and min(clip_c_grid) > 0.08:
            new_clip.update([round(min(clip_c_grid) * 0.7, 2), round(min(clip_c_grid) * 0.5, 2)])
            expanded = True
        if b_h6[3] >= max(post_grid) - 1e-9:
            new_post.update([round(max(post_grid) + 0.10, 2), round(max(post_grid) + 0.22, 2)])
            expanded = True

        if expanded:
            print(f"\n--- Boundary Expansion Round {expand_round+1} (Gaussian hypotheses) ---", flush=True)
            se_grid, psf_grid = sorted(new_se), sorted(new_psf)
            gamma_grid, alpha_grid = sorted(new_gamma), sorted(new_alpha)
            clip_c_grid, post_grid = sorted(new_clip), sorted(new_post)
            eval_gaussian_train(se_grid, psf_grid, gamma_grid, alpha_grid, clip_c_grid, post_grid, scores_h1, scores_h3, scores_h4, scores_h6)

        expanded_h5 = False
        new_csr, new_slp, new_h5p = set(csr_grid), set(slope_grid), set(h5_psf_grid)
        if b_h5[0] >= max(csr_grid) - 1e-9 and max(csr_grid) < 0.39:
            new_csr.update([0.30, 0.38])
            expanded_h5 = True
        if b_h5[1] >= max(slope_grid) - 1e-9:
            new_slp.update([round(max(slope_grid) + 0.8, 2), round(max(slope_grid) + 1.6, 2)])
            expanded_h5 = True
        if b_h5[2] >= max(h5_psf_grid) - 1e-9:
            new_h5p.update([round(max(h5_psf_grid) + 0.14, 2), round(max(h5_psf_grid) + 0.28, 2)])
            expanded_h5 = True
        if expanded_h5:
            print(f"\n--- Boundary Expansion Round {expand_round+1} (H5 Buie) ---", flush=True)
            csr_grid, slope_grid, h5_psf_grid = sorted(new_csr), sorted(new_slp), sorted(new_h5p)
            eval_buie_train(csr_grid, slope_grid, h5_psf_grid, scores_h5)

        if not expanded and not expanded_h5:
            break

    # Phase 4: Local half-step refinement strictly on Train around each hypothesis's coarse winner
    def neighbors_around(val: float, grid: list[float]) -> list[float]:
        s = sorted(grid)
        idx = s.index(val)
        pts = [val]
        if idx > 0:
            pts.append(round(0.5 * (s[idx - 1] + val), 4))
        if idx + 1 < len(s):
            pts.append(round(0.5 * (val + s[idx + 1]), 4))
        return sorted(set(pts))

    print("\n--- Phase 3: Local Half-Step Refinement on Train ---", flush=True)
    b_h1 = min(scores_h1, key=scores_h1.get)
    b_h3 = min(scores_h3, key=scores_h3.get)
    b_h4 = min(scores_h4, key=scores_h4.get)
    b_h6 = min(scores_h6, key=scores_h6.get)
    b_h5 = min(scores_h5, key=scores_h5.get)

    # Refine H1
    eval_gaussian_train(neighbors_around(b_h1[0], se_grid), neighbors_around(b_h1[1], psf_grid), [1.0], [0.0], [1.0], [0.0], scores_h1, {}, {}, {})
    # Refine H3
    eval_gaussian_train(neighbors_around(b_h3[0], se_grid), neighbors_around(b_h3[1], psf_grid), neighbors_around(b_h3[2], gamma_grid), [0.0], [1.0], [0.0], {}, scores_h3, {}, {})
    # Refine H4
    eval_gaussian_train(neighbors_around(b_h4[0], se_grid), neighbors_around(b_h4[1], psf_grid), [1.0], neighbors_around(b_h4[2], alpha_grid), [1.0], [0.0], {}, {}, scores_h4, {})
    # Refine H6
    eval_gaussian_train(neighbors_around(b_h6[0], se_grid), neighbors_around(b_h6[1], psf_grid), [1.0], [0.0], neighbors_around(b_h6[2], clip_c_grid), neighbors_around(b_h6[3], post_grid), {}, {}, {}, scores_h6)
    # Refine H5
    eval_buie_train(neighbors_around(b_h5[0], csr_grid), neighbors_around(b_h5[1], slope_grid), neighbors_around(b_h5[2], h5_psf_grid), scores_h5)

    # Lock Train-fitted winners & record boundary status
    opt_h1 = min(scores_h1, key=scores_h1.get)
    opt_h3 = min(scores_h3, key=scores_h3.get)
    opt_h4 = min(scores_h4, key=scores_h4.get)
    opt_h6 = min(scores_h6, key=scores_h6.get)
    opt_h5 = min(scores_h5, key=scores_h5.get)

    candidates: dict[str, dict[str, Any]] = {
        "H0": {"tier": 0, "n_params": 0, "sun_type": "gaussian", "sun_params": {"sigma_eff_mrad": 2.09}, "post_params": {}, "train_kl": round(scores_h1[(2.09, 0.0)], 6), "boundary_check": {}},
        "H1": {
            "tier": 1, "n_params": 2, "sun_type": "gaussian",
            "sun_params": {"sigma_eff_mrad": opt_h1[0]},
            "post_params": {"sigma_psf_m": opt_h1[1]},
            "train_kl": round(scores_h1[opt_h1], 6),
            "boundary_check": {
                "sigma_eff_mrad": is_interior(opt_h1[0], se_grid),
                "sigma_psf_m": is_interior(opt_h1[1], psf_grid, allow_low_zero=True),
            },
        },
        "H5": {
            "tier": 2, "n_params": 3, "sun_type": "buie",
            "sun_params": {"csr": opt_h5[0], "sigma_slope_mrad": opt_h5[1]},
            "post_params": {"sigma_psf_m": opt_h5[2]},
            "train_kl": round(scores_h5[opt_h5], 6),
            "boundary_check": {
                "csr": is_interior(opt_h5[0], csr_grid, allow_low_zero=True),
                "sigma_slope_mrad": is_interior(opt_h5[1], slope_grid, allow_low_zero=True),
                "sigma_psf_m": is_interior(opt_h5[2], h5_psf_grid, allow_low_zero=True),
            },
        },
        "H3": {
            "tier": 2, "n_params": 3, "sun_type": "gaussian",
            "sun_params": {"sigma_eff_mrad": opt_h3[0]},
            "post_params": {"sigma_psf_m": opt_h3[1], "gamma": opt_h3[2]},
            "train_kl": round(scores_h3[opt_h3], 6),
            "boundary_check": {
                "sigma_eff_mrad": is_interior(opt_h3[0], se_grid),
                "sigma_psf_m": is_interior(opt_h3[1], psf_grid, allow_low_zero=True),
                "gamma": is_interior(opt_h3[2], gamma_grid),
            },
        },
        "H4": {
            "tier": 2, "n_params": 3, "sun_type": "gaussian",
            "sun_params": {"sigma_eff_mrad": opt_h4[0]},
            "post_params": {"sigma_psf_m": opt_h4[1], "alpha": opt_h4[2]},
            "train_kl": round(scores_h4[opt_h4], 6),
            "boundary_check": {
                "sigma_eff_mrad": is_interior(opt_h4[0], se_grid),
                "sigma_psf_m": is_interior(opt_h4[1], psf_grid, allow_low_zero=True),
                "alpha": is_interior(opt_h4[2], alpha_grid, allow_low_zero=True),
            },
        },
        "H6": {
            "tier": 3, "n_params": 4, "sun_type": "gaussian",
            "sun_params": {"sigma_eff_mrad": opt_h6[0]},
            "post_params": {"sigma_psf_m": opt_h6[1], "clip_c": opt_h6[2], "sigma_post_m": opt_h6[3]},
            "train_kl": round(scores_h6[opt_h6], 6),
            "boundary_check": {
                "sigma_eff_mrad": is_interior(opt_h6[0], se_grid),
                "sigma_psf_m": is_interior(opt_h6[1], psf_grid, allow_low_zero=True),
                "clip_c": is_interior(opt_h6[2], clip_c_grid, allow_high_one=True),
                "sigma_post_m": is_interior(opt_h6[3], post_grid, allow_low_zero=True),
            },
        },
    }

    # Phase 5: Independent Val evaluation (35 mirrors)
    print("\n--- Phase 4: Independent Val Evaluation ---", flush=True)
    val_per_mirror: dict[str, dict[str, dict[str, float]]] = {h: {} for h in candidates}
    val_summary: dict[str, Any] = {}

    for hname, cfg in candidates.items():
        for hid in val_ids:
            cd = cal_data[hid]
            raw = trace_one_mirror_in_group(
                sc_defl, id_to_idx[hid], len(all_ids), cd, cfg["sun_type"], cfg["sun_params"], device
            )
            pred = fm.apply_post_optics(raw, hname, cfg["post_params"])
            gt = cd["gt"].to(device)
            per_img = fm.compute_flux_metrics_per_image(pred, gt)
            val_per_mirror[hname][hid] = fm.summarize_mirror_metrics(per_img)

        # Aggregate overall + by distance bin
        bins = {"all": val_ids}
        for bname in ("near", "mid", "far"):
            b_ids = [h for h in val_ids if fm.distance_bin(split_table[h]["r_m"]) == bname]
            if b_ids:
                bins[bname] = b_ids

        agg = {}
        for bname, b_ids in bins.items():
            agg[bname] = {
                "n_mirrors": len(b_ids),
                "kl_mean": round(float(np.mean([val_per_mirror[hname][h]["kl"] for h in b_ids])), 6),
                "kl_median": round(float(np.median([val_per_mirror[hname][h]["kl"] for h in b_ids])), 6),
                "flux_acc_mean": round(float(np.mean([val_per_mirror[hname][h]["flux_acc_pct"] for h in b_ids])), 3),
                "top1_err_mean": round(float(np.mean([val_per_mirror[hname][h]["top1_rel_err_pct"] for h in b_ids])), 3),
                "top1_err_median": round(float(np.median([val_per_mirror[hname][h]["top1_rel_err_pct"] for h in b_ids])), 3),
                "a50_err_mean": round(float(np.mean([val_per_mirror[hname][h]["a50_rel_err_pct"] for h in b_ids])), 3),
                "a50_err_median": round(float(np.median([val_per_mirror[hname][h]["a50_rel_err_pct"] for h in b_ids])), 3),
                "a50_a10_pred_mean": round(float(np.mean([val_per_mirror[hname][h]["a50_a10_pred"] for h in b_ids])), 4),
                "a50_a10_gt_mean": round(float(np.mean([val_per_mirror[hname][h]["a50_a10_gt"] for h in b_ids])), 4),
            }
        val_summary[hname] = agg
        print(
            f"  [{hname}] TrainKL={cfg['train_kl']:.5f} | Val(all): KL={agg['all']['kl_mean']:.5f} (med {agg['all']['kl_median']:.5f}) "
            f"Acc={agg['all']['flux_acc_mean']:.2f}% Top1={agg['all']['top1_err_median']:.2f}% A50={agg['all']['a50_err_median']:.2f}% "
            f"A50/A10={agg['all']['a50_a10_pred_mean']:.3f} vs GT {agg['all']['a50_a10_gt_mean']:.3f} | params={cfg['sun_params']} {cfg['post_params']}",
            flush=True,
        )

    # Phase 6: Pre-registered complexity-gated Wilcoxon selection (p < 0.05)
    h_order = ["H0", "H1", "H5", "H3", "H4", "H6"]
    pairwise_wilcoxon: dict[str, Any] = {}
    for i, ha in enumerate(h_order):
        for hb in h_order[i + 1 :]:
            ka = [val_per_mirror[ha][h]["kl"] for h in val_ids]
            kb = [val_per_mirror[hb][h]["kl"] for h in val_ids]
            pairwise_wilcoxon[f"{ha}_vs_{hb}"] = paired_wilcoxon(ka, kb)

    winner = "H0"
    selection_trace = []

    def promotes(w: dict[str, Any]) -> bool:
        """Promote complex model only if BOTH mean & median KL improve AND paired Wilcoxon p < 0.05."""
        return (w["mean_diff"] < 0) and (w["median_diff"] < 0) and (w["p_two_sided"] < 0.05)

    # Tier 1: H1 vs H0
    w_t1 = paired_wilcoxon([val_per_mirror["H1"][h]["kl"] for h in val_ids], [val_per_mirror[winner][h]["kl"] for h in val_ids])
    if promotes(w_t1):
        winner = "H1"
        selection_trace.append({"step": "Tier1_H1_vs_H0", "promoted": True, **w_t1})
    else:
        selection_trace.append({"step": "Tier1_H1_vs_H0", "promoted": False, **w_t1})

    # Tier 2: best of (H5, H3, H4) by Val mean KL vs current winner
    best_t2 = min(["H5", "H3", "H4"], key=lambda h: val_summary[h]["all"]["kl_mean"])
    w_t2 = paired_wilcoxon([val_per_mirror[best_t2][h]["kl"] for h in val_ids], [val_per_mirror[winner][h]["kl"] for h in val_ids])
    if promotes(w_t2):
        prev = winner
        winner = best_t2
        selection_trace.append({"step": f"Tier2_{best_t2}_vs_{prev}", "promoted": True, "best_t2": best_t2, **w_t2})
    else:
        selection_trace.append({"step": f"Tier2_{best_t2}_vs_{winner}", "promoted": False, "best_t2": best_t2, **w_t2})

    # Tier 3: H6 vs current winner
    w_t3 = paired_wilcoxon([val_per_mirror["H6"][h]["kl"] for h in val_ids], [val_per_mirror[winner][h]["kl"] for h in val_ids])
    if promotes(w_t3):
        prev = winner
        winner = "H6"
        selection_trace.append({"step": f"Tier3_H6_vs_{prev}", "promoted": True, **w_t3})
    else:
        selection_trace.append({"step": f"Tier3_H6_vs_{winner}", "promoted": False, **w_t3})

    print(f"\n>>> GATE B WINNER [{args.split}]: {winner} <<<", flush=True)

    # Phase 7: Simulator Floor vs Shape Signal rule (Top-1% demotion check per distance bin)
    w_cfg = candidates[winner]
    floor_vs_signal_per_mirror: dict[str, dict[str, float]] = {}
    for hid in val_ids:
        cd = cal_data[hid]
        raw_d = trace_one_mirror_in_group(sc_defl, id_to_idx[hid], len(all_ids), cd, w_cfg["sun_type"], w_cfg["sun_params"], device)
        pred_d = fm.apply_post_optics(raw_d, winner, w_cfg["post_params"])
        raw_i = trace_one_mirror_in_group(sc_ideal, val_to_ideal_idx[hid], len(val_ids), cd, w_cfg["sun_type"], w_cfg["sun_params"], device)
        pred_i = fm.apply_post_optics(raw_i, winner, w_cfg["post_params"])

        m_floor = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred_d, cd["gt"].to(device)))
        m_sig = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred_i, pred_d))
        floor_vs_signal_per_mirror[hid] = {
            "r_m": split_table[hid]["r_m"],
            "bin": fm.distance_bin(split_table[hid]["r_m"]),
            "floor_top1_pct": m_floor["top1_rel_err_pct"],
            "signal_top1_pct": m_sig["top1_rel_err_pct"],
            "floor_a50_pct": m_floor["a50_rel_err_pct"],
            "signal_a50_pct": m_sig["a50_rel_err_pct"],
            "floor_kl": m_floor["kl"],
            "signal_kl": m_sig["kl"],
        }

    floor_vs_signal_by_bin: dict[str, Any] = {}
    for bname in ("all", "near", "mid", "far"):
        b_ids = val_ids if bname == "all" else [h for h in val_ids if fm.distance_bin(split_table[h]["r_m"]) == bname]
        if not b_ids:
            continue
        fl_t1 = float(np.median([floor_vs_signal_per_mirror[h]["floor_top1_pct"] for h in b_ids]))
        sg_t1 = float(np.median([floor_vs_signal_per_mirror[h]["signal_top1_pct"] for h in b_ids]))
        fl_a50 = float(np.median([floor_vs_signal_per_mirror[h]["floor_a50_pct"] for h in b_ids]))
        sg_a50 = float(np.median([floor_vs_signal_per_mirror[h]["signal_a50_pct"] for h in b_ids]))
        demote = fl_t1 >= sg_t1
        floor_vs_signal_by_bin[bname] = {
            "n_mirrors": len(b_ids),
            "simulator_floor_top1_median_pct": round(fl_t1, 3),
            "shape_signal_top1_median_pct": round(sg_t1, 3),
            "top1_demoted_to_auxiliary": demote,
            "simulator_floor_a50_median_pct": round(fl_a50, 3),
            "shape_signal_a50_median_pct": round(sg_a50, 3),
        }
        print(
            f"  [Floor vs Signal | {bname:4s} n={len(b_ids):2d}] "
            f"Top1 floor={fl_t1:5.2f}% vs signal={sg_t1:5.2f}% -> demote={demote} | "
            f"A50 floor={fl_a50:5.2f}% vs signal={sg_a50:5.2f}%",
            flush=True,
        )

    # Phase 8: Per-image weather/CSR jitter (+/-0.5 mrad) marginalization & 90% coverage check on Val
    jitter_sd = 0.5  # mrad (LEDGER.md Open #1: +/- 0.4-0.6 mrad)
    # 3-point Gauss-Hermite quadrature for marginalized mean flux + 9 quantiles for 90% interval
    gh_deltas = [-math.sqrt(1.5) * jitter_sd, 0.0, math.sqrt(1.5) * jitter_sd]
    gh_weights = [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0]
    q_probs = np.linspace(0.05, 0.95, 9)
    q_deltas = [float(stats.norm.ppf(p) * jitter_sd) for p in q_probs]

    def jitter_sun(delta_mrad: float) -> dict[str, float]:
        sp = dict(w_cfg["sun_params"])
        if w_cfg["sun_type"] == "gaussian":
            sp["sigma_eff_mrad"] = max(0.3, sp["sigma_eff_mrad"] + delta_mrad)
        else:
            sp["sigma_slope_mrad"] = max(0.0, sp["sigma_slope_mrad"] + delta_mrad)
        return sp

    marg_kl_list, base_kl_list = [], []
    cov90_top1_hits, cov90_a50_hits, total_imgs = 0, 0, 0
    for hid in val_ids:
        cd = cal_data[hid]
        gt = cd["gt"].to(device)
        p_gt = fm.normalize_density(gt)
        k_top1 = max(1, int(round(0.01 * gt.shape[-2] * gt.shape[-1])))
        k_anc = max(1, int(round(0.001 * gt.shape[-2] * gt.shape[-1])))
        px_area = (fm.CROP_M ** 2) / float(gt.shape[-2] * gt.shape[-1])
        top1_gt = torch.topk(p_gt.reshape(gt.shape[0], -1), k_top1, dim=-1).values.mean(dim=-1)
        anc_gt = torch.topk(p_gt.reshape(gt.shape[0], -1), k_anc, dim=-1).values.mean(dim=-1).view(-1, 1, 1)
        a50_gt = (p_gt >= 0.50 * anc_gt).float().sum(dim=(-2, -1)) * px_area

        # Marginalized density via 3-pt GH
        p_marg = torch.zeros_like(p_gt)
        for d, wt in zip(gh_deltas, gh_weights):
            raw = trace_one_mirror_in_group(sc_defl, id_to_idx[hid], len(all_ids), cd, w_cfg["sun_type"], jitter_sun(d), device)
            pred = fm.apply_post_optics(raw, winner, w_cfg["post_params"])
            p_marg = p_marg + wt * fm.normalize_density(pred)
        m_marg = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(p_marg, gt))
        marg_kl_list.append(m_marg["kl"])
        base_kl_list.append(val_per_mirror[winner][hid]["kl"])

        # 90% interval from 9-quantile jitter ensemble (5% to 95%)
        t1_ens, a50_ens = [], []
        for d in q_deltas:
            raw = trace_one_mirror_in_group(sc_defl, id_to_idx[hid], len(all_ids), cd, w_cfg["sun_type"], jitter_sun(d), device)
            pred = fm.apply_post_optics(raw, winner, w_cfg["post_params"])
            p_h = fm.normalize_density(pred)
            t1_h = torch.topk(p_h.reshape(gt.shape[0], -1), k_top1, dim=-1).values.mean(dim=-1)
            anc_h = torch.topk(p_h.reshape(gt.shape[0], -1), k_anc, dim=-1).values.mean(dim=-1).view(-1, 1, 1)
            a50_h = (p_h >= 0.50 * anc_h).float().sum(dim=(-2, -1)) * px_area
            t1_ens.append(t1_h)
            a50_ens.append(a50_h)
        t1_stack = torch.stack(t1_ens, dim=0)   # [9, N]
        a50_stack = torch.stack(a50_ens, dim=0)
        cov90_top1_hits += int(((top1_gt >= t1_stack.min(dim=0).values) & (top1_gt <= t1_stack.max(dim=0).values)).sum().item())
        cov90_a50_hits += int(((a50_gt >= a50_stack.min(dim=0).values) & (a50_gt <= a50_stack.max(dim=0).values)).sum().item())
        total_imgs += int(gt.shape[0])

    jitter_report = {
        "jitter_sd_mrad": jitter_sd,
        "base_val_kl_mean": round(float(np.mean(base_kl_list)), 6),
        "marginalized_val_kl_mean": round(float(np.mean(marg_kl_list)), 6),
        "kl_wilcoxon_marg_vs_base": paired_wilcoxon(marg_kl_list, base_kl_list),
        "cov90_top1_pct": round(100.0 * cov90_top1_hits / max(total_imgs, 1), 2),
        "cov90_a50_pct": round(100.0 * cov90_a50_hits / max(total_imgs, 1), 2),
        "n_val_images": total_imgs,
    }
    print(
        f"  [Weather/CSR jitter +/-{jitter_sd} mrad] KL {jitter_report['base_val_kl_mean']:.5f} -> "
        f"{jitter_report['marginalized_val_kl_mean']:.5f} (p={jitter_report['kl_wilcoxon_marg_vs_base']['p_two_sided']:.4g}) | "
        f"90% cov Top1={jitter_report['cov90_top1_pct']:.1f}%, A50={jitter_report['cov90_a50_pct']:.1f}%",
        flush=True,
    )

    report = {
        "split": args.split,
        "device": str(device),
        "seed": fm.SEED,
        "n_rays": N_RAYS,
        "frames_per_mirror": GATE_B_FRAMES,
        "n_train_mirrors": len(train_ids),
        "n_val_mirrors": len(val_ids),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "final_search_grids": {
            "sigma_eff_mrad": se_grid,
            "sigma_psf_m": psf_grid,
            "gamma": gamma_grid,
            "alpha": alpha_grid,
            "clip_c": clip_c_grid,
            "sigma_post_m": post_grid,
            "buie_csr": csr_grid,
            "buie_slope_mrad": slope_grid,
            "buie_psf_m": h5_psf_grid,
        },
        "candidates": candidates,
        "val_summary": val_summary,
        "pairwise_wilcoxon_val_kl": pairwise_wilcoxon,
        "selection_trace": selection_trace,
        "selected_hypothesis": winner,
        "selected_config": candidates[winner],
        "floor_vs_signal_by_bin": floor_vs_signal_by_bin,
        "floor_vs_signal_per_mirror": floor_vs_signal_per_mirror,
        "weather_csr_jitter_check": jitter_report,
        "val_per_mirror": val_per_mirror,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Gate B report -> {out_path} ({report['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
