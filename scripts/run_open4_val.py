"""Open #4 Val runner: PCA Low-Rank Gaussian Prior (+ Radial [1/r, r] Ablation) with SVGD / OU-Langevin,
plus fair same-forward-model ARTIST-Ensemble uncertainty baseline, and optional unified H6 sensitivity.

Strictly obeys LEDGER.md v6.4:
- Independent per-split Train->Val execution with hard split_loader.assert_no_leakage guards (zero Test access).
- Hyperparameters selected uniformly by Val 3D normal RMSE (float64 atan2) across all methods.
- Evaluates on exact Gate A PAINT balanced (primary) + azimuth & high_variance unseen-angle test pools,
  averaging over the same 5 deterministic K=1, 2 draws per Val mirror.
- Computes 3D normal RMSE, NURBS z MAE, 3D/flux 90% predictive interval coverage (empirical Weibull & Student-t),
  exact empirical CRPS (3D z, 3D slope, relative Top-1%, relative A50%), unseen-angle posterior-predictive flux,
  and directional paired Wilcoxon tests (including LEDGER v6.4 non-inferiority at delta_KL=0.015,
  delta_FluxAcc=2.0 pp, delta_Top1=2.0 pp on non-demoted splits; A50% reported without NI gate).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Import forward_models first (loads artist.flux.bitmap before artist.nurbs.surfaces to avoid artist-csp 2.0 circular import)
import forward_models as fm
import pca_prior as pp
import posterior_samplers as ps
import split_loader as sl
from artist.flux import bitmap
from artist.geometry.transforms import perform_canting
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
from run_gate_a import (
    MANIFEST_PATH,
    N_DRAWS,
    N_RAYS_EVAL,
    N_RAYS_OPT,
    NURBS_CACHE_PATH,
    compute_normal_and_z_errors,
    prepare_paint_split_tensors,
)

# LEDGER.md v6.4 locked non-inferiority margins (vs Val-3D-selected Pure ARTIST)
DELTA_KL = 0.015
DELTA_FLUX_ACC_PP = 2.0
DELTA_TOP1_PP = 2.0

PCA_DIMS = (8, 16, 32)
PCA_BETAS = (10.0, 35.0, 120.0)
SVGD_STEPS = 50
SVGD_LR = 0.08
LANGEVIN_STEPS = 50
LANGEVIN_ETA = 0.08

ARTIST_ENS_SIGMA_MM = (0.15, 0.4, 1.0)
ARTIST_ENS_LRS = (5e-5, 1e-4)
ARTIST_ENS_STEPS = 50
ARTIST_ENS_WS = 0.20
ARTIST_ENS_WI = 0.05


def build_chunk_scenarios(
    val_ids: list[str],
    chunk_mirrors: int,
    n_draws: int,
    n_particles: int,
    manifest: dict[str, Any],
    n_rays: int,
    device: torch.device,
) -> list[tuple[list[int], Scenario]]:
    """Build chunked replicated Scenarios where each Val mirror has (n_draws * n_particles) copies."""
    tower_path = Path(manifest["tower_measurements"])
    pp_cfg, planar_cfg, cyl_cfg = extract_paint_tower_measurements(tower_path, device=device)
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

    chunks: list[tuple[list[int], Scenario]] = []
    for start in range(0, len(val_ids), chunk_mirrors):
        v_indices = list(range(start, min(start + chunk_mirrors, len(val_ids))))
        paths = []
        for vi in v_indices:
            hid = val_ids[vi]
            p_path = Path(manifest["heliostats"][hid]["properties"])
            for d in range(n_draws):
                for p in range(n_particles):
                    paths.append((f"{hid}_d{d}_p{p}", p_path))
        hlist, proto = extract_paint_heliostats_ideal_surface(
            paths=paths,
            power_plant_position=pp_cfg.power_plant_position,
            number_of_nurbs_control_points=torch.tensor([8, 8], device=device),
            device=device,
        )
        with tempfile.TemporaryDirectory() as td:
            hp = Path(td) / f"chunk_{start}.h5"
            H5ScenarioGenerator(hp, pp_cfg, planar_cfg, cyl_cfg, ls_cfg, hlist, proto).generate_scenario()
            with h5py.File(hp, "r") as f:
                sc = Scenario.load_scenario_from_hdf5(
                    scenario_file=f,
                    number_of_surface_points_per_facet=torch.tensor(fm.SURF_PTS, device=device),
                    device=device,
                )
        # Mandatory actuator soft-limit relaxation (prevents branch-2 flip -> zero flux at extreme azimuths)
        act = sc.heliostat_field.heliostat_groups[0].kinematics.actuators
        act.non_optimizable_parameters[:, indices.actuator_min_motor_position] = -1e6
        act.non_optimizable_parameters[:, indices.actuator_max_motor_position] = 1e6
        chunks.append((v_indices, sc))
    return chunks


def _slice_chunk_train_tensors(
    train_k: dict[str, torch.Tensor],
    v_indices: list[int],
    n_draws: int,
    n_particles: int,
    k_shot: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice and repeat K-shot train tensors for a chunk: [C*D*P*K, ...]."""
    c_len = len(v_indices)
    start_md = v_indices[0] * n_draws
    end_md = (v_indices[-1] + 1) * n_draws
    assert v_indices == list(range(v_indices[0], v_indices[-1] + 1)), "v_indices must be contiguous"
    out = []
    for key in ("gt", "inc", "tidx", "tc"):
        t = train_k[key][start_md * k_shot : end_md * k_shot]
        # Reshape [C*D, K, ...] -> repeat along particle dim -> [C*D*P*K, ...]
        rest = t.shape[1:]
        t_rep = (
            t.reshape(c_len * n_draws, 1, k_shot, *rest)
            .expand(c_len * n_draws, n_particles, k_shot, *rest)
            .reshape(c_len * n_draws * n_particles * k_shot, *rest)
            .to(device)
        )
        out.append(t_rep)
    return out[0], out[1], out[2], out[3]


def _trace_and_kl_per_particle(
    sc: Scenario,
    ctrl_pts: torch.Tensor,          # [N_surf, 4, 8, 8, 3]
    eval_pts: torch.Tensor,          # [N_surf*K, 4, 2500, 2]
    gt_tr: torch.Tensor,             # [N_surf*K, 256, 256]
    inc_tr: torch.Tensor,
    tidx_tr: torch.Tensor,
    aim_tr: torch.Tensor,
    k_shot: int,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    kl_loss_fn: KLDivergenceLoss,
    device: torch.device,
) -> torch.Tensor:
    """Differentiably raytrace N_surf surfaces across K images and return SUM of KL over K [N_surf]."""
    hg = sc.heliostat_field.heliostat_groups[0]
    n_surf = ctrl_pts.shape[0]
    mask = torch.full((n_surf,), k_shot, dtype=torch.int32, device=device)
    hg.nurbs_control_points = ctrl_pts
    hg.activate_heliostats(active_heliostats_mask=mask, device=device)
    nurbs = NURBSSurfaces(degrees=hg.nurbs_degrees, control_points=hg.active_nurbs_control_points, device=device)
    pts, nrms = nurbs.calculate_surface_points_and_normals(
        evaluation_points=eval_pts,
        canting=hg.active_canting,
        facet_translations=hg.active_facet_translations,
        device=device,
    )
    hg.active_surface_points = pts.reshape(n_surf * k_shot, -1, 4)
    hg.active_surface_normals = nrms.reshape(n_surf * k_shot, -1, 4)
    hg.align_surfaces_with_incident_ray_directions(
        aim_points=aim_tr,
        incident_ray_directions=inc_tr,
        active_heliostats_mask=mask,
        device=device,
    )
    rt = HeliostatRayTracer(
        scenario=sc,
        heliostat_group=hg,
        blocking_active=False,
        batch_size=min(n_surf * k_shot, 96),
        random_seed=fm.SEED,
        bitmap_resolution=torch.tensor(fm.BITMAP_RES, device=device),
        dni=None,
    )
    pred_full, _, _, _ = rt.trace_rays(
        incident_ray_directions=inc_tr,
        active_heliostats_mask=mask,
        target_area_indices=tidx_tr,
        device=device,
    )
    pred_crop = bitmap.crop_flux_distributions_around_center(
        flux_distributions=pred_full,
        solar_tower=sc.solar_tower,
        target_area_indices=tidx_tr,
        device=device,
    )
    assert (pred_crop.detach().sum(dim=(-2, -1)) > 0).all(), "Zero-flux raytrace detected during sampling!"
    pred_opt = fm.apply_post_optics(pred_crop, fwd_h, fwd_cfg["post_params"])
    # Sum over K observed images (exact Bayesian log-likelihood scaling with K)
    kl_sum = kl_loss_fn(prediction=pred_opt, ground_truth=gt_tr, reduction_dimensions=(1, 2)).reshape(n_surf, k_shot).sum(dim=1)
    return kl_sum


def run_pca_posterior_sampling(
    chunks: list[tuple[list[int], Scenario]],
    val_ids: list[str],
    split_table: dict[str, dict[str, Any]],
    cache: dict[str, Any],
    prior: pp.PCAGaussianPrior,
    train_k: dict[str, torch.Tensor],
    k_shot: int,
    n_draws: int,
    n_particles: int,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    sampler_kind: str,               # "svgd" or "langevin"
    beta: float,
    n_steps: int,
    step_lr: float,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Run SVGD or OU-Langevin in whitened PCA latent space; returns particle control points [N_val, D, P, 4, 8, 8, 3] on CPU."""
    t0 = time.perf_counter()
    prior_dev = prior.to(device)
    kl_loss_fn = KLDivergenceLoss()
    d_lat = prior.latent_dim
    all_cp = torch.empty((len(val_ids), n_draws, n_particles, 4, 8, 8, 3), dtype=torch.float32)

    for chunk_idx, (v_indices, sc) in enumerate(chunks):
        c_len = len(v_indices)
        m_chunk = c_len * n_draws
        n_surf = m_chunk * n_particles
        sc.light_sources.light_source_list[0].number_of_rays = N_RAYS_OPT
        fm.set_sun_distribution(sc, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device)

        gt_tr, inc_tr, tidx_tr, aim_tr = _slice_chunk_train_tensors(
            train_k, v_indices, n_draws, n_particles, k_shot, device
        )
        ideal_xy = torch.stack(
            [cache["mirrors"][val_ids[vi]]["ideal_cp"][..., :2] for vi in v_indices for _ in range(n_draws * n_particles)],
            dim=0,
        ).to(device)  # [N_surf, 4, 8, 8, 2]
        r_m = torch.tensor(
            [split_table[val_ids[vi]]["r_m"] for vi in v_indices for _ in range(n_draws)],
            dtype=torch.float32,
            device=device,
        ).view(m_chunk, 1)  # [M_chunk, 1]

        hg = sc.heliostat_field.heliostat_groups[0]
        # Micro-batch along K when n_surf * k_shot > 360 to stay safely inside 24 GB VRAM (exact sum of per-image grads)
        k_chunk = min(k_shot, max(1, 180 // n_surf)) if n_surf * k_shot > 360 else k_shot
        eval_pts_base = (
            create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
            .unsqueeze(0)
            .unsqueeze(0)
        )

        # Deterministic per-chunk initialization from exact prior N(0, I_d)
        gen = torch.Generator(device=device).manual_seed(fm.SEED + 1000 * k_shot + chunk_idx * 17)
        theta = torch.randn((m_chunk, n_particles, d_lat), dtype=torch.float32, device=device, generator=gen)

        if sampler_kind == "svgd":
            updater = ps.BatchedSVGDUpdater((m_chunk, n_particles, d_lat), lr=step_lr, device=device)
        else:
            updater = None

        for step in range(n_steps):
            if k_chunk >= k_shot:
                eval_pts = eval_pts_base.expand(n_surf * k_shot, hg.number_of_facets_per_heliostat, -1, -1)
                theta_req = theta.detach().requires_grad_(True)
                z_dec = prior_dev.decode(theta_req, r_m=r_m).reshape(n_surf, 4, 8, 8, 1)
                ctrl_pts = torch.cat([ideal_xy, z_dec], dim=-1)
                kl_sum = _trace_and_kl_per_particle(
                    sc, ctrl_pts, eval_pts, gt_tr, inc_tr, tidx_tr, aim_tr, k_shot, fwd_h, fwd_cfg, kl_loss_fn, device
                )
                # Negative log-likelihood summed across all independent particles: exact gradient per particle
                nll_total = (beta * kl_sum).sum()
                (grad_nll,) = torch.autograd.grad(nll_total, theta_req)
                lik_grad = -grad_nll.detach()  # grad_theta log p(y | theta)
            else:
                grad_acc = torch.zeros_like(theta)
                for k0 in range(0, k_shot, k_chunk):
                    k1 = min(k0 + k_chunk, k_shot)
                    ks_sub = k1 - k0
                    gt_sub = gt_tr.reshape(n_surf, k_shot, *gt_tr.shape[1:])[:, k0:k1].reshape(n_surf * ks_sub, *gt_tr.shape[1:])
                    inc_sub = inc_tr.reshape(n_surf, k_shot, *inc_tr.shape[1:])[:, k0:k1].reshape(n_surf * ks_sub, *inc_tr.shape[1:])
                    tidx_sub = tidx_tr.reshape(n_surf, k_shot)[:, k0:k1].reshape(n_surf * ks_sub)
                    aim_sub = aim_tr.reshape(n_surf, k_shot, *aim_tr.shape[1:])[:, k0:k1].reshape(n_surf * ks_sub, *aim_tr.shape[1:])
                    eval_sub = eval_pts_base.expand(n_surf * ks_sub, hg.number_of_facets_per_heliostat, -1, -1)
                    theta_req = theta.detach().requires_grad_(True)
                    z_dec = prior_dev.decode(theta_req, r_m=r_m).reshape(n_surf, 4, 8, 8, 1)
                    ctrl_pts = torch.cat([ideal_xy, z_dec], dim=-1)
                    kl_sub = _trace_and_kl_per_particle(
                        sc, ctrl_pts, eval_sub, gt_sub, inc_sub, tidx_sub, aim_sub, ks_sub, fwd_h, fwd_cfg, kl_loss_fn, device
                    )
                    (g_sub,) = torch.autograd.grad((beta * kl_sub).sum(), theta_req)
                    grad_acc = grad_acc + g_sub.detach()
                lik_grad = -grad_acc

            if sampler_kind == "svgd":
                score = lik_grad - theta.detach()
                lr_scale = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * step / float(n_steps)))
                theta = updater.step(theta.detach(), score, lr_scale=lr_scale)
            elif sampler_kind == "langevin":
                # Mild cosine eta schedule over second half for low discretization bias
                eta_t = step_lr * (0.4 + 0.6 * 0.5 * (1.0 + math.cos(math.pi * step / float(n_steps))))
                theta = ps.ou_langevin_step(theta.detach(), lik_grad, eta=eta_t, generator=gen)
            else:
                raise ValueError(f"Unknown sampler_kind={sampler_kind!r}")

        with torch.no_grad():
            z_final = prior_dev.decode(theta, r_m=r_m).reshape(n_surf, 4, 8, 8, 1)
            cp_final = torch.cat([ideal_xy, z_final], dim=-1).reshape(c_len, n_draws, n_particles, 4, 8, 8, 3).cpu()
            for local_i, vi in enumerate(v_indices):
                all_cp[vi] = cp_final[local_i]

    if device.type == "cuda":
        torch.cuda.synchronize()
    return all_cp, time.perf_counter() - t0


def _smooth_random_z_init(
    shape: tuple[int, int, int, int],  # [N_surf, 4, 8, 8]
    sigma_mm: float,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    """Zero-mean spatially smooth random NURBS z initialization (no Train mirror data used)."""
    raw = torch.randn(shape, dtype=torch.float32, device=device, generator=generator)
    # Apply light 3x3 average smoothing 3x over each 8x8 facet so initial facets are physically smooth
    x = raw.reshape(-1, 1, 8, 8)
    for _ in range(3):
        x = torch.nn.functional.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
    x = x.reshape(shape)
    x = x - x.mean(dim=(-2, -1), keepdim=True)
    x = x / x.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    return x * (sigma_mm * 1e-3)


def run_artist_ensemble(
    chunks: list[tuple[list[int], Scenario]],
    val_ids: list[str],
    cache: dict[str, Any],
    train_k: dict[str, torch.Tensor],
    k_shot: int,
    n_draws: int,
    n_particles: int,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    sigma_init_mm: float,
    lr: float,
    n_steps: int,
    weight_smooth: float,
    weight_ideal: float,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Multi-start Pure ARTIST ensemble baseline (same forward model, NO shape prior)."""
    t0 = time.perf_counter()
    kl_loss_fn = KLDivergenceLoss()
    smooth_reg = SmoothnessRegularizer(reduction_dimensions=(1,))
    ideal_reg = IdealSurfaceRegularizer(reduction_dimensions=(1,))
    all_cp = torch.empty((len(val_ids), n_draws, n_particles, 4, 8, 8, 3), dtype=torch.float32)

    for chunk_idx, (v_indices, sc) in enumerate(chunks):
        c_len = len(v_indices)
        n_surf = c_len * n_draws * n_particles
        sc.light_sources.light_source_list[0].number_of_rays = N_RAYS_OPT
        fm.set_sun_distribution(sc, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device)

        gt_tr, inc_tr, tidx_tr, aim_tr = _slice_chunk_train_tensors(
            train_k, v_indices, n_draws, n_particles, k_shot, device
        )
        orig_ctrl = torch.stack(
            [cache["mirrors"][val_ids[vi]]["ideal_cp"] for vi in v_indices for _ in range(n_draws * n_particles)],
            dim=0,
        ).to(device)

        gen = torch.Generator(device=device).manual_seed(fm.SEED + 5000 * k_shot + chunk_idx * 31)
        init_ctrl = orig_ctrl.clone()
        init_ctrl[..., 2] = _smooth_random_z_init((n_surf, 4, 8, 8), sigma_init_mm, device, gen)
        # Keep outer edges at 0 to align with SurfaceReconstructor.lock_control_points_on_outer_edges
        init_ctrl[:, :, 0, :, 2] = 0.0
        init_ctrl[:, :, -1, :, 2] = 0.0
        init_ctrl[:, :, :, 0, 2] = 0.0
        init_ctrl[:, :, :, -1, 2] = 0.0

        hg = sc.heliostat_field.heliostat_groups[0]
        eval_pts = (
            create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(n_surf * k_shot, hg.number_of_facets_per_heliostat, -1, -1)
        )

        ctrl_param = init_ctrl.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([ctrl_param], lr=lr)

        for _ in range(n_steps):
            opt.zero_grad()
            kl_sum = _trace_and_kl_per_particle(
                sc, ctrl_param, eval_pts, gt_tr, inc_tr, tidx_tr, aim_tr, k_shot, fwd_h, fwd_cfg, kl_loss_fn, device
            )
            fl_vec = kl_sum / float(k_shot)  # Exact Gate A per-surface mean KL scaling
            s_vec = smooth_reg(current_control_points=ctrl_param, original_control_points=orig_ctrl, device=device)
            i_vec = ideal_reg(current_control_points=ctrl_param, original_control_points=orig_ctrl, device=device)
            eps = 1e-12
            alpha = weight_smooth * fl_vec.detach() / (s_vec.detach() + eps)
            beta = weight_ideal * fl_vec.detach() / (i_vec.detach() + eps)
            total = (fl_vec + alpha * s_vec + beta * i_vec).sum()
            total.backward()
            ctrl_param.grad = SurfaceReconstructor.lock_control_points_on_outer_edges(
                gradients=ctrl_param.grad, device=device
            )
            opt.step()

        cp_final = ctrl_param.detach().reshape(c_len, n_draws, n_particles, 4, 8, 8, 3).cpu()
        for local_i, vi in enumerate(v_indices):
            all_cp[vi] = cp_final[local_i]

    if device.type == "cuda":
        torch.cuda.synchronize()
    return all_cp, time.perf_counter() - t0


def evaluate_3d_uncertainty(
    particles_cp: torch.Tensor,      # [N_val, D, P, 4, 8, 8, 3] CPU
    val_ids: list[str],
    cache: dict[str, Any],
    degrees: torch.Tensor,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Fast exact 3D evaluation (posterior mean normal RMSE + 3D z/slope 90% coverage & CRPS).

    Uses the exact Scenario NURBS degrees (hg.nurbs_degrees = [3, 3]) to match Gate A & Prior-Mean.
    """
    n_val, n_draws, n_particles = particles_cp.shape[:3]
    degrees = degrees.to(device)
    eval_pts_1 = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0)
        .unsqueeze(0)
    )
    # Subsample 10x10 per facet (400 pts/mirror) for fast exact 3D slope CRPS & coverage, full 50x50 for RMSE
    sub_idx = torch.linspace(0, fm.SURF_PTS[0] * fm.SURF_PTS[1] - 1, 100, dtype=torch.long, device=device)

    per_mirror: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for vi, hid in enumerate(val_ids):
            m_cache = cache["mirrors"][hid]
            gt_cp = m_cache["fitted_cp"].unsqueeze(0).to(device)             # [1, 4, 8, 8, 3]
            gt_z_mm = (gt_cp[0, ..., 2].cpu().numpy().reshape(-1)) * 1000.0  # [256]
            cant = m_cache["canting"].unsqueeze(0).to(device)                # [1, 4, 2, 4]
            trans = m_cache["facet_translations"].unsqueeze(0).to(device)    # [1, 4, 4]
            ep1 = eval_pts_1.expand(1, 4, -1, -1)
            _, n_gt_full = NURBSSurfaces(degrees, gt_cp, device=device).calculate_surface_points_and_normals(
                ep1, canting=cant, facet_translations=trans, device=device
            )
            n_gt_3 = n_gt_full.reshape(1, -1, 4)[..., :3]  # [1, 10000, 3]
            # Un-canted local GT slopes (mrad) on subsampled grid for 3D slope CRPS & coverage
            n_gt_loc = perform_canting(cant, n_gt_full[:, :, sub_idx, :], inverse=True, device=device)[0, :, :, :3]
            sx_gt = (-n_gt_loc[..., 0] / n_gt_loc[..., 2].clamp(min=1e-6) * 1000.0).reshape(-1).cpu().numpy()
            sy_gt = (-n_gt_loc[..., 1] / n_gt_loc[..., 2].clamp(min=1e-6) * 1000.0).reshape(-1).cpu().numpy()
            slopes_gt = np.concatenate([sx_gt, sy_gt], axis=0)  # [800]

            draw_stats = []
            for d in range(n_draws):
                cp_p = particles_cp[vi, d].to(device)                        # [P, 4, 8, 8, 3]
                cp_mean = cp_p.mean(dim=0, keepdim=True)                     # [1, 4, 8, 8, 3]

                # Posterior mean 3D normal RMSE (exact float64 atan2 on full 50x50 grid)
                _, n_mean = NURBSSurfaces(degrees, cp_mean, device=device).calculate_surface_points_and_normals(
                    ep1, canting=cant, facet_translations=trans, device=device
                )
                ang_mean = fm.angular_error_mrad(n_mean.reshape(1, -1, 4)[..., :3], n_gt_3)
                rmse_mean = float(torch.sqrt((ang_mean ** 2).mean()).item())
                z_mae_mm = float(((cp_mean[0, ..., 2] - gt_cp[0, ..., 2]).abs().mean() * 1000.0).item())

                # Particle-level 3D normals on full 50x50 grid (batched over P)
                ep_p = eval_pts_1.expand(n_particles, 4, -1, -1)
                cant_p = cant.expand(n_particles, -1, -1, -1)
                trans_p = trans.expand(n_particles, -1, -1)
                _, n_part = NURBSSurfaces(degrees, cp_p, device=device).calculate_surface_points_and_normals(
                    ep_p, canting=cant_p, facet_translations=trans_p, device=device
                )
                ang_part = fm.angular_error_mrad(
                    n_part.reshape(n_particles, -1, 4)[..., :3], n_gt_3.expand(n_particles, -1, -1)
                )
                rmse_part = float(torch.sqrt((ang_part ** 2).mean(dim=-1)).mean().item())

                # 3D z_local coverage & CRPS (mm)
                z_p_mm = (cp_p[..., 2].cpu().numpy().reshape(n_particles, -1)) * 1000.0  # [P, 256]
                cov_z = ps.interval_coverage_90(z_p_mm, gt_z_mm)
                crps_z = float(ps.ensemble_crps(z_p_mm, gt_z_mm).mean())

                # 3D local normal slope coverage & CRPS (mrad)
                n_p_loc = perform_canting(cant_p, n_part[:, :, sub_idx, :], inverse=True, device=device)[..., :3]
                sx_p = (-n_p_loc[..., 0] / n_p_loc[..., 2].clamp(min=1e-6) * 1000.0).reshape(n_particles, -1).cpu().numpy()
                sy_p = (-n_p_loc[..., 1] / n_p_loc[..., 2].clamp(min=1e-6) * 1000.0).reshape(n_particles, -1).cpu().numpy()
                slopes_p = np.concatenate([sx_p, sy_p], axis=1)  # [P, 800]
                cov_sl = ps.interval_coverage_90(slopes_p, slopes_gt)
                crps_sl = float(ps.ensemble_crps(slopes_p, slopes_gt).mean())

                draw_stats.append({
                    "normal_rmse_mrad": rmse_mean,
                    "particle_normal_rmse_mrad": rmse_part,
                    "z_mae_mm": z_mae_mm,
                    "cov90_z_emp_pct": float(cov_z["cov90_emp"].mean() * 100.0),
                    "cov90_z_t_pct": float(cov_z["cov90_t"].mean() * 100.0),
                    "width90_z_t_mm": float(cov_z["width90_t"].mean()),
                    "crps_z_mm": crps_z,
                    "cov90_slope_emp_pct": float(cov_sl["cov90_emp"].mean() * 100.0),
                    "cov90_slope_t_pct": float(cov_sl["cov90_t"].mean() * 100.0),
                    "width90_slope_t_mrad": float(cov_sl["width90_t"].mean()),
                    "crps_slope_mrad": crps_sl,
                })
            keys = draw_stats[0].keys()
            per_mirror[hid] = {k: round(float(np.mean([ds[k] for ds in draw_stats])), 6) for k in keys}
    return per_mirror


def evaluate_unseen_flux_and_uncertainty(
    particles_cp: torch.Tensor,      # [N_val, D, P, 4, 8, 8, 3] CPU
    chunks: list[tuple[list[int], Scenario]],
    val_ids: list[str],
    unseen_map: dict[str, dict[str, torch.Tensor]],
    geom_per_mirror: dict[str, dict[str, float]],
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Full 100-ray unseen-angle flux & uncertainty evaluation across all P particles (batched on GPU)."""
    _, n_draws, n_particles = particles_cp.shape[:3]
    k_top1 = max(1, int(round(0.01 * fm.BITMAP_RES[0] * fm.BITMAP_RES[1])))
    k_anc = max(1, int(round(0.001 * fm.BITMAP_RES[0] * fm.BITMAP_RES[1])))
    px_area = (fm.CROP_M ** 2) / float(fm.BITMAP_RES[0] * fm.BITMAP_RES[1])

    per_mirror: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for v_indices, sc in chunks:
            sc.light_sources.light_source_list[0].number_of_rays = N_RAYS_EVAL
            fm.set_sun_distribution(sc, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device)
            hg = sc.heliostat_field.heliostat_groups[0]
            c_len = len(v_indices)
            n_total = c_len * n_draws * n_particles

            # Load all particle control points in this chunk and compute surface points/normals once
            cp_chunk = torch.stack([particles_cp[vi] for vi in v_indices], dim=0).reshape(n_total, 4, 8, 8, 3).to(device)
            eval_pts = (
                create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
                .unsqueeze(0)
                .unsqueeze(0)
                .expand(n_total, hg.number_of_facets_per_heliostat, -1, -1)
            )
            pts, nrms = NURBSSurfaces(hg.nurbs_degrees, cp_chunk, device=device).calculate_surface_points_and_normals(
                eval_pts, canting=hg.canting, facet_translations=hg.facet_translations, device=device
            )
            hg.surface_points = pts.reshape(n_total, -1, 4)
            hg.surface_normals = nrms.reshape(n_total, -1, 4)

            for local_i, vi in enumerate(v_indices):
                hid = val_ids[vi]
                cd = unseen_map[hid]
                gt_flux = cd["gt"].to(device)     # [N_u, 256, 256]
                n_u = gt_flux.shape[0]
                p_gt = fm.normalize_density(gt_flux)
                top1_gt = torch.topk(p_gt.reshape(n_u, -1), k_top1, dim=-1).values.mean(dim=-1).cpu().numpy()
                anc_gt = torch.topk(p_gt.reshape(n_u, -1), k_anc, dim=-1).values.mean(dim=-1).view(n_u, 1, 1)
                a50_gt = ((p_gt >= 0.50 * anc_gt).float().sum(dim=(-2, -1)) * px_area).cpu().numpy()

                inc_1 = cd["inc"].to(device)
                tidx_1 = cd["tidx"].to(device)
                tc_1 = cd["tc"].to(device)

                draw_metrics = []
                # Sub-batch particles (<= 8 at a time) so DistortionDataset stays safely < 2 GB on 24 GB GPU
                p_batch = min(n_particles, 8)
                for d in range(n_draws):
                    slot_base = (local_i * n_draws + d) * n_particles
                    pred_dens_list = []
                    top1_list = []
                    a50_list = []

                    # Common Random Numbers seed per draw across chunks
                    torch.manual_seed(fm.SEED + d)
                    if device.type == "cuda":
                        torch.cuda.manual_seed_all(fm.SEED + d)

                    for p0 in range(0, n_particles, p_batch):
                        p1 = min(p0 + p_batch, n_particles)
                        pb = p1 - p0
                        mask = torch.zeros(n_total, dtype=torch.int32, device=device)
                        mask[slot_base + p0 : slot_base + p1] = n_u
                        inc_b = inc_1.unsqueeze(0).expand(pb, -1, -1).reshape(pb * n_u, -1)
                        tidx_b = tidx_1.unsqueeze(0).expand(pb, -1).reshape(pb * n_u)
                        tc_b = tc_1.unsqueeze(0).expand(pb, -1, -1).reshape(pb * n_u, -1)

                        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
                        hg.align_surfaces_with_incident_ray_directions(
                            aim_points=tc_b,
                            incident_ray_directions=inc_b,
                            active_heliostats_mask=mask,
                            device=device,
                        )
                        rt = HeliostatRayTracer(
                            scenario=sc,
                            heliostat_group=hg,
                            blocking_active=False,
                            batch_size=min(pb * n_u, 64),
                            random_seed=fm.SEED,
                            bitmap_resolution=torch.tensor(fm.BITMAP_RES, device=device),
                            dni=None,
                        )
                        pred_full, _, _, _ = rt.trace_rays(
                            incident_ray_directions=inc_b,
                            active_heliostats_mask=mask,
                            target_area_indices=tidx_b,
                            device=device,
                        )
                        pred_crop = bitmap.crop_flux_distributions_around_center(
                            flux_distributions=pred_full,
                            solar_tower=sc.solar_tower,
                            target_area_indices=tidx_b,
                            device=device,
                        )
                        assert (pred_crop.sum(dim=(-2, -1)) > 0).all(), f"Zero-flux eval for {hid} d={d}"
                        pred_opt = fm.apply_post_optics(pred_crop, fwd_h, fwd_cfg["post_params"])
                        p_hat = fm.normalize_density(pred_opt).reshape(pb, n_u, fm.BITMAP_RES[0], fm.BITMAP_RES[1])
                        pred_dens_list.append(p_hat)

                        t1_b = torch.topk(p_hat.reshape(pb * n_u, -1), k_top1, dim=-1).values.mean(dim=-1).reshape(pb, n_u)
                        anc_b = torch.topk(p_hat.reshape(pb * n_u, -1), k_anc, dim=-1).values.mean(dim=-1).view(pb, n_u, 1, 1)
                        a50_b = (p_hat >= 0.50 * anc_b).float().sum(dim=(-2, -1)) * px_area
                        top1_list.append(t1_b.cpu().numpy())
                        a50_list.append(a50_b.cpu().numpy())

                    # Posterior predictive mean flux density [N_u, H, W]
                    p_all = torch.cat(pred_dens_list, dim=0)   # [P, N_u, H, W]
                    p_pred_mean = p_all.mean(dim=0)            # [N_u, H, W]
                    m_flux = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(p_pred_mean, gt_flux))

                    # Flux uncertainty over P particles
                    t1_ens = np.concatenate(top1_list, axis=0)   # [P, N_u]
                    a50_ens = np.concatenate(a50_list, axis=0)   # [P, N_u]
                    cov_t1 = ps.interval_coverage_90(t1_ens, top1_gt)
                    cov_a50 = ps.interval_coverage_90(a50_ens, a50_gt)
                    crps_t1_rel = ps.ensemble_crps(t1_ens / np.maximum(top1_gt[None, :], 1e-12), np.ones(n_u)) * 100.0
                    crps_a50_rel = ps.ensemble_crps(a50_ens / np.maximum(a50_gt[None, :], 1e-6), np.ones(n_u)) * 100.0

                    m_flux["cov90_top1_emp_pct"] = float(cov_t1["cov90_emp"].mean() * 100.0)
                    m_flux["cov90_top1_t_pct"] = float(cov_t1["cov90_t"].mean() * 100.0)
                    m_flux["cov90_a50_emp_pct"] = float(cov_a50["cov90_emp"].mean() * 100.0)
                    m_flux["cov90_a50_t_pct"] = float(cov_a50["cov90_t"].mean() * 100.0)
                    m_flux["crps_top1_rel_pct"] = float(crps_t1_rel.mean())
                    m_flux["crps_a50_rel_pct"] = float(crps_a50_rel.mean())
                    draw_metrics.append(m_flux)

                keys = draw_metrics[0].keys()
                merged = dict(geom_per_mirror[hid])
                for k in keys:
                    merged[k] = round(float(np.mean([dm[k] for dm in draw_metrics])), 6)
                per_mirror[hid] = merged
    return per_mirror


def summarize_open4_by_bin(
    per_mirror: dict[str, dict[str, float]],
    val_ids: list[str],
    split_table: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    sample_keys = list(next(iter(per_mirror.values())).keys())
    for bname in ("all", "near", "mid", "far"):
        b_ids = val_ids if bname == "all" else [h for h in val_ids if fm.distance_bin(split_table[h]["r_m"]) == bname]
        if not b_ids:
            continue
        entry: dict[str, Any] = {"n_mirrors": len(b_ids)}
        for k in sample_keys:
            vals = [per_mirror[h][k] for h in b_ids]
            entry[f"{k}_mean"] = round(float(np.mean(vals)), 5)
            entry[f"{k}_median"] = round(float(np.median(vals)), 5)
        out[bname] = entry
    return out


def compare_methods_directional(
    cand_pm: dict[str, dict[str, float]],
    base_pm: dict[str, dict[str, float]],
    val_ids: list[str],
    split_table: dict[str, dict[str, Any]],
    *,
    ni_deltas: dict[str, float | None] | None = None,
    crps_vs_det_pairs: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Per-bin directional paired Wilcoxon tests (including LEDGER v6.4 non-inferiority checks)."""
    metric_specs = [
        ("normal_rmse_mrad", False),
        ("z_mae_mm", False),
        ("kl", False),
        ("flux_acc_pct", True),
        ("top1_rel_err_pct", False),
        ("a50_rel_err_pct", False),
    ]
    out: dict[str, Any] = {}
    for bname in ("all", "near", "mid", "far"):
        b_ids = val_ids if bname == "all" else [h for h in val_ids if fm.distance_bin(split_table[h]["r_m"]) == bname]
        if not b_ids:
            continue
        b_out: dict[str, Any] = {}
        for m, hib in metric_specs:
            if m in cand_pm[b_ids[0]] and m in base_pm[b_ids[0]]:
                delta = ni_deltas.get(m) if ni_deltas is not None else None
                b_out[m] = ps.paired_wilcoxon_directional(
                    [cand_pm[h][m] for h in b_ids],
                    [base_pm[h][m] for h in b_ids],
                    higher_is_better=hib,
                    non_inferiority_delta=delta,
                )
        if crps_vs_det_pairs:
            for c_key, b_key in crps_vs_det_pairs:
                if c_key in cand_pm[b_ids[0]] and b_key in base_pm[b_ids[0]]:
                    b_out[f"{c_key}_vs_{b_key}"] = ps.paired_wilcoxon_directional(
                        [cand_pm[h][c_key] for h in b_ids],
                        [base_pm[h][b_key] for h in b_ids],
                        higher_is_better=False,
                    )
        out[bname] = b_out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("id_random", "near_far", "east_west"), required=True)
    ap.add_argument(
        "--method",
        choices=("pca_svgd", "pca_langevin", "radial_pca_svgd", "radial_pca_langevin", "artist_ensemble"),
        required=True,
    )
    ap.add_argument("--forward-override", choices=("none", "H6"), default="none")
    ap.add_argument("--n-particles", type=int, default=12)
    ap.add_argument("--chunk-mirrors", type=int, default=3)
    ap.add_argument("--smoke", action="store_true", help="Fast 1-config, 3-mirror end-to-end verification")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(fm.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fm.SEED)
    np.random.seed(fm.SEED)

    gb_path = Path(f"results/gate_b_{args.split}.json")
    ga_path = Path(f"results/gate_a_{args.split}.json")
    pm_path = Path("results/prior_mean_val.json")
    gb = json.loads(gb_path.read_text())
    assert gb["split"] == args.split, f"CROSS-SPLIT LEAKAGE BLOCKED: {gb_path} is for {gb['split']!r}"

    if args.forward_override == "none":
        fwd_h = gb["selected_hypothesis"]
        fwd_cfg = gb["selected_config"]
        suffix = ""
    else:
        fwd_h = "H6"
        fwd_cfg = gb["candidates"]["H6"]
        suffix = "_H6"

    out_path = args.out or Path(f"results/open4_{args.method}_{args.split}{suffix}.json")
    train_ids = sl.get_split_ids(args.split, ("train",))
    val_ids = sl.get_split_ids(args.split, ("val",))
    sl.assert_no_leakage(args.split, train_ids, allowed_roles=("train",))
    sl.assert_no_leakage(args.split, val_ids, allowed_roles=("val",))
    assert not (set(train_ids) & set(val_ids))
    if args.smoke:
        val_ids = val_ids[:3]

    split_table = sl.load_split_table(args.split)
    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(NURBS_CACHE_PATH, map_location="cpu", weights_only=False)
    t_all = time.perf_counter()

    print(
        f"=== Open #4 [{args.method} | {args.split} | Fwd={fwd_h}] on {device}: "
        f"Train={len(train_ids)}, Val={len(val_ids)}, P={args.n_particles}, smoke={args.smoke} ===",
        flush=True,
    )

    # Single-copy Scenario just for parsing PAINT calibration frames (identical to run_gate_a)
    from run_gate_b import build_split_scenario

    sc_parse = build_split_scenario(val_ids, manifest, cache, N_RAYS_OPT, device, use_fitted=False)
    nurbs_degrees = sc_parse.heliostat_field.heliostat_groups[0].nurbs_degrees.detach().clone()
    unseen_bal, train_bal = prepare_paint_split_tensors(val_ids, manifest, cache, sc_parse, "balanced", device)
    chunks = build_chunk_scenarios(
        val_ids, args.chunk_mirrors, N_DRAWS, args.n_particles, manifest, N_RAYS_OPT, device
    )

    # Load baseline per-mirror dictionaries (only when using locked Gate B winner and not smoke)
    ga_data = json.loads(ga_path.read_text()) if (ga_path.exists() and args.forward_override == "none") else None
    pm_data = json.loads(pm_path.read_text())["splits"][args.split] if (pm_path.exists() and args.forward_override == "none") else None

    # LEDGER v6.4 non-inferiority deltas (Top-1% only on non-demoted splits or H6 override)
    top1_demoted = bool(args.forward_override == "none" and gb["floor_vs_signal_by_bin"]["all"]["top1_demoted_to_auxiliary"])
    ni_deltas = {
        "kl": DELTA_KL,
        "flux_acc_pct": DELTA_FLUX_ACC_PP,
        "top1_rel_err_pct": None if top1_demoted else DELTA_TOP1_PP,
        "a50_rel_err_pct": None,  # LEDGER v6.4: reported without NI gate
    }

    # Build hyperparameter grid
    is_pca = args.method in ("pca_svgd", "pca_langevin", "radial_pca_svgd", "radial_pca_langevin")
    prior_mode: pp.PriorMode = "radial_pca" if args.method.startswith("radial_") else "pca"
    sampler_kind = "svgd" if args.method.endswith("svgd") else "langevin"

    if is_pca:
        dims = (16,) if args.smoke else PCA_DIMS
        betas = (150.0,) if args.smoke else PCA_BETAS
        priors_by_d = {d: pp.fit_pca_prior(args.split, cache, d, mode=prior_mode) for d in dims}
        n_steps = 15 if args.smoke else (SVGD_STEPS if sampler_kind == "svgd" else LANGEVIN_STEPS)
        step_lr = SVGD_LR if sampler_kind == "svgd" else LANGEVIN_ETA
        grid_cfgs = [
            {"cfg_id": f"d{d}_beta{int(b)}", "latent_dim": d, "beta": b, "steps": n_steps, "lr": step_lr}
            for d in dims
            for b in betas
        ]
    else:
        sigmas = (1.5,) if args.smoke else ARTIST_ENS_SIGMA_MM
        lrs = (5e-5,) if args.smoke else ARTIST_ENS_LRS
        n_steps = 15 if args.smoke else ARTIST_ENS_STEPS
        grid_cfgs = [
            {
                "cfg_id": f"sig{sig}_lr{lr:.0e}",
                "sigma_init_mm": sig,
                "lr": lr,
                "steps": n_steps,
                "weight_smooth": ARTIST_ENS_WS,
                "weight_ideal": ARTIST_ENS_WI,
            }
            for sig in sigmas
            for lr in lrs
        ]

    grid_3d_results: dict[str, dict[str, Any]] = {"K1": {}, "K2": {}}
    selected_balanced: dict[str, Any] = {}
    selected_cfg_objs: dict[str, dict[str, Any]] = {}

    for k_shot in (1, 2):
        k_key = f"K{k_shot}"
        print(f"\n--- Grid Sweep [{args.method} | {args.split} | {k_key} | select by Val 3D RMSE] ---", flush=True)
        best_cid = None
        best_rmse = float("inf")
        best_cp: torch.Tensor | None = None
        best_geom_pm: dict[str, dict[str, float]] | None = None

        for cfg in grid_cfgs:
            cid = cfg["cfg_id"]
            if is_pca:
                cp_all, dt = run_pca_posterior_sampling(
                    chunks=chunks,
                    val_ids=val_ids,
                    split_table=split_table,
                    cache=cache,
                    prior=priors_by_d[cfg["latent_dim"]],
                    train_k=train_bal[k_shot],
                    k_shot=k_shot,
                    n_draws=N_DRAWS,
                    n_particles=args.n_particles,
                    fwd_h=fwd_h,
                    fwd_cfg=fwd_cfg,
                    sampler_kind=sampler_kind,
                    beta=cfg["beta"],
                    n_steps=cfg["steps"],
                    step_lr=cfg["lr"],
                    device=device,
                )
            else:
                cp_all, dt = run_artist_ensemble(
                    chunks=chunks,
                    val_ids=val_ids,
                    cache=cache,
                    train_k=train_bal[k_shot],
                    k_shot=k_shot,
                    n_draws=N_DRAWS,
                    n_particles=args.n_particles,
                    fwd_h=fwd_h,
                    fwd_cfg=fwd_cfg,
                    sigma_init_mm=cfg["sigma_init_mm"],
                    lr=cfg["lr"],
                    n_steps=cfg["steps"],
                    weight_smooth=cfg["weight_smooth"],
                    weight_ideal=cfg["weight_ideal"],
                    device=device,
                )

            geom_pm = evaluate_3d_uncertainty(cp_all, val_ids, cache, nurbs_degrees, device)
            geom_sum = summarize_open4_by_bin(geom_pm, val_ids, split_table)
            rmse_all = geom_sum["all"]["normal_rmse_mrad_mean"]
            grid_3d_results[k_key][cid] = {
                "params": cfg,
                "opt_time_s": round(dt, 2),
                "summary_3d_by_bin": geom_sum,
            }
            print(
                f"  [{k_key} {cid:18s}] 3D={rmse_all:.4f} mrad (med {geom_sum['all']['normal_rmse_mrad_median']:.4f}, "
                f"part {geom_sum['all']['particle_normal_rmse_mrad_mean']:.4f}) | "
                f"cov90_z(emp/t)={geom_sum['all']['cov90_z_emp_pct_mean']:.1f}/{geom_sum['all']['cov90_z_t_pct_mean']:.1f}% | "
                f"crps_z={geom_sum['all']['crps_z_mm_mean']:.3f}mm | "
                f"cov90_sl={geom_sum['all']['cov90_slope_t_pct_mean']:.1f}% ({dt:.1f}s)",
                flush=True,
            )
            if rmse_all < best_rmse:
                best_rmse = rmse_all
                best_cid = cid
                best_cp = cp_all
                best_geom_pm = geom_pm
                selected_cfg_objs[k_key] = cfg
            if device.type == "cuda":
                torch.cuda.empty_cache()

        assert best_cid is not None and best_cp is not None and best_geom_pm is not None
        print(f">>> [{k_key}] Val-3D winner = {best_cid} (3D={best_rmse:.4f} mrad) -> evaluating 100-ray unseen flux...", flush=True)
        t_ev = time.perf_counter()
        full_pm = evaluate_unseen_flux_and_uncertainty(
            best_cp, chunks, val_ids, unseen_bal, best_geom_pm, fwd_h, fwd_cfg, device
        )
        ev_time = time.perf_counter() - t_ev
        full_sum = summarize_open4_by_bin(full_pm, val_ids, split_table)
        print(
            f"  [Balanced {k_key} FULL] 3D={full_sum['all']['normal_rmse_mrad_mean']:.4f} mrad | "
            f"KL={full_sum['all']['kl_mean']:.5f} | Acc={full_sum['all']['flux_acc_pct_mean']:.2f}% | "
            f"Top1={full_sum['all']['top1_rel_err_pct_median']:.2f}% | A50={full_sum['all']['a50_rel_err_pct_median']:.2f}% | "
            f"cov90(t) z={full_sum['all']['cov90_z_t_pct_mean']:.1f}% sl={full_sum['all']['cov90_slope_t_pct_mean']:.1f}% "
            f"T1={full_sum['all']['cov90_top1_t_pct_mean']:.1f}% A50={full_sum['all']['cov90_a50_t_pct_mean']:.1f}% | "
            f"CRPS T1={full_sum['all']['crps_top1_rel_pct_mean']:.2f}% A50={full_sum['all']['crps_a50_rel_pct_mean']:.2f}% ({ev_time:.1f}s)",
            flush=True,
        )

        # Paired directional comparisons vs baselines (when available on same locked forward model)
        comparisons: dict[str, Any] = {}
        if ga_data is not None and not args.smoke:
            ideal_pm = ga_data["baselines_balanced"]["ideal"]["per_mirror"]
            defl_pm = ga_data["baselines_balanced"]["defl_ref"]["per_mirror"]
            cid_pa3 = ga_data["selected_configs_balanced"][k_key]["oracle_best_3d_reference"]["config_id"]
            pa3_pm = ga_data["grid_results_balanced"][k_key][cid_pa3]["per_mirror"]
            cid_pakl = ga_data["selected_configs_balanced"][k_key]["selected_by_val_unseen_kl"]["config_id"]
            pakl_pm = ga_data["grid_results_balanced"][k_key][cid_pakl]["per_mirror"]

            comparisons["vs_ideal"] = compare_methods_directional(full_pm, ideal_pm, val_ids, split_table)
            comparisons["vs_defl_ref"] = compare_methods_directional(full_pm, defl_pm, val_ids, split_table)
            comparisons["vs_pure_artist_val3d"] = compare_methods_directional(
                full_pm,
                pa3_pm,
                val_ids,
                split_table,
                ni_deltas=ni_deltas,
                crps_vs_det_pairs=[
                    ("crps_z_mm", "z_mae_mm"),
                    ("crps_top1_rel_pct", "top1_rel_err_pct"),
                    ("crps_a50_rel_pct", "a50_rel_err_pct"),
                ],
            )
            comparisons["vs_pure_artist_kl"] = compare_methods_directional(full_pm, pakl_pm, val_ids, split_table)

        if pm_data is not None and not args.smoke:
            prior_mean_pm = pm_data["balanced"]["prior_mean"]["per_mirror"]
            comparisons["vs_prior_mean"] = compare_methods_directional(
                full_pm,
                prior_mean_pm,
                val_ids,
                split_table,
                crps_vs_det_pairs=[
                    ("crps_z_mm", "z_mae_mm"),
                    ("crps_top1_rel_pct", "top1_rel_err_pct"),
                    ("crps_a50_rel_pct", "a50_rel_err_pct"),
                ],
            )

        selected_balanced[k_key] = {
            "config_id": best_cid,
            "params": selected_cfg_objs[k_key],
            "eval_time_s": round(ev_time, 2),
            "summary_by_bin": full_sum,
            "comparisons_balanced": comparisons,
            "per_mirror": full_pm,
        }

    # Cross-angle breakdown (PAINT azimuth & high_variance) for Val-3D-selected winning configs
    cross_angle_eval: dict[str, Any] = {}
    if not args.smoke:
        for paint_st in ("azimuth", "high_variance"):
            print(f"\n--- Cross-Angle Breakdown [{args.method} | {args.split} | PAINT {paint_st}] ---", flush=True)
            unseen_st, train_st = prepare_paint_split_tensors(val_ids, manifest, cache, sc_parse, paint_st, device)
            cross_angle_eval[paint_st] = {}
            for k_shot in (1, 2):
                k_key = f"K{k_shot}"
                cfg = selected_cfg_objs[k_key]
                if is_pca:
                    cp_st, dt = run_pca_posterior_sampling(
                        chunks=chunks,
                        val_ids=val_ids,
                        split_table=split_table,
                        cache=cache,
                        prior=priors_by_d[cfg["latent_dim"]],
                        train_k=train_st[k_shot],
                        k_shot=k_shot,
                        n_draws=N_DRAWS,
                        n_particles=args.n_particles,
                        fwd_h=fwd_h,
                        fwd_cfg=fwd_cfg,
                        sampler_kind=sampler_kind,
                        beta=cfg["beta"],
                        n_steps=cfg["steps"],
                        step_lr=cfg["lr"],
                        device=device,
                    )
                else:
                    cp_st, dt = run_artist_ensemble(
                        chunks=chunks,
                        val_ids=val_ids,
                        cache=cache,
                        train_k=train_st[k_shot],
                        k_shot=k_shot,
                        n_draws=N_DRAWS,
                        n_particles=args.n_particles,
                        fwd_h=fwd_h,
                        fwd_cfg=fwd_cfg,
                        sigma_init_mm=cfg["sigma_init_mm"],
                        lr=cfg["lr"],
                        n_steps=cfg["steps"],
                        weight_smooth=cfg["weight_smooth"],
                        weight_ideal=cfg["weight_ideal"],
                        device=device,
                    )
                geom_st = evaluate_3d_uncertainty(cp_st, val_ids, cache, nurbs_degrees, device)
                full_st = evaluate_unseen_flux_and_uncertainty(
                    cp_st, chunks, val_ids, unseen_st, geom_st, fwd_h, fwd_cfg, device
                )
                sum_st = summarize_open4_by_bin(full_st, val_ids, split_table)
                comps_st: dict[str, Any] = {}
                if pm_data is not None:
                    comps_st["vs_ideal"] = compare_methods_directional(
                        full_st, pm_data["cross_angle"][paint_st]["ideal"]["per_mirror"], val_ids, split_table
                    )
                    comps_st["vs_prior_mean"] = compare_methods_directional(
                        full_st, pm_data["cross_angle"][paint_st]["prior_mean"]["per_mirror"], val_ids, split_table
                    )
                cross_angle_eval[paint_st][k_key] = {
                    "config_id": cfg["cfg_id"],
                    "opt_time_s": round(dt, 2),
                    "summary_by_bin": sum_st,
                    "comparisons": comps_st,
                    "per_mirror": full_st,
                }
                print(
                    f"  [{paint_st:13s} {k_key}] 3D={sum_st['all']['normal_rmse_mrad_mean']:.4f} mrad | "
                    f"KL={sum_st['all']['kl_mean']:.5f} | Acc={sum_st['all']['flux_acc_pct_mean']:.2f}% | "
                    f"cov90(t) z={sum_st['all']['cov90_z_t_pct_mean']:.1f}% T1={sum_st['all']['cov90_top1_t_pct_mean']:.1f}%",
                    flush=True,
                )

    report = {
        "split": args.split,
        "method": args.method,
        "forward_override": args.forward_override,
        "forward_hypothesis": fwd_h,
        "forward_config": fwd_cfg,
        "top1_demoted": top1_demoted,
        "non_inferiority_deltas": ni_deltas,
        "device": str(device),
        "seed": fm.SEED,
        "n_train_mirrors": len(train_ids),
        "n_val_mirrors": len(val_ids),
        "n_draws_per_mirror": N_DRAWS,
        "n_particles": args.n_particles,
        "n_rays_opt": N_RAYS_OPT,
        "n_rays_eval": N_RAYS_EVAL,
        "smoke": args.smoke,
        "torch_version": torch.__version__,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "grid_3d_balanced": grid_3d_results,
        "selected_balanced": selected_balanced,
        "cross_angle_eval": cross_angle_eval,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Open #4 report -> {out_path} ({report['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
