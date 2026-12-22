"""E1 core: Faithful reproduction of Peer A (Pargmann et al., Nature Communications 2024) in ARTIST 2.0.

Paper-specified components (docs/E1_PREREG_DRAFT.md Open #6 / E1):
- 7x7 cubic NURBS (degree [3, 3]), initialized at the ideal planar mirror (z = 0).
- In-plane (x, y) control point positions fixed; only local z [M, 4, 7, 7] is optimized with Adam.
- Flux L1 loss with zero-mean and intensity normalization:
    f(I) = (I - mean(I)) / mean(I),   L1(pred, gt) = mean(|f(pred) - f(gt)|)
  (algebraically identical to sum(|p_pred - p_gt|) for p = I / sum(I); resolution-invariant; O(0.20-0.25)
   matching Peer A Fig. 1c).
- L1 regularization on z displacements from the flat plane: w_reg * sum(|z|) per heliostat.
- Supports both A1 (H0: Gaussian sun 2.09 mrad, no PSF/clip) and A2 (split-own calibrated H6).
- Memory-safe micro-batch gradient accumulation along frames so N_RAYS_OPT up to 1500 fits in 24 GB VRAM.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from artist.flux import bitmap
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

import forward_models as fm

E1_N_CTRL = 7
E1_DEGREES = (3, 3)
H0_CFG: dict[str, Any] = {
    "sun_type": "gaussian",
    "sun_params": {"sigma_eff_mrad": 2.09},
    "post_params": {},
}


def peer_a_l1_loss(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Zero-mean, intensity-normalized L1 loss per image [N, H, W] -> [N].

    With f(I) = (I - mean(I)) / max(mean(I), eps), mean(|f(pred) - f(gt)|) equals sum(|p_pred - p_gt|)
    where p = I / sum(I): resolution-invariant and numerically O(0.20-0.25) for ~90% FluxAcc spots.
    """
    mp = pred.mean(dim=(-2, -1), keepdim=True).clamp(min=eps)
    mg = gt.mean(dim=(-2, -1), keepdim=True).clamp(min=eps)
    fp = (pred - mp) / mp
    fg = (gt - mg) / mg
    return (fp - fg).abs().mean(dim=(-2, -1))


def peer_a_l1_reg(z_ctrl: torch.Tensor) -> torch.Tensor:
    """L1 regularization on local z control-point displacements from ideal flat plane [M, 4, 7, 7] -> [M]."""
    return z_ctrl.abs().sum(dim=(1, 2, 3))


def build_7x7_scenario(
    mirror_ids: list[str],
    manifest: dict[str, Any],
    n_rays: int,
    device: torch.device,
    n_reps: int = 1,
) -> tuple[Scenario, torch.Tensor]:
    """Build a multi-heliostat ARTIST Scenario with 7x7 degree-[3,3] ideal planar NURBS."""
    tower_path = Path(manifest["tower_measurements"])
    pp_cfg, planar_cfg, cyl_cfg = extract_paint_tower_measurements(tower_path, device=device)
    paths = []
    for hid in mirror_ids:
        pp_path = Path(manifest["heliostats"][hid]["properties"])
        for rep in range(n_reps):
            name = hid if n_reps == 1 else f"{hid}_d{rep}"
            paths.append((name, pp_path))

    hlist, proto = extract_paint_heliostats_ideal_surface(
        paths=paths,
        power_plant_position=pp_cfg.power_plant_position,
        number_of_nurbs_control_points=torch.tensor([E1_N_CTRL, E1_N_CTRL], device=device),
        device=device,
    )
    ls_cfg = LightSourceListConfig([
        LightSourceConfig(
            light_source_key="sun_1",
            light_source_type=constants.sun_key,
            number_of_rays=int(n_rays),
            distribution_type=constants.light_source_distribution_is_normal,
            mean=0.0,
            covariance=4.3681e-06,  # (2.09 mrad)^2
        )
    ])
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "e1_7x7.h5"
        H5ScenarioGenerator(hp, pp_cfg, planar_cfg, cyl_cfg, ls_cfg, hlist, proto).generate_scenario()
        with h5py.File(hp, "r") as f:
            sc = Scenario.load_scenario_from_hdf5(
                scenario_file=f,
                number_of_surface_points_per_facet=torch.tensor(fm.SURF_PTS, device=device),
                device=device,
            )
    hg = sc.heliostat_field.heliostat_groups[0]
    assert hg.nurbs_degrees.detach().cpu().tolist() == list(E1_DEGREES), hg.nurbs_degrees
    assert tuple(hg.nurbs_control_points.shape[1:]) == (4, E1_N_CTRL, E1_N_CTRL, 3), hg.nurbs_control_points.shape
    # Relax uncalibrated nominal actuator limits to avoid branch-2 zero-flux flips at extreme azimuths
    act = hg.kinematics.actuators
    act.non_optimizable_parameters[:, indices.actuator_min_motor_position] = -1e6
    act.non_optimizable_parameters[:, indices.actuator_max_motor_position] = 1e6
    ideal_cp = hg.nurbs_control_points.detach().clone()
    return sc, ideal_cp


def _trace_batch_l1(
    sc: Scenario,
    ctrl_all: torch.Tensor,          # [M, 4, 7, 7, 3] (requires_grad)
    eval_pts_k: torch.Tensor,        # [M * k_chunk, 4, N, 2]
    gt_k: torch.Tensor,              # [M, K, H, W]
    inc_k: torch.Tensor,             # [M, K, 4]
    tidx_k: torch.Tensor,            # [M, K]
    aim_k: torch.Tensor,             # [M, K, 4]
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    seed: int,
    device: torch.device,
    k_micro: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Forward trace in micro-batches along K; returns detached per-surface mean L1 [M] and differentiable chunks."""
    hg = sc.heliostat_field.heliostat_groups[0]
    m_surf, k_shot = gt_k.shape[0], gt_k.shape[1]
    loss_terms: list[torch.Tensor] = []
    l1_detached = torch.zeros((m_surf,), dtype=torch.float32, device=device)

    for k0 in range(0, k_shot, k_micro):
        k1 = min(k0 + k_micro, k_shot)
        kc = k1 - k0
        mask = torch.full((m_surf,), kc, dtype=torch.int32, device=device)
        gt_mb = gt_k[:, k0:k1].reshape(m_surf * kc, *gt_k.shape[2:])
        inc_mb = inc_k[:, k0:k1].reshape(m_surf * kc, 4)
        tidx_mb = tidx_k[:, k0:k1].reshape(m_surf * kc)
        aim_mb = aim_k[:, k0:k1].reshape(m_surf * kc, 4)

        hg.nurbs_control_points = ctrl_all
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        ev_mb = eval_pts_k[: m_surf * kc]
        nurbs = NURBSSurfaces(degrees=hg.nurbs_degrees, control_points=hg.active_nurbs_control_points, device=device)
        pts, nrms = nurbs.calculate_surface_points_and_normals(
            evaluation_points=ev_mb,
            canting=hg.active_canting,
            facet_translations=hg.active_facet_translations,
            device=device,
        )
        hg.active_surface_points = pts.reshape(m_surf * kc, -1, 4)
        hg.active_surface_normals = nrms.reshape(m_surf * kc, -1, 4)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_mb,
            incident_ray_directions=inc_mb,
            active_heliostats_mask=mask,
            device=device,
        )
        rt = HeliostatRayTracer(
            scenario=sc,
            heliostat_group=hg,
            blocking_active=False,
            batch_size=min(m_surf * kc, 64),
            random_seed=seed,
            bitmap_resolution=torch.tensor(fm.BITMAP_RES, device=device),
            dni=None,
        )
        pred_full, _, _, _ = rt.trace_rays(
            incident_ray_directions=inc_mb,
            active_heliostats_mask=mask,
            target_area_indices=tidx_mb,
            device=device,
        )
        pred_crop = bitmap.crop_flux_distributions_around_center(
            flux_distributions=pred_full,
            solar_tower=sc.solar_tower,
            target_area_indices=tidx_mb,
            device=device,
        )
        pred_opt = fm.apply_post_optics(pred_crop, fwd_h, fwd_cfg["post_params"])
        l1_mb = peer_a_l1_loss(pred_opt, gt_mb).reshape(m_surf, kc).sum(dim=1) / float(k_shot)
        l1_detached += l1_mb.detach()
        loss_terms.append(l1_mb)
    return l1_detached, loss_terms


def run_peer_a_batched(
    sc: Scenario,
    ideal_cp: torch.Tensor,          # [M, 4, 7, 7, 3]
    gt_k: torch.Tensor,              # [M, K, H, W]
    inc_k: torch.Tensor,             # [M, K, 4]
    tidx_k: torch.Tensor,            # [M, K]
    aim_k: torch.Tensor,             # [M, K, 4]
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    *,
    n_rays_opt: int,
    lr: float = 1e-4,
    w_reg: float = 0.2,
    max_epochs: int = 2500,
    log_every: int = 100,
    loss_rel_tol: float = 1e-3,
    tau_cp_m: float | None = None,
    seed: int = fm.SEED,
    k_micro: int | None = None,
    eval_cb: Any = None,
    device: torch.device = torch.device("cuda"),
    init_state: dict[str, Any] | None = None,
    skip_converged_in_trace: bool = True,
) -> dict[str, Any]:
    """Run faithful Peer A Adam optimization for M surfaces in parallel with per-surface convergence stopping.

    When tau_cp_m is None, runs all max_epochs without early stopping (for smoke convergence profiling).
    Uses exact micro-batch gradient accumulation along K so large n_rays_opt (e.g. 1500) never OOMs.
    Supports exact checkpoint continuation via init_state / returned resume_state (preserving Adam moments
    and convergence window state across 2500 -> 5000 -> 10000 epoch tiers).
    """
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    sc.light_sources.light_source_list[0].number_of_rays = int(n_rays_opt)
    fm.set_sun_distribution(sc, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device)
    hg = sc.heliostat_field.heliostat_groups[0]

    m_surf, k_shot = gt_k.shape[0], gt_k.shape[1]
    if k_micro is None:
        # Keep peak rays/autograd activations bounded on 24 GB RTX 4090
        if n_rays_opt >= 1000:
            k_micro = 1
        elif n_rays_opt >= 100:
            k_micro = min(k_shot, 2)
        else:
            k_micro = k_shot

    ideal_xy = ideal_cp[..., :2].detach().to(device)
    gt_d = gt_k.to(device)
    inc_d = inc_k.to(device)
    tidx_d = tidx_k.to(device)
    aim_d = aim_k.to(device)

    eval_pts_k = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(m_surf * k_micro, hg.number_of_facets_per_heliostat, -1, -1)
    )

    if init_state is not None:
        z_init = init_state["z_ctrl"].detach().clone().to(device=device, dtype=torch.float32)
        assert tuple(z_init.shape) == (m_surf, 4, E1_N_CTRL, E1_N_CTRL), z_init.shape
        z_ctrl = z_init.requires_grad_(True)
        opt = torch.optim.Adam([z_ctrl], lr=float(lr))
        opt_state_copy = {
            "param_groups": [dict(pg) for pg in init_state["opt_state"]["param_groups"]],
            "state": {
                k: {sk: (sv.detach().clone() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
                for k, v in init_state["opt_state"]["state"].items()
            },
        }
        opt.load_state_dict(opt_state_copy)
        for g in opt.param_groups:
            g["lr"] = float(lr)
        active = init_state["active"].detach().clone().to(device=device, dtype=torch.bool)
        converged_epoch = list(init_state["converged_epoch"])
        prev_win_loss = (
            None
            if init_state.get("prev_win_loss") is None
            else init_state["prev_win_loss"].detach().clone().to(device=device, dtype=torch.float32)
        )
        prev_win_z = init_state["prev_win_z"].detach().clone().to(device=device, dtype=torch.float32)
        last_l1_vec = init_state["last_l1_vec"].detach().clone().to(device=device, dtype=torch.float32)
        start_epoch = int(init_state["epochs_run"])
        trajectory: list[dict[str, Any]] = list(init_state.get("trajectory", []))
    else:
        z_ctrl = torch.zeros((m_surf, 4, E1_N_CTRL, E1_N_CTRL), dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.Adam([z_ctrl], lr=float(lr))
        active = torch.ones((m_surf,), dtype=torch.bool, device=device)
        converged_epoch = [None for _ in range(m_surf)]
        prev_win_loss = None
        prev_win_z = z_ctrl.detach().clone()
        last_l1_vec = torch.zeros((m_surf,), dtype=torch.float32, device=device)
        start_epoch = 0
        trajectory = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for ep in range(start_epoch + 1, max_epochs + 1):
        if tau_cp_m is not None and not bool(active.any()):
            break

        z_before_step = z_ctrl.detach().clone()
        opt.zero_grad()

        # Micro-batch gradient accumulation along K (mathematically identical to full-batch Adam step)
        all_active = bool(active.all())
        trace_active_only = bool(skip_converged_in_trace and not all_active)
        if trace_active_only:
            active_idx = active.nonzero(as_tuple=False).squeeze(-1)
            n_act = int(active_idx.numel())
            l1_vec = last_l1_vec.clone()
            l1_act_accum = torch.zeros((n_act,), dtype=torch.float32, device=device)
        else:
            active_idx = None
            n_act = m_surf
            l1_vec = torch.zeros((m_surf,), dtype=torch.float32, device=device)
            l1_act_accum = None

        for k0 in range(0, k_shot, k_micro):
            k1 = min(k0 + k_micro, k_shot)
            kc = k1 - k0
            if trace_active_only:
                assert active_idx is not None and l1_act_accum is not None
                mask = active.to(torch.int32) * kc
                gt_mb = gt_d[active_idx, k0:k1].reshape(n_act * kc, *gt_d.shape[2:])
                inc_mb = inc_d[active_idx, k0:k1].reshape(n_act * kc, 4)
                tidx_mb = tidx_d[active_idx, k0:k1].reshape(n_act * kc)
                aim_mb = aim_d[active_idx, k0:k1].reshape(n_act * kc, 4)
            else:
                mask = torch.full((m_surf,), kc, dtype=torch.int32, device=device)
                gt_mb = gt_d[:, k0:k1].reshape(m_surf * kc, *gt_d.shape[2:])
                inc_mb = inc_d[:, k0:k1].reshape(m_surf * kc, 4)
                tidx_mb = tidx_d[:, k0:k1].reshape(m_surf * kc)
                aim_mb = aim_d[:, k0:k1].reshape(m_surf * kc, 4)

            ctrl_full = torch.cat([ideal_xy, z_ctrl.unsqueeze(-1)], dim=-1)
            hg.nurbs_control_points = ctrl_full
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            nurbs = NURBSSurfaces(degrees=hg.nurbs_degrees, control_points=hg.active_nurbs_control_points, device=device)
            pts, nrms = nurbs.calculate_surface_points_and_normals(
                evaluation_points=eval_pts_k[: n_act * kc],
                canting=hg.active_canting,
                facet_translations=hg.active_facet_translations,
                device=device,
            )
            hg.active_surface_points = pts.reshape(n_act * kc, -1, 4)
            hg.active_surface_normals = nrms.reshape(n_act * kc, -1, 4)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=aim_mb,
                incident_ray_directions=inc_mb,
                active_heliostats_mask=mask,
                device=device,
            )
            rt = HeliostatRayTracer(
                scenario=sc,
                heliostat_group=hg,
                blocking_active=False,
                batch_size=min(n_act * kc, 64),
                random_seed=seed,
                bitmap_resolution=torch.tensor(fm.BITMAP_RES, device=device),
                dni=None,
            )
            pred_full, _, _, _ = rt.trace_rays(
                incident_ray_directions=inc_mb,
                active_heliostats_mask=mask,
                target_area_indices=tidx_mb,
                device=device,
            )
            pred_crop = bitmap.crop_flux_distributions_around_center(
                flux_distributions=pred_full,
                solar_tower=sc.solar_tower,
                target_area_indices=tidx_mb,
                device=device,
            )
            pred_opt = fm.apply_post_optics(pred_crop, fwd_h, fwd_cfg["post_params"])
            l1_mb = peer_a_l1_loss(pred_opt, gt_mb).reshape(n_act, kc).sum(dim=1) / float(k_shot)
            if trace_active_only:
                assert l1_act_accum is not None
                l1_mb.sum().backward()
                l1_act_accum += l1_mb.detach()
            else:
                (l1_mb * active.float()).sum().backward()
                l1_vec += l1_mb.detach()

        if trace_active_only:
            assert active_idx is not None and l1_act_accum is not None
            l1_vec[active_idx] = l1_act_accum
        last_l1_vec = l1_vec.detach().clone()

        reg_vec = peer_a_l1_reg(z_ctrl)
        if w_reg > 0.0:
            (float(w_reg) * reg_vec * active.float()).sum().backward()

        # Freeze already-converged surfaces completely (zero grad + restore exact z)
        if z_ctrl.grad is not None:
            z_ctrl.grad.mul_(active.view(m_surf, 1, 1, 1).float())
        opt.step()
        with torch.no_grad():
            if not all_active:
                z_ctrl.copy_(torch.where(active.view(m_surf, 1, 1, 1), z_ctrl, z_before_step))
            step_dz_max = (z_ctrl - z_before_step).abs().amax(dim=(1, 2, 3))  # [M] meters
            tot_loss = l1_vec + float(w_reg) * reg_vec.detach()

        if ep % log_every == 0 or ep == max_epochs:
            with torch.no_grad():
                win_dz_max = (z_ctrl - prev_win_z).abs().amax(dim=(1, 2, 3))  # [M] meters
                if prev_win_loss is None:
                    rel_dloss = torch.full((m_surf,), float("nan"), device=device)
                else:
                    rel_dloss = (tot_loss - prev_win_loss).abs() / prev_win_loss.abs().clamp(min=1e-12)

                snap_cp = torch.cat([ideal_xy, z_ctrl.detach().unsqueeze(-1)], dim=-1).cpu()
                rec: dict[str, Any] = {
                    "epoch": int(ep),
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "l1_flux_loss": [round(float(x), 6) for x in l1_vec.cpu().tolist()],
                    "l1_reg_term": [round(float(float(w_reg) * x), 6) for x in reg_vec.detach().cpu().tolist()],
                    "total_loss": [round(float(x), 6) for x in tot_loss.cpu().tolist()],
                    "rel_loss_change_100": [None if not np.isfinite(x) else round(float(x), 6) for x in rel_dloss.cpu().tolist()],
                    "max_dz_100_mm": [round(float(x * 1000.0), 6) for x in win_dz_max.cpu().tolist()],
                    "max_dz_step_mm": [round(float(x * 1000.0), 6) for x in step_dz_max.cpu().tolist()],
                }
                if eval_cb is not None:
                    rec["eval"] = eval_cb(ep, snap_cp)
                trajectory.append(rec)

                if tau_cp_m is not None and prev_win_loss is not None:
                    newly_done = active & (rel_dloss < loss_rel_tol) & (win_dz_max < float(tau_cp_m))
                    for i in range(m_surf):
                        if bool(newly_done[i]) and converged_epoch[i] is None:
                            converged_epoch[i] = int(ep)
                    active = active & (~newly_done)

                prev_win_loss = tot_loss.clone()
                prev_win_z = z_ctrl.detach().clone()

            if tau_cp_m is not None and not bool(active.any()):
                break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_gb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3), 3)
    else:
        peak_vram_gb = 0.0

    elapsed = round(time.perf_counter() - t0, 2)
    final_cp = torch.cat([ideal_xy, z_ctrl.detach().unsqueeze(-1)], dim=-1).cpu()
    epochs_run = int(trajectory[-1]["epoch"]) if trajectory else start_epoch

    # Save CPU-only optimizer state for clean cross-job continuation
    opt_state_raw = opt.state_dict()
    opt_state_cpu = {
        "param_groups": opt_state_raw["param_groups"],
        "state": {
            k: {sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()}
            for k, v in opt_state_raw["state"].items()
        },
    }
    resume_state = {
        "z_ctrl": z_ctrl.detach().cpu().clone(),
        "opt_state": opt_state_cpu,
        "epochs_run": epochs_run,
        "active": active.detach().cpu().clone(),
        "converged_epoch": list(converged_epoch),
        "prev_win_loss": None if prev_win_loss is None else prev_win_loss.detach().cpu().clone(),
        "prev_win_z": prev_win_z.detach().cpu().clone(),
        "last_l1_vec": last_l1_vec.detach().cpu().clone(),
        "trajectory": trajectory,
    }
    return {
        "final_cp": final_cp,
        "final_z": z_ctrl.detach().cpu(),
        "converged_epoch": converged_epoch,
        "epochs_run": epochs_run,
        "elapsed_s": elapsed,
        "peak_vram_gb": peak_vram_gb,
        "k_micro": int(k_micro),
        "trajectory": trajectory,
        "resume_state": resume_state,
    }
