"""Shared forward optics (H0-H6), Buie (2003) sunshape, physical metrics, and closed-form NURBS fitter.

Used identically by Gate B, spatial autocorrelation, Gate A, and downstream posterior samplers.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from artist.flux import bitmap
from artist.geometry import coordinates
from artist.geometry.transforms import perform_canting
from artist.io.paint_scenario_parser import (
    extract_paint_deflectometry_data,
    extract_paint_heliostats_ideal_surface,
)
from artist.nurbs.surfaces import NURBSSurfaces
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer

CROP_M = 6.0
BITMAP_RES = (256, 256)
PX_PER_M = BITMAP_RES[0] / CROP_M
SURF_PTS = (50, 50)
SEED = 42


def distance_bin(r_m: float) -> str:
    if r_m < 60.0:
        return "near"
    if r_m < 140.0:
        return "mid"
    return "far"


def angular_error_mrad(n1: torch.Tensor, n2: torch.Tensor) -> torch.Tensor:
    """Numerically exact angle (mrad) between 3D normal vectors using float64 atan2(||a x b||, a.b).

    Avoids float32 acos(dot) underflow where angles < 0.35 mrad round to exactly 0.
    """
    a = n1.to(torch.float64)
    b = n2.to(torch.float64)
    a = a / a.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    b = b / b.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    cross = torch.linalg.norm(torch.linalg.cross(a, b, dim=-1), dim=-1)
    dot = (a * b).sum(dim=-1)
    return torch.atan2(cross, dot) * 1000.0


class GaussianSunDistribution:
    """Isotropic 2D Gaussian angular distortion in radians (matching ARTIST default Sun)."""

    def __init__(self, sigma_mrad: float, device: torch.device) -> None:
        self.sigma_rad = float(sigma_mrad) * 1e-3
        self.device = device
        cov = self.sigma_rad ** 2
        self._dist = torch.distributions.MultivariateNormal(
            torch.zeros(2, device=device),
            torch.tensor([[cov, 0.0], [0.0, cov]], device=device),
        )

    def sample(self, sample_shape: tuple[int, ...]) -> torch.Tensor:
        return self._dist.sample(sample_shape)


class BuieSunDistribution:
    """Physical Buie (2003) solar brightness profile convolved with 2D Gaussian slope error.

    Core disk: theta in [0, 4.65] mrad, I(theta) = cos(0.326 * theta) / cos(0.308 * theta).
    Aureole:   theta in (4.65, 43.6] mrad, I(theta) = exp(kappa) * theta^gamma, normalized
               so aureole flux fraction equals CSR (circumsolar ratio).
    When CSR == 0, reduces to the pure limb-darkened solar disk (radius 4.65 mrad).
    Returns [..., 2] angular distortions in radians.
    """

    THETA_SUN_MRAD = 4.65
    THETA_MAX_MRAD = 43.6

    def __init__(self, csr: float, sigma_slope_mrad: float, device: torch.device, n_grid: int = 2048) -> None:
        self.csr = float(csr)
        self.sigma_slope_rad = float(sigma_slope_mrad) * 1e-3
        self.device = device

        # Precompute exact inverse radial CDF on CPU in float64, move lookup tables to device
        n_core = n_grid // 2
        n_aur = n_grid - n_core
        t_core = np.linspace(0.0, self.THETA_SUN_MRAD, n_core, dtype=np.float64)
        # Buie (2003) limb-darkened solar disk profile
        i_core = np.cos(0.326 * t_core) / np.cos(0.308 * t_core)
        w_core = t_core * i_core  # 2*pi*theta*I(theta) radial Jacobian
        cdf_core = np.cumsum(0.5 * (w_core[:-1] + w_core[1:]) * np.diff(t_core))
        cdf_core = np.concatenate([[0.0], cdf_core / cdf_core[-1]])

        if self.csr <= 1e-6:
            theta_grid = t_core
            cdf = cdf_core
        else:
            chi = max(min(self.csr, 0.40), 1e-4)
            gamma = 2.2 * math.log(0.52 * chi) * (chi ** 0.43) - 0.1
            kappa = 0.9 * math.log(13.5 * chi) * (chi ** -0.3)
            # Log-spaced grid captures steep power-law decay near 4.65 mrad accurately
            t_aur = np.geomspace(self.THETA_SUN_MRAD, self.THETA_MAX_MRAD, n_aur + 1, dtype=np.float64)[1:]
            i_aur = np.exp(kappa) * (t_aur ** gamma)
            w_aur = t_aur * i_aur
            t_aur_full = np.concatenate([[self.THETA_SUN_MRAD], t_aur])
            w_aur_full = np.concatenate([[self.THETA_SUN_MRAD * np.exp(kappa) * (self.THETA_SUN_MRAD ** gamma)], w_aur])
            cdf_aur = np.cumsum(0.5 * (w_aur_full[:-1] + w_aur_full[1:]) * np.diff(t_aur_full))
            cdf_aur = cdf_aur / cdf_aur[-1]

            theta_grid = np.concatenate([t_core, t_aur])
            cdf = np.concatenate([(1.0 - chi) * cdf_core, (1.0 - chi) + chi * cdf_aur])

        cdf[0] = 0.0
        cdf[-1] = 1.0
        self.theta_rad_grid = torch.tensor(theta_grid * 1e-3, dtype=torch.float32, device=device)
        self.cdf_grid = torch.tensor(cdf, dtype=torch.float32, device=device)

    def sample(self, sample_shape: tuple[int, ...]) -> torch.Tensor:
        u = torch.rand(sample_shape, device=self.device)
        phi = torch.rand(sample_shape, device=self.device) * (2.0 * math.pi)
        idx = torch.searchsorted(self.cdf_grid, u.reshape(-1)).clamp(1, self.cdf_grid.numel() - 1)
        c0 = self.cdf_grid[idx - 1]
        c1 = self.cdf_grid[idx]
        t0 = self.theta_rad_grid[idx - 1]
        t1 = self.theta_rad_grid[idx]
        frac = ((u.reshape(-1) - c0) / (c1 - c0).clamp(min=1e-12)).clamp(0.0, 1.0)
        theta = (t0 + frac * (t1 - t0)).reshape(sample_shape)
        dx = theta * torch.cos(phi)
        dy = theta * torch.sin(phi)
        out = torch.stack([dx, dy], dim=-1)
        if self.sigma_slope_rad > 0.0:
            out = out + torch.randn_like(out) * self.sigma_slope_rad
        return out


def set_sun_distribution(scenario: Any, sun_type: str, params: dict[str, float], device: torch.device) -> None:
    sun = scenario.light_sources.light_source_list[0]
    if sun_type == "gaussian":
        sun.distribution = GaussianSunDistribution(params["sigma_eff_mrad"], device=device)
    elif sun_type == "buie":
        sun.distribution = BuieSunDistribution(
            csr=params["csr"],
            sigma_slope_mrad=params["sigma_slope_mrad"],
            device=device,
        )
    else:
        raise ValueError(f"Unknown sun_type={sun_type!r}")


def gaussian_blur_2d(img: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Separable differentiable 2D Gaussian blur on [N, H, W] tensor."""
    if sigma_px <= 1e-4:
        return img
    radius = max(1, int(math.ceil(3.5 * sigma_px)))
    coords = torch.arange(-radius, radius + 1, dtype=img.dtype, device=img.device)
    k1d = torch.exp(-0.5 * (coords / sigma_px) ** 2)
    k1d = k1d / k1d.sum()
    x = img.unsqueeze(1)
    x = F.conv2d(x, k1d.view(1, 1, 1, -1), padding=(0, radius))
    x = F.conv2d(x, k1d.view(1, 1, -1, 1), padding=(radius, 0))
    return x.squeeze(1)


def apply_post_optics(
    pred_raw: torch.Tensor,
    hypothesis: str,
    params: dict[str, float],
    px_per_m: float = PX_PER_M,
) -> torch.Tensor:
    """Differentiable post-raytracing forward imaging model (H0, H1, H3, H4, H5, H6)."""
    if hypothesis == "H0":
        return pred_raw

    psf_m = float(params.get("sigma_psf_m", 0.0))
    x = gaussian_blur_2d(pred_raw, psf_m * px_per_m)

    if hypothesis in ("H1", "H5"):
        return x

    mx = x.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    xn = (x / mx).clamp(min=0.0)

    if hypothesis == "H3":
        gamma = float(params["gamma"])
        if abs(gamma - 1.0) <= 1e-6:
            return xn
        return torch.where(xn > 0.0, xn.clamp(min=1e-12) ** gamma, torch.zeros_like(xn))

    if hypothesis == "H4":
        alpha = float(params["alpha"])
        return xn / (1.0 + alpha * xn)

    if hypothesis == "H6":
        clip_c = float(params["clip_c"])
        post_m = float(params.get("sigma_post_m", 0.0))
        xc = torch.clamp(xn, max=clip_c)
        return gaussian_blur_2d(xc, post_m * px_per_m)

    raise ValueError(f"Unknown hypothesis={hypothesis!r}")


def normalize_density(flux: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return flux / flux.sum(dim=(-2, -1), keepdim=True).clamp(min=eps)


def compute_flux_metrics_per_image(
    pred: torch.Tensor,
    gt: torch.Tensor,
    crop_m: float = CROP_M,
) -> dict[str, torch.Tensor]:
    """Scale-invariant physical flux metrics per image on [N, H, W] tensors.

    All metrics operate on unit-integral spatial flux density p = F / sum(F).
    """
    p_hat = normalize_density(pred)
    p_gt = normalize_density(gt)
    n, h, w = p_hat.shape
    px_area_m2 = (crop_m * crop_m) / float(h * w)

    # Top-1% peak density (655 pixels on 256x256)
    k_top1 = max(1, int(round(0.01 * h * w)))
    top1_hat = torch.topk(p_hat.reshape(n, -1), k_top1, dim=-1).values.mean(dim=-1)
    top1_gt = torch.topk(p_gt.reshape(n, -1), k_top1, dim=-1).values.mean(dim=-1).clamp(min=1e-12)
    top1_rel_err_pct = ((top1_hat - top1_gt).abs() / top1_gt) * 100.0
    top1_bias_pct = ((top1_hat - top1_gt) / top1_gt) * 100.0

    # A50% area (above 50% of top-0.1% peak anchor) and A50/A10 flat-topness ratio
    k_anchor = max(1, int(round(0.001 * h * w)))
    anc_hat = torch.topk(p_hat.reshape(n, -1), k_anchor, dim=-1).values.mean(dim=-1).view(n, 1, 1)
    anc_gt = torch.topk(p_gt.reshape(n, -1), k_anchor, dim=-1).values.mean(dim=-1).view(n, 1, 1)

    a50_hat = (p_hat >= 0.50 * anc_hat).float().sum(dim=(-2, -1)) * px_area_m2
    a50_gt = (p_gt >= 0.50 * anc_gt).float().sum(dim=(-2, -1)) * px_area_m2
    a10_hat = (p_hat >= 0.10 * anc_hat).float().sum(dim=(-2, -1)) * px_area_m2
    a10_gt = (p_gt >= 0.10 * anc_gt).float().sum(dim=(-2, -1)) * px_area_m2

    a50_rel_err_pct = ((a50_hat - a50_gt).abs() / a50_gt.clamp(min=1e-6)) * 100.0
    a50_a10_hat = a50_hat / a10_hat.clamp(min=1e-6)
    a50_a10_gt = a50_gt / a10_gt.clamp(min=1e-6)

    l1 = (p_hat - p_gt).abs().sum(dim=(-2, -1))
    flux_acc_pct = (1.0 - 0.5 * l1) * 100.0
    eps = 1e-12
    kl = (p_gt * (torch.log(p_gt + eps) - torch.log(p_hat + eps))).sum(dim=(-2, -1))

    return {
        "top1_rel_err_pct": top1_rel_err_pct,
        "top1_bias_pct": top1_bias_pct,
        "a50_rel_err_pct": a50_rel_err_pct,
        "a50_pred_m2": a50_hat,
        "a50_gt_m2": a50_gt,
        "a50_a10_pred": a50_a10_hat,
        "a50_a10_gt": a50_a10_gt,
        "flux_acc_pct": flux_acc_pct,
        "kl": kl,
    }


def summarize_mirror_metrics(per_img: dict[str, torch.Tensor]) -> dict[str, float]:
    return {k: round(float(v.mean().item()), 6) for k, v in per_img.items()}


def trace_mirror_raw(
    scenario: Any,
    inc_dirs: torch.Tensor,
    target_indices: torch.Tensor,
    target_centers: torch.Tensor,
    sun_type: str,
    sun_params: dict[str, float],
    device: torch.device,
    seed: int = SEED,
) -> torch.Tensor:
    """Ray-trace a single-heliostat Scenario across N calibration directions and crop around centroid."""
    set_sun_distribution(scenario, sun_type, sun_params, device)
    hg = scenario.heliostat_field.heliostat_groups[0]
    n = inc_dirs.shape[0]
    mask = torch.tensor([n], dtype=torch.int32, device=device)
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=target_centers,
            incident_ray_directions=inc_dirs,
            active_heliostats_mask=mask,
            device=device,
        )
        rt = HeliostatRayTracer(
            scenario=scenario,
            heliostat_group=hg,
            blocking_active=False,
            batch_size=n,
            random_seed=seed,
            bitmap_resolution=torch.tensor(BITMAP_RES, device=device),
            dni=None,
        )
        pred_full, _, _, _ = rt.trace_rays(
            incident_ray_directions=inc_dirs,
            active_heliostats_mask=mask,
            target_area_indices=target_indices,
            device=device,
        )
        pred_crop = bitmap.crop_flux_distributions_around_center(
            flux_distributions=pred_full,
            solar_tower=scenario.solar_tower,
            target_area_indices=target_indices,
            device=device,
        )
    return pred_crop


def fit_nurbs_lstsq_local(
    hid: str,
    prop_path: Path,
    defl_path: Path,
    power_plant_position: torch.Tensor,
    n_ctrl: int = 8,
    step_size: int = 20,
    device: torch.device = torch.device("cpu"),
    degrees: tuple[int, int] = (3, 3),
) -> dict[str, Any]:
    """Closed-form globally optimal linear least-squares NURBS fit in un-canted local facet frame.

    Matches ARTIST's exact NURBS basis derivatives, facet translations, and canting convention.
    Defaults to degrees=(3, 3) to match ARTIST Scenario evaluation degree.
    Returns ideal_cp [4, n, n, 3], fitted_cp [4, n, n, 3], z_local [4, n, n], canting [4, 2, 4],
    facet_translations [4, 4], heliostat_position [4], nurbs_degrees [deg_u, deg_v],
    and fit normal RMSE (mrad) vs raw deflectometry.
    """
    hlist, _ = extract_paint_heliostats_ideal_surface(
        paths=[(hid, prop_path)],
        power_plant_position=power_plant_position,
        number_of_nurbs_control_points=torch.tensor([n_ctrl, n_ctrl], device=device),
        device=device,
    )
    hcfg = hlist.heliostat_list[0]
    facets = hcfg.surface.facet_list
    n_facets = len(facets)
    canting = torch.stack([f.canting for f in facets], dim=0).unsqueeze(0)          # [1, F, 2, 4]
    trans = torch.stack([f.translation_vector for f in facets], dim=0).unsqueeze(0) # [1, F, 4]
    ideal_cp = torch.stack([f.control_points for f in facets], dim=0).unsqueeze(0)  # [1, F, n, n, 3]

    pts_list, nrm_list = extract_paint_deflectometry_data(defl_path, number_of_facets=n_facets, device=device)
    deg_u, deg_v = int(degrees[0]), int(degrees[1])
    deg_t = torch.tensor([deg_u, deg_v], device=device)
    fitted_cp = ideal_cp.clone()
    fit_errs = []

    for fi in range(n_facets):
        pts = pts_list[fi][::step_size] - trans[0, fi, :3]
        nrm = nrm_list[fi][::step_size]
        nrm_4d = coordinates.convert_3d_directions_to_4d_format(nrm, device=device).unsqueeze(0).unsqueeze(0)
        nrm_loc = perform_canting(canting[:, fi : fi + 1], nrm_4d, inverse=True, device=device)[0, 0, :, :3]
        sx_gt = -nrm_loc[:, 0] / nrm_loc[:, 2].clamp(min=1e-6)
        sy_gt = -nrm_loc[:, 1] / nrm_loc[:, 2].clamp(min=1e-6)

        x_min, x_max = ideal_cp[0, fi, :, 0, 0].min(), ideal_cp[0, fi, :, 0, 0].max()
        y_min, y_max = ideal_cp[0, fi, 0, :, 1].min(), ideal_cp[0, fi, 0, :, 1].max()
        u = ((pts[:, 0] - x_min) / (x_max - x_min)).clamp(1e-5, 1.0 - 1e-5)
        v = ((pts[:, 1] - y_min) / (y_max - y_min)).clamp(1e-5, 1.0 - 1e-5)
        uv = torch.stack([u, v], dim=-1).unsqueeze(0).unsqueeze(0)

        nb = NURBSSurfaces(degrees=deg_t, control_points=ideal_cp[:, fi : fi + 1], device=device)
        su = nb.find_spans(0, uv, nb.knot_vectors_u, device=device)
        sv = nb.find_spans(1, uv, nb.knot_vectors_v, device=device)
        bu_list = nb.basis_functions_and_derivatives(0, uv, nb.knot_vectors_u, su, nth_derivative=1, device=device)
        bv_list = nb.basis_functions_and_derivatives(1, uv, nb.knot_vectors_v, sv, nth_derivative=1, device=device)

        n_pts = u.shape[0]
        bu = torch.zeros((n_pts, n_ctrl), dtype=torch.float64, device=device)
        dbu = torch.zeros_like(bu)
        bv = torch.zeros((n_pts, n_ctrl), dtype=torch.float64, device=device)
        dbv = torch.zeros_like(bv)
        row = torch.arange(n_pts, device=device)
        for k in range(deg_u + 1):
            bu[row, su[0, 0] - deg_u + k] = bu_list[0][k][0, 0].double()
            dbu[row, su[0, 0] - deg_u + k] = bu_list[1][k][0, 0].double()
        for k in range(deg_v + 1):
            bv[row, sv[0, 0] - deg_v + k] = bv_list[0][k][0, 0].double()
            dbv[row, sv[0, 0] - deg_v + k] = bv_list[1][k][0, 0].double()

        dx_du = (dbu @ ideal_cp[0, fi, :, 0, 0].double()).clamp(min=1e-9)
        dy_dv = (dbv @ ideal_cp[0, fi, 0, :, 1].double()).clamp(min=1e-9)
        n_var = n_ctrl * n_ctrl
        ax = (dbu[:, :, None] * bv[:, None, :]).reshape(n_pts, n_var) / dx_du[:, None]
        ay = (bu[:, :, None] * dbv[:, None, :]).reshape(n_pts, n_var) / dy_dv[:, None]
        a_mean = torch.ones((1, n_var), dtype=torch.float64, device=device)
        a_mat = torch.cat([ax, ay, a_mean], dim=0)
        b_vec = torch.cat([sx_gt.double(), sy_gt.double(), torch.zeros(1, dtype=torch.float64, device=device)], dim=0)
        z_sol = torch.linalg.lstsq(a_mat, b_vec).solution.float().reshape(n_ctrl, n_ctrl)
        fitted_cp[0, fi, :, :, 2] = z_sol

        # Measure residual against raw deflectometry normals on this facet (exact float64 atan2)
        nb_fit = NURBSSurfaces(degrees=deg_t, control_points=fitted_cp[:, fi : fi + 1], device=device)
        _, n_fit = nb_fit.calculate_surface_points_and_normals(
            uv, canting=canting[:, fi : fi + 1], facet_translations=trans[:, fi : fi + 1], device=device
        )
        fit_errs.append(angular_error_mrad(n_fit[0, 0, :, :3], nrm))

    all_err = torch.cat(fit_errs)
    return {
        "heliostat_id": hid,
        "ideal_cp": ideal_cp[0].cpu(),           # [4, n, n, 3]
        "fitted_cp": fitted_cp[0].cpu(),         # [4, n, n, 3]
        "z_local": fitted_cp[0, :, :, :, 2].cpu(),  # [4, n, n]
        "canting": canting[0].cpu(),             # [4, 2, 4]
        "facet_translations": trans[0].cpu(),    # [4, 4]
        "position": hcfg.position.cpu(),         # [4]
        "nurbs_degrees": [deg_u, deg_v],
        "fit_normal_rmse_mrad": float(torch.sqrt((all_err ** 2).mean()).item()),
        "fit_normal_median_mrad": float(all_err.median().item()),
    }


def assert_cache_degrees_match(cache: dict[str, Any], expected_degrees: torch.Tensor | tuple[int, int] | list[int]) -> None:
    """Block silent NURBS degree mismatch between truth cache fitting and downstream evaluation."""
    exp = [int(x) for x in (expected_degrees.tolist() if isinstance(expected_degrees, torch.Tensor) else expected_degrees)]
    got = cache.get("nurbs_degrees")
    if got is None or [int(x) for x in got] != exp:
        raise ValueError(
            f"NURBS degree mismatch: cache has nurbs_degrees={got!r}, expected {exp!r}. "
            "Use the degree-matched truth cache (e.g. data/clean_pool/nurbs_8x8_deg3_cache.pt)."
        )


def assert_disjoint_frame_ids(train_ids: list[str] | set[str], unseen_ids: list[str] | set[str], label: str = "") -> None:
    """Hard assertion preventing any overlap between training and unseen evaluation frame pools."""
    tr = {str(x) for x in train_ids}
    un = {str(x) for x in unseen_ids}
    if not un:
        raise AssertionError(f"Empty unseen frame pool{f' ({label})' if label else ''}")
    overlap = sorted(tr & un)
    if overlap:
        raise AssertionError(
            f"Train/unseen frame overlap{f' ({label})' if label else ''}: {len(overlap)} shared ids ({overlap[:5]})"
        )


def _detrend_facet_plane_local(
    pts_loc: torch.Tensor,   # [M, F, N, 4] local un-canted surface points
    nrm_loc: torch.Tensor,   # [M, F, N, 4] local un-canted surface normals
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove per-facet best-fit plane (a*x + b*y + c) from local z and exact tilt (a, b) from local normals."""
    p64 = pts_loc[..., :3].to(torch.float64)
    n64 = nrm_loc[..., :3].to(torch.float64)
    x = p64[..., 0]
    y = p64[..., 1]
    z = p64[..., 2]
    ones = torch.ones_like(x)
    design = torch.stack([x, y, ones], dim=-1)  # [M, F, N, 3]
    # Normal equations per (M, F): 3x3 solve is exact and fast on CPU/GPU
    ata = design.transpose(-1, -2) @ design     # [M, F, 3, 3]
    atz = design.transpose(-1, -2) @ z.unsqueeze(-1)  # [M, F, 3, 1]
    coef = torch.linalg.solve(ata, atz).squeeze(-1)   # [M, F, 3] -> (a, b, c)
    a = coef[..., 0:1]
    b = coef[..., 1:2]
    c = coef[..., 2:3]
    z_dt = z - (a * x + b * y + c)
    # Exact surface normal of z_dt(x, y) = z(x, y) - (a*x + b*y + c) has slopes (sx - a, sy - b)
    nz = n64[..., 2].clamp(min=1e-9)
    sx = -n64[..., 0] / nz - a
    sy = -n64[..., 1] / nz - b
    n_dt = torch.stack([-sx, -sy, torch.ones_like(sx)], dim=-1)
    n_dt = n_dt / n_dt.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return z_dt, n_dt


def compute_surface_3d_metrics(
    ctrl_rec: torch.Tensor,          # [M, F, n_rec, n_rec, 3]
    ctrl_gt: torch.Tensor,           # [M, F, n_gt, n_gt, 3]
    canting: torch.Tensor,           # [M, F, 2, 4]
    trans: torch.Tensor,             # [M, F, 4]
    degrees: torch.Tensor,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Unified SURF_PTS=50 surface-grid 3D metrics (works across 7x7 vs 8x8 control grids).

    Returns numpy arrays of shape [M]:
      - normal_rmse_mrad: primary normal RMSE on canted surface grid (float64 atan2)
      - surf_z_mae_mm: primary surface-point local z MAE (mm)
      - normal_rmse_detilt_mrad: R8 per-facet plane-tilt-removed normal RMSE (mrad)
      - surf_z_mae_detilt_mm: R8 per-facet plane-tilt+translation-removed surface z MAE (mm)
    """
    from artist.nurbs.utils import create_nurbs_evaluation_grid

    m, n_facets = ctrl_rec.shape[0], ctrl_rec.shape[1]
    with torch.no_grad():
        eval_pts = (
            create_nurbs_evaluation_grid(torch.tensor(SURF_PTS, device=device), device=device)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(m, n_facets, -1, -1)
        )
        nb_rec = NURBSSurfaces(degrees, ctrl_rec.to(device), device=device)
        nb_gt = NURBSSurfaces(degrees, ctrl_gt.to(device), device=device)

        _, n_rec_c = nb_rec.calculate_surface_points_and_normals(
            eval_pts, canting=canting.to(device), facet_translations=trans.to(device), device=device
        )
        _, n_gt_c = nb_gt.calculate_surface_points_and_normals(
            eval_pts, canting=canting.to(device), facet_translations=trans.to(device), device=device
        )
        ang = angular_error_mrad(n_rec_c.reshape(m, -1, 4)[..., :3], n_gt_c.reshape(m, -1, 4)[..., :3])
        normal_rmse = torch.sqrt((ang ** 2).mean(dim=-1)).cpu().numpy()

        p_rec_l, n_rec_l = nb_rec.calculate_surface_points_and_normals(
            eval_pts, canting=None, facet_translations=None, device=device
        )
        p_gt_l, n_gt_l = nb_gt.calculate_surface_points_and_normals(
            eval_pts, canting=None, facet_translations=None, device=device
        )
        surf_z_mae = (
            (p_rec_l[..., 2].to(torch.float64) - p_gt_l[..., 2].to(torch.float64)).abs().mean(dim=(1, 2)) * 1000.0
        ).cpu().numpy()

        z_rec_dt, n_rec_dt = _detrend_facet_plane_local(p_rec_l, n_rec_l)
        z_gt_dt, n_gt_dt = _detrend_facet_plane_local(p_gt_l, n_gt_l)
        ang_dt = angular_error_mrad(n_rec_dt.reshape(m, -1, 3), n_gt_dt.reshape(m, -1, 3))
        normal_rmse_dt = torch.sqrt((ang_dt ** 2).mean(dim=-1)).cpu().numpy()
        surf_z_mae_dt = ((z_rec_dt - z_gt_dt).abs().mean(dim=(1, 2)) * 1000.0).cpu().numpy()

    return {
        "normal_rmse_mrad": normal_rmse,
        "surf_z_mae_mm": surf_z_mae,
        "normal_rmse_detilt_mrad": normal_rmse_dt,
        "surf_z_mae_detilt_mm": surf_z_mae_dt,
    }


def compute_normal_rmse_vs_raw_defl(
    ctrl_rec: torch.Tensor,          # [4, n, n, 3] single mirror
    ideal_cp: torch.Tensor,          # [4, n_id, n_id, 3] for facet (x_min, x_max, y_min, y_max)
    canting: torch.Tensor,           # [4, 2, 4]
    trans: torch.Tensor,             # [4, 4]
    degrees: torch.Tensor,
    defl_path: Path,
    step_size: int = 20,
    device: torch.device = torch.device("cpu"),
) -> float:
    """R10 sensitivity: normal RMSE (mrad, float64 atan2) directly against raw deflectometry normals."""
    n_facets = int(ctrl_rec.shape[0])
    pts_list, nrm_list = extract_paint_deflectometry_data(defl_path, number_of_facets=n_facets, device=device)
    cp_d = ctrl_rec.unsqueeze(0).to(device)
    id_d = ideal_cp.unsqueeze(0).to(device)
    cant_d = canting.unsqueeze(0).to(device)
    tr_d = trans.unsqueeze(0).to(device)
    deg_d = degrees.to(device)
    errs = []
    with torch.no_grad():
        for fi in range(n_facets):
            pts = pts_list[fi][::step_size] - tr_d[0, fi, :3]
            nrm = nrm_list[fi][::step_size]
            x_min, x_max = id_d[0, fi, :, 0, 0].min(), id_d[0, fi, :, 0, 0].max()
            y_min, y_max = id_d[0, fi, 0, :, 1].min(), id_d[0, fi, 0, :, 1].max()
            u = ((pts[:, 0] - x_min) / (x_max - x_min)).clamp(1e-5, 1.0 - 1e-5)
            v = ((pts[:, 1] - y_min) / (y_max - y_min)).clamp(1e-5, 1.0 - 1e-5)
            uv = torch.stack([u, v], dim=-1).unsqueeze(0).unsqueeze(0)
            nb = NURBSSurfaces(degrees=deg_d, control_points=cp_d[:, fi : fi + 1], device=device)
            _, n_rec = nb.calculate_surface_points_and_normals(
                uv, canting=cant_d[:, fi : fi + 1], facet_translations=tr_d[:, fi : fi + 1], device=device
            )
            errs.append(angular_error_mrad(n_rec[0, 0, :, :3], nrm))
    all_err = torch.cat(errs)
    return float(torch.sqrt((all_err ** 2).mean()).item())
