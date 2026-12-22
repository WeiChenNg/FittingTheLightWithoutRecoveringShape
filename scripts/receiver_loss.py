"""Open #7 (7a) pure-physics cylindrical receiver ray-tracing and annual intercept-loss calculation.

Implements docs/SCREENING_PREREG_DRAFT.md §2–§3:
- Uses ARTIST native convex-cylinder receiver parsed from PAINT tower measurements (inner aperture).
- Aim point defaults to the cylinder patch surface center (center + R * normal), matching
  SolarTower.get_centers_of_target_areas([rec_idx]), NOT the cylinder axis center.
- Pure physical rendering (sunshape + mirror surface only, NO H6 camera/PSF/clipping operator).
- Aperture sensitivity scales height and opening_angle proportionally with radius fixed (4.14 m).
- Enforces degree-[3,3] truth cache check and strict Train-only leakage guards during exploration.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

import forward_models as fm
import split_loader as sl
from artist.geometry import coordinates
from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import create_nurbs_evaluation_grid
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer

JUELICH_LAT_DEG = 50.913421122592574
RECEIVER_KEY = "receiver"

# Klein (1977) recommended average day-of-year per month and month lengths (sum = 365)
KLEIN_12_DOYS = (17, 47, 75, 105, 135, 162, 198, 228, 258, 288, 318, 344)
KLEIN_12_WEIGHTS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
SEASONAL_4_DOYS = (80, 172, 265, 355)  # equinoxes & solstices


def assert_pure_train_mirrors(mirror_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Block any mirror that is Val, Test, or Pilot in ANY of the three main splits."""
    tables = {s: sl.load_split_table(s) for s in ("id_random", "near_far", "east_west")}
    qc_id_train = set(sl.get_split_ids("id_random", ("train",)))
    meta: dict[str, dict[str, Any]] = {}
    for hid in mirror_ids:
        assert hid in qc_id_train, f"{hid} is not a QC-passed id_random Train mirror"
        roles = {}
        for s, tbl in tables.items():
            role = tbl[hid]["split"]
            if role in ("val", "test", "excluded_pilot"):
                raise ValueError(f"LEAKAGE BLOCKED: {hid} has role {role!r} in split {s!r}")
            roles[s] = role
        meta[hid] = {
            "r_m": round(float(tables["id_random"][hid]["r_m"]), 2),
            "east_m": round(float(tables["id_random"][hid]["east_m"]), 2),
            "roles": roles,
        }
    return meta


def assert_split_train_only(split_name: sl.SplitName, mirror_ids: list[str]) -> None:
    """Hard runtime guard allowing strictly QC-passed Train mirrors for a given split."""
    sl.assert_no_leakage(split_name, mirror_ids, allowed_roles=("train",), allow_test=False, apply_defl_qc=True)


def get_receiver_target_index(sc: Any) -> int:
    """Return global target_area index of cylindrical 'receiver' in sc.solar_tower."""
    st = sc.solar_tower
    n_planar = int(st.number_of_target_areas_per_type[0].item())
    cyl_names = list(st.target_areas[1].names)
    if RECEIVER_KEY not in cyl_names:
        raise ValueError(f"Cylindrical target {RECEIVER_KEY!r} not found in {cyl_names}")
    return n_planar + cyl_names.index(RECEIVER_KEY)


def get_receiver_aim_point(sc: Any, *, use_axis_center: bool = False) -> torch.Tensor:
    """Return 4D homogeneous aim point [4] on the receiver patch center (or cylinder axis if requested)."""
    rec_idx = get_receiver_target_index(sc)
    st = sc.solar_tower
    cyl = st.target_areas[1]
    cyl_local_idx = rec_idx - int(st.number_of_target_areas_per_type[0].item())
    axis_center = cyl.centers[cyl_local_idx]
    if use_axis_center:
        return axis_center.clone()

    expected_patch = axis_center.clone()
    expected_patch[:3] = axis_center[:3] + cyl.radii[cyl_local_idx] * cyl.normals[cyl_local_idx, :3]
    api_center = st.get_centers_of_target_areas(
        torch.tensor([rec_idx], dtype=torch.int32, device=axis_center.device),
        device=axis_center.device,
    )[0]
    err = float((api_center[:3] - expected_patch[:3]).norm().item())
    assert err < 1e-4, f"Receiver patch center mismatch: API {api_center[:3].tolist()} vs expected {expected_patch[:3].tolist()}"
    return api_center


def set_receiver_aperture_scale(
    sc: Any,
    scale: float,
    base_height: float | None = None,
    base_opening_angle: float | None = None,
) -> tuple[float, float]:
    """Scale cylindrical receiver height and opening_angle proportionally with radius fixed (draft §11.8).

    Returns (base_height, base_opening_angle) so callers can rescale cleanly across {0.75, 1.0, 1.25}.
    """
    rec_idx = get_receiver_target_index(sc)
    st = sc.solar_tower
    cyl = st.target_areas[1]
    cyl_local_idx = rec_idx - int(st.number_of_target_areas_per_type[0].item())
    h0 = float(cyl.heights[cyl_local_idx].item()) if base_height is None else float(base_height)
    a0 = float(cyl.opening_angles[cyl_local_idx].item()) if base_opening_angle is None else float(base_opening_angle)
    cyl.heights[cyl_local_idx] = h0 * float(scale)
    cyl.opening_angles[cyl_local_idx] = a0 * float(scale)
    return h0, a0


def build_solar_grid(
    mode: str = "12d",
    dt_hours: float = 1.0,
    min_elev_deg: float = 10.0,
    lat_deg: float = JUELICH_LAT_DEG,
) -> dict[str, Any]:
    """Build symmetric clear-sky annual solar grid at Juelich in ARTIST ENU incident-ray convention.

    Uses Spencer (1971) solar declination, true solar time symmetric around 12:00, and
    Meinel (1976) + Kasten-Young (1989) clear-sky DNI (W/m^2).
    """
    if mode == "4d":
        doys = list(SEASONAL_4_DOYS)
        day_w = [365.0 / 4.0] * 4
    elif mode == "12d":
        doys = list(KLEIN_12_DOYS)
        day_w = [float(w) for w in KLEIN_12_WEIGHTS]
    elif mode == "24d":
        doys = [int(round(7.5 + k * (365.0 / 24.0))) for k in range(24)]
        day_w = [365.0 / 24.0] * 24
    else:
        raise ValueError(f"Unknown solar grid mode={mode!r}; expected '4d', '12d', or '24d'")

    lat = math.radians(lat_deg)
    max_k = int(math.floor(11.999 / dt_hours))
    solar_hours = [12.0 + k * dt_hours for k in range(-max_k, max_k + 1)]

    az_list, el_list, dni_list, dw_list, doy_list, hr_list = [], [], [], [], [], []
    for doy, dw in zip(doys, day_w):
        b = 2.0 * math.pi * (doy - 1) / 365.0
        decl = (
            0.006918
            - 0.399912 * math.cos(b)
            + 0.070257 * math.sin(b)
            - 0.006758 * math.cos(2.0 * b)
            + 0.000907 * math.sin(2.0 * b)
            - 0.002697 * math.cos(3.0 * b)
            + 0.00148 * math.sin(3.0 * b)
        )
        e0 = 1.0 + 0.033 * math.cos(2.0 * math.pi * doy / 365.0)
        for sh in solar_hours:
            omega = math.radians(15.0 * (sh - 12.0))
            sin_el = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(omega)
            sin_el = max(-1.0, min(1.0, sin_el))
            el = math.asin(sin_el)
            el_deg = math.degrees(el)
            if el_deg < min_elev_deg:
                continue
            # ARTIST convention: South=0 deg, East=+90 deg, West=-90 deg
            cos_el = max(math.cos(el), 1e-9)
            sin_az = -math.cos(decl) * math.sin(omega) / cos_el
            cos_az = (sin_el * math.sin(lat) - math.sin(decl)) / (cos_el * math.cos(lat))
            az_deg = math.degrees(math.atan2(sin_az, cos_az))
            # Kasten-Young (1989) airmass + Meinel (1976) clear-sky DNI
            am = 1.0 / (sin_el + 0.50572 * ((el_deg + 6.07995) ** -1.6364))
            dni = 1361.0 * e0 * (0.7 ** (am ** 0.678))

            az_list.append(az_deg)
            el_list.append(el_deg)
            dni_list.append(dni)
            dw_list.append(dw * dt_hours)
            doy_list.append(doy)
            hr_list.append(sh)

    az_t = torch.tensor(az_list, dtype=torch.float32)
    el_t = torch.tensor(el_list, dtype=torch.float32)
    sun_enu = coordinates.azimuth_elevation_to_enu(az_t, el_t, degree=True, device=torch.device("cpu"))
    sun_4d = coordinates.convert_3d_directions_to_4d_format(sun_enu, device=torch.device("cpu"))
    inc_dirs = -sun_4d  # ARTIST incident_ray_directions point FROM sun TO heliostat

    return {
        "mode": mode,
        "dt_hours": float(dt_hours),
        "min_elev_deg": float(min_elev_deg),
        "n_times": len(az_list),
        "inc_dirs": inc_dirs,                                      # [T, 4]
        "dni": torch.tensor(dni_list, dtype=torch.float64),        # [T]
        "day_dt_weights": torch.tensor(dw_list, dtype=torch.float64),  # [T]
        "az_deg": np.array(az_list, dtype=np.float64),
        "el_deg": np.array(el_list, dtype=np.float64),
        "doy": np.array(doy_list, dtype=np.int32),
        "solar_h": np.array(hr_list, dtype=np.float64),
    }


def compute_mirror_energy_weights(
    mirror_positions: torch.Tensor,  # [M, 4] or [M, 3]
    aim_point: torch.Tensor,         # [4] or [3]
    grid: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-mirror energy weights [M, T] = day_dt * DNI * cos(theta_inc) and unweighted [M, T]."""
    pos = mirror_positions[..., :3].to(torch.float64).cpu()   # [M, 3]
    aim = aim_point[:3].to(torch.float64).cpu()               # [3]
    r_vec = aim[None, :] - pos                                # [M, 3]
    r_hat = r_vec / r_vec.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    s_hat = -grid["inc_dirs"][:, :3].to(torch.float64).cpu()  # [T, 3] heliostat -> sun
    s_hat = s_hat / s_hat.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    dot_sr = (r_hat[:, None, :] * s_hat[None, :, :]).sum(dim=-1).clamp(-1.0, 1.0)
    cos_inc = torch.sqrt(((1.0 + dot_sr) * 0.5).clamp(min=0.0))  # [M, T]
    w_base = (grid["day_dt_weights"] * grid["dni"])[None, :]     # [1, T]
    w_energy = (w_base * cos_inc).numpy()
    w_unweighted = np.broadcast_to(grid["day_dt_weights"].numpy()[None, :], w_energy.shape).copy()
    return w_energy, w_unweighted


def decompose_facet_tilt_and_detilt(
    fitted_cp: torch.Tensor,  # [M, 4, n, n, 3]
    ideal_cp: torch.Tensor,   # [M, 4, n, n, 3]
    degrees: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split (fitted_cp - ideal_cp) into exact R8 per-facet best-fit plane (tilt) + residual (detilt).

    Matches forward_models._detrend_facet_plane_local to machine precision because ideal_cp z == 0
    and control-point (x, y) are linear (B-spline linear precision).
    """
    m, n_facets = fitted_cp.shape[0], fitted_cp.shape[1]
    with torch.no_grad():
        eval_pts = (
            create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(m, n_facets, -1, -1)
        )
        cp_gt = fitted_cp.to(device)
        cp_id = ideal_cp.to(device)
        p_gt_l, _ = NURBSSurfaces(degrees.to(device), cp_gt, device=device).calculate_surface_points_and_normals(
            eval_pts, canting=None, facet_translations=None, device=device
        )
        p_id_l, _ = NURBSSurfaces(degrees.to(device), cp_id, device=device).calculate_surface_points_and_normals(
            eval_pts, canting=None, facet_translations=None, device=device
        )
        x = p_gt_l[..., 0].to(torch.float64)
        y = p_gt_l[..., 1].to(torch.float64)
        dz = p_gt_l[..., 2].to(torch.float64) - p_id_l[..., 2].to(torch.float64)
        design = torch.stack([x, y, torch.ones_like(x)], dim=-1)
        coef = torch.linalg.solve(
            design.transpose(-1, -2) @ design,
            design.transpose(-1, -2) @ dz.unsqueeze(-1),
        ).squeeze(-1)  # [M, F, 3] -> (a, b, c)
        a = coef[..., 0:1, None]
        b = coef[..., 1:2, None]
        c = coef[..., 2:3, None]
        cx = cp_gt[..., 0].to(torch.float64)
        cy = cp_gt[..., 1].to(torch.float64)
        z_plane = (a * cx + b * cy + c).to(cp_gt.dtype)

        cp_tilt = cp_id.clone()
        cp_tilt[..., 2] = cp_id[..., 2] + z_plane
        cp_detilt = cp_gt.clone()
        cp_detilt[..., 2] = cp_gt[..., 2] - z_plane
    return cp_tilt.cpu(), cp_detilt.cpu()


def _bitmap_centroids_norm(bitmaps: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Compute intensity-weighted centroid in normalized [0, 1] x [0, 1] (e_norm, u_norm) coordinates."""
    # bitmaps: [M, H(u_top_to_bot), W(e)] -> flip u back to bottom=0, top=1 to match cylinder z in [0, H]
    b = torch.flip(bitmaps, [1]).to(torch.float64)
    m, h, w = b.shape
    total = b.sum(dim=(-2, -1))
    e_grid = torch.linspace(0.0, 1.0, w, dtype=torch.float64, device=b.device)[None, None, :]
    u_grid = torch.linspace(0.0, 1.0, h, dtype=torch.float64, device=b.device)[None, :, None]
    e_c = torch.where(total > 0, (b * e_grid).sum(dim=(-2, -1)) / total.clamp(min=1e-12), torch.full_like(total, float("nan")))
    u_c = torch.where(total > 0, (b * u_grid).sum(dim=(-2, -1)) / total.clamp(min=1e-12), torch.full_like(total, float("nan")))
    return e_c.cpu().numpy(), u_c.cpu().numpy()


def trace_receiver_grid(
    sc: Any,
    surface_cps: dict[str, torch.Tensor],
    grid: dict[str, Any],
    sun_type: str,
    sun_params: dict[str, float],
    device: torch.device,
    *,
    use_axis_center: bool = False,
    batch_size: int = 16,
    seed: int = fm.SEED,
    bitmap_res: tuple[int, int] = fm.BITMAP_RES,
    track_centroids: bool = False,
) -> dict[str, Any]:
    """Trace multiple surface variants across all mirrors & solar grid points with exact CRN per sun time.

    Returns per-variant [M, T] intercept_factor, peak_flux (max pixel), optional centroid (e_norm, u_norm),
    and weighted / unweighted annual summaries.
    """
    hg = sc.heliostat_field.heliostat_groups[0]
    m = len(hg.names)
    t_n = int(grid["n_times"])
    rec_idx = get_receiver_target_index(sc)
    aim_pt = get_receiver_aim_point(sc, use_axis_center=use_axis_center).to(device)
    aim_batch = aim_pt.unsqueeze(0).expand(m, 4).contiguous()
    tidx_batch = torch.full((m,), rec_idx, dtype=torch.int32, device=device)
    active_mask = torch.ones(m, dtype=torch.int32, device=device)
    bm_res_t = torch.tensor(bitmap_res, device=device)

    fm.set_sun_distribution(sc, sun_type, sun_params, device)
    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(m, hg.number_of_facets_per_heliostat, -1, -1)
    )

    # Precompute surface points & normals on GPU for each variant (avoids recomputing NURBS T times)
    surf_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for name, cp in surface_cps.items():
            pts, nrms = NURBSSurfaces(hg.nurbs_degrees, cp.to(device), device=device).calculate_surface_points_and_normals(
                eval_pts, canting=hg.canting, facet_translations=hg.facet_translations, device=device
            )
            surf_cache[name] = (pts.reshape(m, -1, 4), nrms.reshape(m, -1, 4))

    eta_out = {name: np.zeros((m, t_n), dtype=np.float64) for name in surface_cps}
    peak_out = {name: np.zeros((m, t_n), dtype=np.float64) for name in surface_cps}
    e_cent = {name: np.zeros((m, t_n), dtype=np.float64) for name in surface_cps} if track_centroids else {}
    u_cent = {name: np.zeros((m, t_n), dtype=np.float64) for name in surface_cps} if track_centroids else {}

    inc_all = grid["inc_dirs"].to(device)
    with torch.no_grad():
        for ti in range(t_n):
            inc_batch = inc_all[ti].unsqueeze(0).expand(m, 4).contiguous()
            rt = None
            for name in surface_cps:
                pts_v, nrms_v = surf_cache[name]
                hg.surface_points = pts_v
                hg.surface_normals = nrms_v
                hg.activate_heliostats(active_heliostats_mask=active_mask, device=device)
                hg.align_surfaces_with_incident_ray_directions(
                    aim_points=aim_batch,
                    incident_ray_directions=inc_batch,
                    active_heliostats_mask=active_mask,
                    device=device,
                )
                if rt is None:
                    # Shared across all surface variants at time ti -> exact Common Random Numbers
                    rt = HeliostatRayTracer(
                        scenario=sc,
                        heliostat_group=hg,
                        blocking_active=False,
                        batch_size=min(batch_size, m),
                        random_seed=seed + ti,
                        bitmap_resolution=bm_res_t,
                        dni=None,
                    )
                bitmaps, intercept_f, _, _ = rt.trace_rays(
                    incident_ray_directions=inc_batch,
                    active_heliostats_mask=active_mask,
                    target_area_indices=tidx_batch,
                    device=device,
                )
                eta_out[name][:, ti] = intercept_f.to(torch.float64).cpu().numpy()
                peak_out[name][:, ti] = bitmaps.amax(dim=(-2, -1)).to(torch.float64).cpu().numpy()
                if track_centroids:
                    ec, uc = _bitmap_centroids_norm(bitmaps)
                    e_cent[name][:, ti] = ec
                    u_cent[name][:, ti] = uc

    w_en, w_unw = compute_mirror_energy_weights(hg.positions, aim_pt, grid)
    w_en_n = w_en / w_en.sum(axis=1, keepdims=True)
    w_unw_n = w_unw / w_unw.sum(axis=1, keepdims=True)

    summary: dict[str, dict[str, np.ndarray]] = {}
    for name in surface_cps:
        row: dict[str, np.ndarray] = {
            "eta_weighted": (eta_out[name] * w_en_n).sum(axis=1),
            "eta_unweighted": (eta_out[name] * w_unw_n).sum(axis=1),
            "peak_weighted": (peak_out[name] * w_en_n).sum(axis=1),
            "peak_unweighted": (peak_out[name] * w_unw_n).sum(axis=1),
            "eta_per_time": eta_out[name],
            "peak_per_time": peak_out[name],
        }
        if track_centroids:
            row["centroid_e_mean"] = np.nanmean(e_cent[name], axis=1)
            row["centroid_u_mean"] = np.nanmean(u_cent[name], axis=1)
        summary[name] = row

    return {
        "mirror_ids": list(hg.names),
        "aim_point": aim_pt.cpu().tolist(),
        "use_axis_center": bool(use_axis_center),
        "variants": summary,
    }
