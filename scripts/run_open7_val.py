"""Open #7 (7a + 7b) Val formal rendering & feature extraction script (LEDGER.md v6.10).

Implements Open #7 §§7-2 through 7-6 with strict split isolation and anti-leakage guards:
- Mode 'dry_run_train' (Stage 1, default): runs the EXACT same rendering and feature-extraction
  pipeline on a never-Val Train mirror subset (strictly disjoint from ALL 70 unique Val mirrors
  across all 3 splits, Pilot mirrors, and Test mirrors) so Stage 1 parity can be verified without
  touching any Val mirror.
- Mode 'val' (Stage 2, requires --confirm-val-release): runs ONCE on each split's QC-passed Val
  mirrors (id_random=32, near_far=30, east_west=23), never touching Test.

7a receiver rendering (§7-2, §7-3, §7-4):
- Native ARTIST convex-cylinder 'receiver', aim at patch center (center + R * normal).
- N_RAYS=100, Klein 12d x 1h solar grid (T=116, el >= 10 deg), energy-weighted & unweighted,
  Gaussian 2.09 mrad sunshape (optional Buie CSR=0.02/0.05 sensitivity), degree-[3,3] cache,
  PYTHONHASHSEED=0, aperture sensitivity x1.00 / x0.75 / x1.25.
- Surfaces: ideal, truth (deg-[3,3]), prior_mean (full Train(S) mean, asserted identical to #4b
  audit_baselines_{split}_deg3_cp.pt), #4b 300-step MAP K=10 (results/surfaces/kcurve_*_map300_cp.pt),
  plus R8 tilt_only / detilt_only decomposition of truth ONLY at scale=1.00.
- E1 columns explicitly left None pending Open #6 Val completion.
- Optional R10 raw deflectometry sensitivity (from local .h5 or pre-packed compact .pt).

7b screening features (§7-5):
- Reuses #4b archived per-mirror frame_ids (K=10 primary + K=1/2/5 5-draw subsets) in Val mode,
  or archived X4 train frame_ids + deterministic K=1/2/5 draws in dry_run_train mode.
- Asserts zero overlap between K=10 input frame_ids and unseen_frame_ids for every mirror.
- Uses each split's locked H6 config (results/gate_b_{split}.json) and Train(S) Prior-Mean.
- Persists all per-mirror & per-frame intermediate values (frame_ids, eta, dL, peak, F1-F4).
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
from artist.geometry import coordinates
from artist.io.paint_scenario_parser import extract_paint_deflectometry_data
from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import create_nurbs_evaluation_grid
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from run_gate_b import MANIFEST_PATH, build_split_scenario, load_mirror_cal_batch, trace_one_mirror_in_group
from run_open7_7a_prior_mean_train import SCALES, compute_loo_prior_mean_cps
from run_open7_7a_train import (
    DEG3_CACHE_PATH,
    GAUSS_H0,
    SPLITS,
    get_never_val_train_pools,
    require_hash_seed,
)
from run_open7_7b_features_train import compute_spot_moments, fit_f4_facet_tilts_batched

# Registered Open #7 §7-5 primary score parameters (frozen on never-Val Train pools, X8/X11/X12)
PREREG_MAIN_SCORE_PARAMS: dict[str, dict[str, float]] = {
    "id_random": {
        "w": 0.10,
        "g_mean": 0.00603185,
        "g_std": 0.01709224,
        "f1_excess_pm_mean": 0.0292016,
        "f1_excess_pm_std": 0.07536562,
    },
    "near_far": {
        "w": 0.05,
        "g_mean": 0.0009848,
        "g_std": 0.00397946,
        "f1_excess_pm_mean": 0.01516265,
        "f1_excess_pm_std": 0.07347394,
    },
    "east_west": {
        "w": 0.25,
        "g_mean": 0.00172064,
        "g_std": 0.00524554,
        "f1_excess_pm_mean": 0.01849347,
        "f1_excess_pm_std": 0.08555443,
    },
}

# Registered Open #7 §7-7 AUROC p80 thresholds (frozen on never-Val Train pools, X5)
PREREG_AUROC_P80_THRESHOLDS: dict[str, float] = {
    "id_random": 0.007328,
    "near_far": 0.000402,
    "east_west": 0.003613,
}

DEFAULT_MAIN_SCORE_JSON = Path("results/open7_exploration/open7_main_score_power.json")
DEFAULT_TRAIN_CV_JSON = Path("results/open7_exploration/open7_train_cv_power.json")
DEFAULT_EXPL_7A_JSON = Path("results/open7_exploration/7a_train_losses.json")
DEFAULT_EXPL_7B_JSON = Path("results/open7_exploration/7b_train_features.json")
BUIE_SENSITIVITIES: tuple[tuple[str, dict[str, float]], ...] = (
    ("buie_csr002", {"csr": 0.02, "sigma_slope_mrad": 0.0}),
    ("buie_csr005", {"csr": 0.05, "sigma_slope_mrad": 0.0}),
)


def verify_prereg_params_consistency(
    main_score_json: Path = DEFAULT_MAIN_SCORE_JSON,
    train_cv_json: Path = DEFAULT_TRAIN_CV_JSON,
) -> dict[str, Any]:
    """Assert exact parity between LEDGER §7-5/§7-7 constants and exploration JSON artifacts."""
    ms_data = json.loads(main_score_json.read_text())
    cv_data = json.loads(train_cv_json.read_text())
    by_g = ms_data["by_g_candidate"]["one_minus_eta_pm_w"]

    verified: dict[str, Any] = {}
    for s in SPLITS:
        fp = by_g[s]["final_prereg_params"]
        assert fp["selected_g"] == "one_minus_eta_pm_w", f"{s}: unexpected selected_g={fp['selected_g']}"
        assert int(fp["std_ddof"]) == 0, f"{s}: expected std_ddof=0, got {fp['std_ddof']}"
        for key, ref_val in PREREG_MAIN_SCORE_PARAMS[s].items():
            got_val = float(fp[key])
            assert abs(got_val - ref_val) <= 1e-8, (
                f"Prereg param mismatch [{s}.{key}]: LEDGER={ref_val} vs JSON={got_val}"
            )
        p80_got = float(cv_data["splits"][s]["p80_threshold_full_train"])
        p80_ref = PREREG_AUROC_P80_THRESHOLDS[s]
        assert abs(p80_got - p80_ref) <= 1e-6, (
            f"AUROC p80 mismatch [{s}]: LEDGER={p80_ref} vs JSON={p80_got}"
        )
        verified[s] = {
            **PREREG_MAIN_SCORE_PARAMS[s],
            "auroc_p80_threshold": p80_ref,
            "selected_g": "one_minus_eta_pm_w",
            "std_ddof": 0,
        }
    return verified


def compute_split_prior_mean_z(
    split_name: sl.SplitName,
    cache: dict[str, Any],
    *,
    verify_audit_baseline: bool = True,
) -> tuple[torch.Tensor, list[str], float | None]:
    """Compute split's Train(S) Prior-Mean z_local [4, 8, 8], matching #4b Prior-Mean bit-for-bit."""
    train_ids = sl.get_split_ids(split_name, ("train",), allow_test=False, apply_defl_qc=True)
    sl.assert_no_leakage(split_name, train_ids, allowed_roles=("train",), allow_test=False, apply_defl_qc=True)
    z_mean = (
        torch.stack([cache["mirrors"][h]["z_local"].to(torch.float64) for h in train_ids], dim=0)
        .mean(dim=0)
        .to(torch.float32)
    )
    audit_diff: float | None = None
    audit_path = Path(f"results/surfaces/audit_baselines_{split_name}_deg3_cp.pt")
    if verify_audit_baseline and audit_path.exists():
        bl = torch.load(audit_path, map_location="cpu", weights_only=False)
        assert bl["split"] == split_name, f"Audit baseline split mismatch: {bl['split']} != {split_name}"
        assert bl["train_ids"] == train_ids, f"Audit baseline train_ids mismatch for {split_name}"
        audit_diff = float((z_mean - bl["prior_mean_z_local"]).abs().max().item())
        assert audit_diff < 1e-6, f"Prior-Mean z_local mismatch vs {audit_path}: max_diff={audit_diff}"
    return z_mean, train_ids, audit_diff


def build_prior_mean_cps_from_z(
    hg_names: list[str],
    cache: dict[str, Any],
    z_mean: torch.Tensor,
) -> torch.Tensor:
    """Attach a split's [4, 8, 8] Prior-Mean z_local onto each mirror's ideal_cp (x, y)."""
    cps = []
    for h in hg_names:
        cp = cache["mirrors"][h]["ideal_cp"].clone()
        cp[..., 2] = z_mean
        cps.append(cp)
    return torch.stack(cps, dim=0)


def load_4b_map300_k10_cps(
    split_name: sl.SplitName,
    hg_names: list[str],
    expected_val_ids: list[str],
) -> torch.Tensor:
    """Load audited #4b 300-step MAP K=10 control points ordered by hg_names."""
    surf_path = Path(f"results/surfaces/kcurve_{split_name}_H6_deg3_map300_cp.pt")
    assert surf_path.exists(), f"Missing #4b surface file: {surf_path}"
    surf = torch.load(surf_path, map_location="cpu", weights_only=False)
    assert surf["split"] == split_name, f"Surface split mismatch: {surf['split']} != {split_name}"
    assert surf["nurbs_degrees"] == [3, 3], f"Surface degree mismatch: {surf['nurbs_degrees']}"
    s_ids = list(surf["val_ids"])
    assert s_ids == expected_val_ids, f"Surface val_ids mismatch for {split_name}"
    assert set(hg_names) == set(s_ids), f"Scenario names mismatch for {split_name}"

    raw_cp = surf["by_k"]["10"]["map300_cp"]  # [N_val, 1, 1, 4, 8, 8, 3]
    assert raw_cp.ndim == 7 and raw_cp.shape[0] == len(s_ids) and raw_cp.shape[1] == 1 and raw_cp.shape[2] == 1, (
        f"Unexpected map300_cp shape {tuple(raw_cp.shape)}"
    )
    cp_squeezed = raw_cp[:, 0, 0]  # [N_val, 4, 8, 8, 3]
    idx_map = {h: i for i, h in enumerate(s_ids)}
    return torch.stack([cp_squeezed[idx_map[h]] for h in hg_names], dim=0)


def select_dry_run_never_val_mirrors(
    split_name: sl.SplitName,
    per_split_nv: dict[str, list[str]],
    all_val: set[str],
    n_mirrors: int = 10,
    expl_7a_path: Path = DEFAULT_EXPL_7A_JSON,
) -> list[str]:
    """Deterministically pick n_mirrors never-Val Train mirrors spanning the loss distribution."""
    nv_ids = list(per_split_nv[split_name])
    sl.assert_no_leakage(split_name, nv_ids, allowed_roles=("train",), allow_test=False, apply_defl_qc=True)
    assert not (set(nv_ids) & all_val), f"Val mirror leaked into {split_name} never-Val pool"
    assert not (set(nv_ids) & sl.PILOT_MIRRORS), f"Pilot mirror leaked into {split_name} never-Val pool"

    if n_mirrors >= len(nv_ids):
        chosen = sorted(nv_ids)
    elif expl_7a_path.exists():
        # Stratified evenly by rank of dl_truth_w so dry-run covers high-, mid-, and low-loss mirrors
        ref = json.loads(expl_7a_path.read_text())["by_scale"]["1.00"]["per_mirror"]
        ordered = sorted(nv_ids, key=lambda h: (float(ref[h]["dl_truth_w"]), h))
        idxs = sorted({int(round(i * (len(ordered) - 1) / max(n_mirrors - 1, 1))) for i in range(n_mirrors)})
        chosen = sorted(ordered[i] for i in idxs)
    else:
        idxs = [int(round(i * (len(nv_ids) - 1) / max(n_mirrors - 1, 1))) for i in range(n_mirrors)]
        chosen = sorted({nv_ids[i] for i in idxs})

    assert not (set(chosen) & all_val), "LEAKAGE: Val mirror entered dry-run selection!"
    assert not (set(chosen) & sl.PILOT_MIRRORS), "LEAKAGE: Pilot mirror entered dry-run selection!"
    sl.assert_no_leakage(split_name, chosen, allowed_roles=("train",), allow_test=False, apply_defl_qc=True)
    return chosen


def build_raw_defl_surface_pack(
    mirror_ids: list[str],
    cache: dict[str, Any],
    *,
    method: str = "uniform_stride_2500",
) -> dict[str, Any]:
    """Resample raw PAINT deflectometry .h5 points/normals onto uniform 4x(50x50)=10000 grid per mirror.

    Must run on a machine that has data/clean_pool/*/Deflectometry/*.h5 (local Mac).
    Returns a compact CPU tensor dict ({'points': [M, 10000, 4], 'normals': [M, 10000, 4], ...})
    suitable for either local CPU tracing or rsync to GPU nodes.
    """
    from scipy.spatial import cKDTree

    assert method in ("kd_nearest_50x50", "uniform_stride_2500"), f"Unknown R10 method={method!r}"
    dev = torch.device("cpu")
    deg = torch.tensor([3, 3], dtype=torch.int32, device=dev)
    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=dev), device=dev)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(1, 4, -1, -1)
    )
    pts_by_m: dict[str, torch.Tensor] = {}
    nrm_by_m: dict[str, torch.Tensor] = {}
    diag_by_m: dict[str, dict[str, Any]] = {}

    for hid in sorted(mirror_ids):
        m = cache["mirrors"][hid]
        defl_path = Path(m["best_defl_path"])
        assert defl_path.exists(), f"Raw deflectometry .h5 missing locally: {defl_path}"
        pts_list, nrm_list = extract_paint_deflectometry_data(defl_path, number_of_facets=4, device=dev)
        nb_id = NURBSSurfaces(deg, m["ideal_cp"].unsqueeze(0), device=dev)
        p_id, _ = nb_id.calculate_surface_points_and_normals(
            eval_pts,
            canting=m["canting"].unsqueeze(0),
            facet_translations=m["facet_translations"].unsqueeze(0),
            device=dev,
        )
        f_pts, f_nrms = [], []
        max_nn_dist = 0.0
        n_raw_counts = []
        for fi in range(4):
            p_raw = pts_list[fi].numpy()
            n_raw = nrm_list[fi].numpy()
            n_raw_counts.append(int(p_raw.shape[0]))
            if method == "kd_nearest_50x50":
                tree = cKDTree(p_raw[:, :2])
                dists, nn = tree.query(p_id[0, fi, :, :2].numpy(), k=1)
                max_nn_dist = max(max_nn_dist, float(dists.max()))
                p_sel = torch.from_numpy(p_raw[nn]).to(torch.float32)
                n_sel = torch.from_numpy(n_raw[nn]).to(torch.float32)
            else:
                n_target = fm.SURF_PTS[0] * fm.SURF_PTS[1]
                idxs = np.linspace(0, p_raw.shape[0] - 1, n_target, dtype=np.int64)
                p_sel = torch.from_numpy(p_raw[idxs]).to(torch.float32)
                n_sel = torch.from_numpy(n_raw[idxs]).to(torch.float32)
            n_sel = n_sel / n_sel.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            f_pts.append(coordinates.convert_3d_points_to_4d_format(p_sel, device=dev))
            f_nrms.append(coordinates.convert_3d_directions_to_4d_format(n_sel, device=dev))
        pts_by_m[hid] = torch.cat(f_pts, dim=0)  # [10000, 4]
        nrm_by_m[hid] = torch.cat(f_nrms, dim=0)  # [10000, 4]
        diag_by_m[hid] = {
            "defl_path": str(defl_path),
            "n_raw_per_facet": n_raw_counts,
            "max_nn_dist_m": round(max_nn_dist, 6),
        }

    return {
        "method": method,
        "surf_pts": list(fm.SURF_PTS),
        "mirror_ids": sorted(mirror_ids),
        "points": pts_by_m,
        "normals": nrm_by_m,
        "diagnostics": diag_by_m,
    }


def trace_raw_deflectometry_receiver(
    sc: Any,
    ideal_cp: torch.Tensor,         # [M, 4, 8, 8, 3]
    raw_pts: torch.Tensor,          # [M, 10000, 4]
    raw_nrms: torch.Tensor,         # [M, 10000, 4]
    grid: dict[str, Any],
    sun_type: str,
    sun_params: dict[str, float],
    device: torch.device,
    *,
    batch_size: int = 16,
    seed: int = fm.SEED,
    bitmap_res: tuple[int, int] = fm.BITMAP_RES,
) -> dict[str, Any]:
    """Trace raw deflectometry point-cloud surfaces directly on the convex cylinder receiver with exact CRN vs ideal."""
    hg = sc.heliostat_field.heliostat_groups[0]
    m = len(hg.names)
    t_n = int(grid["n_times"])
    rec_idx = rl.get_receiver_target_index(sc)
    aim_pt = rl.get_receiver_aim_point(sc, use_axis_center=False).to(device)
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
    with torch.no_grad():
        id_pts, id_nrms = NURBSSurfaces(hg.nurbs_degrees, ideal_cp.to(device), device=device).calculate_surface_points_and_normals(
            eval_pts, canting=hg.canting, facet_translations=hg.facet_translations, device=device
        )
        # Pair ideal canted normals onto the EXACT same physical ray origins as raw_pts so ideal & raw_defl
        # share identical uniform physical area weighting and Common Random Numbers (avoids B-spline center-bunching).
        raw_pts_d = raw_pts.to(device)
        surf_cache = {
            "ideal": (raw_pts_d, id_nrms.reshape(m, -1, 4)),
            "raw_defl": (raw_pts_d, raw_nrms.to(device)),
        }
    assert surf_cache["ideal"][0].shape == surf_cache["raw_defl"][0].shape, (
        f"R10 point count mismatch: ideal={tuple(surf_cache['ideal'][0].shape)} vs raw={tuple(surf_cache['raw_defl'][0].shape)}"
    )

    eta_out = {name: np.zeros((m, t_n), dtype=np.float64) for name in surf_cache}
    peak_out = {name: np.zeros((m, t_n), dtype=np.float64) for name in surf_cache}
    inc_all = grid["inc_dirs"].to(device)

    with torch.no_grad():
        for ti in range(t_n):
            inc_batch = inc_all[ti].unsqueeze(0).expand(m, 4).contiguous()
            rt = None
            for name in ("ideal", "raw_defl"):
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

    w_en, w_unw = rl.compute_mirror_energy_weights(hg.positions, aim_pt, grid)
    w_en_n = w_en / w_en.sum(axis=1, keepdims=True)
    w_unw_n = w_unw / w_unw.sum(axis=1, keepdims=True)

    summary: dict[str, dict[str, np.ndarray]] = {}
    for name in ("ideal", "raw_defl"):
        summary[name] = {
            "eta_weighted": (eta_out[name] * w_en_n).sum(axis=1),
            "eta_unweighted": (eta_out[name] * w_unw_n).sum(axis=1),
            "peak_weighted": (peak_out[name] * w_en_n).sum(axis=1),
            "peak_unweighted": (peak_out[name] * w_unw_n).sum(axis=1),
        }
    return {"mirror_ids": list(hg.names), "variants": summary}


def _load_frame_schedule_for_split(
    split_name: sl.SplitName,
    mirror_ids: list[str],
    mode: str,
    manifest: dict[str, Any],
    cache: dict[str, Any],
    expl_7b_data: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Return per-mirror frame_ids_k10, k_draws (K=1/2/5/10), and unseen_frame_ids with strict disjointness checks."""
    schedule: dict[str, dict[str, Any]] = {}
    if mode == "val":
        kc_path = Path(f"results/kcurve_{split_name}_H6_deg3_map300.json")
        assert kc_path.exists(), f"Missing #4b archived kcurve JSON: {kc_path}"
        kc = json.loads(kc_path.read_text())
        assert kc["split"] == split_name and kc["val_ids"] == mirror_ids, f"#4b val_ids mismatch for {split_name}"
        for hid in mirror_ids:
            tr10 = [str(f) for f in kc["by_k"]["10"]["frame_ids"][hid][0]]
            unseen = [str(f) for f in kc["unseen_frame_ids"][hid]]
            assert len(tr10) == 10, f"{split_name}/{hid}: expected 10 K=10 frames, got {len(tr10)}"
            fm.assert_disjoint_frame_ids(tr10, unseen, label=f"open7_val/{split_name}/{hid}")
            k_draws: dict[str, list[list[str]]] = {"10": [tr10]}
            tr10_set = set(tr10)
            for k_str in ("1", "2", "5"):
                draws = [[str(f) for f in d] for d in kc["by_k"][k_str]["frame_ids"][hid]]
                assert len(draws) == 5, f"{split_name}/{hid} K={k_str}: expected 5 draws, got {len(draws)}"
                for di, d in enumerate(draws):
                    assert len(d) == int(k_str), f"{split_name}/{hid} K={k_str} draw {di}: wrong len {len(d)}"
                    assert set(d) <= tr10_set, f"{split_name}/{hid} K={k_str} draw {di}: frame not in K=10 pool!"
                    fm.assert_disjoint_frame_ids(d, unseen, label=f"open7_val/{split_name}/{hid}/K{k_str}/d{di}")
                k_draws[k_str] = draws
            schedule[hid] = {
                "frame_ids_k10": tr10,
                "unseen_frame_ids": unseen,
                "k_draws": k_draws,
                "frame_source": str(kc_path),
            }
    else:
        # Dry-run on never-Val Train mirrors: reuse archived X4 frame_ids if available, verify zero overlap with test pool
        expl_pm = expl_7b_data["splits"][split_name]["per_mirror"] if expl_7b_data is not None else {}
        for vi, hid in enumerate(mirror_ids):
            hinfo = manifest["heliostats"][hid]
            best_dt = cache["mirrors"][hid]["best_defl_datetime"]
            sp = sl.build_paint_official_frame_splits(
                hid, hinfo["calibrations"], best_dt, split_type="balanced", window_days=180.0
            )
            unseen = sorted(str(c["id"]) for c in sp["test"])
            if hid in expl_pm:
                tr10 = [str(f) for f in expl_pm[hid]["frame_ids"]]
                src = str(DEFAULT_EXPL_7B_JSON)
            else:
                tr10 = [str(c["id"]) for c in sorted(sp["train"], key=lambda c: str(c["id"]))[:10]]
                src = "paint_balanced_train"
            assert len(tr10) == 10, f"dry_run/{split_name}/{hid}: expected 10 frames, got {len(tr10)}"
            fm.assert_disjoint_frame_ids(tr10, unseen, label=f"open7_dryrun/{split_name}/{hid}")
            pool_dicts = [{"id": fid} for fid in tr10]
            k_draws = {"10": [tr10]}
            for k_int in (1, 2, 5):
                draws_d = sl.sample_k_shot_draws(pool_dicts, k=k_int, n_draws=5, seed=fm.SEED + vi * 10 + k_int)
                draws = [[str(c["id"]) for c in d] for d in draws_d]
                for di, d in enumerate(draws):
                    fm.assert_disjoint_frame_ids(d, unseen, label=f"open7_dryrun/{split_name}/{hid}/K{k_int}/d{di}")
                k_draws[str(k_int)] = draws
            schedule[hid] = {
                "frame_ids_k10": tr10,
                "unseen_frame_ids": unseen,
                "k_draws": k_draws,
                "frame_source": src,
            }
    return schedule


def run_split_open7(
    split_name: sl.SplitName,
    mirror_ids: list[str],
    mode: str,
    manifest: dict[str, Any],
    cache: dict[str, Any],
    grid: dict[str, Any],
    device: torch.device,
    *,
    batch_size: int = 16,
    f4_batch_size: int = 12,
    f4_steps: int = 60,
    seed: int = fm.SEED,
    include_buie: bool = False,
    raw_defl_pack: dict[str, Any] | None = None,
    expl_7b_data: dict[str, Any] | None = None,
    dry_run_loo_pool: list[str] | None = None,
) -> dict[str, Any]:
    """Run full 7a receiver rendering + 7b feature extraction for one split."""
    t_split = time.perf_counter()

    # 1. Hard role & leakage isolation guard
    if mode == "val":
        expected_val = sl.get_split_ids(split_name, ("val",), allow_test=False, apply_defl_qc=True)
        assert mirror_ids == expected_val, f"[{split_name}] Val mirror list mismatch!"
        sl.assert_no_leakage(split_name, mirror_ids, allowed_roles=("val",), allow_test=False, apply_defl_qc=True)
    elif mode == "dry_run_train":
        sl.assert_no_leakage(split_name, mirror_ids, allowed_roles=("train",), allow_test=False, apply_defl_qc=True)
        all_val = set()
        for s in SPLITS:
            all_val |= set(sl.get_split_ids(s, ("val",), allow_test=False, apply_defl_qc=True))
        assert not (set(mirror_ids) & all_val), f"[{split_name}] LEAKAGE: Val mirror in dry_run_train!"
        assert not (set(mirror_ids) & sl.PILOT_MIRRORS), f"[{split_name}] LEAKAGE: Pilot mirror in dry_run_train!"
    else:
        raise ValueError(f"Unknown mode={mode!r}")

    tbl = sl.load_split_table(split_name)
    gate_b = json.loads(Path(f"results/gate_b_{split_name}.json").read_text())
    assert gate_b["split"] == split_name
    h6_cfg = gate_b["candidates"]["H6"]

    # 2. Prior-Mean control points (full Train(S) mean, matching #4b Prior-Mean)
    z_pm_train, train_ids, pm_audit_diff = compute_split_prior_mean_z(split_name, cache, verify_audit_baseline=True)

    # 3. Build scenario and surface variants for 7a
    sc_7a = build_split_scenario(mirror_ids, manifest, cache, n_rays=100, device=device, use_fitted=True)
    deg = sc_7a.heliostat_field.heliostat_groups[0].nurbs_degrees
    fm.assert_cache_degrees_match(cache, deg)
    hg_names = list(sc_7a.heliostat_field.heliostat_groups[0].names)
    assert set(hg_names) == set(mirror_ids) and len(hg_names) == len(mirror_ids)

    cp_id = torch.stack([cache["mirrors"][h]["ideal_cp"] for h in hg_names], dim=0)
    cp_gt = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in hg_names], dim=0)
    cant = torch.stack([cache["mirrors"][h]["canting"] for h in hg_names], dim=0)
    trans = torch.stack([cache["mirrors"][h]["facet_translations"] for h in hg_names], dim=0)

    if dry_run_loo_pool is not None:
        # Optional Stage-1 parity mode: use exact X8a LOO never-Val Prior-Mean for apples-to-apples parity check
        assert mode == "dry_run_train", "LOO Prior-Mean is only allowed in dry_run_train parity check"
        n_pool = len(dry_run_loo_pool)
        z_pool_sum = torch.stack([cache["mirrors"][h]["z_local"].to(torch.float64) for h in dry_run_loo_pool], dim=0).sum(dim=0)
        pm_list = []
        for h in hg_names:
            cp = cache["mirrors"][h]["ideal_cp"].clone()
            z_loo_h = ((z_pool_sum - cache["mirrors"][h]["z_local"].to(torch.float64)) / float(n_pool - 1)).to(torch.float32)
            cp[..., 2] = z_loo_h
            pm_list.append(cp)
        cp_pm = torch.stack(pm_list, dim=0)
        pm_mode_tag = "loo_never_val_train_parity"
    else:
        cp_pm = build_prior_mean_cps_from_z(hg_names, cache, z_pm_train)
        pm_mode_tag = "full_split_train_mean_matching_4b"

    cp_map300: torch.Tensor | None = None
    if mode == "val":
        cp_map300 = load_4b_map300_k10_cps(split_name, hg_names, mirror_ids)

    # R8 tilt / detilt decomposition of truth (computed once, rendered ONLY at scale=1.00 per §7-3)
    cp_tilt, cp_detilt = rl.decompose_facet_tilt_and_detilt(cp_gt, cp_id, deg, device)
    m3_full = fm.compute_surface_3d_metrics(cp_id, cp_gt, cant, trans, deg, device)
    m3_tilt = fm.compute_surface_3d_metrics(cp_id, cp_tilt, cant, trans, deg, device)

    base_h = float(sc_7a.solar_tower.target_areas[1].heights[0].item())
    base_a = float(sc_7a.solar_tower.target_areas[1].opening_angles[0].item())

    # 4. Run 7a receiver raytracing across scales {1.00, 0.75, 1.25}
    by_scale: dict[str, Any] = {}
    for scale in SCALES:
        t0 = time.perf_counter()
        s_key = f"{scale:.2f}"
        rl.set_receiver_aperture_scale(sc_7a, scale, base_height=base_h, base_opening_angle=base_a)
        cps_trace: dict[str, torch.Tensor] = {
            "ideal": cp_id,
            "truth": cp_gt,
            "prior_mean": cp_pm,
        }
        if cp_map300 is not None:
            cps_trace["map300_k10"] = cp_map300
        if abs(scale - 1.0) < 1e-6:
            cps_trace["tilt_only"] = cp_tilt
            cps_trace["detilt_only"] = cp_detilt

        tr = rl.trace_receiver_grid(
            sc_7a,
            cps_trace,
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
        surf_keys = ["truth", "prior_mean"] + (["map300_k10"] if cp_map300 is not None else [])
        for i, h in enumerate(hg_names):
            eta_id_w = float(v["ideal"]["eta_weighted"][i])
            eta_id_u = float(v["ideal"]["eta_unweighted"][i])
            pk_id_w = float(v["ideal"]["peak_weighted"][i])
            pk_id_u = float(v["ideal"]["peak_unweighted"][i])

            row: dict[str, Any] = {
                "r_m": round(float(tbl[h]["r_m"]), 3),
                "east_m": round(float(tbl[h]["east_m"]), 3),
                "north_m": round(float(tbl[h]["north_m"]), 3),
                "eta_ideal_w": round(eta_id_w, 6),
                "eta_ideal_u": round(eta_id_u, 6),
                "one_minus_eta_ideal_w": round(1.0 - eta_id_w, 6),
                "peak_ideal_w": round(pk_id_w, 6),
                "peak_ideal_u": round(pk_id_u, 6),
                # Placeholders for E1 (to be filled after Open #6 completes per §7-4)
                "eta_e1_a1_w": None,
                "dl_e1_a1_w": None,
                "peak_rel_diff_e1_a1_w": None,
                "eta_e1_a2_w": None,
                "dl_e1_a2_w": None,
                "peak_rel_diff_e1_a2_w": None,
            }
            for sk in surf_keys:
                eta_w = float(v[sk]["eta_weighted"][i])
                eta_u = float(v[sk]["eta_unweighted"][i])
                pk_w = float(v[sk]["peak_weighted"][i])
                pk_u = float(v[sk]["peak_unweighted"][i])
                tag = "pm" if sk == "prior_mean" else sk
                row[f"eta_{tag}_w"] = round(eta_w, 6)
                row[f"eta_{tag}_u"] = round(eta_u, 6)
                row[f"dl_{tag}_w"] = round(eta_id_w - eta_w, 6)
                row[f"dl_{tag}_u"] = round(eta_id_u - eta_u, 6)
                row[f"peak_{tag}_w"] = round(pk_w, 6)
                row[f"peak_{tag}_u"] = round(pk_u, 6)
                row[f"peak_rel_diff_{tag}_w"] = round((pk_w - pk_id_w) / max(pk_id_w, 1e-12), 6)
                row[f"peak_abs_rel_diff_{tag}_w"] = round(abs(pk_w - pk_id_w) / max(pk_id_w, 1e-12), 6)
                row[f"peak_drop_rel_{tag}_w"] = round((pk_id_w - pk_w) / max(pk_id_w, 1e-12), 6)

            # Zero-photo geometry comparator G = 1 - eta_pm (frozen §7-6)
            row["one_minus_eta_pm_w"] = round(1.0 - float(v["prior_mean"]["eta_weighted"][i]), 6)
            row["one_minus_eta_pm_u"] = round(1.0 - float(v["prior_mean"]["eta_unweighted"][i]), 6)

            if cp_map300 is None:
                row["eta_map300_k10_w"] = None
                row["dl_map300_k10_w"] = None
                row["peak_rel_diff_map300_k10_w"] = None
                row["peak_abs_rel_diff_map300_k10_w"] = None

            if abs(scale - 1.0) < 1e-6:
                eta_t_w = float(v["tilt_only"]["eta_weighted"][i])
                eta_d_w = float(v["detilt_only"]["eta_weighted"][i])
                eta_t_u = float(v["tilt_only"]["eta_unweighted"][i])
                eta_d_u = float(v["detilt_only"]["eta_unweighted"][i])
                dl_t_w = eta_id_w - eta_t_w
                dl_d_w = eta_id_w - eta_d_w
                row["eta_tilt_w"] = round(eta_t_w, 6)
                row["eta_detilt_w"] = round(eta_d_w, 6)
                row["dl_tilt_w"] = round(dl_t_w, 6)
                row["dl_detilt_w"] = round(dl_d_w, 6)
                row["dl_tilt_u"] = round(eta_id_u - eta_t_u, 6)
                row["dl_detilt_u"] = round(eta_id_u - eta_d_u, 6)
                row["defect_type_binary"] = "tilt" if dl_t_w > dl_d_w else "detilt"
                row["warp_3d_mrad"] = round(float(m3_full["normal_rmse_mrad"][i]), 5)
                row["warp_detilt_mrad"] = round(float(m3_full["normal_rmse_detilt_mrad"][i]), 5)
                row["warp_tilt_mrad"] = round(float(m3_tilt["normal_rmse_mrad"][i]), 5)
            per_m[h] = row

        dl_arr = np.array([per_m[h]["dl_truth_w"] for h in hg_names], dtype=np.float64)
        by_scale[s_key] = {
            "elapsed_s": el_s,
            "height_m": round(float(sc_7a.solar_tower.target_areas[1].heights[0].item()), 5),
            "opening_angle_deg": round(float(torch.rad2deg(sc_7a.solar_tower.target_areas[1].opening_angles[0]).item()), 4),
            "radius_m": round(float(sc_7a.solar_tower.target_areas[1].radii[0].item()), 5),
            "mean_dl_truth_w": round(float(dl_arr.mean()), 6),
            "median_dl_truth_w": round(float(np.median(dl_arr)), 6),
            "max_dl_truth_w": round(float(dl_arr.max()), 6),
            "per_mirror": per_m,
        }
        print(
            f"  [{split_name} | 7a] scale={s_key} ({el_s:.1f}s): "
            f"mean_dl_truth={dl_arr.mean():.5f}, max={dl_arr.max():.5f}",
            flush=True,
        )

    rl.set_receiver_aperture_scale(sc_7a, 1.0, base_height=base_h, base_opening_angle=base_a)

    # Optional Buie sunshape sensitivity at scale=1.00 (§7-2)
    buie_out: dict[str, Any] = {}
    if include_buie:
        for b_tag, b_params in BUIE_SENSITIVITIES:
            tb0 = time.perf_counter()
            tr_b = rl.trace_receiver_grid(
                sc_7a,
                {"ideal": cp_id, "truth": cp_gt, "prior_mean": cp_pm},
                grid,
                "buie",
                b_params,
                device,
                use_axis_center=False,
                batch_size=batch_size,
                seed=seed,
            )
            vb = tr_b["variants"]
            pm_b: dict[str, dict[str, float]] = {}
            for i, h in enumerate(hg_names):
                e_id = float(vb["ideal"]["eta_weighted"][i])
                e_gt = float(vb["truth"]["eta_weighted"][i])
                e_pm = float(vb["prior_mean"]["eta_weighted"][i])
                pm_b[h] = {
                    "eta_ideal_w": round(e_id, 6),
                    "eta_truth_w": round(e_gt, 6),
                    "dl_truth_w": round(e_id - e_gt, 6),
                    "eta_pm_w": round(e_pm, 6),
                    "one_minus_eta_pm_w": round(1.0 - e_pm, 6),
                }
            buie_out[b_tag] = {
                "sun_params": b_params,
                "elapsed_s": round(time.perf_counter() - tb0, 2),
                "per_mirror": pm_b,
            }
            print(f"  [{split_name} | 7a] {b_tag} done ({buie_out[b_tag]['elapsed_s']:.1f}s)", flush=True)

    # Optional R10 raw deflectometry sensitivity at scale=1.00 (§7-2, §7-7)
    r10_out: dict[str, Any] | None = None
    if raw_defl_pack is not None:
        tr10_0 = time.perf_counter()
        raw_pts = torch.stack([raw_defl_pack["points"][h] for h in hg_names], dim=0)
        raw_nrms = torch.stack([raw_defl_pack["normals"][h] for h in hg_names], dim=0)
        tr_r10 = trace_raw_deflectometry_receiver(
            sc_7a,
            cp_id,
            raw_pts,
            raw_nrms,
            grid,
            GAUSS_H0[0],
            GAUSS_H0[1],
            device,
            batch_size=batch_size,
            seed=seed,
        )
        vr = tr_r10["variants"]
        pm_r10: dict[str, dict[str, float]] = {}
        for i, h in enumerate(hg_names):
            e_id = float(vr["ideal"]["eta_weighted"][i])
            e_rd = float(vr["raw_defl"]["eta_weighted"][i])
            e_id_u = float(vr["ideal"]["eta_unweighted"][i])
            e_rd_u = float(vr["raw_defl"]["eta_unweighted"][i])
            pk_id = float(vr["ideal"]["peak_weighted"][i])
            pk_rd = float(vr["raw_defl"]["peak_weighted"][i])
            pm_r10[h] = {
                "eta_ideal_w": round(e_id, 6),
                "eta_raw_defl_w": round(e_rd, 6),
                "dl_raw_defl_w": round(e_id - e_rd, 6),
                "eta_ideal_u": round(e_id_u, 6),
                "eta_raw_defl_u": round(e_rd_u, 6),
                "dl_raw_defl_u": round(e_id_u - e_rd_u, 6),
                "peak_ideal_w": round(pk_id, 6),
                "peak_raw_defl_w": round(pk_rd, 6),
                "peak_rel_diff_raw_defl_w": round((pk_rd - pk_id) / max(pk_id, 1e-12), 6),
                "peak_abs_rel_diff_raw_defl_w": round(abs(pk_rd - pk_id) / max(pk_id, 1e-12), 6),
            }
        r10_out = {
            "method": raw_defl_pack["method"],
            "elapsed_s": round(time.perf_counter() - tr10_0, 2),
            "per_mirror": pm_r10,
        }
        print(f"  [{split_name} | 7a R10] raw deflectometry traced ({r10_out['elapsed_s']:.1f}s)", flush=True)

    del sc_7a
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Run 7b photo feature extraction (F1–F3 at N_RAYS=100 under H6 + F4 at N_RAYS=20)
    t_7b = time.perf_counter()
    schedule = _load_frame_schedule_for_split(split_name, mirror_ids, mode, manifest, cache, expl_7b_data)

    sc_eval = build_split_scenario(mirror_ids, manifest, cache, n_rays=100, device=device, use_fitted=False)
    fm.assert_cache_degrees_match(cache, sc_eval.heliostat_field.heliostat_groups[0].nurbs_degrees)
    hg_e = sc_eval.heliostat_field.heliostat_groups[0]
    hg_e_names = list(hg_e.names)
    assert hg_e_names == hg_names, "Scenario mirror order drift between 7a and 7b"
    n_m = len(hg_e_names)

    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(n_m, hg_e.number_of_facets_per_heliostat, -1, -1)
    )
    with torch.no_grad():
        pts_pm, nrms_pm = NURBSSurfaces(hg_e.nurbs_degrees, cp_pm.to(device), device=device).calculate_surface_points_and_normals(
            eval_pts, canting=hg_e.canting, facet_translations=hg_e.facet_translations, device=device
        )
        hg_e.surface_points = pts_pm.reshape(n_m, -1, 4)
        hg_e.surface_normals = nrms_pm.reshape(n_m, -1, 4)

    cal_map: dict[str, dict[str, torch.Tensor]] = {}
    feats_per_m: dict[str, dict[str, Any]] = {}
    print(f"  [{split_name} | 7b] Extracting F1–F3 (N_RAYS=100, H6, {pm_mode_tag}) for {n_m} mirrors...", flush=True)
    for vi, hid in enumerate(hg_e_names):
        cal_by_id = {str(c["id"]): c for c in manifest["heliostats"][hid]["calibrations"]}
        fids = schedule[hid]["frame_ids_k10"]
        frames = [cal_by_id[fid] for fid in fids]
        cd = load_mirror_cal_batch(hid, frames, sc_eval, device)
        cal_map[hid] = cd

        with torch.no_grad():
            raw_pm = trace_one_mirror_in_group(
                sc_eval, vi, n_m, cd, h6_cfg["sun_type"], h6_cfg["sun_params"], device, seed=seed
            )
            pred_pm = fm.apply_post_optics(raw_pm, "H6", h6_cfg["post_params"])
            gt_dev = cd["gt"].to(device)

            mom_real = compute_spot_moments(gt_dev)
            mom_pm = compute_spot_moments(pred_pm)
            fmet = fm.compute_flux_metrics_per_image(pred_pm, gt_dev)

            w_real = mom_real["rms_r_m"].cpu().numpy()
            w_pm = mom_pm["rms_r_m"].cpu().numpy()
            w_ex = w_real - w_pm
            maj_real = mom_real["major_r_m"].cpu().numpy()
            maj_pm = mom_pm["major_r_m"].cpu().numpy()
            sk_real = mom_real["skew3"].cpu().numpy()
            sk_pm = mom_pm["skew3"].cpu().numpy()
            kl_arr = fmet["kl"].cpu().numpy()
            l1_arr = (2.0 * (1.0 - fmet["flux_acc_pct"] / 100.0)).cpu().numpy()

        # Index K=1, 2, 5 draw-level means directly from the K=10 per-frame arrays (exact archived subsets)
        fid_to_idx = {fid: idx for idx, fid in enumerate(fids)}
        by_k_draws: dict[str, dict[str, list[float]]] = {}
        for k_str in ("1", "2", "5"):
            draw_lists = schedule[hid]["k_draws"][k_str]
            by_k_draws[k_str] = {
                "f1_raw_m": [],
                "f1_pm_m": [],
                "f1_excess_pm_m": [],
                "f2_skew_real": [],
                "f3_kl_pm": [],
                "f3_l1_pm": [],
            }
            for d_fids in draw_lists:
                d_idx = [fid_to_idx[f] for f in d_fids]
                by_k_draws[k_str]["f1_raw_m"].append(round(float(w_real[d_idx].mean()), 6))
                by_k_draws[k_str]["f1_pm_m"].append(round(float(w_pm[d_idx].mean()), 6))
                by_k_draws[k_str]["f1_excess_pm_m"].append(round(float(w_ex[d_idx].mean()), 6))
                by_k_draws[k_str]["f2_skew_real"].append(round(float(sk_real[d_idx].mean()), 6))
                by_k_draws[k_str]["f3_kl_pm"].append(round(float(kl_arr[d_idx].mean()), 6))
                by_k_draws[k_str]["f3_l1_pm"].append(round(float(l1_arr[d_idx].mean()), 6))

        feats_per_m[hid] = {
            "r_m": round(float(tbl[hid]["r_m"]), 3),
            "east_m": round(float(tbl[hid]["east_m"]), 3),
            "north_m": round(float(tbl[hid]["north_m"]), 3),
            "frame_ids_k10": fids,
            "unseen_frame_ids": schedule[hid]["unseen_frame_ids"],
            "k_draws": schedule[hid]["k_draws"],
            "frame_source": schedule[hid]["frame_source"],
            "f1_raw_m": round(float(w_real.mean()), 6),
            "f1_pm_m": round(float(w_pm.mean()), 6),
            "f1_excess_pm_m": round(float(w_ex.mean()), 6),
            "f1_ratio_pm": round(float((w_real / np.maximum(w_pm, 1e-6)).mean()), 6),
            "f1_major_m": round(float(maj_real.mean()), 6),
            "f1_excess_major_m": round(float((maj_real - maj_pm).mean()), 6),
            "f2_skew_real": round(float(sk_real.mean()), 6),
            "f2_skew_excess_pm": round(float((sk_real - sk_pm).mean()), 6),
            "f3_kl_pm": round(float(kl_arr.mean()), 6),
            "f3_l1_pm": round(float(l1_arr.mean()), 6),
            "per_frame": {
                "f1_raw_m": [round(float(x), 6) for x in w_real],
                "f1_pm_m": [round(float(x), 6) for x in w_pm],
                "f1_excess_pm_m": [round(float(x), 6) for x in w_ex],
                "f2_skew_real": [round(float(x), 6) for x in sk_real],
                "f3_kl_pm": [round(float(x), 6) for x in kl_arr],
                "f3_l1_pm": [round(float(x), 6) for x in l1_arr],
            },
            "by_k_draws": by_k_draws,
        }

    del sc_eval
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # F4 secondary score (6-DOF inter-facet relative tilt fit at K=10 under H6)
    print(f"  [{split_name} | 7b] Fitting F4 ({f4_steps} steps, batch={f4_batch_size})...", flush=True)
    for b0 in range(0, n_m, f4_batch_size):
        b1 = min(b0 + f4_batch_size, n_m)
        b_ids = hg_e_names[b0:b1]
        sc_b = build_split_scenario(b_ids, manifest, cache, n_rays=20, device=device, use_fitted=False)
        b_names = list(sc_b.heliostat_field.heliostat_groups[0].names)
        b_pm = torch.stack([cp_pm[hg_e_names.index(h)] for h in b_names], dim=0)
        gt_k = torch.stack([cal_map[h]["gt"] for h in b_names], dim=0)
        inc_k = torch.stack([cal_map[h]["inc"] for h in b_names], dim=0)
        tidx_k = torch.stack([cal_map[h]["tidx"] for h in b_names], dim=0)
        aim_k = torch.stack([cal_map[h]["tc"] for h in b_names], dim=0)

        f4_res = fit_f4_facet_tilts_batched(
            sc_b,
            b_pm,
            gt_k,
            inc_k,
            tidx_k,
            aim_k,
            h6_cfg,
            device,
            n_rays_opt=20,
            steps=f4_steps,
            lr=3e-4,
            k_micro=5,
            seed=seed,
        )
        for bi, hid in enumerate(b_names):
            r_m = float(tbl[hid]["r_m"])
            t_rms = float(f4_res["f4_tilt_rms_mrad"][bi])
            feats_per_m[hid]["f4_tilt_rms_mrad"] = round(t_rms, 6)
            feats_per_m[hid]["f4_tilt_max_mrad"] = round(float(f4_res["f4_tilt_max_mrad"][bi]), 6)
            feats_per_m[hid]["f4_disp_m"] = round(2.0 * r_m * t_rms * 1e-3, 6)
            feats_per_m[hid]["f4_kl_drop"] = round(float(f4_res["f4_kl_drop"][bi]), 6)
            feats_per_m[hid]["f4_kl_end"] = round(float(f4_res["f4_kl_end"][bi]), 6)
        del sc_b
        if device.type == "cuda":
            torch.cuda.empty_cache()

    el_7b = round(time.perf_counter() - t_7b, 2)
    print(f"  [{split_name}] Complete in {time.perf_counter() - t_split:.1f}s (7b={el_7b:.1f}s)", flush=True)

    return {
        "split": split_name,
        "mode": mode,
        "n_mirrors": len(hg_names),
        "mirror_ids": sorted(mirror_ids),
        "n_train_for_prior_mean": len(train_ids),
        "prior_mean_mode": pm_mode_tag,
        "prior_mean_parity_vs_audit_max_diff": pm_audit_diff,
        "h6_cfg": {
            "sun_type": h6_cfg["sun_type"],
            "sun_params": h6_cfg["sun_params"],
            "post_params": h6_cfg["post_params"],
        },
        "elapsed_s": round(time.perf_counter() - t_split, 2),
        "receiver_7a": {
            "by_scale": by_scale,
            "buie_sensitivity": buie_out if include_buie else None,
            "r10_raw_defl": r10_out,
        },
        "features_7b": {
            "elapsed_s": el_7b,
            "per_mirror": feats_per_m,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Open #7 Val formal rendering & feature extraction (7a + 7b)")
    parser.add_argument(
        "--mode",
        choices=("dry_run_train", "val"),
        default="dry_run_train",
        help="Execution mode: dry_run_train (Stage 1, zero Val) or val (Stage 2, requires --confirm-val-release)",
    )
    parser.add_argument(
        "--confirm-val-release",
        action="store_true",
        help="Explicit release gate required to execute --mode val (prevents accidental Val runs)",
    )
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--dry-run-n", type=int, default=10, help="Number of never-Val train mirrors per split in dry-run")
    parser.add_argument(
        "--dry-run-loo-pm",
        action="store_true",
        help="In dry_run_train only: use LOO never-Val Prior-Mean for exact apples-to-apples parity vs X4/X8a",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--f4-batch-size", type=int, default=12)
    parser.add_argument("--f4-steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=fm.SEED)
    parser.add_argument("--include-buie", action="store_true", help="Also run Buie CSR=0.02/0.05 sensitivity at scale=1.00")
    parser.add_argument(
        "--pack-r10-out",
        type=Path,
        default=None,
        help="Local-Mac helper: pack raw deflectometry .h5 points for target mirrors to .pt and exit",
    )
    parser.add_argument(
        "--r10-method",
        choices=("uniform_stride_2500", "kd_nearest_50x50"),
        default="uniform_stride_2500",
    )
    parser.add_argument("--r10-pack", type=Path, default=None, help="Pre-packed R10 raw deflectometry .pt for GPU tracing")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    hash_seed = require_hash_seed()
    if args.mode == "val" and not args.confirm_val_release:
        raise PermissionError(
            "REFUSED: --mode val requires explicit --confirm-val-release after researcher Stage 1 sign-off!"
        )
    if args.dry_run_loo_pm and args.mode != "dry_run_train":
        raise ValueError("--dry-run-loo-pm is strictly restricted to --mode dry_run_train")

    # Verify registered parameter parity upfront (before any rendering)
    prereg_verified = verify_prereg_params_consistency()

    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, (3, 3))

    # Determine target mirrors per split under strict role guards
    _, per_split_nv, all_val = get_never_val_train_pools()
    target_ids_by_split: dict[str, list[str]] = {}
    for s in args.splits:
        if args.mode == "val":
            v_ids = sl.get_split_ids(s, ("val",), allow_test=False, apply_defl_qc=True)
            sl.assert_no_leakage(s, v_ids, allowed_roles=("val",), allow_test=False, apply_defl_qc=True)
            target_ids_by_split[s] = v_ids
        else:
            target_ids_by_split[s] = select_dry_run_never_val_mirrors(s, per_split_nv, all_val, n_mirrors=args.dry_run_n)

    # Optional local-Mac R10 packing helper
    if args.pack_r10_out is not None:
        all_target = sorted({h for ids in target_ids_by_split.values() for h in ids})
        if args.mode == "dry_run_train":
            assert not (set(all_target) & all_val), "LEAKAGE: Val mirror in dry-run R10 pack!"
        pack = build_raw_defl_surface_pack(all_target, cache, method=args.r10_method)
        args.pack_r10_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(pack, args.pack_r10_out)
        print(f"Saved R10 raw deflectometry pack ({len(all_target)} mirrors, method={args.r10_method}) -> {args.pack_r10_out}")
        return

    device = torch.device(args.device)
    t_start = time.perf_counter()
    grid = rl.build_solar_grid("12d", dt_hours=1.0, min_elev_deg=10.0)
    assert grid["n_times"] == 116, f"Expected T=116 solar grid points, got {grid['n_times']}"

    raw_defl_pack = torch.load(args.r10_pack, map_location="cpu", weights_only=False) if args.r10_pack is not None else None
    expl_7b_data = json.loads(DEFAULT_EXPL_7B_JSON.read_text()) if (args.mode == "dry_run_train" and DEFAULT_EXPL_7B_JSON.exists()) else None

    splits_out: dict[str, Any] = {}
    isolation_checks: dict[str, Any] = {}
    for s in args.splits:
        m_ids = target_ids_by_split[s]
        print(f"=== Open #7 [{args.mode} | {s}] n={len(m_ids)} ===", flush=True)
        splits_out[s] = run_split_open7(
            s,
            m_ids,
            args.mode,
            manifest,
            cache,
            grid,
            device,
            batch_size=args.batch_size,
            f4_batch_size=args.f4_batch_size,
            f4_steps=args.f4_steps,
            seed=args.seed,
            include_buie=args.include_buie,
            raw_defl_pack=raw_defl_pack,
            expl_7b_data=expl_7b_data,
            dry_run_loo_pool=per_split_nv[s] if args.dry_run_loo_pm else None,
        )
        isolation_checks[s] = {
            "mode": args.mode,
            "n_mirrors": len(m_ids),
            "zero_pilot_overlap": len(set(m_ids) & sl.PILOT_MIRRORS) == 0,
            "zero_all_val_overlap_if_dryrun": (len(set(m_ids) & all_val) == 0) if args.mode == "dry_run_train" else None,
            "test_access_locked": True,
            "frame_disjoint_verified": True,
            "prior_mean_parity_vs_audit_max_diff": splits_out[s]["prior_mean_parity_vs_audit_max_diff"],
        }

    default_out = (
        Path("results/open7_val/open7_val_raw.json")
        if args.mode == "val"
        else Path("results/open7_val/stage1_dryrun/open7_dryrun_raw.json")
    )
    out_p = args.out or default_out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "meta": {
            "mode": args.mode,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "node": os.environ.get("SLURMD_NODENAME", "local"),
            "pythonhashseed": hash_seed,
            "seed": int(args.seed),
            "device": str(device),
            "torch_version": torch.__version__,
            "cache_path": str(DEG3_CACHE_PATH),
            "nurbs_degrees": cache["nurbs_degrees"],
            "n_rays": 100,
            "sun_type": GAUSS_H0[0],
            "sun_params": GAUSS_H0[1],
            "solar_grid": {"mode": "12d", "dt_hours": 1.0, "min_elev_deg": 10.0, "n_times": grid["n_times"]},
            "receiver_target": rl.RECEIVER_KEY,
            "aim_point_mode": "patch_center",
            "scales": list(SCALES),
            "include_buie": bool(args.include_buie),
            "include_r10_raw_defl": raw_defl_pack is not None,
            "r10_method": raw_defl_pack["method"] if raw_defl_pack is not None else None,
            "dry_run_loo_pm": bool(args.dry_run_loo_pm),
            "prereg_params_verified": prereg_verified,
            "isolation_checks": isolation_checks,
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        },
        "splits": splits_out,
    }
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} (total {out['meta']['total_elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
