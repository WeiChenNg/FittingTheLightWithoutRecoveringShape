"""Open #9 Test runner for P-1, S-1..S-7, and EP-2 alpha=1 MAP-300 (docs/OPEN9_TEST_PREREG_DRAFT.md 9-2, 9-3, 9-5).

SEALED BY DEFAULT: refuses to access Test mirrors unless --allow-test is explicitly passed.
Formal runs additionally require:
  1. Clean git working tree (scripts/code_version.py require_clean_tree)
  2. Explicit PYTHONHASHSEED (require_hash_seed)
  3. External pre-registration timestamp archive reference (--prereg-ref, OSF/Zenodo URL or DOI)
  4. Archived Test frame splits JSON generated once in 9-1.2 step 3 (--frame-splits)

Reuses run_open8_homotopy_train.py's M1 float64 KL/TV and 5-level homotopy MAP-300 pipeline with:
  - Full-Train PCA prior and Prior-Mean of that split (exclude_ids=None; NEVER includes Val or Test)
  - Frozen H6 forward config and (d, beta) verified against protocol 9-2.2
  - Raw, R8 detilt, and S-6 defocused 3D normal RMSE recorded for Prior-Mean and every alpha in {0,0.25,0.5,0.75,1}
  - Same-run alpha=1 MAP-300 surfaces saved to results/test/surfaces/ so EP-2 & R10 reuse them without rerunning.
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
import forward_models as fm  # noqa: E402  (import first: artist-csp circular import)
import analyze_open9_p1 as a9  # noqa: E402
import pca_prior as pp  # noqa: E402
import run_open8_homotopy_train as r8  # noqa: E402
import split_loader as sl  # noqa: E402
from code_version import require_clean_tree  # noqa: E402
from run_audit_4b import CONV_TOL, DEG3_CACHE_PATH, SPLITS, require_hash_seed, run_pca_map_with_conv  # noqa: E402
from run_gate_a import MANIFEST_PATH, N_RAYS_EVAL, N_RAYS_OPT  # noqa: E402
from run_gate_b import build_split_scenario, load_mirror_cal_batch  # noqa: E402
from run_kcurve_val import MAP_ETA  # noqa: E402
from run_open4_val import build_chunk_scenarios  # noqa: E402

ALPHAS = r8.ALPHAS
K_SHOT = r8.K_SHOT
MAP_STEPS = r8.MAP_STEPS
OPT_SEED = r8.OPT_SEED
SYNTH_SEED = r8.SYNTH_SEED
DIAG_SEED = r8.DIAG_SEED
OUT_DIR = Path("results/test")
TEST_MANIFEST_PATH = Path("data/clean_pool/manifest_with_test.json")
TEST_CACHE_PATH = Path("data/clean_pool/nurbs_8x8_deg3_cache_with_test.pt")
TEST_QC_PATH = Path("data/clean_pool/defl_qc_exclusions_with_test.json")

# Frozen per-split configuration from docs/OPEN9_TEST_PREREG_DRAFT.md section 9-2.2
FROZEN_SPLIT_CONFIG: dict[str, dict[str, Any]] = {
    "id_random": {
        "sigma_eff_mrad": 2.295,
        "sigma_psf_m": 0.21,
        "clip_c": 0.45,
        "sigma_post_m": 0.22,
        "latent_dim": 8,
        "beta": 10.0,
        "n_train_expected": 148,
    },
    "near_far": {
        "sigma_eff_mrad": 2.500,
        "sigma_psf_m": 0.21,
        "clip_c": 0.45,
        "sigma_post_m": 0.22,
        "latent_dim": 32,
        "beta": 10.0,
        "n_train_expected": 139,
    },
    "east_west": {
        "sigma_eff_mrad": 2.700,
        "sigma_psf_m": 0.21,
        "clip_c": 0.45,
        "sigma_post_m": 0.22,
        "latent_dim": 8,
        "beta": 10.0,
        "n_train_expected": 76,
    },
}


# ----------------------------------------------------------------------------- safety & config guards
def require_test_unsealed(allow_test: bool, *, formal: bool = True, prereg_ref: str | None = None) -> None:
    """Hard runtime gate keeping Test sealed until explicit unsealing and external preregistration."""
    if not allow_test:
        raise PermissionError(
            "Test set is SEALED (allow_test=False). Pass --allow-test ONLY after Open #9 is finalized, "
            "registered in LEDGER.md, committed, and timestamp-archived on OSF/Zenodo."
        )
    if formal and not (prereg_ref and prereg_ref.strip()):
        raise PermissionError(
            "Formal Test run requires --prereg-ref (external OSF/Zenodo timestamp URL or DOI)."
        )


def verify_frozen_split_config(
    split: str,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    d_lat: int,
    beta: float,
    n_train: int | None = None,
) -> None:
    """Assert loaded split parameters match the frozen protocol 9-2.2 table exactly."""
    if split not in FROZEN_SPLIT_CONFIG:
        raise ValueError(f"Unknown split={split!r}")
    exp = FROZEN_SPLIT_CONFIG[split]
    assert fwd_h == "H6", f"{split}: expected H6, got {fwd_h!r}"
    assert fwd_cfg.get("sun_type") == "gaussian", f"{split}: expected gaussian sun, got {fwd_cfg.get('sun_type')!r}"
    sun_p = fwd_cfg["sun_params"]
    post_p = fwd_cfg["post_params"]
    assert abs(float(sun_p["sigma_eff_mrad"]) - exp["sigma_eff_mrad"]) < 1e-9, (split, sun_p, exp)
    assert abs(float(post_p["sigma_psf_m"]) - exp["sigma_psf_m"]) < 1e-9, (split, post_p, exp)
    assert abs(float(post_p["clip_c"]) - exp["clip_c"]) < 1e-9, (split, post_p, exp)
    assert abs(float(post_p["sigma_post_m"]) - exp["sigma_post_m"]) < 1e-9, (split, post_p, exp)
    assert int(d_lat) == exp["latent_dim"], (split, d_lat, exp["latent_dim"])
    assert abs(float(beta) - exp["beta"]) < 1e-9, (split, beta, exp["beta"])
    if n_train is not None:
        assert int(n_train) == exp["n_train_expected"], (split, n_train, exp["n_train_expected"])


def load_frozen_split_config(split: str) -> tuple[str, dict[str, Any], int, float, Path]:
    """Load split-own H6 and (d, beta) from frozen Train/Val artifacts and assert match against 9-2.2."""
    gb = json.loads(Path(f"results/gate_b_{split}.json").read_text())
    use_h6_file = gb["selected_hypothesis"] != "H6"
    src_name = f"open4_pca_langevin_{split}{'_H6' if use_h6_file else ''}.json"
    src_path = Path("results") / src_name
    if not src_path.exists():
        src_path = Path("results/archive/2026-12_biased_truth") / src_name
    src = json.loads(src_path.read_text())
    fwd_h, fwd_cfg = src["forward_hypothesis"], src["forward_config"]
    assert fwd_h == "H6" and fwd_cfg == gb["candidates"]["H6"]
    sel = src["selected_balanced"]["K2"]["params"]
    d_lat, beta = int(sel["latent_dim"]), float(sel["beta"])
    verify_frozen_split_config(split, fwd_h, fwd_cfg, d_lat, beta)
    return fwd_h, fwd_cfg, d_lat, beta, src_path


def assert_test_role_isolation(
    split: str,
    test_ids: list[str],
    *,
    allow_test: bool,
    qc_path: Path = sl.DEFL_QC_PATH,
) -> list[str]:
    """Verify Test IDs are strictly disjoint from Train, Val, and Pilot mirrors (returns Train IDs)."""
    require_test_unsealed(allow_test, formal=False)
    train_ids = sl.get_split_ids(split, ("train",), qc_path=qc_path)
    val_ids = sl.get_split_ids(split, ("val",), qc_path=qc_path)
    sl.assert_no_leakage(split, test_ids, allowed_roles=("test",), allow_test=allow_test, qc_path=qc_path)
    s_test = set(test_ids)
    assert s_test.isdisjoint(train_ids), f"{split}: test/train overlap detected"
    assert s_test.isdisjoint(val_ids), f"{split}: test/val overlap detected"
    assert s_test.isdisjoint(sl.PILOT_MIRRORS), f"{split}: pilot mirror in test_ids"
    return train_ids


# ----------------------------------------------------------------------------- archived frame splits (9-1.2)
def build_frame_split_record(
    hid: str,
    cal_records: list[dict[str, Any]],
    best_defl_datetime: str,
) -> dict[str, Any]:
    """Deterministic 9-1.2 step 3/4 frame split record for one mirror; catches <30 planar frames cleanly."""
    try:
        grouped = sl.build_paint_official_frame_splits(
            hid,
            cal_records,
            best_defl_datetime,
            split_type="balanced",
            window_days=180.0,
            min_window_frames=30,
            training_size=K_SHOT,
            validation_size=10,
        )
    except ValueError as exc:
        return {"status": "excluded_insufficient_frames", "reason": str(exc)}
    tr = sorted(str(c["id"]) for c in grouped["train"])
    va = sorted(str(c["id"]) for c in grouped["validation"])
    te = sorted(str(c["id"]) for c in grouped["test"])
    assert len(tr) == K_SHOT, (hid, len(tr))
    fm.assert_disjoint_frame_ids(tr, va, label=f"{hid}/tr_va")
    fm.assert_disjoint_frame_ids(tr, te, label=f"{hid}/tr_te")
    fm.assert_disjoint_frame_ids(va, te, label=f"{hid}/va_te")
    return {"status": "ok", "train": tr, "validation": va, "test": te}


def load_archived_frame_splits_full(
    archive_path: Path,
    split_ids: list[str],
) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]], dict[str, dict[str, list[list[str]]]], dict[str, str]]:
    """Load once-archived Test frame splits (train K=10, unseen test, K-shot draws, excluded) with strict checks."""
    if not archive_path.exists():
        raise FileNotFoundError(f"Archived Test frame splits not found: {archive_path}")
    data = json.loads(archive_path.read_text())
    mirrors = data.get("mirrors", {})
    excluded_all = data.get("excluded_insufficient_frames", {})

    active_ids: list[str] = []
    train_fids: dict[str, list[str]] = {}
    unseen_fids: dict[str, list[str]] = {}
    k_draws: dict[str, dict[str, list[list[str]]]] = {}
    excluded: dict[str, str] = {}
    for hid in split_ids:
        if hid in excluded_all:
            excluded[hid] = str(excluded_all[hid])
            continue
        if hid not in mirrors:
            raise KeyError(f"Mirror {hid!r} missing from archived frame splits {archive_path}")
        rec = mirrors[hid]
        tr = [str(x) for x in rec["train"]]
        va = [str(x) for x in rec["validation"]]
        te = [str(x) for x in rec["test"]]
        if len(tr) != K_SHOT:
            raise ValueError(f"{hid}: expected K={K_SHOT} train frames in archive, got {len(tr)}")
        fm.assert_disjoint_frame_ids(tr, va, label=f"{hid}/tr_va")
        fm.assert_disjoint_frame_ids(tr, te, label=f"{hid}/tr_te")
        fm.assert_disjoint_frame_ids(va, te, label=f"{hid}/va_te")
        tr_set = set(tr)
        raw_kd = rec.get("k_draws", {"10": [sorted(tr)]})
        parsed_kd: dict[str, list[list[str]]] = {}
        for k_str, draws in raw_kd.items():
            k_int = int(k_str)
            parsed_draws = [[str(fid) for fid in d] for d in draws]
            for d in parsed_draws:
                if len(d) != k_int or not set(d).issubset(tr_set):
                    raise ValueError(f"{hid}: invalid K={k_int} draw in archive {archive_path}")
            parsed_kd[str(k_int)] = parsed_draws
        active_ids.append(hid)
        train_fids[hid] = sorted(tr)
        unseen_fids[hid] = sorted(te)
        k_draws[hid] = parsed_kd
    return active_ids, train_fids, unseen_fids, k_draws, excluded


def load_archived_frame_splits(
    archive_path: Path,
    split_ids: list[str],
) -> tuple[list[str], dict[str, list[str]], dict[str, str]]:
    """Load once-archived Test frame splits and validate disjointness + K=10 for every mirror."""
    active_ids, train_fids, _, _, excluded = load_archived_frame_splits_full(archive_path, split_ids)
    return active_ids, train_fids, excluded


# ----------------------------------------------------------------------------- per-batch evaluation
def surface_metrics_all(
    cp: torch.Tensor,
    ids: list[str],
    cache: dict[str, Any],
    degrees: torch.Tensor,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Raw, R8 detilt, and S-6 defocus 3D surface metrics on the standard SURF_PTS=50 grid."""
    base = r8.surface_metrics(cp, ids, cache, degrees, device)
    gt = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in ids], dim=0)
    defocus = a9.compute_surface_defocus_metrics(cp, gt, degrees, device)
    return {**base, **defocus}


def run_test_batch(
    batch_ids: list[str],
    train_fids_by_mirror: dict[str, list[str]],
    prior: pp.PCAGaussianPrior,
    manifest: dict[str, Any],
    cache: dict[str, Any],
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    beta: float,
    alphas: tuple[float, ...],
    map_steps: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run M1 (float64 KL/TV) + 5-level homotopy MAP-300 + raw/R8/S-6 3D metrics on one batch of mirrors."""
    t0 = time.perf_counter()
    n = len(batch_ids)
    sc_truth = build_split_scenario(batch_ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=True)
    assert list(sc_truth.heliostat_field.heliostat_groups[0].names) == batch_ids, "sc_truth order mismatch"
    degrees = sc_truth.heliostat_field.heliostat_groups[0].nurbs_degrees.detach().clone()
    fm.assert_cache_degrees_match(cache, degrees)

    sc_pm = build_split_scenario(batch_ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=False)
    assert list(sc_pm.heliostat_field.heliostat_groups[0].names) == batch_ids, "sc_pm order mismatch"
    cp_pm = r8.prior_mean_cp(batch_ids, cache, prior)
    r8.set_static_surfaces(sc_pm, cp_pm, device)

    per_mirror: dict[str, dict[str, Any]] = {}
    obs: dict[float, list[torch.Tensor]] = {a: [] for a in alphas}
    geo: dict[str, list[torch.Tensor]] = {"inc": [], "tidx": [], "tc": []}
    self_check_kl = None

    with torch.no_grad():
        for vi, hid in enumerate(batch_ids):
            cal_by_id = {str(c["id"]): c for c in manifest["heliostats"][hid]["calibrations"]}
            fids = train_fids_by_mirror[hid]
            frames = [cal_by_id[fid] for fid in fids]
            assert len(frames) == K_SHOT, (hid, len(frames))

            cd = load_mirror_cal_batch(hid, frames, sc_truth, device)
            photo = cd["gt"].float()
            r_s = r8.render(sc_truth, vi, n, cd, fwd_h, fwd_cfg, device, SYNTH_SEED)
            r_d = r8.render(sc_truth, vi, n, cd, fwd_h, fwd_cfg, device, DIAG_SEED)
            pm_d = r8.render(sc_pm, vi, n, cd, fwd_h, fwd_cfg, device, DIAG_SEED)
            if vi == 0:
                r_s2 = r8.render(sc_truth, vi, n, cd, fwd_h, fwd_cfg, device, SYNTH_SEED)
                self_check_kl = float(r8.kl_per_frame(r_s, r_s2).mean())
                assert abs(self_check_kl) < 1e-6, f"SYNTH re-trace self-check KL={self_check_kl}"

            defl_dt = str(cache["mirrors"][hid]["best_defl_datetime"])
            rec: dict[str, Any] = {
                "frame_ids": fids,
                "best_defl_datetime": defl_dt,
                "campaign": defl_dt[:10],
                "S_kl": float(r8.kl_per_frame(r_s, pm_d).mean()),
                "M_kl": float(r8.kl_per_frame(photo, r_d).mean()),
                "N_kl": float(r8.kl_per_frame(r_s, r_d).mean()),
                "S_tv": float(r8.tv_per_frame(r_s, pm_d).mean()),
                "M_tv": float(r8.tv_per_frame(photo, r_d).mean()),
                "N_tv": float(r8.tv_per_frame(r_s, r_d).mean()),
                "by_alpha": {},
            }
            for a in alphas:
                i_a_f64 = r8.mix_observation(r_s.double(), photo.double(), a)
                obs[a].append(i_a_f64.float())
                rec["by_alpha"][f"{a:g}"] = {
                    "M_kl": float(r8.kl_per_frame(i_a_f64, r_d).mean()),
                    "M_tv": float(r8.tv_per_frame(i_a_f64, r_d).mean()),
                    "delta_kl": float((r8.kl_per_frame(i_a_f64, pm_d) - r8.kl_per_frame(i_a_f64, r_d)).mean()),
                }
            if "0" in rec["by_alpha"]:
                assert abs(rec["by_alpha"]["0"]["M_kl"] - rec["N_kl"]) < 1e-9, (
                    hid, rec["by_alpha"]["0"]["M_kl"], rec["N_kl"]
                )
            if "1" in rec["by_alpha"]:
                assert abs(rec["by_alpha"]["1"]["M_kl"] - rec["M_kl"]) < 1e-9, (
                    hid, rec["by_alpha"]["1"]["M_kl"], rec["M_kl"]
                )
            for key in geo:
                geo[key].append(cd[key])
            per_mirror[hid] = rec
    t_m1 = time.perf_counter() - t0

    m_pm = surface_metrics_all(cp_pm, batch_ids, cache, degrees, device)
    for i, hid in enumerate(batch_ids):
        per_mirror[hid]["pm_normal_rmse_mrad"] = float(m_pm["normal_rmse_mrad"][i])
        per_mirror[hid]["pm_normal_rmse_detilt_mrad"] = float(m_pm["normal_rmse_detilt_mrad"][i])
        per_mirror[hid]["pm_normal_rmse_defocus_mrad"] = float(m_pm["normal_rmse_defocus_mrad"][i])
        per_mirror[hid]["pm_surf_z_mae_mm"] = float(m_pm["surf_z_mae_mm"][i])
        per_mirror[hid]["pm_surf_z_mae_defocus_mm"] = float(m_pm["surf_z_mae_defocus_mm"][i])
        per_mirror[hid]["gt_k_mean_mrad_per_m"] = float(m_pm["gt_k_mean_mrad_per_m"][i])

    chunks = build_chunk_scenarios(batch_ids, 3, 1, 1, manifest, N_RAYS_OPT, device)
    geo_t = {key: torch.cat(v, dim=0).to(device) for key, v in geo.items()}

    surfaces: dict[str, Any] = {"batch_ids": batch_ids, "prior_mean_cp": cp_pm, "by_alpha": {}}
    timing: dict[str, float] = {}
    for a in alphas:
        tk = {"gt": torch.cat(obs[a], dim=0).to(device), **geo_t}
        mres = run_pca_map_with_conv(
            chunks, batch_ids, cache, prior, tk, K_SHOT, 1, fwd_h, fwd_cfg, beta,
            map_steps, map_steps, MAP_ETA, CONV_TOL, device,
        )
        cp = mres["cp_300"][:, 0, 0]
        m = surface_metrics_all(cp, batch_ids, cache, degrees, device)
        for i, hid in enumerate(batch_ids):
            ba = per_mirror[hid]["by_alpha"][f"{a:g}"]
            ba["normal_rmse_mrad"] = float(m["normal_rmse_mrad"][i])
            ba["normal_rmse_detilt_mrad"] = float(m["normal_rmse_detilt_mrad"][i])
            ba["normal_rmse_defocus_mrad"] = float(m["normal_rmse_defocus_mrad"][i])
            ba["surf_z_mae_mm"] = float(m["surf_z_mae_mm"][i])
            ba["surf_z_mae_defocus_mm"] = float(m["surf_z_mae_defocus_mm"][i])
            ba["gain_mrad"] = per_mirror[hid]["pm_normal_rmse_mrad"] - ba["normal_rmse_mrad"]
            ba["gain_detilt_mrad"] = per_mirror[hid]["pm_normal_rmse_detilt_mrad"] - ba["normal_rmse_detilt_mrad"]
            ba["gain_defocus_mrad"] = per_mirror[hid]["pm_normal_rmse_defocus_mrad"] - ba["normal_rmse_defocus_mrad"]
            ba["last_step_norm"] = mres["last_step_300_per_mirror"][hid]
        surfaces["by_alpha"][f"{a:g}"] = {"cp": cp, "theta": mres["theta_300"][:, 0]}
        timing[f"{a:g}"] = mres["opt_time_300_s"]
        if device.type == "cuda":
            torch.cuda.empty_cache()

    batch_meta = {
        "batch_ids": batch_ids,
        "synth_self_check_kl": self_check_kl,
        "m1_time_s": round(t_m1, 1),
        "map_time_s": timing,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return {"batch": batch_meta, "per_mirror": per_mirror}, surfaces


# ----------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="Open #9 Test runner for P-1, S-1..S-7, and EP-2 (SEALED by default).")
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--allow-test", action="store_true", default=False, help="Explicitly unseal Test mirrors.")
    ap.add_argument("--prereg-ref", default=None, help="External OSF/Zenodo timestamp URL or DOI (required when formal).")
    ap.add_argument("--frame-splits", type=Path, required=True, help="Archived Test frame splits JSON (9-1.2 step 3).")
    ap.add_argument("--manifest", type=Path, default=TEST_MANIFEST_PATH)
    ap.add_argument("--cache", type=Path, default=TEST_CACHE_PATH)
    ap.add_argument("--qc-path", type=Path, default=TEST_QC_PATH)
    ap.add_argument("--chunk-size", type=int, default=25, help="Mirrors per resumable checkpoint batch.")
    ap.add_argument("--map-steps", type=int, default=MAP_STEPS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true", help="Non-formal check (still requires --allow-test).")
    args = ap.parse_args()

    formal = not args.smoke
    require_test_unsealed(args.allow_test, formal=formal, prereg_ref=args.prereg_ref)
    hash_seed = require_hash_seed()
    code_ver = require_clean_tree(formal=formal)

    device = torch.device(args.device)
    torch.manual_seed(OPT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(OPT_SEED)
    np.random.seed(OPT_SEED)

    fwd_h, fwd_cfg, d_lat, beta, src_path = load_frozen_split_config(args.split)
    test_ids = sl.get_split_ids(args.split, ("test",), allow_test=args.allow_test, qc_path=args.qc_path)
    train_ids = assert_test_role_isolation(args.split, test_ids, allow_test=args.allow_test, qc_path=args.qc_path)
    verify_frozen_split_config(args.split, fwd_h, fwd_cfg, d_lat, beta, n_train=len(train_ids))

    active_ids, train_fids, excluded_frames = load_archived_frame_splits(args.frame_splits, test_ids)

    manifest = json.loads(args.manifest.read_text())
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, [3, 3])
    # Full-Train prior of this split (Test mirrors are never in Train; no cross-fitting)
    prior = pp.fit_pca_prior(args.split, cache, d_lat, mode="pca", exclude_ids=None)
    assert prior.n_train == len(train_ids), (prior.n_train, len(train_ids))

    alphas = (0.0, 1.0) if args.smoke else ALPHAS
    map_steps = 5 if args.smoke else args.map_steps
    run_ids = active_ids[:2] if args.smoke else active_ids

    tag = "_smoke" if args.smoke else ""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "surfaces").mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"open9_p1_{args.split}_test{tag}.json"
    surf_path = args.out_dir / "surfaces" / f"open9_p1_{args.split}_test{tag}_cp.pt"

    report: dict[str, Any] = {
        "experiment": "open9_test_p1_homotopy",
        "protocol_doc": "docs/OPEN9_TEST_PREREG_DRAFT.md",
        "prereg_ref": args.prereg_ref,
        "split": args.split,
        "roles": ["test"],
        "prior_roles": ["train"],
        "prior_n_train": prior.n_train,
        "prior_explained_variance_ratio": prior.explained_variance_ratio,
        "frame_splits_archive": str(args.frame_splits),
        "frame_splits_sha256": a9.sha256_file(args.frame_splits),
        "excluded_insufficient_frames": excluded_frames,
        "cache_path": str(DEG3_CACHE_PATH),
        "pythonhashseed": hash_seed,
        "forward_hypothesis": fwd_h,
        "forward_config": fwd_cfg,
        "config_source": str(src_path),
        "latent_dim": d_lat,
        "beta": beta,
        "k_shot": K_SHOT,
        "alphas": list(alphas),
        "map_steps": map_steps,
        "map_eta": MAP_ETA,
        "n_rays_opt": N_RAYS_OPT,
        "n_rays_eval": N_RAYS_EVAL,
        "opt_seed": OPT_SEED,
        "synth_seed": SYNTH_SEED,
        "diag_seed": DIAG_SEED,
        "smoke": args.smoke,
        "code_version": code_ver,
        "torch_version": torch.__version__,
        "device": str(device),
        "batches": {},
        "per_mirror": {},
    }
    surf_store: dict[str, Any] = {"split": args.split, "batches": {}}

    if not args.smoke and out_path.exists() and surf_path.exists():
        prev = json.loads(out_path.read_text())
        if prev.get("frame_splits_sha256") == report["frame_splits_sha256"] and prev.get("alphas") == list(alphas):
            report["batches"] = prev["batches"]
            report["per_mirror"] = prev["per_mirror"]
            surf_store = torch.load(surf_path, map_location="cpu", weights_only=False)
            print(f"  Resuming: completed batches={sorted(report['batches'], key=int)}", flush=True)

    t_all = time.perf_counter()
    for b_idx, start in enumerate(range(0, len(run_ids), args.chunk_size)):
        key = str(b_idx)
        if key in report["batches"]:
            print(f"  [batch {b_idx}] SKIP (in checkpoint)", flush=True)
            continue
        batch_ids = run_ids[start : start + args.chunk_size]
        print(f"  [batch {b_idx}] {len(batch_ids)} Test mirrors", flush=True)
        res, surf = run_test_batch(
            batch_ids, train_fids, prior, manifest, cache, fwd_h, fwd_cfg, beta, alphas, map_steps, device
        )
        report["batches"][key] = res["batch"]
        report["per_mirror"].update(res["per_mirror"])
        surf_store["batches"][key] = surf
        report["elapsed_s"] = round(time.perf_counter() - t_all, 1)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        torch.save(surf_store, surf_path)

    print(f"Saved Open #9 Test [{args.split}] -> {out_path} & {surf_path} ({time.perf_counter() - t_all:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
