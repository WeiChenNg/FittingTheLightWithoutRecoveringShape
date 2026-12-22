"""Open #9 P-1 and S-1..S-7 Test analysis (docs/OPEN9_TEST_PREREG_DRAFT.md 9-5, v6.14).

Implements:
  - P-1 (primary): partial Spearman r_p(log rho, gain | PMerr) using open9_null_model.partial_spearman,
    one-sided permutation test (N=10000, seed=50042), lookup of frozen q95(n) from
    results/open9_null/q95_table.json (never resampled), and intersection-union verdict across all 3 splits.
  - S-1: plain one-sided Spearman(log rho, gain) (descriptive).
  - S-2: frozen Open #8 train isotonic model f_train(log rho) vs per-alpha mean g_train(alpha) on 5-level
    homotopy (fit/save/load helpers + Test MAE & descriptive paired Wilcoxon via posterior_samplers).
  - S-3: frozen rho*_train split comparison (descriptive).
  - S-4: mismatch-only partial Spearman(-log M, gain | PMerr) (co-reported with P-1, descriptive).
  - S-5: deflectometry campaign offset classifier (Train/Val only, frozen baseline {2022-03-03, 2023-02-08})
    and stratified P-1 / EP-2 (non-offset layer co-reported with P-1; descriptive; n < 5 descriptive only).
  - S-6: defocused 3D metric (R8 detilt + per-facet uniform spherical term k=(kx+ky)/2 removed) and
    recomputed P-1 / EP-2 (descriptive).
  - S-7: nonlinear confounding sensitivity replacing rank-linear PMerr with quintile bin dummies (descriptive).

Splits overlap in Test mirrors and are NEVER pooled into independent samples.
Formal execution requires a clean git tree (scripts/code_version.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward_models as fm  # noqa: E402  (import first: artist-csp circular import)
from analyze_kcurve import DELTA_MIN as EP2_DELTA_MIN, split_verdict as ep2_split_verdict  # noqa: E402
from analyze_open8 import spearman_greater, zero_crossing  # noqa: E402
from code_version import require_clean_tree  # noqa: E402
from open9_null_model import partial_spearman  # noqa: E402
from posterior_samplers import paired_wilcoxon_directional  # noqa: E402

SPLITS: tuple[str, ...] = ("id_random", "near_far", "east_west")
ALPHAS: tuple[str, ...] = ("0", "0.25", "0.5", "0.75", "1")
ALPHA_P1 = 0.05
PERM_SEED = 50042
N_PERM_P1 = 10000
KL_FLOOR = 1e-12

Q95_TABLE_PATH = Path("results/open9_null/q95_table.json")
Q95_TABLE_SHA256 = "8c1ad9e295ba0f1648b1c7fff30f6df5ad8da07b20720fd0c5f363c327bbfee8"

S2_FROZEN_MODELS_PATH = Path("results/open8/s2_frozen_models.json")
S2_FROZEN_MODELS_SHA256 = "0d7942546924828cf091e9d92b87ba4cf404483ef343fd0fcad7a7c21ccc5ca2"
OPEN8_DIR = Path("results/open8")
DEFAULT_TEST_DIR = Path("results/test")

FROZEN_OFFSET_CAMPAIGNS: frozenset[str] = frozenset({"2022-03-03", "2023-02-08"})
S5_MIN_N_FOR_TEST = 5
S5_RESID_THRESHOLD_MRAD_PER_M = 0.5
S5_PAIR_DK_THRESHOLD_MRAD_PER_M = 0.5
S5_MAX_DTILT_MRAD = 0.3


# ----------------------------------------------------------------------------- provenance & utilities
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_log_kl(vals: np.ndarray, ids: list[str], floor: float = KL_FLOOR) -> tuple[np.ndarray, list[str]]:
    """Apply protocol 9-5.1 numerical floor (1e-12) before log and return list of clamped mirror IDs."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != len(ids):
        raise ValueError(f"Shape mismatch: vals.shape={arr.shape}, len(ids)={len(ids)}")
    if np.any(arr < -1e-15):
        raise ValueError(f"Negative KL encountered (min={float(arr.min()):.3e})")
    clamped = [ids[i] for i in range(len(ids)) if arr[i] < floor]
    return np.log(np.maximum(arr, floor)), clamped


# ----------------------------------------------------------------------------- P-1 core (9-5.2)
def p1_permutation_test(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    n_perm: int = N_PERM_P1,
    seed: int = PERM_SEED,
) -> dict[str, Any]:
    """One-sided permutation test for partial_spearman(x, y, z) using open9_null_model.partial_spearman."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    if not (x_arr.ndim == y_arr.ndim == z_arr.ndim == 1 and len(x_arr) == len(y_arr) == len(z_arr)):
        raise ValueError("x, y, z must be 1D arrays of equal length")
    if n_perm < 1:
        raise ValueError(f"n_perm must be >= 1, got {n_perm}")

    r_obs = float(partial_spearman(x_arr, y_arr, z_arr))
    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(n_perm):
        r_perm = partial_spearman(rng.permutation(x_arr), y_arr, z_arr)
        if np.isfinite(r_obs) and np.isfinite(r_perm) and r_perm >= r_obs:
            ge_count += 1
    p_perm = float((1 + ge_count) / (n_perm + 1)) if np.isfinite(r_obs) else float("nan")
    return {
        "n": int(len(x_arr)),
        "r_p": r_obs,
        "p_perm": p_perm,
        "n_perm": int(n_perm),
        "perm_seed": int(seed),
        "n_perm_ge_obs": int(ge_count),
    }


def load_frozen_q95(
    split: str,
    n: int,
    table_path: Path = Q95_TABLE_PATH,
    *,
    expected_sha256: str | None = Q95_TABLE_SHA256,
) -> dict[str, Any]:
    """Look up q95(n) strictly from the frozen q95_table.json (never resamples or extrapolates)."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split={split!r}")
    if not table_path.exists():
        raise FileNotFoundError(f"Frozen q95 table not found: {table_path}")
    actual_sha = sha256_file(table_path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"Frozen q95 table SHA-256 mismatch for {table_path}: got {actual_sha}, expected {expected_sha256}"
        )
    data = json.loads(table_path.read_text())
    split_tbl = data["splits"][split]
    q95_by_n = split_tbl["q95_by_n"]
    key = str(int(n))
    if key not in q95_by_n:
        avail = sorted(int(k) for k in q95_by_n)
        raise KeyError(
            f"Frozen q95 table for {split!r} has no entry for n={n} (available {avail[0]}..{avail[-1]}). "
            "Protocol 9-5.2 forbids resampling or extrapolating."
        )
    entry = q95_by_n[key]
    return {
        "n": int(n),
        "q95": float(entry["q95"]),
        "null_median": float(entry["median"]),
        "q95_table_path": str(table_path),
        "q95_table_sha256": actual_sha,
        "null_file_sha256": split_tbl.get("sha256"),
    }


# ----------------------------------------------------------------------------- S-2 frozen models
def fit_s2_frozen_model_for_split(o8_split: dict[str, Any]) -> dict[str, Any]:
    """Fit frozen f_train(log rho), g_train(alpha), and rho*_train on Open #8 Train results (one split)."""
    if o8_split.get("roles") != ["train"]:
        raise ValueError(f"S-2 frozen model must be fitted on Train only, got roles={o8_split.get('roles')!r}")
    if o8_split.get("smoke", False):
        raise ValueError("Refusing to freeze S-2 model from a smoke run")

    alphas = [f"{a:g}" for a in o8_split["alphas"]]
    pm = o8_split["per_mirror"]
    ids = sorted(pm)
    if not ids:
        raise ValueError("Empty per_mirror in Open #8 split data")

    S_kl = np.array([float(pm[h]["S_kl"]) for h in ids], dtype=np.float64)
    M_alpha = np.array([[float(pm[h]["by_alpha"][a]["M_kl"]) for a in alphas] for h in ids], dtype=np.float64)
    gain = np.array([[float(pm[h]["by_alpha"][a]["gain_mrad"]) for a in alphas] for h in ids], dtype=np.float64)
    log_rho_alpha = np.log(np.maximum(S_kl, KL_FLOOR)[:, None] / np.maximum(M_alpha, KL_FLOOR))

    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(log_rho_alpha.ravel(), gain.ravel())
    g_train = {a: float(gain[:, j].mean()) for j, a in enumerate(alphas)}
    log_rho_star = zero_crossing(log_rho_alpha, gain)
    rho_star = float(np.exp(log_rho_star)) if log_rho_star is not None else None

    return {
        "split": o8_split["split"],
        "n_train_mirrors": len(ids),
        "alphas": alphas,
        "f_train": {
            "kind": "isotonic_increasing_clip",
            "X_thresholds": [float(v) for v in iso.X_thresholds_],
            "y_thresholds": [float(v) for v in iso.y_thresholds_],
            "out_of_bounds": "clip",
        },
        "g_train": g_train,
        "log_rho_star_train": log_rho_star,
        "rho_star_train": rho_star,
    }


def eval_frozen_isotonic(f_train: dict[str, Any], x: np.ndarray) -> np.ndarray:
    """Evaluate serialized piecewise-linear IsotonicRegression(increasing=True, out_of_bounds='clip')."""
    if f_train.get("kind") != "isotonic_increasing_clip" or f_train.get("out_of_bounds") != "clip":
        raise ValueError(f"Unsupported frozen f_train schema: {f_train.get('kind')!r}")
    xt = np.asarray(f_train["X_thresholds"], dtype=np.float64)
    yt = np.asarray(f_train["y_thresholds"], dtype=np.float64)
    if xt.ndim != 1 or yt.ndim != 1 or len(xt) != len(yt) or len(xt) == 0:
        raise ValueError("Invalid isotonic threshold arrays")
    if len(xt) > 1 and not np.all(np.diff(xt) >= 0.0):
        raise ValueError("Isotonic X_thresholds must be non-decreasing")
    return np.interp(np.asarray(x, dtype=np.float64), xt, yt)


def fit_and_save_s2_frozen_models(
    open8_dir: Path = OPEN8_DIR,
    out_path: Path = S2_FROZEN_MODELS_PATH,
    *,
    formal: bool = True,
) -> tuple[dict[str, Any], str]:
    """Fit frozen S-2/S-3 models for all 3 splits from Open #8 Train outputs and write JSON archive."""
    ver = require_clean_tree(formal=formal)
    payload: dict[str, Any] = {
        "artifact": "open9_s2_s3_frozen_train_models",
        "protocol_ref": "docs/OPEN9_TEST_PREREG_DRAFT.md#9-5.3",
        "source_experiment": "open8_homotopy_train",
        "code_version": ver,
        "splits": {},
    }
    for s in SPLITS:
        src = open8_dir / f"open8_{s}_train.json"
        if not src.exists():
            raise FileNotFoundError(f"Missing Open #8 train file: {src}")
        o8 = json.loads(src.read_text())
        entry = fit_s2_frozen_model_for_split(o8)
        entry["source_file"] = str(src)
        entry["source_sha256"] = sha256_file(src)
        payload["splits"][s] = entry
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload, sha256_file(out_path)


def load_s2_frozen_models(
    path: Path = S2_FROZEN_MODELS_PATH,
    *,
    expected_sha256: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Load frozen S-2/S-3 models JSON and optionally verify its SHA-256 hash."""
    if not path.exists():
        raise FileNotFoundError(f"Frozen S-2 models file not found: {path}")
    actual_sha = sha256_file(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"Frozen S-2 models SHA-256 mismatch for {path}: got {actual_sha}, expected {expected_sha256}"
        )
    data = json.loads(path.read_text())
    for s in SPLITS:
        if s not in data.get("splits", {}):
            raise KeyError(f"Frozen S-2 models missing split {s!r}")
    return data, actual_sha


def evaluate_s2(
    log_rho_alpha: np.ndarray,
    gain_alpha: np.ndarray,
    alphas: list[str],
    frozen_split: dict[str, Any],
) -> dict[str, Any]:
    """S-2 (9-5.3, descriptive): compare frozen f_train(log rho) vs frozen g_train(alpha) by per-mirror MAE."""
    if list(alphas) != list(frozen_split["alphas"]):
        raise ValueError(f"Alpha grid mismatch: got {alphas}, frozen {frozen_split['alphas']}")
    if log_rho_alpha.shape != gain_alpha.shape or log_rho_alpha.ndim != 2:
        raise ValueError(f"Expected 2D [n, A] arrays, got {log_rho_alpha.shape} and {gain_alpha.shape}")

    pred_f = eval_frozen_isotonic(frozen_split["f_train"], log_rho_alpha)
    g_vec = np.array([float(frozen_split["g_train"][a]) for a in alphas], dtype=np.float64)
    pred_g = np.broadcast_to(g_vec[None, :], gain_alpha.shape)

    err_f = np.abs(pred_f - gain_alpha).mean(axis=1)
    err_g = np.abs(pred_g - gain_alpha).mean(axis=1)
    w = paired_wilcoxon_directional(err_f, err_g, higher_is_better=False, non_inferiority_delta=0.0)
    return {
        "descriptive_only": True,
        "n_mirrors": int(gain_alpha.shape[0]),
        "alphas": list(alphas),
        "mae_f_train": float(err_f.mean()),
        "mae_g_train": float(err_g.mean()),
        "mean_mae_diff_f_minus_g": float((err_f - err_g).mean()),
        "n_mirrors_f_better": int(w["n_a_better"]),
        "n_mirrors_g_better": int(w["n_b_better"]),
        "p_one_sided_g_worse": float(w["p_non_inferiority"]),
        "wilcoxon_directional": w,
        "note": "descriptive only (9-5.3): Open #8 used cross-fitted prior while Test uses full-Train prior",
    }


# ----------------------------------------------------------------------------- S-3 & S-4
def evaluate_s3(log_rho: np.ndarray, gain: np.ndarray, log_rho_star: float | None) -> dict[str, Any]:
    """S-3 (9-5.3, descriptive): stratify Test mirrors by frozen rho*_train."""
    if log_rho_star is None or not np.isfinite(log_rho_star):
        return {"descriptive_only": True, "log_rho_star_train": None, "rho_star_train": None, "skipped": True}
    lr = np.asarray(log_rho, dtype=np.float64)
    g = np.asarray(gain, dtype=np.float64)
    low = lr < float(log_rho_star)
    high = ~low

    def _grp(mask: np.ndarray) -> dict[str, Any]:
        sub = g[mask]
        if sub.size == 0:
            return {"n": 0, "mean_gain": None, "median_gain": None, "n_better": 0}
        return {
            "n": int(sub.size),
            "mean_gain": float(sub.mean()),
            "median_gain": float(np.median(sub)),
            "n_better": int((sub > 0.0).sum()),
        }

    g_low, g_high = _grp(low), _grp(high)
    diff = (
        float(g_high["mean_gain"] - g_low["mean_gain"])
        if (g_high["mean_gain"] is not None and g_low["mean_gain"] is not None)
        else None
    )
    return {
        "descriptive_only": True,
        "log_rho_star_train": float(log_rho_star),
        "rho_star_train": float(np.exp(log_rho_star)),
        "below_rho_star": g_low,
        "at_or_above_rho_star": g_high,
        "mean_gain_high_minus_low": diff,
    }


def evaluate_s4(
    log_m: np.ndarray,
    gain: np.ndarray,
    pmerr: np.ndarray,
    *,
    log_s: np.ndarray | None = None,
    n_perm: int = N_PERM_P1,
    seed: int = PERM_SEED,
) -> dict[str, Any]:
    """S-4 (9-5.2 co-reported, 9-5.3 descriptive): partial Spearman of -log M vs gain controlling PMerr."""
    res = p1_permutation_test(-np.asarray(log_m, dtype=np.float64), gain, pmerr, n_perm=n_perm, seed=seed)
    out: dict[str, Any] = {
        "descriptive_only": True,
        "co_reported_with_P1": True,
        **res,
    }
    if log_s is not None:
        out["diagnostic_logS_r_p"] = float(partial_spearman(np.asarray(log_s, dtype=np.float64), gain, pmerr))
    return out


# ----------------------------------------------------------------------------- S-5 campaign offset & stratification
def classify_offset_campaigns(
    per_scan: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    *,
    frozen_campaigns: frozenset[str] = FROZEN_OFFSET_CAMPAIGNS,
    min_n: int = S5_MIN_N_FOR_TEST,
    resid_thresh: float = S5_RESID_THRESHOLD_MRAD_PER_M,
    pair_dk_thresh: float = S5_PAIR_DK_THRESHOLD_MRAD_PER_M,
    max_dtilt: float = S5_MAX_DTILT_MRAD,
) -> dict[str, Any]:
    """Protocol 9-5.3 S-5 campaign offset classifier on Train/Val deflectometry scans (never Test outcomes).

    Fits OLS of k_mean on (east_m, north_m, r_m, 1/r_m, canting) on non-frozen baseline scans, then flags a
    campaign if (n >= min_n and |mean_resid| > resid_thresh) OR (cross-campaign non-recanted pairs against
    baseline campaigns have |mean_dk| > pair_dk_thresh). Frozen baseline campaigns are never removed.
    """
    valid_scans = [
        s for s in per_scan
        if s.get("east_m") is not None
        and s.get("north_m") is not None
        and s.get("k_mean") is not None
        and (s.get("resid_rms_mean") is None or float(s["resid_rms_mean"]) <= 1.0)
    ]
    baseline = [s for s in valid_scans if s["campaign"] not in frozen_campaigns]
    if not baseline:
        raise ValueError("No baseline scans available to fit S-5 curvature regression")

    canting_levels = sorted({str(s.get("canting", "?")) for s in baseline})

    def _design_row(s: dict[str, Any]) -> np.ndarray | None:
        c = str(s.get("canting", "?"))
        if c not in canting_levels:
            return None
        e, n = float(s["east_m"]), float(s["north_m"])
        r = float(np.hypot(e, n))
        inv_r = 1.0 / max(r, 1e-6)
        dummies = [1.0 if c == lvl else 0.0 for lvl in canting_levels[1:]]
        return np.array([1.0, e, n, r, inv_r, *dummies], dtype=np.float64)

    X_base = np.vstack([_design_row(s) for s in baseline])
    y_base = np.array([float(s["k_mean"]) for s in baseline], dtype=np.float64)
    beta, *_ = np.linalg.lstsq(X_base, y_base, rcond=None)

    resid_by_camp: dict[str, list[float]] = {}
    for s in valid_scans:
        row = _design_row(s)
        if row is None:
            continue
        resid = float(s["k_mean"]) - float(row @ beta)
        resid_by_camp.setdefault(str(s["campaign"]), []).append(resid)

    # Normal reference campaigns for cross-campaign pair evaluation: non-frozen with >= min_n scans & normal residual
    normal_ref_camps = {
        c for c, rv in resid_by_camp.items()
        if c not in frozen_campaigns and len(rv) >= min_n and abs(float(np.mean(rv))) <= resid_thresh
    }

    pair_dk_by_camp: dict[str, list[float]] = {}
    for p in pairs:
        if float(p.get("dtilt_mean", 0.0)) > max_dtilt:
            continue
        ca, cb = str(p["a"])[:10], str(p["b"])[:10]
        if ca == cb:
            continue
        dk_ab = float(p["dk_mean"])  # k(b) - k(a)
        if ca in normal_ref_camps:
            pair_dk_by_camp.setdefault(cb, []).append(dk_ab)
        if cb in normal_ref_camps:
            pair_dk_by_camp.setdefault(ca, []).append(-dk_ab)

    all_camps = sorted(set(resid_by_camp) | set(pair_dk_by_camp) | set(frozen_campaigns))
    details: dict[str, dict[str, Any]] = {}
    flagged: set[str] = set(frozen_campaigns)
    for c in all_camps:
        rv = resid_by_camp.get(c, [])
        pv = pair_dk_by_camp.get(c, [])
        mean_r = float(np.mean(rv)) if rv else None
        mean_p = float(np.mean(pv)) if pv else None
        hit_resid = bool(len(rv) >= min_n and mean_r is not None and abs(mean_r) > resid_thresh)
        hit_pair = bool(len(pv) >= 1 and mean_p is not None and abs(mean_p) > pair_dk_thresh)
        is_off = bool((c in frozen_campaigns) or hit_resid or hit_pair)
        if is_off:
            flagged.add(c)
        details[c] = {
            "n_scans": len(rv),
            "mean_resid_mrad_per_m": mean_r,
            "hit_resid_rule": hit_resid,
            "n_cross_pairs": len(pv),
            "mean_pair_dk_mrad_per_m": mean_p,
            "hit_pair_rule": hit_pair,
            "in_frozen_baseline": c in frozen_campaigns,
            "classified_offset": is_off,
        }
    return {
        "frozen_baseline_campaigns": sorted(frozen_campaigns),
        "offset_campaigns": sorted(flagged),
        "campaigns": details,
    }


def evaluate_s5_strata(
    ids: list[str],
    campaigns: list[str],
    log_rho: np.ndarray,
    gain: np.ndarray,
    pmerr: np.ndarray,
    *,
    offset_campaigns: frozenset[str] | set[str] = FROZEN_OFFSET_CAMPAIGNS,
    n_perm: int = N_PERM_P1,
    seed: int = PERM_SEED,
) -> dict[str, Any]:
    """S-5 (9-5.3): P-1 and EP-2 stratified by non-offset vs offset deflectometry campaigns."""
    off_set = frozenset(offset_campaigns)
    if not FROZEN_OFFSET_CAMPAIGNS.issubset(off_set):
        raise ValueError(
            f"Frozen offset campaigns {sorted(FROZEN_OFFSET_CAMPAIGNS)} cannot be removed; got {sorted(off_set)}"
        )
    is_off = np.array([c in off_set for c in campaigns], dtype=bool)

    def _run_stratum(mask: np.ndarray, label: str) -> dict[str, Any]:
        idx = np.where(mask)[0]
        n = int(idx.size)
        camps = sorted({campaigns[i] for i in idx})
        sub_ids = [ids[i] for i in idx]
        sub_g = gain[idx]
        rec: dict[str, Any] = {
            "stratum": label,
            "descriptive_only": True,
            "n": n,
            "campaigns_present": camps,
            "mirror_ids": sub_ids,
            "mean_gain": float(sub_g.mean()) if n > 0 else None,
            "median_gain": float(np.median(sub_g)) if n > 0 else None,
            "n_better": int((sub_g > 0.0).sum()) if n > 0 else 0,
        }
        if n < S5_MIN_N_FOR_TEST:
            rec["small_n_descriptive_only"] = True
            rec["P1"] = None
            rec["EP2"] = None
        else:
            rec["small_n_descriptive_only"] = False
            rec["P1"] = p1_permutation_test(log_rho[idx], gain[idx], pmerr[idx], n_perm=n_perm, seed=seed)
            rec["EP2"] = ep2_split_verdict(gain[idx], delta=EP2_DELTA_MIN)
        return rec

    return {
        "descriptive_only": True,
        "offset_campaigns_used": sorted(off_set),
        "non_offset": _run_stratum(~is_off, "non_offset"),
        "offset": _run_stratum(is_off, "offset"),
    }


# ----------------------------------------------------------------------------- S-6 defocus 3D metric
def detrend_facet_plane_and_defocus_local(
    pts_loc: torch.Tensor,  # [M, F, N, 4] or [M, F, N, 3]
    nrm_loc: torch.Tensor,  # [M, F, N, 4] or [M, F, N, 3]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Protocol 9-5.3 S-6: R8 per-facet plane detilt followed by per-facet uniform spherical defocus removal.

    Fits slopes sx_dt = ax + kx*xc + c1*yc, sy_dt = ay + c2*xc + ky*yc on centered local (xc, yc),
    takes uniform spherical curvature k = 0.5 * (kx + ky), and subtracts the quadratic surface
    0.5 * k * (xc^2 + yc^2) (exact slope shift (k*xc, k*yc)).
    Returns (z_defocus [M,F,N], n_defocus [M,F,N,3], k_mrad_per_m [M,F]).
    """
    z_dt, n_dt = fm._detrend_facet_plane_local(pts_loc, nrm_loc)
    p64 = pts_loc[..., :3].to(torch.float64)
    xc = p64[..., 0] - p64[..., 0].mean(dim=-1, keepdim=True)
    yc = p64[..., 1] - p64[..., 1].mean(dim=-1, keepdim=True)
    ones = torch.ones_like(xc)
    design = torch.stack([ones, xc, yc], dim=-1)  # [M, F, N, 3]

    nz = n_dt[..., 2].clamp(min=1e-9)
    sx = -n_dt[..., 0] / nz
    sy = -n_dt[..., 1] / nz

    ata = design.transpose(-1, -2) @ design  # [M, F, 3, 3]
    ats = design.transpose(-1, -2) @ torch.stack([sx, sy], dim=-1)  # [M, F, 3, 2]
    coef = torch.linalg.solve(ata, ats)  # [M, F, 3, 2]: [:,:,:,0]=cx, [:,:,:,1]=cy
    kx = coef[..., 1, 0]  # [M, F]
    ky = coef[..., 2, 1]  # [M, F]
    k = 0.5 * (kx + ky)   # [M, F] in rad/m

    k_exp = k.unsqueeze(-1)
    sx_df = sx - k_exp * xc
    sy_df = sy - k_exp * yc
    n_df = torch.stack([-sx_df, -sy_df, torch.ones_like(sx_df)], dim=-1)
    n_df = n_df / n_df.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    z_df = z_dt - 0.5 * k_exp * (xc ** 2 + yc ** 2)
    z_df = z_df - z_df.mean(dim=-1, keepdim=True)
    return z_df, n_df, k * 1000.0


def compute_surface_defocus_metrics(
    ctrl_rec: torch.Tensor,   # [M, F, n_rec, n_rec, 3]
    ctrl_gt: torch.Tensor,    # [M, F, n_gt, n_gt, 3]
    degrees: torch.Tensor,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Evaluate S-6 defocused 3D normal RMSE (mrad) and local z MAE (mm) on the standard SURF_PTS=50 grid."""
    from artist.nurbs.surfaces import NURBSSurfaces
    from artist.nurbs.utils import create_nurbs_evaluation_grid

    m, n_facets = ctrl_rec.shape[0], ctrl_rec.shape[1]
    with torch.no_grad():
        eval_pts = (
            create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(m, n_facets, -1, -1)
        )
        nb_rec = NURBSSurfaces(degrees, ctrl_rec.to(device), device=device)
        nb_gt = NURBSSurfaces(degrees, ctrl_gt.to(device), device=device)
        p_rec_l, n_rec_l = nb_rec.calculate_surface_points_and_normals(
            eval_pts, canting=None, facet_translations=None, device=device
        )
        p_gt_l, n_gt_l = nb_gt.calculate_surface_points_and_normals(
            eval_pts, canting=None, facet_translations=None, device=device
        )
        z_rec_df, n_rec_df, k_rec = detrend_facet_plane_and_defocus_local(p_rec_l, n_rec_l)
        z_gt_df, n_gt_df, k_gt = detrend_facet_plane_and_defocus_local(p_gt_l, n_gt_l)
        ang_df = fm.angular_error_mrad(n_rec_df.reshape(m, -1, 3), n_gt_df.reshape(m, -1, 3))
        normal_rmse_df = torch.sqrt((ang_df ** 2).mean(dim=-1)).cpu().numpy()
        surf_z_mae_df = ((z_rec_df - z_gt_df).abs().mean(dim=(1, 2)) * 1000.0).cpu().numpy()

    return {
        "normal_rmse_defocus_mrad": normal_rmse_df,
        "surf_z_mae_defocus_mm": surf_z_mae_df,
        "rec_k_mean_mrad_per_m": k_rec.mean(dim=-1).cpu().numpy(),
        "gt_k_mean_mrad_per_m": k_gt.mean(dim=-1).cpu().numpy(),
    }


def evaluate_s6(
    log_rho: np.ndarray,
    gain_defocus: np.ndarray,
    pmerr_defocus: np.ndarray,
    *,
    n_perm: int = N_PERM_P1,
    seed: int = PERM_SEED,
) -> dict[str, Any]:
    """S-6 (9-5.3, descriptive): recompute P-1 and EP-2 under defocused 3D normal RMSE."""
    return {
        "descriptive_only": True,
        "P1_defocus": p1_permutation_test(log_rho, gain_defocus, pmerr_defocus, n_perm=n_perm, seed=seed),
        "EP2_defocus": ep2_split_verdict(gain_defocus, delta=EP2_DELTA_MIN),
    }


# ----------------------------------------------------------------------------- S-7 quintile dummy partial Spearman
def partial_spearman_quintile_dummies(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    n_bins: int = 5,
) -> float:
    """Protocol 9-5.3 S-7: residualize rank(x) and rank(y) on quintile bin dummies of z, then Spearman."""
    rx = rankdata(np.asarray(x, dtype=np.float64))
    ry = rankdata(np.asarray(y, dtype=np.float64))
    z_arr = np.asarray(z, dtype=np.float64)
    edges = np.quantile(z_arr, np.linspace(0.0, 1.0, n_bins + 1)[1:-1])
    bins = np.searchsorted(edges, z_arr, side="right")
    ex = rx.copy()
    ey = ry.copy()
    for b in np.unique(bins):
        m = bins == b
        ex[m] -= ex[m].mean()
        ey[m] -= ey[m].mean()
    return float(spearmanr(ex, ey).correlation)


def evaluate_s7(
    log_rho: np.ndarray,
    gain: np.ndarray,
    pmerr: np.ndarray,
    *,
    n_bins: int = 5,
    n_perm: int = N_PERM_P1,
    seed: int = PERM_SEED,
) -> dict[str, Any]:
    """S-7 (9-5.3, descriptive): quintile-dummy nonlinear confounding sensitivity with permutation p."""
    x_arr = np.asarray(log_rho, dtype=np.float64)
    y_arr = np.asarray(gain, dtype=np.float64)
    z_arr = np.asarray(pmerr, dtype=np.float64)
    r_obs = partial_spearman_quintile_dummies(x_arr, y_arr, z_arr, n_bins=n_bins)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        r_p = partial_spearman_quintile_dummies(rng.permutation(x_arr), y_arr, z_arr, n_bins=n_bins)
        if np.isfinite(r_obs) and np.isfinite(r_p) and r_p >= r_obs:
            ge += 1
    p_perm = float((1 + ge) / (n_perm + 1)) if np.isfinite(r_obs) else float("nan")
    return {
        "descriptive_only": True,
        "n": int(len(x_arr)),
        "n_bins": int(n_bins),
        "r_p_quintile": r_obs,
        "p_perm": p_perm,
        "n_perm": int(n_perm),
        "perm_seed": int(seed),
    }


# ----------------------------------------------------------------------------- per-split & overall orchestration
def analyze_open9_split(
    raw_split: dict[str, Any],
    q95_entry: dict[str, Any],
    s2_frozen_split: dict[str, Any] | None = None,
    *,
    offset_campaigns: frozenset[str] | set[str] = FROZEN_OFFSET_CAMPAIGNS,
    n_perm: int = N_PERM_P1,
    perm_seed: int = PERM_SEED,
) -> dict[str, Any]:
    """Run full P-1 and S-1..S-7 analysis for a single split (never pools across splits)."""
    split = str(raw_split["split"])
    pm = raw_split["per_mirror"]
    ids = sorted(pm)
    n = len(ids)
    if n == 0:
        raise ValueError(f"No evaluated mirrors in split {split!r}")
    if int(q95_entry["n"]) != n:
        raise ValueError(f"q95 lookup n={q95_entry['n']} does not match evaluated n={n} for split {split!r}")

    S_kl = np.array([float(pm[h]["S_kl"]) for h in ids], dtype=np.float64)
    M_kl = np.array([float(pm[h]["M_kl"]) for h in ids], dtype=np.float64)
    log_s, clamped_s = safe_log_kl(S_kl, ids)
    log_m, clamped_m = safe_log_kl(M_kl, ids)
    log_rho = log_s - log_m
    rho = np.exp(log_rho)

    pmerr = np.array([float(pm[h]["pm_normal_rmse_mrad"]) for h in ids], dtype=np.float64)
    gain = np.array([float(pm[h]["by_alpha"]["1"]["gain_mrad"]) for h in ids], dtype=np.float64)
    delta1 = np.array([float(pm[h]["by_alpha"]["1"]["delta_kl"]) for h in ids], dtype=np.float64)
    campaigns = [str(pm[h]["campaign"]) for h in ids]

    # P-1 primary test
    p1_perm = p1_permutation_test(log_rho, gain, pmerr, n_perm=n_perm, seed=perm_seed)
    q95 = float(q95_entry["q95"])
    p1_pass = bool(np.isfinite(p1_perm["r_p"]) and p1_perm["r_p"] > q95 and p1_perm["p_perm"] < ALPHA_P1)
    p1 = {
        **p1_perm,
        "q95_threshold": q95,
        "q95_null_median": float(q95_entry["null_median"]),
        "q95_table_sha256": q95_entry["q95_table_sha256"],
        "alpha": ALPHA_P1,
        "passes_q95": bool(np.isfinite(p1_perm["r_p"]) and p1_perm["r_p"] > q95),
        "passes_perm_p": bool(np.isfinite(p1_perm["p_perm"]) and p1_perm["p_perm"] < ALPHA_P1),
        "pass": p1_pass,
    }

    # S-1 plain Spearman
    s1 = {"descriptive_only": True, **spearman_greater(log_rho, gain)}

    # S-2 frozen data collapse (requires 5 homotopy alphas and frozen train model)
    alphas = [f"{a:g}" for a in raw_split["alphas"]]
    clamped_m_alpha: dict[str, list[str]] = {}
    if s2_frozen_split is not None and list(alphas) == list(s2_frozen_split["alphas"]):
        log_m_cols = []
        for a in alphas:
            ma = np.array([float(pm[h]["by_alpha"][a]["M_kl"]) for h in ids], dtype=np.float64)
            lm_a, cl_a = safe_log_kl(ma, ids)
            log_m_cols.append(lm_a)
            if cl_a:
                clamped_m_alpha[a] = cl_a
        log_rho_alpha = log_s[:, None] - np.column_stack(log_m_cols)
        gain_alpha = np.array(
            [[float(pm[h]["by_alpha"][a]["gain_mrad"]) for a in alphas] for h in ids], dtype=np.float64
        )
        s2 = evaluate_s2(log_rho_alpha, gain_alpha, alphas, s2_frozen_split)
    else:
        s2 = {"descriptive_only": True, "skipped": True, "reason": "missing frozen S-2 model or alpha grid mismatch"}

    # S-3 frozen rho*_train stratification
    log_rho_star = s2_frozen_split["log_rho_star_train"] if s2_frozen_split is not None else None
    s3 = evaluate_s3(log_rho, gain, log_rho_star)

    # S-4 mismatch alone (-log M)
    s4 = evaluate_s4(log_m, gain, pmerr, log_s=log_s, n_perm=n_perm, seed=perm_seed)

    # S-5 deflectometry campaign stratification
    s5 = evaluate_s5_strata(
        ids, campaigns, log_rho, gain, pmerr,
        offset_campaigns=offset_campaigns, n_perm=n_perm, seed=perm_seed,
    )

    # S-6 defocused 3D metric
    pmerr_df = np.array([float(pm[h]["pm_normal_rmse_defocus_mrad"]) for h in ids], dtype=np.float64)
    gain_df = np.array([float(pm[h]["by_alpha"]["1"]["gain_defocus_mrad"]) for h in ids], dtype=np.float64)
    s6 = evaluate_s6(log_rho, gain_df, pmerr_df, n_perm=n_perm, seed=perm_seed)

    # S-7 quintile dummy nonlinear confounding sensitivity
    s7 = evaluate_s7(log_rho, gain, pmerr, n_perm=n_perm, seed=perm_seed)

    # Mandatory full-reporting block (9-5.3 bottom line)
    per_mirror_report = {
        h: {
            "S_kl": float(S_kl[i]),
            "M_kl": float(M_kl[i]),
            "rho_kl": float(rho[i]),
            "log_rho_kl": float(log_rho[i]),
            "delta_kl_alpha1": float(delta1[i]),
            "pm_normal_rmse_mrad": float(pmerr[i]),
            "gain_mrad": float(gain[i]),
            "pm_normal_rmse_defocus_mrad": float(pmerr_df[i]),
            "gain_defocus_mrad": float(gain_df[i]),
            "campaign": campaigns[i],
        }
        for i, h in enumerate(ids)
    }

    return {
        "split": split,
        "n_evaluated": n,
        "mirror_ids": ids,
        "P1": p1,
        "co_reported_with_P1": {
            "S4_neg_logM_r_p": s4["r_p"],
            "S4_neg_logM_p_perm": s4["p_perm"],
            "S5_non_offset_n": s5["non_offset"]["n"],
            "S5_non_offset_r_p": None if s5["non_offset"]["P1"] is None else s5["non_offset"]["P1"]["r_p"],
            "S5_non_offset_p_perm": None if s5["non_offset"]["P1"] is None else s5["non_offset"]["P1"]["p_perm"],
        },
        "S1_plain_spearman": s1,
        "S2_data_collapse": s2,
        "S3_rho_star_split": s3,
        "S4_mismatch_alone": s4,
        "S5_campaign_strata": s5,
        "S6_defocus_3d": s6,
        "S7_quintile_confounder": s7,
        "EP2_raw_summary": ep2_split_verdict(gain, delta=EP2_DELTA_MIN),
        "mandatory_reporting": {
            "mean_S_kl": float(S_kl.mean()),
            "median_S_kl": float(np.median(S_kl)),
            "mean_M_kl": float(M_kl.mean()),
            "median_M_kl": float(np.median(M_kl)),
            "median_rho_kl": float(np.median(rho)),
            "frac_delta1_le_0": float((delta1 <= 0.0).mean()),
            "frac_rho_lt_1": float((rho < 1.0).mean()),
            "clamped_S_mirrors": clamped_s,
            "clamped_M_mirrors": clamped_m,
            "clamped_M_alpha_mirrors": clamped_m_alpha,
            "per_mirror": per_mirror_report,
        },
    }


def summarize_open9_overall(per_split: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Intersection-union summary across all 3 splits (9-5.2 & 9-5.4). Never pools mirrors across splits."""
    missing = [s for s in SPLITS if s not in per_split]
    if missing:
        raise ValueError(f"All 3 splits required for IUT verdict; missing {missing}")

    per_split_pass = {s: bool(per_split[s]["P1"]["pass"]) for s in SPLITS}
    confirmed = all(per_split_pass.values())

    id_sets = {s: set(per_split[s]["mirror_ids"]) for s in SPLITS}
    union_ids = set().union(*id_sets.values())
    triple_ids = id_sets["id_random"] & id_sets["near_far"] & id_sets["east_west"]
    pairwise = {
        "id_random_cap_near_far": len(id_sets["id_random"] & id_sets["near_far"]),
        "id_random_cap_east_west": len(id_sets["id_random"] & id_sets["east_west"]),
        "near_far_cap_east_west": len(id_sets["near_far"] & id_sets["east_west"]),
    }

    return {
        "rule": "intersection_union_all_3_splits (9-5.2, near_far included, no 2-of-3 fallback)",
        "per_split_pass": per_split_pass,
        "n_splits_passed": sum(per_split_pass.values()),
        "P1_overall_confirmed": confirmed,
        "submission_route": "Nature Communications" if confirmed else "Solar Energy",
        "abstract_template_key": "confirmed" if confirmed else "not_confirmed",
        "independence_declaration": {
            "n_unique_test_mirrors": len(union_ids),
            "n_total_split_evaluations": sum(len(v) for v in id_sets.values()),
            "n_triple_overlap": len(triple_ids),
            "pairwise_overlaps": pairwise,
            "pooled_hypothesis_test_performed": False,
        },
    }


def resolve_s5_offset_campaigns(prep_audit_path: Path | None) -> frozenset[str]:
    """Load S-5 offset campaigns from 9-1.2 prep audit (if given), guaranteeing frozen baseline subset."""
    if prep_audit_path is None:
        return FROZEN_OFFSET_CAMPAIGNS
    if not prep_audit_path.exists():
        raise FileNotFoundError(f"Prep audit file not found: {prep_audit_path}")
    data = json.loads(prep_audit_path.read_text())
    camps = frozenset(data["s5_campaign_classification"]["offset_campaigns"])
    if not FROZEN_OFFSET_CAMPAIGNS.issubset(camps):
        raise ValueError(
            f"Prep audit offset campaigns {sorted(camps)} missing frozen baseline {sorted(FROZEN_OFFSET_CAMPAIGNS)}"
        )
    return camps


# ----------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="Open #9 P-1 and S-1..S-7 analysis (or freeze S-2 train models).")
    ap.add_argument("--fit-frozen-s2", action="store_true", help="Fit & save frozen S-2/S-3 models from Open #8 Train.")
    ap.add_argument("--open8-dir", type=Path, default=OPEN8_DIR)
    ap.add_argument("--s2-models", type=Path, default=S2_FROZEN_MODELS_PATH)
    ap.add_argument("--s2-expected-sha256", default=S2_FROZEN_MODELS_SHA256)
    ap.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    ap.add_argument("--prep-audit", type=Path, default=None, help="Optional 9-1.2 prep audit JSON for S-5 new campaigns.")
    ap.add_argument("--q95-table", type=Path, default=Q95_TABLE_PATH)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-perm", type=int, default=N_PERM_P1)
    ap.add_argument("--smoke", action="store_true", help="Allow dirty git tree for mock/smoke checks.")
    args = ap.parse_args()

    if args.fit_frozen_s2:
        payload, digest = fit_and_save_s2_frozen_models(
            open8_dir=args.open8_dir, out_path=args.s2_models, formal=not args.smoke
        )
        print(f"Saved frozen S-2/S-3 train models -> {args.s2_models} (sha256={digest})")
        for s in SPLITS:
            sp = payload["splits"][s]
            print(f"  {s:10s} n_train={sp['n_train_mirrors']} rho*={sp['rho_star_train']}")
        return

    ver = require_clean_tree(formal=not args.smoke)
    s2_data, s2_sha = load_s2_frozen_models(args.s2_models, expected_sha256=args.s2_expected_sha256)
    prep_path = args.prep_audit
    if prep_path is None and (args.test_dir / "open9_test_prep_audit.json").exists():
        prep_path = args.test_dir / "open9_test_prep_audit.json"
    offset_campaigns = resolve_s5_offset_campaigns(prep_path)

    per_split_out: dict[str, dict[str, Any]] = {}
    for s in SPLITS:
        raw_path = args.test_dir / f"open9_p1_{s}_test.json"
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing Test run output: {raw_path}")
        raw = json.loads(raw_path.read_text())
        if not args.smoke:
            if raw.get("roles") != ["test"] or raw.get("smoke", False):
                raise ValueError(f"Formal Test analysis requires formal test output, got {raw_path}")
            if raw.get("code_version", {}).get("git_dirty") is not False:
                raise ValueError(f"Refusing formal analysis on dirty run output: {raw_path}")
        n_eval = len(raw["per_mirror"])
        q95_entry = load_frozen_q95(s, n_eval, args.q95_table)
        per_split_out[s] = analyze_open9_split(
            raw, q95_entry, s2_data["splits"][s],
            offset_campaigns=offset_campaigns, n_perm=args.n_perm, perm_seed=PERM_SEED,
        )

    overall = summarize_open9_overall(per_split_out)
    out_path = args.out or (args.test_dir / "open9_p1_verdict.json")
    verdict = {
        "experiment": "open9_test_p1_verdict",
        "protocol_doc": "docs/OPEN9_TEST_PREREG_DRAFT.md",
        "code_version": ver,
        "s2_frozen_models_path": str(args.s2_models),
        "s2_frozen_models_sha256": s2_sha,
        "q95_table_path": str(args.q95_table),
        "q95_table_sha256": Q95_TABLE_SHA256,
        "overall": overall,
        "splits": per_split_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(verdict, indent=2) + "\n")
    print(f"Saved Open #9 P-1 verdict -> {out_path}")
    print(f"OVERALL P-1 confirmed={overall['P1_overall_confirmed']} -> route={overall['submission_route']}")


if __name__ == "__main__":
    main()
