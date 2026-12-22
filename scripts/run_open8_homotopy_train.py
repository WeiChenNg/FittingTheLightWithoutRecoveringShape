"""Open #8 synthetic->real homotopy mechanism exploration (LEDGER.md v6.13, docs/OPEN8_MECHANISM_DRAFT.md).

TRAIN MIRRORS ONLY (split_loader hard-asserts allowed_roles=("train",)); never touches Val or Test.

Per split, Train mirrors are split into 5 distance-stratified folds (seed 42). For each fold, a PCA prior and
Prior-Mean are fitted on the other 4 folds (cross-fitting), then on each fold mirror's 10-frame PAINT
'balanced' train pool:
  M1  signal / mismatch / noise-floor KLs and the likelihood margin Delta(alpha);
  M2  K=10 MAP-300 (audited #4b/#4c settings) on the interpolated observation
      I_alpha = (1 - alpha) * norm(R_truth^SYNTH) + alpha * norm(P_real),  alpha in ALPHAS.
alpha = 0 is the #4c (mismatch-free synthetic) condition and alpha = 1 the #4b (real photo) condition.

Seeds (pairwise distinct, as #4c): OPT_SEED=42 inside MAP, SYNTH_SEED=10042 builds observations,
DIAG_SEED=20042 renders every prediction-side flux used by M1.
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
import pca_prior as pp  # noqa: E402
import split_loader as sl  # noqa: E402
from code_version import require_clean_tree  # noqa: E402
from artist.nurbs.surfaces import NURBSSurfaces  # noqa: E402
from artist.nurbs.utils import create_nurbs_evaluation_grid  # noqa: E402
from artist.optim.loss import KLDivergenceLoss  # noqa: E402
from run_audit_4b import CONV_TOL, DEG3_CACHE_PATH, SPLITS, require_hash_seed, run_pca_map_with_conv  # noqa: E402
from run_gate_a import MANIFEST_PATH, N_RAYS_EVAL, N_RAYS_OPT  # noqa: E402
from run_gate_b import build_split_scenario, load_mirror_cal_batch, trace_one_mirror_in_group  # noqa: E402
from run_kcurve_val import MAP_ETA  # noqa: E402
from run_open4_val import build_chunk_scenarios  # noqa: E402

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
K_SHOT = 10
N_FOLDS = 5
FOLD_SEED = 42
MAP_STEPS = 300
OPT_SEED = fm.SEED  # 42
SYNTH_SEED = 10042
DIAG_SEED = 20042
OUT_DIR = Path("results/open8")
assert len({OPT_SEED, SYNTH_SEED, DIAG_SEED}) == 3


# ----------------------------------------------------------------------------- pure helpers (unit-tested)
def assign_folds(ids: list[str], r_m: dict[str, float], n_folds: int = N_FOLDS, seed: int = FOLD_SEED) -> dict[str, int]:
    """Distance-stratified folds: sort by r_m, then randomly permute fold labels within each block of n_folds."""
    order = sorted(ids, key=lambda h: (r_m[h], h))
    rng = np.random.default_rng(seed)
    folds: dict[str, int] = {}
    for start in range(0, len(order), n_folds):
        block = order[start : start + n_folds]
        labels = rng.permutation(n_folds)[: len(block)]
        for h, f in zip(block, labels):
            folds[h] = int(f)
    return folds


def l1_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-image L1 normalization over the last two dims (same as ARTIST KLDivergenceLoss)."""
    return x / x.abs().sum(dim=(-2, -1), keepdim=True).clamp(min=eps)


def mix_observation(r_truth: torch.Tensor, photo: torch.Tensor, alpha: float) -> torch.Tensor:
    """I_alpha = (1 - alpha) * norm(r_truth) + alpha * norm(photo); a valid normalized flux distribution."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    return (1.0 - alpha) * l1_normalize(r_truth) + alpha * l1_normalize(photo)


_KL = KLDivergenceLoss()


def kl_per_frame(obs: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """KL(obs || pred) per frame [N]: the MAP likelihood term, evaluated in float64.

    ARTIST's float32 KL is the difference of two ~10-nat sums over 65536 pixels, so values of ~0.04 carry
    ~1e-4 cancellation error; M1 is descriptive, so it uses float64 (MAP itself keeps the registered loss)."""
    return _KL(prediction=pred.double(), ground_truth=obs.double(), reduction_dimensions=(1, 2))


def tv_per_frame(obs: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """Total-variation distance per frame [N] (L1 sensitivity metric, float64)."""
    return 0.5 * (l1_normalize(obs.double()) - l1_normalize(pred.double())).abs().sum(dim=(-2, -1))


# ----------------------------------------------------------------------------- scenario helpers
def set_static_surfaces(sc: Any, cp: torch.Tensor, device: torch.device) -> None:
    """Replace a Scenario group's control points and recompute static surface points/normals (as build_split_scenario)."""
    hg = sc.heliostat_field.heliostat_groups[0]
    n = cp.shape[0]
    hg.nurbs_control_points = cp.to(device)
    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0).unsqueeze(0)
        .expand(n, hg.number_of_facets_per_heliostat, -1, -1)
    )
    nurbs = NURBSSurfaces(degrees=hg.nurbs_degrees, control_points=hg.nurbs_control_points, device=device)
    pts, nrms = nurbs.calculate_surface_points_and_normals(
        evaluation_points=eval_pts, canting=hg.canting, facet_translations=hg.facet_translations, device=device
    )
    hg.surface_points = pts.reshape(n, -1, 4)
    hg.surface_normals = nrms.reshape(n, -1, 4)


def prior_mean_cp(ids: list[str], cache: dict[str, Any], prior: pp.PCAGaussianPrior) -> torch.Tensor:
    """[n, 4, 8, 8, 3] Prior-Mean control points (= MAP at theta=0)."""
    z = prior.mean_z.reshape(4, 8, 8, 1)
    return torch.stack([torch.cat([cache["mirrors"][h]["ideal_cp"][..., :2], z], dim=-1) for h in ids], dim=0)


def surface_metrics(cp: torch.Tensor, ids: list[str], cache: dict[str, Any], degrees: torch.Tensor, device: torch.device) -> dict[str, np.ndarray]:
    gt = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in ids], dim=0)
    cant = torch.stack([cache["mirrors"][h]["canting"] for h in ids], dim=0)
    tr = torch.stack([cache["mirrors"][h]["facet_translations"] for h in ids], dim=0)
    return fm.compute_surface_3d_metrics(cp, gt, cant, tr, degrees, device)


def render(sc: Any, vi: int, n_total: int, cd: dict[str, torch.Tensor], fwd_h: str, fwd_cfg: dict[str, Any], device: torch.device, seed: int) -> torch.Tensor:
    raw = trace_one_mirror_in_group(sc, vi, n_total, cd, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=seed)
    return fm.apply_post_optics(raw, fwd_h, fwd_cfg["post_params"]).detach().cpu()


# ----------------------------------------------------------------------------- per-fold run
def run_fold(
    split: str,
    fold: int,
    fold_ids: list[str],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    d_lat: int,
    beta: float,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    alphas: tuple[float, ...],
    map_steps: int,
    smoke: bool,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    sl.assert_no_leakage(split, fold_ids, allowed_roles=("train",))
    prior = pp.fit_pca_prior(split, cache, d_lat, mode="pca", exclude_ids=fold_ids)
    n = len(fold_ids)

    sc_truth = build_split_scenario(fold_ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=True)
    assert list(sc_truth.heliostat_field.heliostat_groups[0].names) == fold_ids, "sc_truth order mismatch"
    degrees = sc_truth.heliostat_field.heliostat_groups[0].nurbs_degrees.detach().clone()
    fm.assert_cache_degrees_match(cache, degrees)
    sc_pm = build_split_scenario(fold_ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=False)
    assert list(sc_pm.heliostat_field.heliostat_groups[0].names) == fold_ids, "sc_pm order mismatch"
    cp_pm = prior_mean_cp(fold_ids, cache, prior)
    set_static_surfaces(sc_pm, cp_pm, device)

    per_mirror: dict[str, dict[str, Any]] = {}
    obs: dict[float, list[torch.Tensor]] = {a: [] for a in alphas}
    geo: dict[str, list[torch.Tensor]] = {"inc": [], "tidx": [], "tc": []}
    self_check_kl = None
    with torch.no_grad():
        for vi, hid in enumerate(fold_ids):
            pool = sl.build_paint_official_frame_splits(
                hid, manifest["heliostats"][hid]["calibrations"], cache["mirrors"][hid]["best_defl_datetime"],
                split_type="balanced", window_days=180.0,
            )["train"]
            assert len(pool) == K_SHOT, (hid, len(pool))
            frames = sorted(pool, key=lambda c: str(c["id"]))
            cd = load_mirror_cal_batch(hid, frames, sc_truth, device)
            photo = cd["gt"].float()
            r_s = render(sc_truth, vi, n, cd, fwd_h, fwd_cfg, device, SYNTH_SEED)
            r_d = render(sc_truth, vi, n, cd, fwd_h, fwd_cfg, device, DIAG_SEED)
            pm_d = render(sc_pm, vi, n, cd, fwd_h, fwd_cfg, device, DIAG_SEED)
            if vi == 0:
                r_s2 = render(sc_truth, vi, n, cd, fwd_h, fwd_cfg, device, SYNTH_SEED)
                self_check_kl = float(kl_per_frame(r_s, r_s2).mean())
                assert abs(self_check_kl) < 1e-6, f"SYNTH re-trace self-check KL={self_check_kl}"

            rec: dict[str, Any] = {
                "fold": fold,
                "frame_ids": [str(c["id"]) for c in frames],
                "S_kl": float(kl_per_frame(r_s, pm_d).mean()),
                "M_kl": float(kl_per_frame(photo, r_d).mean()),
                "N_kl": float(kl_per_frame(r_s, r_d).mean()),
                "S_tv": float(tv_per_frame(r_s, pm_d).mean()),
                "M_tv": float(tv_per_frame(photo, r_d).mean()),
                "N_tv": float(tv_per_frame(r_s, r_d).mean()),
                "by_alpha": {},
            }
            for a in alphas:
                i_a_f64 = mix_observation(r_s.double(), photo.double(), a)
                obs[a].append(i_a_f64.float())
                rec["by_alpha"][f"{a:g}"] = {
                    "M_kl": float(kl_per_frame(i_a_f64, r_d).mean()),
                    "M_tv": float(tv_per_frame(i_a_f64, r_d).mean()),
                    "delta_kl": float((kl_per_frame(i_a_f64, pm_d) - kl_per_frame(i_a_f64, r_d)).mean()),
                }
            # Endpoint identities (8-3): I_0 is the synthetic observation, I_1 the real photo.
            if "0" in rec["by_alpha"]:
                assert abs(rec["by_alpha"]["0"]["M_kl"] - rec["N_kl"]) < 1e-9, (hid, rec["by_alpha"]["0"]["M_kl"], rec["N_kl"])
            if "1" in rec["by_alpha"]:
                assert abs(rec["by_alpha"]["1"]["M_kl"] - rec["M_kl"]) < 1e-9, (hid, rec["by_alpha"]["1"]["M_kl"], rec["M_kl"])
            for key in geo:
                geo[key].append(cd[key])
            per_mirror[hid] = rec
    t_m1 = time.perf_counter() - t0

    m_pm = surface_metrics(cp_pm, fold_ids, cache, degrees, device)
    for i, hid in enumerate(fold_ids):
        per_mirror[hid]["pm_normal_rmse_mrad"] = float(m_pm["normal_rmse_mrad"][i])
        per_mirror[hid]["pm_normal_rmse_detilt_mrad"] = float(m_pm["normal_rmse_detilt_mrad"][i])
        per_mirror[hid]["pm_surf_z_mae_mm"] = float(m_pm["surf_z_mae_mm"][i])

    chunks = build_chunk_scenarios(fold_ids, 3, 1, 1, manifest, N_RAYS_OPT, device)
    geo_t = {key: torch.cat(v, dim=0).to(device) for key, v in geo.items()}

    beta0_check = None
    if smoke:
        tk = {"gt": torch.cat(obs[alphas[-1]], dim=0).to(device), **geo_t}
        r0 = run_pca_map_with_conv(chunks, fold_ids, cache, prior, tk, K_SHOT, 1, fwd_h, fwd_cfg, 0.0, 3, 3, MAP_ETA, CONV_TOL, device)
        beta0_check = float((r0["cp_300"][:, 0, 0] - cp_pm).abs().max())
        assert beta0_check < 1e-6, f"beta=0 MAP != Prior-Mean (max |dcp|={beta0_check})"

    surfaces: dict[str, Any] = {"fold_ids": fold_ids, "prior_mean_cp": cp_pm, "by_alpha": {}}
    timing: dict[str, float] = {}
    for a in alphas:
        tk = {"gt": torch.cat(obs[a], dim=0).to(device), **geo_t}
        mres = run_pca_map_with_conv(
            chunks, fold_ids, cache, prior, tk, K_SHOT, 1, fwd_h, fwd_cfg, beta, map_steps, map_steps, MAP_ETA, CONV_TOL, device
        )
        cp = mres["cp_300"][:, 0, 0]
        m = surface_metrics(cp, fold_ids, cache, degrees, device)
        for i, hid in enumerate(fold_ids):
            ba = per_mirror[hid]["by_alpha"][f"{a:g}"]
            ba["normal_rmse_mrad"] = float(m["normal_rmse_mrad"][i])
            ba["normal_rmse_detilt_mrad"] = float(m["normal_rmse_detilt_mrad"][i])
            ba["surf_z_mae_mm"] = float(m["surf_z_mae_mm"][i])
            ba["gain_mrad"] = per_mirror[hid]["pm_normal_rmse_mrad"] - ba["normal_rmse_mrad"]
            ba["gain_detilt_mrad"] = per_mirror[hid]["pm_normal_rmse_detilt_mrad"] - ba["normal_rmse_detilt_mrad"]
            ba["last_step_norm"] = mres["last_step_300_per_mirror"][hid]
        surfaces["by_alpha"][f"{a:g}"] = {"cp": cp, "theta": mres["theta_300"][:, 0]}
        timing[f"{a:g}"] = mres["opt_time_300_s"]
        g = np.array([per_mirror[h]["by_alpha"][f"{a:g}"]["gain_mrad"] for h in fold_ids])
        print(f"    [fold {fold} | alpha={a:<4g}] gain mean={g.mean():+.4f} better={int((g > 0).sum())}/{n} ({mres['opt_time_300_s']:.0f}s)", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fold_rec = {
        "fold_ids": fold_ids,
        "prior_n_train": prior.n_train,
        "prior_explained_variance_ratio": prior.explained_variance_ratio,
        "synth_self_check_kl": self_check_kl,
        "beta0_selfcheck_max_abs_dcp": beta0_check,
        "m1_time_s": round(t_m1, 1),
        "map_time_s": timing,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return {"fold": fold_rec, "per_mirror": per_mirror}, surfaces


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--map-steps", type=int, default=MAP_STEPS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true", help="fold 0, 2 mirrors, alpha {0,1}, 5 MAP steps, beta=0 self-check")
    args = ap.parse_args()

    hash_seed = require_hash_seed()
    device = torch.device(args.device)
    torch.manual_seed(OPT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(OPT_SEED)
    np.random.seed(OPT_SEED)

    gb = json.loads(Path(f"results/gate_b_{args.split}.json").read_text())
    use_h6_file = gb["selected_hypothesis"] != "H6"
    src_name = f"open4_pca_langevin_{args.split}{'_H6' if use_h6_file else ''}.json"
    src_path = Path("results") / src_name
    if not src_path.exists():
        src_path = Path("results/archive/2026-12_biased_truth") / src_name
    src = json.loads(src_path.read_text())
    fwd_h, fwd_cfg = src["forward_hypothesis"], src["forward_config"]
    assert fwd_h == "H6" and fwd_cfg == gb["candidates"]["H6"]
    sel = src["selected_balanced"]["K2"]["params"]
    d_lat, beta = int(sel["latent_dim"]), float(sel["beta"])

    train_ids = sl.get_split_ids(args.split, ("train",))
    sl.assert_no_leakage(args.split, train_ids, allowed_roles=("train",))
    table = sl.load_split_table(args.split)
    folds = assign_folds(train_ids, {h: float(table[h]["r_m"]) for h in train_ids})

    code_ver = require_clean_tree(formal=not args.smoke)
    alphas = (0.0, 1.0) if args.smoke else ALPHAS
    map_steps = 5 if args.smoke else args.map_steps
    fold_list = [0] if args.smoke else args.folds

    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, [3, 3])

    tag = "_smoke" if args.smoke else ""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "surfaces").mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"open8_{args.split}_train{tag}.json"
    surf_path = OUT_DIR / "surfaces" / f"open8_{args.split}_train{tag}_cp.pt"

    report: dict[str, Any] = {
        "experiment": "open8_homotopy_train",
        "ledger_version": "v6.13",
        "design_doc": "docs/OPEN8_MECHANISM_DRAFT.md",
        "split": args.split,
        "roles": ["train"],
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
        "n_folds": N_FOLDS,
        "fold_seed": FOLD_SEED,
        "fold_assignment": folds,
        "smoke": args.smoke,
        "code_version": code_ver,
        "torch_version": torch.__version__,
        "device": str(device),
        "folds": {},
        "per_mirror": {},
    }
    surf_store: dict[str, Any] = {"split": args.split, "folds": {}}
    if not args.smoke and out_path.exists() and surf_path.exists():
        prev = json.loads(out_path.read_text())
        if prev.get("fold_assignment") == folds and prev.get("alphas") == list(alphas) and prev.get("map_steps") == map_steps:
            report["folds"], report["per_mirror"] = prev["folds"], prev["per_mirror"]
            surf_store = torch.load(surf_path, map_location="cpu", weights_only=False)
            print(f"  Resuming: completed folds={sorted(report['folds'], key=int)}", flush=True)

    print(
        f"=== Open #8 homotopy [{args.split} | TRAIN only | n={len(train_ids)} | d={d_lat} beta={beta} | "
        f"alphas={list(alphas)} | steps={map_steps}] ===",
        flush=True,
    )
    t_all = time.perf_counter()
    for f in fold_list:
        if str(f) in report["folds"]:
            print(f"  [fold {f}] SKIP (in checkpoint)", flush=True)
            continue
        fold_ids = sorted(h for h, ff in folds.items() if ff == f)
        if args.smoke:
            fold_ids = fold_ids[:2]
        print(f"  [fold {f}] {len(fold_ids)} mirrors", flush=True)
        res, surf = run_fold(
            args.split, f, fold_ids, manifest, cache, d_lat, beta, fwd_h, fwd_cfg, alphas, map_steps, args.smoke, device
        )
        report["folds"][str(f)] = res["fold"]
        report["per_mirror"].update(res["per_mirror"])
        surf_store["folds"][str(f)] = surf
        report["elapsed_s"] = round(time.perf_counter() - t_all, 1)
        out_path.write_text(json.dumps(report, indent=2))
        torch.save(surf_store, surf_path)
    print(f"Saved Open #8 -> {out_path} & {surf_path} ({time.perf_counter() - t_all:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
