"""Open #9 P-1 mechanical-coupling null model (train mirrors only; independent-review item 1, v6.14 tighten-only window).

Question: how large can the P-1 statistic (partial Spearman of log rho vs gain, controlling prior-mean 3D error) get
when there is NO shape mechanism and the only link between rho and gain is shared ground-truth error?

Construction, per split, per draw d:
  1. Inject a ground-truth scan error e_i into each train mirror's deflectometry truth: a uniform spherical
     (focal) term of curvature dk_i on all 4 facets, dk_i drawn from the empirical same-mirror scan-to-scan dk
     distribution (results/audit_defl_202203/audit_defl_202203.json, re-canted pairs excluded) with random sign.
  2. Recompute, against the perturbed truth T~ = T + e, the per-mirror quantities exactly as Open #8 does:
     S~ = KL(R(T~)^SYNTH || R_pm^DIAG), M~ = KL(photo || R(T~)^DIAG) (float64), PMerr~ and MAPerr~ (alpha = 1 MAP
     surfaces stored by Open #8), gain~ = PMerr~ - MAPerr~.  Store deltas  D_i = (dlogS, dlogM, dgain, dPMerr).
Null statistic (computed in null_table): break the real rho-gain association by permuting log rho across mirrors
within PMerr-quintile strata, then add each mirror's OWN deltas (same e_i drives both sides), subsample to the Test
size n, and compute r_p.  The 95th percentile over (draw, permutation, subsample) is the P-1 null threshold for n.
Read-only on Val/Test: train mirrors only (split_loader assertion).  CPU is enough.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_open8_homotopy_train as r8  # noqa: E402  (imports forward_models first)
import split_loader as sl  # noqa: E402
from code_version import require_clean_tree  # noqa: E402
from run_audit_4b import DEG3_CACHE_PATH, require_hash_seed  # noqa: E402
from run_gate_a import MANIFEST_PATH, N_RAYS_EVAL  # noqa: E402
from run_gate_b import build_split_scenario, load_mirror_cal_batch  # noqa: E402

OUT_DIR = Path("results/open9_null")
NULL_SEED = 30042
REPEAT_CATEGORIES = ("same_night", "within_3d", "cross_2021-09_vs_2022-03", "cross_other")


# ----------------------------------------------------------------------------- pure helpers (unit-tested)
def empirical_dk(audit_path: Path, max_dtilt: float = 0.3) -> np.ndarray:
    """|dk| (mrad/m) of same-mirror repeat scans without re-canting (mean facet tilt change <= max_dtilt mrad)."""
    pairs = json.loads(audit_path.read_text())["pairs"]
    v = [abs(p["dk_mean"]) for p in pairs if p["category"] in REPEAT_CATEGORIES and p["dtilt_mean"] <= max_dtilt]
    assert len(v) >= 20, len(v)
    return np.asarray(v, float)


def add_spherical(cp: torch.Tensor, dk_mrad_per_m: torch.Tensor) -> torch.Tensor:
    """cp [n,4,8,8,3]; add z += 0.5*k*r^2 about each facet's control-point centroid (k in rad/m, slope gain = k)."""
    k = (dk_mrad_per_m * 1e-3).to(cp.dtype).view(-1, 1, 1, 1)
    xy = cp[..., :2]
    d = xy - xy.mean(dim=(2, 3), keepdim=True)
    out = cp.clone()
    out[..., 2] = cp[..., 2] + 0.5 * k * (d ** 2).sum(-1)
    return out


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    Z = np.column_stack([np.ones_like(rz), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float(spearmanr(ex, ey).correlation)


def strata_permutation(z: np.ndarray, rng: np.random.Generator, n_bins: int = 5) -> np.ndarray:
    """Permutation index that shuffles only within quantile bins of z."""
    edges = np.quantile(z, np.linspace(0, 1, n_bins + 1)[1:-1])
    b = np.searchsorted(edges, z, side="right")
    idx = np.arange(len(z))
    out = idx.copy()
    for g in np.unique(b):
        m = idx[b == g]
        out[m] = rng.permutation(m)
    return out


def null_rp(base: dict[str, np.ndarray], deltas: np.ndarray, n: int, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """base: logS, logM, gain, pmerr [N]; deltas [D, N, 4] = (dlogS, dlogM, dgain, dpmerr). Returns r_p samples."""
    logrho = base["logS"] - base["logM"]
    N = len(logrho)
    out = []
    for d in range(deltas.shape[0]):
        dS, dM, dg, dp = (deltas[d, :, j] for j in range(4))
        for _ in range(n_perm):
            pi = strata_permutation(base["pmerr"], rng)
            lr = logrho[pi] + dS - dM
            g = base["gain"] + dg
            pm = base["pmerr"] + dp
            sub = rng.choice(N, size=min(n, N), replace=False)
            out.append(partial_spearman(lr[sub], g[sub], pm[sub]))
    return np.asarray(out)


# ----------------------------------------------------------------------------- rendering stage
def compute_deltas(split: str, n_draws: int, device: torch.device, max_mirrors: int | None) -> dict:
    gb = json.loads(Path(f"results/gate_b_{split}.json").read_text())
    fwd_h, fwd_cfg = "H6", gb["candidates"]["H6"]
    o8 = json.loads(Path(f"results/open8/open8_{split}_train.json").read_text())
    surf = torch.load(f"results/open8/surfaces/open8_{split}_train_cp.pt", weights_only=False)
    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    pool = empirical_dk(Path("results/audit_defl_202203/audit_defl_202203.json"))
    rng = np.random.default_rng(NULL_SEED)
    rows: dict[str, dict] = {}
    done = 0
    for fold, fs in surf["folds"].items():
        ids = list(fs["fold_ids"])
        if max_mirrors is not None:
            ids = ids[: max(0, max_mirrors - done)]
            if not ids:
                break
        sl.assert_no_leakage(split, ids, allowed_roles=("train",))
        sel = [list(fs["fold_ids"]).index(h) for h in ids]
        n = len(ids)
        cp_pm = fs["prior_mean_cp"][sel]
        cp_map = fs["by_alpha"]["1"]["cp"][sel]
        cp_true = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in ids])
        sc = build_split_scenario(ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=True)
        sc_pm = build_split_scenario(ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=False)
        r8.set_static_surfaces(sc_pm, cp_pm, device)
        degrees = sc.heliostat_field.heliostat_groups[0].nurbs_degrees.detach().clone()
        cds = []
        for h in ids:
            want = set(o8["per_mirror"][h]["frame_ids"])
            frames = sorted([c for c in manifest["heliostats"][h]["calibrations"] if str(c["id"]) in want], key=lambda c: str(c["id"]))
            assert len(frames) == 10, (h, len(frames))
            cds.append(load_mirror_cal_batch(h, frames, sc, device))
        with torch.no_grad():
            pm_d = [r8.render(sc_pm, i, n, cds[i], fwd_h, fwd_cfg, device, r8.DIAG_SEED) for i in range(n)]

        def quantities(cp_truth: torch.Tensor) -> np.ndarray:
            r8.set_static_surfaces(sc, cp_truth, device)
            tmp = {h: dict(cache["mirrors"][h], fitted_cp=cp_truth[i]) for i, h in enumerate(ids)}
            c2 = {"mirrors": tmp}
            m_pm = r8.surface_metrics(cp_pm, ids, c2, degrees, device)["normal_rmse_mrad"]
            m_map = r8.surface_metrics(cp_map, ids, c2, degrees, device)["normal_rmse_mrad"]
            q = np.zeros((n, 4))
            with torch.no_grad():
                for i in range(n):
                    r_s = r8.render(sc, i, n, cds[i], fwd_h, fwd_cfg, device, r8.SYNTH_SEED)
                    r_d = r8.render(sc, i, n, cds[i], fwd_h, fwd_cfg, device, r8.DIAG_SEED)
                    photo = cds[i]["gt"].float().cpu()
                    q[i] = [np.log(float(r8.kl_per_frame(r_s, pm_d[i]).mean())),
                            np.log(float(r8.kl_per_frame(photo, r_d).mean())),
                            float(m_pm[i] - m_map[i]), float(m_pm[i])]
            return q

        base = quantities(cp_true)
        dks = rng.choice(pool, size=(n_draws, n)) * rng.choice([-1.0, 1.0], size=(n_draws, n))
        deltas = np.stack([quantities(add_spherical(cp_true, torch.as_tensor(dks[d]))) - base for d in range(n_draws)])
        for i, h in enumerate(ids):
            rows[h] = {"fold": fold, "base": base[i].tolist(), "dk": dks[:, i].tolist(), "deltas": deltas[:, i].tolist(),
                       "check_open8": [o8["per_mirror"][h]["M_kl"], o8["per_mirror"][h]["by_alpha"]["1"]["gain_mrad"]]}
        done += n
        print(f"  {split} fold {fold}: {n} mirrors, {n_draws} draws", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=r8.SPLITS, required=True)
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--max-mirrors", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true", help="exploratory train-only run; dirty file list is recorded")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    require_hash_seed()
    ver = require_clean_tree(formal=not (args.smoke or args.allow_dirty))
    t0 = time.perf_counter()
    rows = compute_deltas(args.split, 2 if args.smoke else args.draws, torch.device(args.device), 2 if args.smoke else args.max_mirrors)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"null_deltas_{args.split}{'_smoke' if args.smoke else ''}.json"
    out.write_text(json.dumps({"split": args.split, "null_seed": NULL_SEED, "code_version": ver, "elapsed_s": time.perf_counter() - t0, "per_mirror": rows}, indent=1))
    print("wrote", out, f"{time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
