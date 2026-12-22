"""Zero-image (K=0) PCA prior sampling uncertainty baseline (LEDGER.md Open #4 Stage 2).

Draws P=12 i.i.d. particles x D=5 draws directly from each split's Train-fitted PCA Gaussian prior
without conditioning on any flux images, and evaluates 3D normal RMSE, 90% predictive interval coverage
(empirical Weibull & Student-t), and empirical CRPS using the exact same functions as Open #4
(scripts/run_open4_val.py::evaluate_3d_uncertainty -> scripts/posterior_samplers.py::{interval_coverage_90,ensemble_crps}).

Runs both the locked Gate B suite and the unified H6 sensitivity suite by reading the selected latent
dimensions d directly from results/open4_pca_langevin_*.json (K=1 and K=2).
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
# Import forward_models first (avoids artist-csp 2.0 circular import before artist.nurbs.surfaces)
import forward_models as fm
import pca_prior as pp
import posterior_samplers as ps
import split_loader as sl
from run_gate_a import MANIFEST_PATH, N_DRAWS, N_RAYS_OPT, NURBS_CACHE_PATH
from run_gate_b import build_split_scenario
from run_open4_val import evaluate_3d_uncertainty, summarize_open4_by_bin

SPLITS: tuple[sl.SplitName, ...] = ("id_random", "near_far", "east_west")
N_PARTICLES = 12


def sample_prior_particles_cp(
    prior: pp.PCAGaussianPrior,
    val_ids: list[str],
    cache: dict[str, Any],
    *,
    n_draws: int = N_DRAWS,
    n_particles: int = N_PARTICLES,
    seed: int = fm.SEED,
) -> torch.Tensor:
    """Sample i.i.d. theta ~ N(0, I_d) and decode into control points [N_val, D, P, 4, 8, 8, 3] on CPU."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    theta = torch.randn((len(val_ids), n_draws, n_particles, prior.latent_dim), dtype=torch.float32, generator=gen)
    z_dec = prior.decode(theta)  # [N_val, D, P, 4, 8, 8]
    ideal_xy = torch.stack([cache["mirrors"][hid]["ideal_cp"][..., :2] for hid in val_ids], dim=0)
    ideal_xy = ideal_xy[:, None, None].expand(-1, n_draws, n_particles, -1, -1, -1, -1)
    return torch.cat([ideal_xy, z_dec.unsqueeze(-1)], dim=-1)


def get_scenario_nurbs_degrees(
    split_name: sl.SplitName,
    manifest: dict[str, Any],
    cache: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    """Read NURBS degrees dynamically from Scenario (never hard-code [2, 2] vs [3, 3])."""
    val_ids = sl.get_split_ids(split_name, ("val",))
    sl.assert_no_leakage(split_name, val_ids, allowed_roles=("val",))
    sc = build_split_scenario(val_ids[:1], manifest, cache, N_RAYS_OPT, device, use_fitted=False)
    return sc.heliostat_field.heliostat_groups[0].nurbs_degrees.detach().clone().cpu()


def open4_source_path(split_name: sl.SplitName, suite: str) -> Path:
    if suite == "locked":
        name = f"open4_pca_langevin_{split_name}.json"
    elif suite == "unified_H6":
        name = "open4_pca_langevin_near_far.json" if split_name == "near_far" else f"open4_pca_langevin_{split_name}_H6.json"
    else:
        raise ValueError(f"Unknown suite={suite!r}")
    p = Path("results") / name
    return p if p.exists() else Path("results/archive/2026-12_biased_truth") / name


def evaluate_suite_split_k(
    split_name: sl.SplitName,
    suite: str,
    k_key: str,
    cache: dict[str, Any],
    nurbs_degrees: torch.Tensor,
    pm_val_splits: dict[str, Any],
    device: torch.device,
    *,
    n_draws: int = N_DRAWS,
    n_particles: int = N_PARTICLES,
    seed: int = fm.SEED,
) -> dict[str, Any]:
    src_path = open4_source_path(split_name, suite)
    src = json.loads(src_path.read_text())
    assert src["split"] == split_name, f"CROSS-SPLIT LEAKAGE BLOCKED: {src_path} is for {src['split']!r}"
    sel = src["selected_balanced"][k_key]
    d_lat = int(sel["params"]["latent_dim"])

    val_ids = sl.get_split_ids(split_name, ("val",))
    sl.assert_no_leakage(split_name, val_ids, allowed_roles=("val",))
    split_table = sl.load_split_table(split_name)

    prior = pp.fit_pca_prior(split_name, cache, d_lat, mode="pca")
    # Deterministic per-(split, d) seed so identical d across suites produces exact identical K=0 draws
    draw_seed = int(seed) + 100 * SPLITS.index(split_name) + d_lat
    cp = sample_prior_particles_cp(prior, val_ids, cache, n_draws=n_draws, n_particles=n_particles, seed=draw_seed)
    per_mirror = evaluate_3d_uncertainty(cp, val_ids, cache, nurbs_degrees, device)
    summary = summarize_open4_by_bin(per_mirror, val_ids, split_table)

    # Paired comparisons vs Prior-Mean deterministic baseline (CRPS reduces to MAE for P=1) and vs Open #4 Langevin
    pm_pm = pm_val_splits[split_name]["balanced"]["prior_mean"]["per_mirror"]
    lang_pm = sel["per_mirror"]

    k0_crps_z = np.array([per_mirror[h]["crps_z_mm"] for h in val_ids], dtype=np.float64)
    pm_z_mae = np.array([pm_pm[h]["z_mae_mm"] for h in val_ids], dtype=np.float64)
    lang_crps_z = np.array([lang_pm[h]["crps_z_mm"] for h in val_ids], dtype=np.float64)

    k0_cov_z = np.array([per_mirror[h]["cov90_z_t_pct"] for h in val_ids], dtype=np.float64)
    lang_cov_z = np.array([lang_pm[h]["cov90_z_t_pct"] for h in val_ids], dtype=np.float64)
    k0_cov_sl = np.array([per_mirror[h]["cov90_slope_t_pct"] for h in val_ids], dtype=np.float64)
    lang_cov_sl = np.array([lang_pm[h]["cov90_slope_t_pct"] for h in val_ids], dtype=np.float64)

    k0_3d = np.array([per_mirror[h]["normal_rmse_mrad"] for h in val_ids], dtype=np.float64)
    pm_3d = np.array([pm_pm[h]["normal_rmse_mrad"] for h in val_ids], dtype=np.float64)

    crps_z_rel_reduction_pct = float((pm_z_mae.mean() - k0_crps_z.mean()) / pm_z_mae.mean() * 100.0)
    return {
        "split": split_name,
        "suite": suite,
        "k_reference": k_key,
        "open4_source": str(src_path),
        "forward_hypothesis": src["forward_hypothesis"],
        "latent_dim": d_lat,
        "explained_variance_ratio": prior.explained_variance_ratio,
        "n_val_mirrors": len(val_ids),
        "n_draws": n_draws,
        "n_particles": n_particles,
        "draw_seed": draw_seed,
        "summary_by_bin": summary,
        "prior_mean_reference": {
            "normal_rmse_mrad_mean": round(float(pm_3d.mean()), 6),
            "z_mae_mm_mean": round(float(pm_z_mae.mean()), 6),
        },
        "langevin_reference": {
            "cov90_z_t_pct_mean": round(float(lang_cov_z.mean()), 4),
            "cov90_slope_t_pct_mean": round(float(lang_cov_sl.mean()), 4),
            "crps_z_mm_mean": round(float(lang_crps_z.mean()), 6),
        },
        "crps_z_rel_reduction_vs_prior_mean_pct": round(crps_z_rel_reduction_pct, 4),
        "paired_tests": {
            "crps_z_vs_prior_mean_z_mae": ps.paired_wilcoxon_directional(k0_crps_z, pm_z_mae, higher_is_better=False),
            "normal_rmse_vs_prior_mean": ps.paired_wilcoxon_directional(k0_3d, pm_3d, higher_is_better=False),
            "cov90_z_t_vs_langevin": ps.paired_wilcoxon_directional(k0_cov_z, lang_cov_z, higher_is_better=True),
            "crps_z_vs_langevin": ps.paired_wilcoxon_directional(k0_crps_z, lang_crps_z, higher_is_better=False),
        },
        "per_mirror": per_mirror,
    }


def run_multi_seed_mc_spread(
    cache: dict[str, Any],
    pm_val_splits: dict[str, Any],
    *,
    n_seeds: int,
    base_seed: int = fm.SEED,
    n_draws: int = N_DRAWS,
    n_particles: int = N_PARTICLES,
) -> dict[str, Any]:
    """Quantify Monte Carlo sampling spread of K=0 prior sampling (z_local coverage & CRPS) across n_seeds."""
    t0 = time.perf_counter()
    # Collect every unique (split, latent_dim) used across locked and unified_H6 Open #4 Langevin configs
    split_dims: dict[sl.SplitName, list[int]] = {s: [] for s in SPLITS}
    for suite in ("locked", "unified_H6"):
        for s in SPLITS:
            src = json.loads(open4_source_path(s, suite).read_text())
            assert src["split"] == s
            for k_key in ("K1", "K2"):
                d_lat = int(src["selected_balanced"][k_key]["params"]["latent_dim"])
                if d_lat not in split_dims[s]:
                    split_dims[s].append(d_lat)

    entries: dict[str, Any] = {}
    for s in SPLITS:
        val_ids = sl.get_split_ids(s, ("val",))
        sl.assert_no_leakage(s, val_ids, allowed_roles=("val",))
        pm_pm = pm_val_splits[s]["balanced"]["prior_mean"]["per_mirror"]
        pm_z_mae_mean = float(np.mean([pm_pm[h]["z_mae_mm"] for h in val_ids]))
        gt_z_mm = np.stack(
            [cache["mirrors"][h]["fitted_cp"][..., 2].numpy().reshape(-1) * 1000.0 for h in val_ids],
            axis=0,
        )  # [N_val, 256]

        for d_lat in sorted(split_dims[s]):
            prior = pp.fit_pca_prior(s, cache, d_lat, mode="pca")
            cov_t_seeds: list[float] = []
            cov_emp_seeds: list[float] = []
            crps_z_seeds: list[float] = []
            crps_red_seeds: list[float] = []

            for si in range(n_seeds):
                seed_i = int(base_seed) + si
                cp = sample_prior_particles_cp(
                    prior, val_ids, cache, n_draws=n_draws, n_particles=n_particles, seed=seed_i
                )
                z_mm = cp[..., 2].numpy().reshape(len(val_ids), n_draws, n_particles, 256) * 1000.0
                m_cov_t, m_cov_emp, m_crps = [], [], []
                for vi in range(len(val_ids)):
                    d_cov_t, d_cov_emp, d_crps = [], [], []
                    for dr in range(n_draws):
                        cov = ps.interval_coverage_90(z_mm[vi, dr], gt_z_mm[vi])
                        d_cov_t.append(float(cov["cov90_t"].mean() * 100.0))
                        d_cov_emp.append(float(cov["cov90_emp"].mean() * 100.0))
                        d_crps.append(float(ps.ensemble_crps(z_mm[vi, dr], gt_z_mm[vi]).mean()))
                    m_cov_t.append(float(np.mean(d_cov_t)))
                    m_cov_emp.append(float(np.mean(d_cov_emp)))
                    m_crps.append(float(np.mean(d_crps)))
                cov_t_seeds.append(float(np.mean(m_cov_t)))
                cov_emp_seeds.append(float(np.mean(m_cov_emp)))
                crps_mean = float(np.mean(m_crps))
                crps_z_seeds.append(crps_mean)
                crps_red_seeds.append(float((pm_z_mae_mean - crps_mean) / pm_z_mae_mean * 100.0))

            def _stats(vals: list[float]) -> dict[str, float]:
                arr = np.asarray(vals, dtype=np.float64)
                return {
                    "mean": round(float(arr.mean()), 4),
                    "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
                    "min": round(float(arr.min()), 4),
                    "max": round(float(arr.max()), 4),
                }

            key = f"{s}_d{d_lat}"
            entries[key] = {
                "split": s,
                "latent_dim": d_lat,
                "n_val_mirrors": len(val_ids),
                "prior_mean_z_mae_mm": round(pm_z_mae_mean, 6),
                "cov90_z_t_pct": _stats(cov_t_seeds),
                "cov90_z_emp_pct": _stats(cov_emp_seeds),
                "crps_z_mm": _stats(crps_z_seeds),
                "crps_z_rel_reduction_vs_prior_mean_pct": _stats(crps_red_seeds),
                "per_seed": {
                    "seeds": [int(base_seed) + si for si in range(n_seeds)],
                    "cov90_z_t_pct": [round(x, 4) for x in cov_t_seeds],
                    "crps_z_mm": [round(x, 6) for x in crps_z_seeds],
                    "crps_z_rel_reduction_vs_prior_mean_pct": [round(x, 4) for x in crps_red_seeds],
                },
            }
            ct = entries[key]["cov90_z_t_pct"]
            cr = entries[key]["crps_z_rel_reduction_vs_prior_mean_pct"]
            print(
                f"  [{key:13s}] ({n_seeds} seeds, P={n_particles}, D={n_draws}): "
                f"Cov90-z(t)={ct['mean']:.2f}% +/- {ct['sd']:.2f}% [{ct['min']:.1f}, {ct['max']:.1f}] | "
                f"CRPS-z red={cr['mean']:.2f}% +/- {cr['sd']:.2f}% [{cr['min']:.1f}, {cr['max']:.1f}]",
                flush=True,
            )

    return {
        "description": (
            f"Multi-seed Monte Carlo spread characterization ({n_seeds} independent seeds, P={n_particles}, D={n_draws}) "
            "for the K=0 PCA prior sampling uncertainty baseline (descriptive only; primary K=0 record is prior_sampling_k0.json)."
        ),
        "base_seed": int(base_seed),
        "n_seeds": int(n_seeds),
        "n_draws": int(n_draws),
        "n_particles": int(n_particles),
        "torch_version": torch.__version__,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_split_dim": entries,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=fm.SEED)
    ap.add_argument("--n-draws", type=int, default=N_DRAWS)
    ap.add_argument("--n-particles", type=int, default=N_PARTICLES)
    ap.add_argument("--n-seeds", type=int, default=1, help="When > 1, run multi-seed MC spread mode")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(NURBS_CACHE_PATH, map_location="cpu", weights_only=False)
    pm_val_splits = json.loads(Path("results/prior_mean_val.json").read_text())["splits"]

    if args.n_seeds > 1:
        out_path = args.out or Path("results/prior_sampling_k0_mc_spread.json")
        print(f"=== K=0 Prior Sampling Multi-Seed MC Spread (n_seeds={args.n_seeds}, P={args.n_particles}, D={args.n_draws}) ===", flush=True)
        report = run_multi_seed_mc_spread(
            cache, pm_val_splits,
            n_seeds=args.n_seeds, base_seed=args.seed, n_draws=args.n_draws, n_particles=args.n_particles,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"\nSaved K=0 multi-seed MC spread -> {out_path} ({report['elapsed_s']:.2f}s)", flush=True)
        return

    out_path = args.out or Path("results/prior_sampling_k0.json")

    nurbs_degrees_by_split = {
        s: get_scenario_nurbs_degrees(s, manifest, cache, device) for s in SPLITS
    }

    suites_out: dict[str, Any] = {}
    for suite in ("locked", "unified_H6"):
        suites_out[suite] = {}
        print(f"\n=== K=0 Prior Sampling Baseline [{suite}] (P={args.n_particles}, D={args.n_draws}) ===", flush=True)
        for k_key in ("K1", "K2"):
            suites_out[suite][k_key] = {}
            for s in SPLITS:
                res = evaluate_suite_split_k(
                    s, suite, k_key, cache, nurbs_degrees_by_split[s], pm_val_splits, device,
                    n_draws=args.n_draws, n_particles=args.n_particles, seed=args.seed,
                )
                suites_out[suite][k_key][s] = res
                a = res["summary_by_bin"]["all"]
                print(
                    f"  [{k_key} | {s:9s} | Fwd={res['forward_hypothesis']} | d={res['latent_dim']:2d}] "
                    f"3D={a['normal_rmse_mrad_mean']:.4f} (PM={res['prior_mean_reference']['normal_rmse_mrad_mean']:.4f}) | "
                    f"Cov90-z(emp/t)={a['cov90_z_emp_pct_mean']:.1f}/{a['cov90_z_t_pct_mean']:.1f}% "
                    f"(Lang={res['langevin_reference']['cov90_z_t_pct_mean']:.1f}%) | "
                    f"Cov90-sl(t)={a['cov90_slope_t_pct_mean']:.1f}% | "
                    f"CRPS-z={a['crps_z_mm_mean']:.4f}mm "
                    f"(-{res['crps_z_rel_reduction_vs_prior_mean_pct']:.1f}% vs PM MAE {res['prior_mean_reference']['z_mae_mm_mean']:.4f}, "
                    f"Lang={res['langevin_reference']['crps_z_mm_mean']:.4f})",
                    flush=True,
                )

    report = {
        "description": (
            "Zero-image (K=0) PCA prior sampling uncertainty baseline reproducing LEDGER.md Open #4 Stage 2 "
            "coverage and CRPS reference across locked Gate B and unified H6 latent-dim selections."
        ),
        "device": str(device),
        "seed": args.seed,
        "n_draws": args.n_draws,
        "n_particles": args.n_particles,
        "nurbs_degrees_by_split": {s: nurbs_degrees_by_split[s].tolist() for s in SPLITS},
        "torch_version": torch.__version__,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "suites": suites_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved K=0 prior sampling baseline -> {out_path} ({report['elapsed_s']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
