"""Spatial autocorrelation test on 8x8 local NURBS PCA coefficients (LEDGER.md Open #3).

Strictly adheres to pre-registered rule:
- Uses ONLY ID-Random Train + Val (192 mirrors; excludes ID-Random Test=40 and pilots=3).
- Fits PCA on the 192 mirrors' un-canted local 8x8 z-control-point deviations (256 dims)
  so field-geometry canting angles CANNOT induce spurious spatial correlation.
- Computes Moran's I (with 5,000-permutation two-sided p-values) across kNN (k=5, 10, 15) and
  Gaussian distance kernels (bw=20m, 40m, 60m), empirical semivariogram vs mirror distance,
  and East vs West Mann-Whitney U tests to decide whether East/West spatial split stays in
  Appendix or gets promoted to Main Table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import split_loader as sl

CACHE_PATH = Path("data/clean_pool/nurbs_8x8_cache.pt")
OUT_JSON = Path("results/spatial_autocorr.json")
OUT_FIG = Path("docs/figures/spatial_autocorr.png")
SEED = 42
N_PERM = 5000


def build_weight_matrix(coords: np.ndarray, kind: str, param: float) -> np.ndarray:
    """Row-standardized spatial weight matrix W (zero diagonal)."""
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    n = coords.shape[0]
    w = np.zeros((n, n), dtype=np.float64)
    if kind == "knn":
        k = int(param)
        for i in range(n):
            nbrs = np.argsort(dist[i])[1 : k + 1]
            w[i, nbrs] = 1.0
        # Symmetrize kNN graph before row-standardizing
        w = 0.5 * (w + w.T)
    elif kind == "gaussian":
        w = np.exp(-0.5 * (dist / float(param)) ** 2)
        np.fill_diagonal(w, 0.0)
    else:
        raise ValueError(kind)
    row_sums = w.sum(axis=1, keepdims=True)
    w = np.divide(w, row_sums, out=np.zeros_like(w), where=row_sums > 0)
    return w


def morans_i_perm(x: np.ndarray, w: np.ndarray, rng: np.random.Generator, n_perm: int = N_PERM) -> dict[str, float]:
    """Compute Moran's I and exact two-sided permutation p-value."""
    n = len(x)
    z = x - x.mean()
    denom = float(np.dot(z, z))
    s0 = float(w.sum())
    if denom <= 1e-18 or s0 <= 1e-18:
        return {"I": 0.0, "E_I": -1.0 / (n - 1), "z_perm": 0.0, "p_two_sided": 1.0}
    obs = (n / s0) * float(z @ (w @ z)) / denom
    # Vectorized permutations
    perms = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        zp = rng.permutation(z)
        perms[b] = (n / s0) * float(zp @ (w @ zp)) / denom
    exp_i = -1.0 / (n - 1)
    sd = float(perms.std(ddof=1))
    z_score = (obs - float(perms.mean())) / max(sd, 1e-12)
    # Two-sided permutation p-value centered at expected null
    p_two = float((np.sum(np.abs(perms - exp_i) >= abs(obs - exp_i)) + 1) / (n_perm + 1))
    return {
        "I": round(obs, 5),
        "E_I": round(exp_i, 5),
        "z_perm": round(z_score, 3),
        "p_two_sided": round(p_two, 5),
    }


def empirical_variogram(z_mat: np.ndarray, coords: np.ndarray, edges: list[float]) -> list[dict[str, Any]]:
    """Multivariate empirical semivariogram: 0.5 * E[||z_i - z_j||^2] normalized by global trace variance."""
    n = coords.shape[0]
    diff_c = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff_c, axis=-1)
    iu, ju = np.triu_indices(n, k=1)
    d_pair = dist[iu, ju]
    # Squared Euclidean distance in standardized or raw z_local (mm^2)
    z_mm = z_mat * 1000.0
    dz2 = np.sum((z_mm[iu] - z_mm[ju]) ** 2, axis=-1) * 0.5
    sill = float(np.sum(np.var(z_mm, axis=0, ddof=1)))
    bins = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (d_pair >= a) & (d_pair < b)
        if not np.any(m):
            continue
        gamma = float(np.mean(dz2[m]))
        se = float(np.std(dz2[m], ddof=1) / np.sqrt(np.sum(m)))
        bins.append({
            "dist_min_m": a,
            "dist_max_m": b,
            "dist_mean_m": round(float(np.mean(d_pair[m])), 2),
            "n_pairs": int(np.sum(m)),
            "semivariance_mm2": round(gamma, 4),
            "se_mm2": round(se, 4),
            "ratio_to_sill": round(gamma / max(sill, 1e-12), 4),
        })
    return bins


def main() -> None:
    rng = np.random.default_rng(SEED)
    # Hard leakage & Deflectometry QC assertion: ONLY QC-passing ID-Random Train + Val
    ids = sl.get_split_ids("id_random", ("train", "val"), apply_defl_qc=True)
    sl.assert_no_leakage("id_random", ids, allowed_roles=("train", "val"), apply_defl_qc=True)
    assert 170 <= len(ids) <= 192, f"Unexpected QC-passing ID-Random Train+Val count: {len(ids)}"

    table = sl.load_split_table("id_random")
    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)

    z_rows = []
    coords = []
    r_vals = []
    east_vals = []
    for hid in ids:
        z_loc = cache["mirrors"][hid]["z_local"].numpy().reshape(-1)  # 256 dims (meters)
        z_rows.append(z_loc)
        coords.append([table[hid]["east_m"], table[hid]["north_m"]])
        r_vals.append(table[hid]["r_m"])
        east_vals.append(table[hid]["east_m"])

    z_mat = np.stack(z_rows, axis=0).astype(np.float64)   # [192, 256]
    coords_arr = np.array(coords, dtype=np.float64)       # [192, 2]
    r_arr = np.array(r_vals, dtype=np.float64)
    east_arr = np.array(east_vals, dtype=np.float64)

    # Fit PCA strictly on these 192 mirrors
    z_mean = z_mat.mean(axis=0, keepdims=True)
    z_centered = z_mat - z_mean
    u, s, vt = np.linalg.svd(z_centered, full_matrices=False)
    eigvals = (s ** 2) / (len(ids) - 1)
    var_ratio = eigvals / eigvals.sum()
    cum_var = np.cumsum(var_ratio)
    scores = z_centered @ vt.T  # [192, 192]

    # Warp RMS per mirror (mm)
    warp_rms_mm = np.sqrt(np.mean((z_mat * 1000.0) ** 2, axis=1))

    # Build spatial weight matrices
    kernels = [
        ("knn_5", "knn", 5),
        ("knn_10", "knn", 10),
        ("knn_15", "knn", 15),
        ("gauss_20m", "gaussian", 20.0),
        ("gauss_40m", "gaussian", 40.0),
        ("gauss_60m", "gaussian", 60.0),
    ]
    w_mats = {name: build_weight_matrix(coords_arr, kind, p) for name, kind, p in kernels}

    # Moran's I for top 10 PCs + warp_rms_mm + distance-detrended PCs (to check pure local clustering vs radial gradient)
    moran_results: dict[str, Any] = {}
    k_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    for kname, w in w_mats.items():
        pc_res = {}
        raw_p = []
        weighted_i = 0.0
        w_sum = 0.0
        for pc in range(10):
            res = morans_i_perm(scores[:, pc], w, rng, n_perm=N_PERM)
            res["var_ratio"] = round(float(var_ratio[pc]), 5)
            pc_res[f"PC{pc+1}"] = res
            raw_p.append(res["p_two_sided"])
            weighted_i += float(var_ratio[pc]) * res["I"]
            w_sum += float(var_ratio[pc])
        # Benjamini-Hochberg FDR across top 10 PCs
        order = np.argsort(raw_p)
        q_vals = np.empty(10)
        prev = 1.0
        for rank_idx in range(9, -1, -1):
            idx = order[rank_idx]
            q = min(prev, raw_p[idx] * 10.0 / (rank_idx + 1))
            q_vals[idx] = q
            prev = q
        for pc in range(10):
            pc_res[f"PC{pc+1}"]["q_bh_fdr"] = round(float(q_vals[pc]), 5)

        moran_results[kname] = {
            "pcs_top10": pc_res,
            "var_weighted_I_top10": round(weighted_i / max(w_sum, 1e-12), 5),
            "warp_rms_mm": morans_i_perm(warp_rms_mm, w, rng, n_perm=N_PERM),
        }

    # East (east_m >= 0) vs West (east_m < 0) Mann-Whitney U + Spearman correlation with east_m & r_m
    east_mask = east_arr >= 0.0
    ew_tests = {}
    for pc in range(10):
        u_stat, p_u = stats.mannwhitneyu(scores[east_mask, pc], scores[~east_mask, pc], alternative="two-sided")
        rho_e, p_e = stats.spearmanr(east_arr, scores[:, pc])
        rho_r, p_r = stats.spearmanr(r_arr, scores[:, pc])
        ew_tests[f"PC{pc+1}"] = {
            "var_ratio": round(float(var_ratio[pc]), 5),
            "east_vs_west_mwu_p": round(float(p_u), 5),
            "spearman_east_rho": round(float(rho_e), 4),
            "spearman_east_p": round(float(p_e), 5),
            "spearman_r_rho": round(float(rho_r), 4),
            "spearman_r_p": round(float(p_r), 5),
        }
    u_rms, p_rms = stats.mannwhitneyu(warp_rms_mm[east_mask], warp_rms_mm[~east_mask], alternative="two-sided")
    rho_rms_r, p_rms_r = stats.spearmanr(r_arr, warp_rms_mm)
    ew_tests["warp_rms_mm"] = {
        "east_median_mm": round(float(np.median(warp_rms_mm[east_mask])), 4),
        "west_median_mm": round(float(np.median(warp_rms_mm[~east_mask])), 4),
        "east_vs_west_mwu_p": round(float(p_rms), 5),
        "spearman_r_rho": round(float(rho_rms_r), 4),
        "spearman_r_p": round(float(p_rms_r), 5),
    }

    # Empirical variogram
    edges = [0, 15, 30, 50, 75, 105, 145, 210, 300]
    vario = empirical_variogram(z_mat, coords_arr, edges)

    # Radial-detrended check: regress out [1, 1/r, r] (physical focal-length gradient)
    x_rad = np.column_stack([np.ones_like(r_arr), 1.0 / r_arr, r_arr])
    beta_rad, _, _, _ = np.linalg.lstsq(x_rad, z_mat, rcond=None)
    z_detr = z_mat - x_rad @ beta_rad
    radial_var_frac = float(1.0 - np.sum(z_detr ** 2) / np.sum((z_mat - z_mean) ** 2))
    _, s_d, vt_d = np.linalg.svd(z_detr, full_matrices=False)
    vr_d = (s_d ** 2) / (s_d ** 2).sum()
    scores_d = z_detr @ vt_d.T
    detrended_moran: dict[str, Any] = {"radial_explained_var_pct": round(radial_var_frac * 100.0, 3)}
    for kname in ("knn_5", "knn_10", "gauss_20m", "gauss_40m"):
        w = w_mats[kname]
        pcs_d = {}
        wt_i = 0.0
        for pc in range(10):
            res_d = morans_i_perm(scores_d[:, pc], w, rng, n_perm=N_PERM)
            res_d["var_ratio"] = round(float(vr_d[pc]), 5)
            pcs_d[f"PC{pc+1}"] = res_d
            wt_i += float(vr_d[pc]) * res_d["I"]
        detrended_moran[kname] = {
            "var_weighted_I_top10": round(wt_i / float(vr_d[:10].sum()), 5),
            "pcs_top10": pcs_d,
        }

    report = {
        "split_scope": f"id_random train+val post-QC ({len(ids)} mirrors; excludes test=40, pilots=3, defl_qc)",
        "n_mirrors": len(ids),
        "n_east": int(east_mask.sum()),
        "n_west": int((~east_mask).sum()),
        "n_perm": N_PERM,
        "pca_spectrum": {
            "top10_var_ratio": [round(float(x), 5) for x in var_ratio[:10]],
            "cum_var_at_k": {
                str(k): round(float(cum_var[k - 1]), 5) for k in (1, 3, 5, 10, 15, 20, 32, 64)
            },
            "k_for_90pct_var": k_90,
            "k_for_95pct_var": int(np.searchsorted(cum_var, 0.95) + 1),
        },
        "morans_i": moran_results,
        "radial_detrended_morans_i": detrended_moran,
        "east_west_and_radial_tests": ew_tests,
        "empirical_variogram": vario,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))

    # Plot diagnostic figure (3 panels: PCA spectrum + Moran's I across top10 PCs + Empirical Variogram)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    # Panel 1: Cumulative PCA variance
    ks = np.arange(1, 41)
    axes[0].plot(ks, cum_var[:40] * 100.0, "o-", ms=3, color="#1f77b4")
    axes[0].axhline(90.0, ls="--", color="gray", lw=1)
    axes[0].axhline(95.0, ls=":", color="gray", lw=1)
    axes[0].set_title(f"8x8 Local NURBS PCA (N={len(ids)})\nk90={k_90}, k95={report['pca_spectrum']['k_for_95pct_var']}")
    axes[0].set_xlabel("Number of PCs")
    axes[0].set_ylabel("Cumulative Explained Variance (%)")
    axes[0].grid(alpha=0.3)

    # Panel 2: Moran's I on PC1..PC10 (knn_10 & gauss_40m)
    x_pc = np.arange(1, 11)
    i_knn = [moran_results["knn_10"]["pcs_top10"][f"PC{i}"]["I"] for i in x_pc]
    q_knn = [moran_results["knn_10"]["pcs_top10"][f"PC{i}"]["q_bh_fdr"] for i in x_pc]
    i_g40 = [moran_results["gauss_40m"]["pcs_top10"][f"PC{i}"]["I"] for i in x_pc]
    axes[1].bar(x_pc - 0.18, i_knn, width=0.35, label="kNN-10", color="#2ca02c")
    axes[1].bar(x_pc + 0.18, i_g40, width=0.35, label="Gauss 40m", color="#ff7f0e")
    for xi, yi, qi in zip(x_pc, i_knn, q_knn):
        if qi < 0.05:
            axes[1].text(xi - 0.18, yi + (0.015 if yi >= 0 else -0.03), "*", ha="center", fontsize=12, fontweight="bold")
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_title("Moran's I of Top 10 PCs (* q_FDR < 0.05)")
    axes[1].set_xlabel("Principal Component")
    axes[1].set_ylabel("Moran's I")
    axes[1].set_xticks(x_pc)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # Panel 3: Multivariate semivariogram normalized to global sill
    dm = [b["dist_mean_m"] for b in vario]
    rt = [b["ratio_to_sill"] for b in vario]
    se_r = [b["se_mm2"] / (b["semivariance_mm2"] / max(b["ratio_to_sill"], 1e-6)) for b in vario]
    axes[2].errorbar(dm, rt, yerr=se_r, fmt="o-", color="#d62728", capsize=3)
    axes[2].axhline(1.0, ls="--", color="gray", lw=1, label="Global Sill (no spatial corr)")
    axes[2].set_title("Multivariate Empirical Variogram")
    axes[2].set_xlabel("Inter-mirror Distance (m)")
    axes[2].set_ylabel("Semivariance / Global Sill")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)

    print(f"=== Spatial Autocorrelation Summary (ID-Random Train+Val post-QC, N={len(ids)}) ===")
    print("PCA cum var:", report["pca_spectrum"]["cum_var_at_k"], f"| k90={k_90}, k95={report['pca_spectrum']['k_for_95pct_var']}")
    for kname in ("knn_5", "knn_10", "gauss_20m", "gauss_40m"):
        mr = moran_results[kname]
        sig_pcs = [
            f"{k}(I={v['I']:+.3f},p={v['p_two_sided']:.4f},q={v['q_bh_fdr']:.4f})"
            for k, v in mr["pcs_top10"].items()
            if v["q_bh_fdr"] < 0.05
        ]
        print(
            f"  [{kname:9s}] var-wt I(top10)={mr['var_weighted_I_top10']:+.4f} | "
            f"warp_rms I={mr['warp_rms_mm']['I']:+.4f} (p={mr['warp_rms_mm']['p_two_sided']:.4f}) | "
            f"FDR<0.05 PCs: {sig_pcs or 'NONE'}"
        )
    print("Variogram ratio_to_sill by dist bin:", [(b["dist_mean_m"], b["ratio_to_sill"]) for b in vario])
    print(f"Saved -> {OUT_JSON} and {OUT_FIG}")


if __name__ == "__main__":
    main()
