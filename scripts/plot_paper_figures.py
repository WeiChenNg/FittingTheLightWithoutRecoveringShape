#!/usr/bin/env python3
"""Generate publication-grade Figure 1–6 (PDF + 300 dpi PNG) strictly from frozen local artifacts.

Zero Test reruns, zero new raytracing, zero cross-split pooling.
Output directory: docs/figures_paper/
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "figures_paper"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))

# Global publication styling (Nature Communications / Solar Energy compatible)
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "figure.dpi": 150,
})

# Consistent colorblind-safe palette across all 6 figures
COL = {
    "ideal": "#6B7280",       # slate gray
    "pm": "#1D4ED8",          # cobalt blue
    "map_real": "#0F766E",    # deep teal (#4b)
    "map_sim": "#16A34A",     # emerald green (#4c)
    "e1_a1": "#DC2626",       # crimson red (H0 tuned)
    "e1_a1_def": "#991B1B",   # dark crimson (H0 default)
    "e1_a2": "#D97706",       # warm amber (H6 tuned)
    "truth": "#111827",       # near black
    "offset": "#E11D48",      # rose crimson (offset campaigns)
    "non_offset": "#0284C7",  # sky blue (non-offset campaigns)
    "train": "#94A3B8",       # medium slate
    "val": "#60A5FA",         # medium blue
    "test": "#0F766E",        # deep teal
    "buffer": "#FEF3C7",      # pale amber
    "rm": "#7C3AED",          # purple (distance baseline)
    "photo_s": "#EA580C",     # orange (S photo-augmented score)
}

SPLITS = ["id_random", "near_far", "east_west"]
SPLIT_LABELS = {
    "id_random": "ID-Random\n(n = 37)",
    "near_far": "Near→Far\n(n = 45)",
    "east_west": "West→East\n(n = 67)",
}
SPLIT_SHORT = {
    "id_random": "ID-Random (n=37)",
    "near_far": "Near→Far (n=45)",
    "east_west": "West→East (n=67)",
}
SPLIT_MARKERS = {"id_random": "o", "near_far": "^", "east_west": "s"}


def load_json(rel_path: str) -> dict:
    with open(ROOT / rel_path, "r", encoding="utf-8") as f:
        return json.load(f)


def add_panel_label(ax, label: str, x: float = -0.14, y: float = 1.11):
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=11, fontweight="bold", va="bottom", ha="left", color="#111827",
    )


def add_title_and_badge(
    ax,
    title: str,
    badge: str | None = None,
    bg: str = "#CCFBF1",
    fg: str = "#115E59",
    fontsize: float = 8.6,
    pad: float = 7.0,
):
    """Left-aligned title with non-overlapping right-aligned evidence badge above title."""
    ax.set_title(title, loc="left", fontsize=fontsize, fontweight="bold", pad=pad)
    if badge:
        ax.text(
            1.0, 1.095, badge, transform=ax.transAxes,
            fontsize=6.4, fontweight="bold", va="bottom", ha="right", color=fg,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=bg, edgecolor="none", alpha=0.95),
        )


def save_fig(fig, stem: str):
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")


def partial_spearman_residuals(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    """Exact rank-regression residualization matching scripts/open9_null_model.py."""
    rx = rankdata(x)
    ry = rankdata(y)
    rz = rankdata(z)
    X = np.column_stack([np.ones_like(rz), rz])
    bx, *_ = np.linalg.lstsq(X, rx, rcond=None)
    by, *_ = np.linalg.lstsq(X, ry, rcond=None)
    return rx - X @ bx, ry - X @ by


# ==============================================================================
# FIGURE 1: Field Architecture, Flat-Top Calibration, Low-Rank Prior & PM Baseline
# ==============================================================================
def make_fig1():
    prep = load_json("results/test/open9_test_prep_audit.json")
    sa = load_json("results/spatial_autocorr.json")
    p1 = load_json("results/test/open9_p1_verdict.json")
    triple_ids = set(prep["triple_test_qc_statuses"].keys())

    fig = plt.figure(figsize=(11.8, 7.9))
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.05, 1.0], wspace=0.33, hspace=0.48)

    # Panel a: 3 side-by-side field maps spanning top row
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0, :], wspace=0.20)
    split_titles = {
        "id_random": "ID-Random (Tr 148 / Val 32 / Test 37)",
        "near_far": "Near→Far (26 m gap; Test r > 142 m)",
        "east_west": "West→East (15 m buffer; Test East)",
    }
    for idx, sp in enumerate(SPLITS):
        ax = fig.add_subplot(gs_top[0, idx])
        eval_test_ids = set(p1["splits"][sp]["mirror_ids"])
        rows = []
        with open(ROOT / f"data/splits/split_{sp}.csv") as f:
            for r in csv.DictReader(f):
                rows.append(r)

        if sp == "near_far":
            theta = np.linspace(0, np.pi, 220)
            ax.fill_between(
                142.2 * np.cos(theta), 142.2 * np.sin(theta),
                np.sqrt(np.maximum(0.0, 116.2**2 - (142.2 * np.cos(theta))**2)),
                color=COL["buffer"], alpha=0.6, zorder=0,
            )
            for rad in (116.2, 142.2):
                ang = np.linspace(0.08, np.pi - 0.08, 180)
                ax.plot(rad * np.cos(ang), rad * np.sin(ang), color="#D97706", ls="--", lw=0.8, zorder=1)
        elif sp == "east_west":
            ax.axvspan(-7.5, 7.5, color=COL["buffer"], alpha=0.65, zorder=0)
            ax.axvline(-7.5, color="#D97706", ls="--", lw=0.8, zorder=1)
            ax.axvline(7.5, color="#D97706", ls="--", lw=0.8, zorder=1)

        pts = {"train": ([], []), "val": ([], []), "test": ([], []), "triple": ([], []), "other": ([], [])}
        for r in rows:
            mid = r["heliostat_id"]
            e, n = float(r["east_m"]), float(r["north_m"])
            role = r["split"]
            if mid in eval_test_ids and mid in triple_ids:
                pts["triple"][0].append(e); pts["triple"][1].append(n)
            elif mid in eval_test_ids:
                pts["test"][0].append(e); pts["test"][1].append(n)
            elif role == "train":
                pts["train"][0].append(e); pts["train"][1].append(n)
            elif role == "val":
                pts["val"][0].append(e); pts["val"][1].append(n)
            else:
                pts["other"][0].append(e); pts["other"][1].append(n)

        ax.scatter(*pts["other"], s=10, c="#E5E7EB", marker="x", lw=0.5, label="Buffer / Excl." if idx == 2 else None, zorder=2)
        ax.scatter(*pts["train"], s=14, c=COL["train"], alpha=0.65, edgecolors="none", label="Train" if idx == 0 else None, zorder=3)
        ax.scatter(*pts["val"], s=18, c=COL["val"], alpha=0.85, edgecolors="white", lw=0.3, label="Val (exploratory)" if idx == 0 else None, zorder=4)
        ax.scatter(*pts["test"], s=24, c=COL["test"], alpha=0.95, edgecolors="white", lw=0.35, label="Test (confirmatory)" if idx == 0 else None, zorder=5)
        if pts["triple"][0]:
            ax.scatter(*pts["triple"], s=44, c="#F59E0B", marker="*", edgecolors="#78350F", lw=0.45,
                       label="Triple-overlap Test (11)" if idx == 0 else None, zorder=6)
        ax.scatter([0], [0], s=55, c="#111827", marker="^", zorder=7, label="Solar Tower" if idx == 0 else None)

        ax.set_title(split_titles[sp], fontsize=8.2, pad=6)
        ax.set_xlabel("East (m)")
        if idx == 0:
            ax.set_ylabel("North (m)")
            add_panel_label(ax, "a", x=-0.18, y=1.06)
            ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.90, fontsize=6.4, handletextpad=0.3, borderpad=0.3)
        ax.set_xlim(-105, 175)
        ax.set_ylim(-10, 245)
        ax.grid(True)

    # Panel b: Gate B Forward Model Calibration (Exploratory: Val)
    ax_b = fig.add_subplot(gs[1, 0])
    hyps = ["H0", "H1", "H3", "H4", "H5", "H6"]
    hyp_names = ["H0\nraw", "H1\nPSF", "H3\nγ", "H4\nsoft", "H5\nBuie", "H6\nclip"]
    x = np.arange(len(hyps))
    width = 0.25
    sp_cols = ["#3B82F6", "#10B981", "#8B5CF6"]
    for i, sp in enumerate(SPLITS):
        gb = load_json(f"results/gate_b_{sp}.json")
        kls = [gb["val_summary"][h]["all"]["kl_mean"] for h in hyps]
        ax_b.bar(x + (i - 1) * width, kls, width=width, color=sp_cols[i], alpha=0.88,
                 label=["ID-Random", "Near→Far", "West→East"][i])
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(hyp_names, fontsize=7.2)
    ax_b.set_ylabel("Val unseen-angle flux KL ↓")
    add_title_and_badge(ax_b, "Forward calibration (Gate B)", "Exploratory: Val", bg="#FEF3C7", fg="#92400E")
    ax_b.set_ylim(0, 0.30)
    ax_b.grid(True, axis="y")
    ax_b.annotate("H6 cuts KL ~67%\n& matches flat-top\n(A50/A10 ≈ 0.44)",
                  xy=(5, 0.083), xytext=(2.6, 0.195),
                  arrowprops=dict(arrowstyle="->", color="#111827", lw=0.8),
                  fontsize=6.6, bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#D97706", lw=0.6))
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4)
    add_panel_label(ax_b, "b", x=-0.20, y=1.08)

    # Panel c: Low-rank PCA spectrum + empirical variogram inset (Exploratory)
    ax_c = fig.add_subplot(gs[1, 1])
    var_r = np.array(sa["pca_spectrum"]["top10_var_ratio"])
    cum_v = np.cumsum(var_r) * 100.0
    ks = np.arange(1, len(var_r) + 1)
    ax_c.bar(ks, var_r * 100.0, color="#93C5FD", edgecolor="#1D4ED8", lw=0.6)
    ax_c.plot(ks, cum_v, color=COL["pm"], marker="o", ms=3.8, lw=1.6)
    ax_c.axhline(90, color="#6B7280", ls=":", lw=0.8)
    ax_c.text(1.25, 44, "PC1: 60.6%\nbowl focus\nρ vs r = −0.55", fontsize=6.2, color="#1E3A8A",
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88))
    ax_c.text(7.0, 93.5, "7 PCs > 90%", fontsize=6.6, color="#1E3A8A", ha="center", fontweight="bold")
    ax_c.set_xticks(ks)
    ax_c.set_xlabel("PCA mode index (256-D NURBS)")
    ax_c.set_ylabel("Variance explained (%)")
    ax_c.set_ylim(0, 108)
    add_title_and_badge(ax_c, "Low-rank shape manifold", "Exploratory: Train+Val", bg="#FEF3C7", fg="#92400E")
    ax_c.grid(True, axis="y")

    ax_in = ax_c.inset_axes([0.55, 0.22, 0.43, 0.43])
    vg = sa["empirical_variogram"]
    dists = [v["dist_mean_m"] for v in vg[:6]]
    ratios = [v["ratio_to_sill"] for v in vg[:6]]
    ax_in.plot(dists, ratios, color=COL["map_real"], marker="s", ms=3.0, lw=1.2)
    ax_in.axvline(15.0, color="#D97706", ls="--", lw=0.8)
    ax_in.axhline(1.0, color="#9CA3AF", ls=":", lw=0.6)
    ax_in.set_xlabel("Pair dist. (m)", fontsize=6.0, labelpad=1)
    ax_in.set_ylabel("γ / sill", fontsize=6.0, labelpad=1)
    ax_in.tick_params(labelsize=5.8)
    ax_in.set_title("Variogram (15 m)", fontsize=6.3, pad=2)
    ax_in.set_ylim(0.66, 1.24)
    add_panel_label(ax_c, "c", x=-0.20, y=1.08)

    # Panel d: Zero-image Prior-Mean baseline vs Ideal on Held-out Test
    ax_d = fig.add_subplot(gs[1, 2])
    pos = np.arange(3)
    for idx, sp in enumerate(SPLITS):
        b0 = load_json(f"results/test/baselines_{sp}_H6_test.json")
        mids = p1["splits"][sp]["mirror_ids"]
        id_vals = np.array([b0["balanced"]["ideal"]["per_mirror"][m]["normal_rmse_mrad"] for m in mids])
        pm_vals = np.array([b0["balanced"]["prior_mean"]["per_mirror"][m]["normal_rmse_mrad"] for m in mids])
        for iv, pv in zip(id_vals, pm_vals):
            ax_d.plot([idx - 0.16, idx + 0.16], [iv, pv], color="#CBD5E1", lw=0.55, alpha=0.75, zorder=1)
        ax_d.scatter(np.full_like(id_vals, idx - 0.16), id_vals, s=11, c=COL["ideal"], alpha=0.50, zorder=2)
        ax_d.scatter(np.full_like(pm_vals, idx + 0.16), pm_vals, s=11, c=COL["pm"], alpha=0.55, zorder=2)
        ax_d.scatter([idx - 0.16], [id_vals.mean()], s=48, c=COL["ideal"], edgecolors="white", lw=0.8, zorder=5,
                     label="Ideal flat (K=0)" if idx == 0 else None)
        ax_d.scatter([idx + 0.16], [pm_vals.mean()], s=48, c=COL["pm"], edgecolors="white", lw=0.8, zorder=5,
                     label="Prior-Mean (K=0)" if idx == 0 else None)
        ax_d.text(idx - 0.20, id_vals.mean() + 0.19, f"{id_vals.mean():.2f}", ha="center", fontsize=6.7, color="#374151", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
        ax_d.text(idx + 0.22, pm_vals.mean() - 0.24, f"{pm_vals.mean():.2f}", ha="center", fontsize=6.7, color=COL["pm"], fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

    ax_d.set_xticks(pos)
    ax_d.set_xticklabels([SPLIT_LABELS[s] for s in SPLITS], fontsize=7.4)
    ax_d.set_ylabel("3D normal RMSE (mrad) ↓")
    ax_d.set_ylim(0.22, 2.52)
    add_title_and_badge(ax_d, "Zero-image Prior-Mean", "Test Confirmatory", bg="#CCFBF1", fg="#115E59")
    ax_d.grid(True, axis="y")
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.5)
    add_panel_label(ax_d, "d", x=-0.20, y=1.08)

    save_fig(fig, "fig1_architecture")


# ==============================================================================
# FIGURE 2: Rendering–Geometry Decoupling in Prior-Free Inversion (EP-1)
# ==============================================================================
def make_fig2():
    pil = load_json("results/test/open9_pillars_verdict.json")
    p1 = load_json("results/test/open9_p1_verdict.json")

    fig = plt.figure(figsize=(12.0, 8.3))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1.0], height_ratios=[1.02, 1.0], wspace=0.28, hspace=0.42)

    # Panel a: 2D vs 3D Paradox Scatter
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axvspan(0, 0.56, ymin=0, ymax=0.645, color="#FEE2E2", alpha=0.34, zorder=0)
    ax_a.axhline(0, color="#374151", ls="--", lw=0.8, zorder=1)
    ax_a.axvline(0, color="#374151", ls="--", lw=0.8, zorder=1)

    for sp in SPLITS:
        mk = SPLIT_MARKERS[sp]
        mids = p1["splits"][sp]["mirror_ids"]
        b0 = load_json(f"results/test/baselines_{sp}_H0_test.json")["balanced"]
        b6 = load_json(f"results/test/baselines_{sp}_H6_test.json")["balanced"]
        e1_a1 = load_json(f"results/test/e1/e1_a1_tuned_{sp}_K10_test.json")["per_mirror"]
        e1_a2 = load_json(f"results/test/e1/e1_a2_tuned_{sp}_K10_test.json")["per_mirror"]
        ep2 = load_json(f"results/test/ep2_4b_{sp}_test.json")["by_k"]["10"]["map"]["per_mirror"]

        dx_a1 = [b0["defl_ref"]["per_mirror"][m]["kl"] - e1_a1[m]["kl"] for m in mids]
        dy_a1 = [b0["prior_mean"]["per_mirror"][m]["normal_rmse_mrad"] - e1_a1[m]["normal_rmse_mrad"] for m in mids]
        dx_a2 = [b6["defl_ref"]["per_mirror"][m]["kl"] - e1_a2[m]["kl"] for m in mids]
        dy_a2 = [b6["prior_mean"]["per_mirror"][m]["normal_rmse_mrad"] - e1_a2[m]["normal_rmse_mrad"] for m in mids]
        dx_4b = [b6["defl_ref"]["per_mirror"][m]["kl"] - ep2[m]["kl"] for m in mids]
        dy_4b = [b6["prior_mean"]["per_mirror"][m]["normal_rmse_mrad"] - ep2[m]["normal_rmse_mrad"] for m in mids]

        lbl_a1 = "Prior-free H0 (a1_tuned)" if sp == "id_random" else None
        lbl_a2 = "Prior-free H6 (a2_tuned)" if sp == "id_random" else None
        lbl_4b = "PCA-MAP H6 (#4b)" if sp == "id_random" else None
        ax_a.scatter(dx_a1, dy_a1, s=20, c=COL["e1_a1"], marker=mk, alpha=0.68, edgecolors="white", lw=0.3, label=lbl_a1, zorder=3)
        ax_a.scatter(dx_a2, dy_a2, s=20, c=COL["e1_a2"], marker=mk, alpha=0.68, edgecolors="white", lw=0.3, label=lbl_a2, zorder=3)
        ax_a.scatter(dx_4b, dy_4b, s=22, c=COL["map_real"], marker=mk, alpha=0.78, edgecolors="white", lw=0.35, label=lbl_4b, zorder=4)

    ax_a.text(0.35, -1.43, "Flux-Fit Paradox Zone\nBeats DeflRef on unseen 2D flux\n(H0: 149/149, H6: 140/149)\nyet degrades 3D vs Prior-Mean",
              fontsize=6.8, color="#991B1B", ha="center", va="bottom",
              bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#FCA5A5", alpha=0.93))
    ax_a.set_xlim(-0.07, 0.56)
    ax_a.set_ylim(-1.55, 0.85)
    ax_a.set_xlabel(r"Unseen flux gain vs DeflRef ($\mathrm{KL}_{\mathrm{DeflRef}} - \mathrm{KL}_{\mathrm{method}}$)  → better 2D")
    ax_a.set_ylabel("3D gain vs Prior-Mean (mrad) ↑")
    add_title_and_badge(ax_a, "Rendering–geometry decoupling (149 evals)", "Test Confirmatory: 93 mirrors", bg="#CCFBF1", fg="#115E59")
    ax_a.grid(True)
    h_col, _ = ax_a.get_legend_handles_labels()
    mk_handles = [plt.Line2D([0], [0], marker=SPLIT_MARKERS[s], color="none", markerfacecolor="#475569", markersize=5.2, label=SPLIT_SHORT[s]) for s in SPLITS]
    ax_a.legend(handles=h_col + mk_handles, loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.93, fontsize=6.2, columnspacing=0.6)
    add_panel_label(ax_a, "a", x=-0.14, y=1.08)

    # Panel b: 3D RMSE across splits & methods
    ax_b = fig.add_subplot(gs[0, 1])
    methods = [
        ("Prior-Mean", COL["pm"]),
        ("Ideal flat", COL["ideal"]),
        ("Prior-free H0 (tuned)", COL["e1_a1"]),
        ("Prior-free H0 (default)", COL["e1_a1_def"]),
        ("Prior-free H6 (tuned)", COL["e1_a2"]),
    ]
    x = np.arange(3)
    w = 0.155
    for mi, (mname, col) in enumerate(methods):
        means, iqrs_lo, iqrs_hi = [], [], []
        for sp in SPLITS:
            mids = p1["splits"][sp]["mirror_ids"]
            b0 = load_json(f"results/test/baselines_{sp}_H0_test.json")["balanced"]
            if mname == "Prior-Mean":
                vals = [b0["prior_mean"]["per_mirror"][m]["normal_rmse_mrad"] for m in mids]
            elif mname == "Ideal flat":
                vals = [b0["ideal"]["per_mirror"][m]["normal_rmse_mrad"] for m in mids]
            elif "H0 (tuned)" in mname:
                e1 = load_json(f"results/test/e1/e1_a1_tuned_{sp}_K10_test.json")["per_mirror"]
                vals = [e1[m]["normal_rmse_mrad"] for m in mids]
            elif "default" in mname:
                e1 = load_json(f"results/test/e1/e1_a1_default_{sp}_K10_test.json")["per_mirror"]
                vals = [e1[m]["normal_rmse_mrad"] for m in mids]
            else:
                e1 = load_json(f"results/test/e1/e1_a2_tuned_{sp}_K10_test.json")["per_mirror"]
                vals = [e1[m]["normal_rmse_mrad"] for m in mids]
            arr = np.array(vals)
            means.append(arr.mean())
            iqrs_lo.append(max(0.0, arr.mean() - np.percentile(arr, 25)))
            iqrs_hi.append(max(0.0, np.percentile(arr, 75) - arr.mean()))
        xpos = x + (mi - 2) * w
        ax_b.bar(xpos, means, width=w * 0.88, color=col, alpha=0.88, label=mname)
        ax_b.errorbar(xpos, means, yerr=[iqrs_lo, iqrs_hi], fmt="none", ecolor="#111827", elinewidth=0.7, capsize=1.8)
        if mi >= 2:
            for xi, mv, hi in zip(xpos, means, iqrs_hi):
                ax_b.text(xi, mv + hi + 0.04, "B", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#991B1B")

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([SPLIT_LABELS[s] for s in SPLITS], fontsize=7.6)
    ax_b.set_ylabel("3D normal RMSE (mrad) ↓  [mean ± IQR]")
    ax_b.set_ylim(0, 2.72)
    add_title_and_badge(ax_b, "All prior-free variants below PM & Ideal", "Test Confirmatory", bg="#CCFBF1", fg="#115E59")
    ax_b.grid(True, axis="y")
    ax_b.text(0.02, 0.96, "27/27 variant×metric = B\n(R8 & R10: 0 flips;\n6-5 Ideal-floor flag)",
              transform=ax_b.transAxes, va="top", ha="left", fontsize=6.4,
              bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#FDBA74", lw=0.6))
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.1)
    add_panel_label(ax_b, "b", x=-0.15, y=1.08)

    # Panel c: Same-forward-model Unseen Flux KL
    ax_c = fig.add_subplot(gs[1, 0])
    grp_x = np.arange(6)
    vals_defl, vals_meth, cols_m, win_txt, xlabels = [], [], [], [], []
    for sp in SPLITS:
        s_short = {"id_random": "ID", "near_far": "NF", "east_west": "EW"}[sp]
        for var, htag, col in [("a1_tuned", "H0", COL["e1_a1"]), ("a2_tuned", "H6", COL["e1_a2"])]:
            fl = pil["EP1"]["by_variant"][var]["descriptive_flux_same_model"][sp]
            ks3 = pil["EP1"]["by_variant"][var]["key_secondary_3_flux_paradox_kl_lt_defl_ref"]["splits"][sp]
            vals_defl.append(fl["kl_defl_ref_mean"])
            vals_meth.append(fl["kl_method_mean"])
            cols_m.append(col)
            win_txt.append(f"{ks3['n_a_lt_b']}/{ks3['n']}")
            xlabels.append(f"{s_short}\n({htag})")
    ax_c.bar(grp_x - 0.18, vals_defl, width=0.34, color=COL["truth"], alpha=0.82, label="DeflRef truth (same forward model)")
    ax_c.bar(grp_x + 0.18, vals_meth, width=0.34, color=cols_m, alpha=0.88, label="Prior-free (red: H0, amber: H6)")
    for i, (vd, vm, wt) in enumerate(zip(vals_defl, vals_meth, win_txt)):
        ax_c.text(i, max(vd, vm) + 0.007, f"{wt}\nwin", ha="center", va="bottom", fontsize=6.5, color="#111827", fontweight="bold")
    ax_c.set_xticks(grp_x)
    ax_c.set_xticklabels(xlabels, fontsize=7.5)
    ax_c.set_ylabel("Unseen-angle flux KL ↓")
    ax_c.set_ylim(0, 0.295)
    add_title_and_badge(ax_c, "Unseen-angle 2D flux KL (R9)", "All 6 Holm p ≤ 1.8×10⁻⁷", bg="#FEE2E2", fg="#991B1B")
    ax_c.grid(True, axis="y")
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.5)
    add_panel_label(ax_c, "c", x=-0.14, y=1.08)

    # Panel d: Spatial 3D normal error map of representative Test mirror AD40
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[1, 1], wspace=0.10)
    e1_a1_id = load_json("results/test/e1/e1_a1_tuned_id_random_K10_test.json")
    e1_a2_id = load_json("results/test/e1/e1_a2_tuned_id_random_K10_test.json")
    b6_id = load_json("results/test/baselines_id_random_H6_test.json")["balanced"]
    ep2_id = load_json("results/test/ep2_4b_id_random_test.json")["by_k"]["10"]["map"]["per_mirror"]

    mids_id = e1_a1_id["mirror_ids"]
    best_m, best_score = None, 1e9
    for idx_m, mid in enumerate(mids_id):
        pm_e = b6_id["prior_mean"]["per_mirror"][mid]["normal_rmse_mrad"]
        a1_e = e1_a1_id["per_mirror"][mid]["normal_rmse_mrad"]
        a2_e = e1_a2_id["per_mirror"][mid]["normal_rmse_mrad"]
        m4_e = ep2_id[mid]["normal_rmse_mrad"]
        sc = abs(pm_e - 0.88) + abs(a1_e - 1.61) + abs(a2_e - 1.86) + abs(m4_e - 0.79)
        if sc < best_score:
            best_score = sc
            best_m = (idx_m, mid, pm_e, m4_e, a1_e, a2_e)
    _, rep_mid, pm_e, m4_e, a1_e, a2_e = best_m

    import forward_models as fm
    from artist.nurbs.surfaces import NURBSSurfaces
    from artist.nurbs.utils import create_nurbs_evaluation_grid

    cache = torch.load(ROOT / "data/clean_pool/nurbs_8x8_deg3_cache_with_test.pt", map_location="cpu", weights_only=False)
    pm_base = torch.load(ROOT / "results/surfaces/audit_baselines_id_random_deg3_cp.pt", map_location="cpu", weights_only=False)
    s_ep2 = torch.load(ROOT / "results/test/surfaces/ep2_4b_id_random_test_cp.pt", map_location="cpu", weights_only=False)
    s_a1 = torch.load(ROOT / "results/test/surfaces/e1_a1_tuned_id_random_K10_test_cp.pt", map_location="cpu", weights_only=False)
    s_a2 = torch.load(ROOT / "results/test/surfaces/e1_a2_tuned_id_random_K10_test_cp.pt", map_location="cpu", weights_only=False)

    dev = torch.device("cpu")
    deg = torch.tensor([3, 3], dtype=torch.int32)
    m_rec = cache["mirrors"][rep_mid]
    gt_cp = m_rec["fitted_cp"].unsqueeze(0)
    canting = m_rec["canting"].unsqueeze(0)
    trans = m_rec["facet_translations"].unsqueeze(0)
    pm_z_mean = pm_base.get("prior_mean_z_local")
    if pm_z_mean is None:
        with open(ROOT / "data/splits/split_id_random.csv") as f:
            tr_ids = [r["heliostat_id"] for r in csv.DictReader(f) if r["split"] == "train" and r["heliostat_id"] in cache["mirrors"] and cache["mirrors"][r["heliostat_id"]].get("qc_pass", True)]
        excl_all = set(load_json("data/clean_pool/defl_qc_exclusions_with_test.json").get("excluded_all_roles", []))
        tr_ids = [m for m in tr_ids if m not in excl_all]
        pm_z_mean = torch.stack([cache["mirrors"][m]["z_local"] for m in tr_ids]).mean(dim=0)
    pm_cp = m_rec["ideal_cp"].clone()
    pm_cp[..., 2] = pm_z_mean
    pm_cp = pm_cp.unsqueeze(0)

    map_cp = s_ep2["by_k"]["10"]["cp"][s_ep2["mirror_ids"].index(rep_mid), 0, 0].unsqueeze(0)
    a1_cp = s_a1["final_cp"][s_a1["mirror_ids"].index(rep_mid), 0].unsqueeze(0)
    a2_cp = s_a2["final_cp"][s_a2["mirror_ids"].index(rep_mid), 0].unsqueeze(0)

    eval_pts = create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS), device=dev).unsqueeze(0).unsqueeze(0).expand(1, 4, -1, -1)
    with torch.no_grad():
        _, n_gt = NURBSSurfaces(deg, gt_cp, device=dev).calculate_surface_points_and_normals(eval_pts, canting=canting, facet_translations=trans, device=dev)

    def facet_err_grid(cp_rec):
        with torch.no_grad():
            _, n_r = NURBSSurfaces(deg, cp_rec, device=dev).calculate_surface_points_and_normals(eval_pts, canting=canting, facet_translations=trans, device=dev)
        ang = fm.angular_error_mrad(n_r[0, :, :, :3], n_gt[0, :, :, :3]).numpy().reshape(4, 50, 50)
        gap = 3
        canvas = np.full((100 + gap, 100 + gap), np.nan)
        canvas[:50, :50] = ang[0]; canvas[:50, 50 + gap:] = ang[1]
        canvas[50 + gap:, :50] = ang[2]; canvas[50 + gap:, 50 + gap:] = ang[3]
        return canvas

    surf_panels = [
        (f"Prior-Mean\n{pm_e:.2f} mrad", facet_err_grid(pm_cp)),
        (f"PCA-MAP\n{m4_e:.2f} mrad", facet_err_grid(map_cp)),
        (f"Prior-free H0\n{a1_e:.2f} mrad", facet_err_grid(a1_cp)),
        (f"Prior-free H6\n{a2_e:.2f} mrad", facet_err_grid(a2_cp)),
    ]
    im = None
    for si, (stitle, grid_img) in enumerate(surf_panels):
        ax_s = fig.add_subplot(gs_d[0, si])
        im = ax_s.imshow(grid_img, cmap="inferno", vmin=0.0, vmax=3.5, origin="lower", interpolation="nearest")
        ax_s.set_xticks([]); ax_s.set_yticks([])
        for spn in ax_s.spines.values():
            spn.set_visible(False)
        ax_s.set_title(stitle, fontsize=7.2, pad=4)
        if si == 0:
            add_panel_label(ax_s, "d", x=-0.42, y=1.32)
    cax = fig.add_axes([0.542, 0.135, 0.358, 0.017])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(f"3D surface normal error on Test mirror {rep_mid} (mrad)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7.0)

    save_fig(fig, "fig2_rendering_geometry_decoupling")


# ==============================================================================
# FIGURE 3: Modal Identifiability Boundary (EP-2 + R8 + S-6)
# ==============================================================================
def make_fig3():
    pil = load_json("results/test/open9_pillars_verdict.json")
    p1 = load_json("results/test/open9_p1_verdict.json")
    kv_val = load_json("results/kcurve_verdict_H6_deg3_map300.json")

    fig = plt.figure(figsize=(12.0, 7.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.04, 1.16], height_ratios=[1.02, 1.0], wspace=0.28, hspace=0.44)

    # Panel a: K=0..10 curves (Test solid vs Val dotted)
    ax_a = fig.add_subplot(gs[0, 0])
    ks = [0, 1, 2, 5, 10]
    sp_styles = {
        "id_random": ("#1D4ED8", "o", "ID-Random (n=37, C)"),
        "near_far": ("#0F766E", "^", "Near→Far (n=45, A; p_Holm=0.011)"),
        "east_west": ("#7C3AED", "s", "West→East (n=67, C)"),
    }
    ax_a.axhline(0.05, color="#DC2626", ls="--", lw=1.0, label=r"Practical margin $\Delta_{\min} = 0.05$ mrad")
    ax_a.axhline(0.0, color="#6B7280", ls=":", lw=0.7)
    for sp in SPLITS:
        c, mk, lbl = sp_styles[sp]
        curve = pil["EP2"]["splits"][sp]["curve"]
        y_test = [curve[str(k)]["mean_gain_mrad"] for k in ks]
        ax_a.plot(ks, y_test, color=c, marker=mk, ms=4.8, lw=1.8, label=lbl)
        vcurve = kv_val["splits"][sp]["curve"]
        y_val = [vcurve[str(k)]["map_gain_mean"] for k in ks]
        ax_a.plot(ks, y_val, color=c, ls=":", lw=1.25, alpha=0.70)
    ax_a.text(9.85, 0.005, "Dotted = Val exploratory (all C)\nTest Page p ≤ 3.0×10⁻⁵", fontsize=6.5, color="#475569", ha="right",
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax_a.set_xticks(ks)
    ax_a.set_xlabel("Number of real flux photos (K)")
    ax_a.set_ylabel("Mean 3D gain vs Prior-Mean (mrad) ↑")
    ax_a.set_ylim(-0.008, 0.138)
    add_title_and_badge(ax_a, "PCA-MAP real-photo K-curve (EP-2)", "Test Confirmatory", bg="#CCFBF1", fg="#115E59")
    ax_a.grid(True)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.3)
    add_panel_label(ax_a, "a", x=-0.15, y=1.08)

    # Panel b: Signature 3-tier Modal Staircase (Raw -> R8 Detilt -> S-6 Defocus)
    ax_b = fig.add_subplot(gs[0, 1])
    x = np.arange(3)
    w = 0.24
    tiers = [
        ("Raw 3D (all modes)", "#0F766E"),
        ("R8 Detilt (no tilt)", "#0284C7"),
        ("S-6 Defocus (no tilt/focus)", "#64748B"),
    ]
    raw_means, raw_v, r8_means, r8_v, s6_means, s6_v = [], [], [], [], [], []
    for sp in SPLITS:
        pk = pil["EP2"]["splits"][sp]["primary_k10"]
        r8 = pil["EP2"]["splits"][sp]["sensitivity_r8_detilt"]
        s6 = p1["splits"][sp]["S6_defocus_3d"]["EP2_defocus"]
        raw_means.append(pk["mean_gain"]); raw_v.append(pk["verdict"])
        r8_means.append(r8["mean_gain"]); r8_v.append(r8["verdict"])
        s6_means.append(s6["mean_gain"]); s6_v.append(s6["verdict"])

    ax_b.axhline(0.05, color="#DC2626", ls="--", lw=1.1, zorder=4, label=r"$\Delta_{\min} = 0.05$ mrad")
    ax_b.axhline(0.0, color="#374151", lw=0.7, zorder=1)
    for ti, (vals, verts, (tname, tcol)) in enumerate([
        (raw_means, raw_v, tiers[0]),
        (r8_means, r8_v, tiers[1]),
        (s6_means, s6_v, tiers[2]),
    ]):
        xpos = x + (ti - 1) * w
        ax_b.bar(xpos, vals, width=w * 0.86, color=tcol, alpha=0.90, label=tname, zorder=3)
        for xi, v, vd in zip(xpos, vals, verts):
            yoff = v + 0.004 if v >= 0 else v - 0.005
            vcol = "#15803D" if vd == "A" else ("#B91C1C" if vd == "B" else "#334155")
            ax_b.text(xi, yoff, f"{v:+.3f}\n({vd})", ha="center", va="bottom" if v >= 0 else "top",
                      fontsize=6.4, fontweight="bold", color=vcol)

    ax_b.annotate("~70% of Near→Far gain is low-order\ntilt + focus; high-order = all B",
                  xy=(1.24, 0.036), xytext=(1.55, 0.088),
                  arrowprops=dict(arrowstyle="->", color="#111827", lw=0.8),
                  fontsize=6.5, bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#D97706", lw=0.6))
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([SPLIT_LABELS[s] for s in SPLITS], fontsize=7.8)
    ax_b.set_ylabel("K=10 mean 3D gain vs PM (mrad)")
    ax_b.set_ylim(-0.035, 0.168)
    add_title_and_badge(ax_b, "Modal decomposition: low- vs high-order", "EP-2 Confirmatory + S-6", bg="#CCFBF1", fg="#115E59")
    ax_b.grid(True, axis="y")
    ax_b.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.93, fontsize=6.0, columnspacing=0.6)
    add_panel_label(ax_b, "b", x=-0.12, y=1.08)

    # Panel c: Distance r_m vs Raw & S-6 Defocus Gain across 3 splits
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, :], wspace=0.20)
    r_lookup = {}
    for sp in SPLITS:
        with open(ROOT / f"data/splits/split_{sp}.csv") as f:
            for r in csv.DictReader(f):
                r_lookup[r["heliostat_id"]] = float(r["r_m"])

    for idx, sp in enumerate(SPLITS):
        ax = fig.add_subplot(gs_bot[0, idx])
        pm_dict = p1["splits"][sp]["mandatory_reporting"]["per_mirror"]
        rs = np.array([r_lookup[m] for m in pm_dict])
        g_raw = np.array([v["gain_mrad"] for v in pm_dict.values()])
        g_def = np.array([v["gain_defocus_mrad"] for v in pm_dict.values()])
        is_off = np.array([v["campaign"] == "2022-03-03" for v in pm_dict.values()])

        ax.axhline(0.05, color="#DC2626", ls="--", lw=0.8, alpha=0.8)
        ax.axhline(0.0, color="#6B7280", ls=":", lw=0.7)
        for r_i, gr, gd in zip(rs, g_raw, g_def):
            ax.plot([r_i, r_i], [gd, gr], color="#CBD5E1", lw=0.55, alpha=0.7, zorder=1)
        ax.scatter(rs[~is_off], g_raw[~is_off], s=20, c=COL["non_offset"], marker="o", alpha=0.85, edgecolors="white", lw=0.3,
                   label="Raw gain (non-offset)" if idx == 0 else None, zorder=3)
        ax.scatter(rs[is_off], g_raw[is_off], s=22, c=COL["offset"], marker="D", alpha=0.85, edgecolors="white", lw=0.3,
                   label="Raw gain (2022-03-03 offset)" if idx == 0 else None, zorder=3)
        ax.scatter(rs, g_def, s=14, c="#475569", marker="x", lw=0.8, alpha=0.75,
                   label="S-6 Defocus gain" if idx == 0 else None, zorder=4)

        ax.set_title(SPLIT_SHORT[sp], fontsize=8.3, pad=5)
        ax.set_xlabel("Distance to tower r (m)")
        if idx == 0:
            ax.set_ylabel("Per-mirror 3D gain (mrad)")
            add_panel_label(ax, "c", x=-0.18, y=1.08)
            ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.1, handletextpad=0.3)
        ax.set_ylim(-0.38, 0.68)
        ax.grid(True)

    save_fig(fig, "fig3_modal_identifiability_boundary")


# ==============================================================================
# FIGURE 4: Bottleneck Attribution (EP-3 Synthetic, P-1 rho, S-6 Near->Far, Campaigns)
# ==============================================================================
def make_fig4():
    pil = load_json("results/test/open9_pillars_verdict.json")
    p1 = load_json("results/test/open9_p1_verdict.json")
    prep = load_json("results/test/open9_test_prep_audit.json")

    fig = plt.figure(figsize=(12.2, 8.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.45)

    # Panel a: EP-3 Mismatch-free Synthetic vs Real Photo K-curves
    ax_a = fig.add_subplot(gs[0, 0])
    ks = [0, 1, 2, 5, 10]
    sp_cols = {"id_random": "#1D4ED8", "near_far": "#0F766E", "east_west": "#7C3AED"}
    ax_a.axhline(0.05, color="#DC2626", ls="--", lw=0.9, label=r"$\Delta_{\min} = 0.05$ mrad")
    for sp in SPLITS:
        c = sp_cols[sp]
        mk = SPLIT_MARKERS[sp]
        ys = [pil["EP3"]["splits"][sp]["curve"][str(k)]["mean_gain_mrad"] for k in ks]
        yr = [pil["EP2"]["splits"][sp]["curve"][str(k)]["mean_gain_mrad"] for k in ks]
        ax_a.plot(ks, ys, color=c, marker=mk, ms=4.8, lw=1.9, label=f"Synth {SPLIT_SHORT[sp]} (A)")
        ax_a.plot(ks, yr, color=c, marker=mk, ms=3.8, lw=1.1, ls="--", alpha=0.65)
        ax_a.fill_between(ks, yr, ys, color=c, alpha=0.07)
    ax_a.text(0.35, 0.275, "Real–synth gap at K=10:\n+0.098 / +0.121 / +0.155 mrad\nCRN not-reached: 0/149; R8: all A",
              va="top", ha="left", fontsize=6.5,
              bbox=dict(boxstyle="round,pad=0.24", fc="#F0FDF4", ec="#16A34A", lw=0.6))
    ax_a.set_xticks(ks)
    ax_a.set_xlabel("Number of flux photos (K)")
    ax_a.set_ylabel("Mean 3D gain vs Prior-Mean (mrad) ↑")
    ax_a.set_ylim(0.0, 0.290)
    add_title_and_badge(ax_a, "Synthetic control (EP-3) vs real (EP-2)", "Test Confirmatory: EP-3 All A", bg="#DCFCE7", fg="#166534")
    ax_a.grid(True)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.2)
    add_panel_label(ax_a, "a", x=-0.14, y=1.08)

    # Panel b: P-1 Primary Endpoint Forest/Lollipop Plot vs Frozen Null q95(n)
    ax_b = fig.add_subplot(gs[0, 1])
    y_pos = np.arange(3)[::-1]
    for i, sp in enumerate(SPLITS):
        y = y_pos[i]
        d = p1["splits"][sp]
        rp = d["P1"]["r_p"]
        q95 = d["P1"]["q95_threshold"]
        qmed = d["P1"]["q95_null_median"]
        passed = d["P1"]["pass"]
        s4 = d["co_reported_with_P1"]["S4_neg_logM_r_p"]
        s5 = d["co_reported_with_P1"]["S5_non_offset_r_p"]

        ax_b.barh(y, q95 - qmed, left=qmed, height=0.32, color="#E2E8F0", edgecolor="#94A3B8", lw=0.7,
                  label="Shared-truth null [med, q95]" if i == 0 else None, zorder=1)
        ax_b.plot([q95, q95], [y - 0.22, y + 0.22], color="#475569", lw=1.6, zorder=2)
        pcol = "#0F766E" if passed else "#DC2626"
        ax_b.scatter([rp], [y], s=66, c=pcol, edgecolors="white", lw=0.8, zorder=5,
                     label="P-1 observed r_p (PASS)" if i == 0 else ("P-1 observed r_p (FAIL)" if i == 1 else None))
        ax_b.scatter([s4], [y - 0.22], s=32, c="#2563EB", marker="s", zorder=4,
                     label="Co-reported S-4 (−log M)" if i == 0 else None)
        ax_b.scatter([s5], [y + 0.22], s=34, c="#D97706", marker="^", zorder=4,
                     label="Co-reported S-5 (non-offset)" if i == 0 else None)
        status = "PASS" if passed else "FAIL"
        ax_b.text(rp + 0.03, y, f"{rp:+.3f} ({status})\nq95={q95:.3f}", va="center", ha="left",
                  fontsize=6.6, fontweight="bold", color=pcol)

    ax_b.axvline(0.0, color="#374151", ls=":", lw=0.8)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([SPLIT_SHORT[s] for s in SPLITS], fontsize=7.8)
    ax_b.set_xlim(-0.34, 0.86)
    ax_b.set_ylim(-0.68, 2.95)
    ax_b.set_xlabel(r"Partial Spearman $r_p$ (controlling Prior-Mean 3D error)")
    add_title_and_badge(ax_b, "Primary endpoint P-1 (ρ = S/M)", "Test: NOT CONFIRMED (2/3)", bg="#FEE2E2", fg="#991B1B")
    ax_b.grid(True, axis="x")
    ax_b.text(0.02, 0.03, "Overall P-1: NOT CONFIRMED (2/3, intersection-union); retained as exploratory (§9-5.4)",
              transform=ax_b.transAxes, fontsize=6.1, fontweight="bold", color="#991B1B",
              bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.6))
    ax_b.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.93, fontsize=5.8, columnspacing=0.6, handletextpad=0.3)
    add_panel_label(ax_b, "b", x=-0.16, y=1.08)

    # Panel c: Near->Far rank-residual mechanism (Raw vs S-6 Defocus)
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.24)
    nf_pm = p1["splits"]["near_far"]["mandatory_reporting"]["per_mirror"]
    log_rho = np.array([v["log_rho_kl"] for v in nf_pm.values()])
    pm_raw = np.array([v["pm_normal_rmse_mrad"] for v in nf_pm.values()])
    g_raw = np.array([v["gain_mrad"] for v in nf_pm.values()])
    pm_def = np.array([v["pm_normal_rmse_defocus_mrad"] for v in nf_pm.values()])
    g_def = np.array([v["gain_defocus_mrad"] for v in nf_pm.values()])
    is_off = np.array([v["campaign"] == "2022-03-03" for v in nf_pm.values()])

    for sub_i, (x_arr, y_arr, z_arr, sub_t, rp_val) in enumerate([
        (log_rho, g_raw, pm_raw, "Near→Far Raw 3D", p1["splits"]["near_far"]["P1"]["r_p"]),
        (log_rho, g_def, pm_def, "Near→Far S-6 Defocus", p1["splits"]["near_far"]["S6_defocus_3d"]["P1_defocus"]["r_p"]),
    ]):
        ax = fig.add_subplot(gs_c[0, sub_i])
        rx, ry = partial_spearman_residuals(x_arr, y_arr, z_arr)
        ax.scatter(rx[~is_off], ry[~is_off], s=22, c=COL["non_offset"], alpha=0.85, edgecolors="white", lw=0.35,
                   label="Non-offset (n=29)" if sub_i == 0 else None)
        ax.scatter(rx[is_off], ry[is_off], s=24, c=COL["offset"], marker="D", alpha=0.88, edgecolors="white", lw=0.35,
                   label="2022-03-03 (n=16)" if sub_i == 0 else None)
        slope, intercept = np.polyfit(rx, ry, 1)
        xx = np.linspace(rx.min(), rx.max(), 50)
        ax.plot(xx, slope * xx + intercept, color="#111827", ls="--", lw=1.0, alpha=0.8)
        ax.set_title(f"{sub_t} (r_p = {rp_val:+.3f})", loc="left", fontsize=7.8, fontweight="bold", pad=6)
        ax.set_xlabel("Residual rank(log ρ | PMerr)", fontsize=7.3)
        if sub_i == 0:
            ax.set_ylabel("Residual rank(gain | PMerr)", fontsize=7.3)
            add_panel_label(ax, "c", x=-0.30, y=1.10)
            ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.9)
        else:
            ax.text(1.0, 1.095, "Descriptive mechanism", transform=ax.transAxes,
                    fontsize=6.2, fontweight="bold", va="bottom", ha="right", color="#92400E",
                    bbox=dict(boxstyle="round,pad=0.18", fc="#FEF3C7", ec="none"))
        ax.grid(True)

    # Panel d: PAINT Deflectometry Campaign Focal Offsets & Test S-5 Stratification
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.36, width_ratios=[1.15, 1.0])
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    camps = prep["s5_campaign_classification"]["campaigns"]
    c_names = sorted(camps.keys())
    c_res = [camps[c]["mean_resid_mrad_per_m"] for c in c_names]
    c_cols = [COL["offset"] if camps[c]["classified_offset"] else COL["non_offset"] for c in c_names]
    y_c = np.arange(len(c_names))
    ax_d1.barh(y_c, c_res, color=c_cols, alpha=0.88, height=0.62)
    ax_d1.axvline(-0.5, color="#DC2626", ls="--", lw=0.9)
    ax_d1.axvline(0.5, color="#DC2626", ls="--", lw=0.9)
    ax_d1.axvline(0.0, color="#374151", lw=0.7)
    ax_d1.set_yticks(y_c)
    ax_d1.set_yticklabels([f"{c[2:]} (n={camps[c]['n_scans']})" for c in c_names], fontsize=6.7)
    ax_d1.set_xlabel("Curvature residual (mrad/m)", fontsize=7.4)
    ax_d1.set_title("Deflectometry focal offset", loc="left", fontsize=8.0, fontweight="bold", pad=6)
    ax_d1.set_xlim(-1.25, 0.55)
    ax_d1.grid(True, axis="x")
    add_panel_label(ax_d1, "d", x=-0.34, y=1.10)

    ax_d2 = fig.add_subplot(gs_d[0, 1])
    x_s = np.arange(3)
    w_s = 0.34
    non_g = [p1["splits"][sp]["S5_campaign_strata"]["non_offset"]["mean_gain"] for sp in SPLITS]
    off_g = [p1["splits"][sp]["S5_campaign_strata"]["offset"]["mean_gain"] for sp in SPLITS]
    ax_d2.bar(x_s - w_s / 2, non_g, width=w_s, color=COL["non_offset"], alpha=0.9, label="Non-offset")
    ax_d2.bar(x_s + w_s / 2, off_g, width=w_s, color=COL["offset"], alpha=0.9, label="Offset (22-03-03)")
    ax_d2.axhline(0.05, color="#DC2626", ls="--", lw=0.8)
    ax_d2.axhline(0.0, color="#374151", lw=0.7)
    ax_d2.set_xticks(x_s)
    ax_d2.set_xticklabels(["ID", "NF", "EW"], fontsize=7.8)
    ax_d2.set_ylabel("EP-2 mean 3D gain (mrad)", fontsize=7.4)
    ax_d2.set_ylim(-0.08, 0.16)
    add_title_and_badge(ax_d2, "Test S-5 strata", "Exploratory + S-5", bg="#FEF3C7", fg="#92400E", fontsize=8.0, pad=6)
    ax_d2.grid(True, axis="y")
    ax_d2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.0)

    save_fig(fig, "fig4_bottleneck_attribution")


# ==============================================================================
# FIGURE 5: Receiver-Level Physical Consequences (EP-4 / 7a, Test Confirmatory)
# ==============================================================================
def make_fig5():
    pil = load_json("results/test/open9_pillars_verdict.json")
    raw7 = load_json("results/test/ep4_open7_test_raw.json")

    fig = plt.figure(figsize=(12.0, 7.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.12], height_ratios=[1.02, 1.0], wspace=0.28, hspace=0.44)

    # Panel a: R8 Curvature vs Tilt Decomposition of Annual Intercept Loss
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(3)
    w = 0.26
    sum_tr, sum_dt, sum_ti, tilt_counts = [], [], [], []
    for sp in SPLITS:
        r8 = pil["EP4"]["splits"][sp]["7a"]["r8_decomposition"]
        sum_tr.append(r8["sum_dl_truth"] * 100.0)
        sum_dt.append(r8["sum_dl_detilt"] * 100.0)
        sum_ti.append(r8["sum_dl_tilt"] * 100.0)
        tilt_counts.append(r8["all_mirrors"]["n_tilt_dom"])
    ax_a.bar(x - w, sum_tr, width=w, color=COL["truth"], alpha=0.88, label="Total true loss ΣΔL_int")
    ax_a.bar(x, sum_dt, width=w, color=COL["map_real"], alpha=0.90, label="Detilt residual (incl. uniform defocus)")
    ax_a.bar(x + w, sum_ti, width=w, color="#F59E0B", alpha=0.90, label="Facet rigid tilt only")
    for i in range(3):
        pct_dt = sum_dt[i] / (sum_dt[i] + sum_ti[i]) * 100.0
        ax_a.text(i, sum_dt[i] + 3.5, f"{pct_dt:.0f}%", ha="center", fontsize=6.9, fontweight="bold", color="#0F766E")
        ax_a.text(i + w, sum_ti[i] + 3.5, f"{tilt_counts[i]} tilt\ndom.", ha="center", fontsize=6.2, color="#92400E")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([SPLIT_LABELS[s] for s in SPLITS], fontsize=7.7)
    ax_a.set_ylabel("Sum of energy-weighted ΔL_int (pp)")
    ax_a.set_ylim(0, 205)
    add_title_and_badge(ax_a, "Detilt residual dominates loss", "Test Confirmatory (7a)", bg="#CCFBF1", fg="#115E59")
    ax_a.grid(True, axis="y")
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.4)
    add_panel_label(ax_a, "a", x=-0.15, y=1.08)

    # Panel b: 2D Consequence Map (ΔL_int MAE vs Peak-Flux Relative Deviation)
    ax_b = fig.add_subplot(gs[0, 1])
    truth_peaks = [pil["EP4"]["splits"][sp]["7a"]["surfaces"]["truth"]["peak_rel_diff_mean"] * 100.0 for sp in SPLITS]
    ax_b.axhspan(min(truth_peaks), max(truth_peaks), color="#E5E7EB", alpha=0.55, zorder=0, label="Truth peak range (−21% to −38%)")
    ax_b.axhline(0.0, color="#374151", ls=":", lw=0.8, zorder=1)

    method_specs = [
        ("Prior-Mean", "prior_mean", False, COL["pm"]),
        ("PCA-MAP (#4b)", "map300_k10", False, COL["map_real"]),
        ("Prior-free H0 (a1_tuned)", "a1_tuned", True, COL["e1_a1"]),
        ("Prior-free H6 (a2_tuned)", "a2_tuned", True, COL["e1_a2"]),
    ]
    for mlabel, mkey, is_e1, col in method_specs:
        xs, ys = [], []
        for sp in SPLITS:
            sd = pil["EP4"]["splits"][sp]
            if not is_e1:
                v = sd["7a"]["surfaces"][mkey]
                xs.append(v["err_vs_truth_mae"] * 100.0)
                ys.append(v["peak_rel_diff_mean"] * 100.0)
            else:
                v = sd["7a_e1_backfill"][mkey]
                xs.append(v["dl_mae_vs_truth"] * 100.0)
                ys.append(v["peak_rel_diff_mean"] * 100.0)
            ax_b.scatter([xs[-1]], [ys[-1]], s=60, c=col, marker=SPLIT_MARKERS[sp], edgecolors="white", lw=0.7,
                         label=mlabel if sp == "id_random" else None, zorder=4)
        ax_b.plot(xs, ys, color=col, lw=1.0, alpha=0.45, zorder=3)

    ax_b.annotate("H0 over-defocuses:\npeak collapse −54% to −58%", xy=(1.27, -54.3), xytext=(0.60, -49.5),
                  arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.75),
                  fontsize=6.5, color="#991B1B", bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.6))
    ax_b.annotate("H6 local spikes:\npeak flips positive\n(−0.5% to +1.8%)", xy=(0.83, 1.84), xytext=(0.57, 9.5),
                  arrowprops=dict(arrowstyle="->", color="#92400E", lw=0.75),
                  fontsize=6.3, color="#92400E", bbox=dict(boxstyle="round,pad=0.20", fc="#FFFBEB", ec="#FCD34D", lw=0.6))
    ax_b.set_xlabel("Intercept-loss prediction MAE vs truth (pp) ↓")
    ax_b.set_ylabel("Mean peak-flux deviation vs Ideal (%)")
    ax_b.set_xlim(0.55, 2.08)
    ax_b.set_ylim(-65, 26)
    add_title_and_badge(ax_b, "Receiver intercept MAE vs peak-flux bias", "Test Confirmatory (7a + E1)", bg="#CCFBF1", fg="#115E59")
    ax_b.grid(True)
    h_m, _ = ax_b.get_legend_handles_labels()
    mk_h = [plt.Line2D([0], [0], marker=SPLIT_MARKERS[s], color="none", markerfacecolor="#475569", markersize=5.0, label=SPLIT_SHORT[s]) for s in SPLITS]
    ax_b.legend(handles=h_m + mk_h, loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=5.7, columnspacing=0.5, handletextpad=0.3)
    add_panel_label(ax_b, "b", x=-0.13, y=1.08)

    # Panel c: Spatial field map of true ΔL_int across 93 unique Test mirrors
    ax_c = fig.add_subplot(gs[1, 0])
    uniq = {}
    for sp in SPLITS:
        pm = raw7["splits"][sp]["receiver_7a"]["by_scale"]["1.00"]["per_mirror"]
        for mid, v in pm.items():
            if mid not in uniq:
                uniq[mid] = v
    es = np.array([v["east_m"] for v in uniq.values()])
    ns = np.array([v["north_m"] for v in uniq.values()])
    dls = np.array([v["dl_truth_w"] * 100.0 for v in uniq.values()])
    sc = ax_c.scatter(es, ns, c=dls, s=22 + dls * 8.5, cmap="magma_r", vmin=0, vmax=10.0, edgecolors="#111827", lw=0.35, zorder=3)
    ax_c.scatter([0], [0], s=65, c="#111827", marker="^", zorder=5)
    top3 = sorted(uniq.items(), key=lambda kv: kv[1]["dl_truth_w"], reverse=True)[:3]
    offsets = [(92, 118), (68, 222), (8, 125)]
    for (mid, v), (tx, ty) in zip(top3, offsets):
        ax_c.annotate(f"{mid} ({v['dl_truth_w']*100:.1f}%)", xy=(v["east_m"], v["north_m"]),
                      xytext=(tx, ty), fontsize=6.4, color="#7F1D1D", fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#FCA5A5", alpha=0.92),
                      arrowprops=dict(arrowstyle="->", color="#7F1D1D", lw=0.65))
    cb = plt.colorbar(sc, ax=ax_c, pad=0.02, fraction=0.046)
    cb.set_label("True ΔL_int (%)", fontsize=7.4)
    cb.ax.tick_params(labelsize=6.8)
    ax_c.set_xlabel("East (m)")
    ax_c.set_ylabel("North (m)")
    ax_c.set_xlim(-58, 175)
    ax_c.set_ylim(-10, 245)
    add_title_and_badge(ax_c, "Spatial loss map (93 unique Test mirrors)", None)
    ax_c.grid(True)
    add_panel_label(ax_c, "c", x=-0.15, y=1.08)

    # Panel d: Per-mirror predicted vs true peak-flux deviation on East-West Test (n=67)
    ax_d = fig.add_subplot(gs[1, 1])
    ew_pm = raw7["splits"]["east_west"]["receiver_7a"]["by_scale"]["1.00"]["per_mirror"]
    pk_tr = np.array([v["peak_rel_diff_truth_w"] * 100.0 for v in ew_pm.values()])
    pk_4b = np.array([v["peak_rel_diff_map300_k10_w"] * 100.0 for v in ew_pm.values()])
    pk_a1 = np.array([v["peak_rel_diff_e1_a1_tuned_w"] * 100.0 for v in ew_pm.values()])
    pk_a2 = np.array([v["peak_rel_diff_e1_a2_tuned_w"] * 100.0 for v in ew_pm.values()])

    lim = [-78, 52]
    ax_d.plot(lim, lim, color="#111827", ls="--", lw=0.9, label="1:1 exact prediction")
    ax_d.axhline(0, color="#9CA3AF", ls=":", lw=0.6)
    ax_d.scatter(pk_tr, pk_4b, s=18, c=COL["map_real"], alpha=0.80, edgecolors="white", lw=0.3, label="PCA-MAP (#4b)")
    ax_d.scatter(pk_tr, pk_a1, s=18, c=COL["e1_a1"], marker="^", alpha=0.72, edgecolors="white", lw=0.3, label="Prior-free H0 (a1_tuned)")
    ax_d.scatter(pk_tr, pk_a2, s=18, c=COL["e1_a2"], marker="s", alpha=0.72, edgecolors="white", lw=0.3, label="Prior-free H6 (a2_tuned)")
    ax_d.set_xlim(-62, 6)
    ax_d.set_ylim(-74, 49)
    ax_d.set_xlabel("True receiver peak-flux deviation vs Ideal (%)")
    ax_d.set_ylabel("Predicted peak-flux deviation (%)")
    add_title_and_badge(ax_d, "Per-mirror peak-flux fidelity (West→East)", "Test Confirmatory (n=67)", bg="#CCFBF1", fg="#115E59")
    ax_d.grid(True)
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.4)
    add_panel_label(ax_d, "d", x=-0.13, y=1.08)

    save_fig(fig, "fig5_receiver_consequences")


# ==============================================================================
# FIGURE 6: Maintenance Screening & Operational Prescription (EP-4 / 7b)
# ==============================================================================
def make_fig6():
    pil = load_json("results/test/open9_pillars_verdict.json")

    fig = plt.figure(figsize=(12.2, 7.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.02, 1.0], width_ratios=[1.18, 1.04], wspace=0.28, hspace=0.44)

    # Panel a: CLR@10%, 20%, 30% across the 3 Test splits
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0, :], wspace=0.20)
    budgets = [10, 20, 30]
    for idx, sp in enumerate(SPLITS):
        ax = fig.add_subplot(gs_a[0, idx])
        sec = pil["EP4"]["splits"][sp]["7b"]["secondary"]["budgets_clr10_20_30"]
        bs = sec["by_score"]
        rand = sec["random_expected"]
        y_g = [bs["G_zero_photo"][f"clr{b}"] for b in budgets]
        y_s = [bs["S_primary"][f"clr{b}"] for b in budgets]
        y_r = [bs["r_m_distance"][f"clr{b}"] for b in budgets]
        y_rnd = [rand[f"clr{b}"] for b in budgets]

        ax.axhline(1.0, color="#111827", ls=":", lw=0.9, label="Oracle ceiling (1.0)" if idx == 0 else None)
        ax.plot(budgets, y_g, color=COL["pm"], marker="o", ms=5.8, lw=2.2, label="Zero-photo geometry G" if idx == 0 else None)
        ax.plot(budgets, y_s, color=COL["photo_s"], marker="x", ms=6.2, lw=1.4, ls="--", label="Photo-augmented S (D=0)" if idx == 0 else None)
        ax.plot(budgets, y_r, color=COL["rm"], marker="^", ms=4.8, lw=1.5, ls="-.", label="Tower distance r_m" if idx == 0 else None)
        ax.plot(budgets, y_rnd, color="#9CA3AF", marker="d", ms=3.8, lw=1.1, ls=":", label="Random baseline" if idx == 0 else None)

        ax.annotate(f"G = S = {y_g[1]*100:.1f}%\n(D = 0.000, B)", xy=(20, y_g[1]), xytext=(16.0, y_g[1] - 0.22),
                    arrowprops=dict(arrowstyle="->", color=COL["pm"], lw=0.8),
                    fontsize=6.7, fontweight="bold", color="#1E3A8A",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#93C5FD", lw=0.6))
        ax.set_xticks(budgets)
        ax.set_xticklabels(["10%", "20%\n(primary)", "30%"], fontsize=7.5)
        ax.set_ylim(0.20, 1.07)
        if idx == 2:
            add_title_and_badge(ax, SPLIT_SHORT[sp], "Test Confirmatory: 7b All B", bg="#CCFBF1", fg="#115E59", fontsize=8.6, pad=6)
        else:
            ax.set_title(SPLIT_SHORT[sp], loc="left", fontsize=8.6, fontweight="bold", pad=6)
        ax.set_xlabel("Maintenance budget (% mirrors)")
        if idx == 0:
            ax.set_ylabel("Captured Loss Ratio (CLR) ↑")
            add_panel_label(ax, "a", x=-0.18, y=1.08)
            ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.2)
        ax.grid(True)

    # Panel b: CLR@20% of S, G and r_m across the primary analysis and all sensitivities.
    # Plots captured-loss levels (not D): S and G coincide in every cell while the level moves.
    def clr_triplet(sp, key):
        b7 = pil["EP4"]["splits"][sp]["7b"]
        sec = b7["secondary"]
        sens = sec["sensitivities"]
        if key == "primary":
            o = b7["primary"]["bca_S_vs_G"]
            return o["clr_score"], o["clr_baseline"], sec["S_vs_r_m_clr20"]["clr_baseline"]
        if key in ("0.75", "1.25"):
            o = sens["aperture_scale"][key]
            return o["clr20_S_frozen"], o["clr20_G_frozen_x100"], o["clr20_r_m"]
        if key == "unw":
            o = sens["unweighted_solar_grid"]
            return o["clr20_S_frozen"], o["clr20_G_frozen_weighted"], o["clr20_r_m"]
        if key == "r10":
            o = sens["r10_raw_deflectometry"]
            return o["clr20_S"], o["clr20_G"], o["clr20_r_m"]
        if key in ("buie_csr002", "buie_csr005"):
            o = sens["buie_sunshape"][key]
            return o["clr20_S_frozen"], o["clr20_G_frozen"], None  # r_m not archived for Buie
        o = sec["peak_flux_loss"]["abs_rel_diff_w"]
        return o["clr20_S"], o["clr20_G"], o["clr20_r_m"]

    rows_spec = [
        ("Primary (annual loss)", "primary"),
        ("Aperture ×0.75", "0.75"),
        ("Aperture ×1.25", "1.25"),
        ("Unweighted solar grid", "unw"),
        ("R10 raw deflectometry", "r10"),
        ("Buie CSR = 0.02", "buie_csr002"),
        ("Buie CSR = 0.05", "buie_csr005"),
        ("Peak-flux loss", "peak"),
    ]
    nrow = len(rows_spec)
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, 0], wspace=0.10)
    axes_b = []
    for j, sp in enumerate(SPLITS):
        ax = fig.add_subplot(gs_b[0, j])
        axes_b.append(ax)
        for i, (_, key) in enumerate(rows_spec):
            y = nrow - 1 - i
            s_v, g_v, r_v = clr_triplet(sp, key)
            if r_v is not None:
                ax.plot([r_v, g_v], [y, y], color="#D1D5DB", lw=1.0, zorder=1)
                ax.scatter(r_v, y, marker="D", s=14, c="#9CA3AF", zorder=2,
                           label=r"Tower distance $r_m$" if i == 0 and j == 0 else None)
            ax.scatter(g_v, y, s=22, c="#0F766E", zorder=3,
                       label="Zero-image geometry G" if i == 0 and j == 0 else None)
            ax.scatter(s_v, y, s=62, facecolors="none", edgecolors="#B91C1C", lw=1.1, zorder=4,
                       label="Photo-augmented S (K = 10)" if i == 0 and j == 0 else None)
        ax.set_xlim(0.62, 1.03)
        ax.set_ylim(-0.6, nrow - 0.3)
        ax.axvline(1.0, color="#6B7280", lw=0.7, ls=":")
        ax.set_xticks([0.7, 0.8, 0.9, 1.0])
        ax.tick_params(labelsize=6.4)
        ax.grid(True, axis="x", lw=0.4, alpha=0.6)
        ax.set_title(SPLIT_SHORT[sp], fontsize=7.2, pad=3)
        ax.set_yticks(range(nrow))
        if j == 0:
            ax.set_yticklabels([r[0] for r in rows_spec][::-1], fontsize=6.6)
        else:
            ax.set_yticklabels([])
        if j == 1:
            ax.set_xlabel(r"CLR@20% (simulated receiver; dotted = oracle)", fontsize=7.0)
    axes_b[0].legend(loc="upper left", bbox_to_anchor=(-0.02, -0.22), ncol=3, frameon=False, fontsize=6.2,
                     handletextpad=0.3, columnspacing=1.0)
    axes_b[0].text(-0.02, 1.16, "S and G coincide in all 24 cells (D = 0, all B)",
                   transform=axes_b[0].transAxes, fontsize=8.2, fontweight="bold", color="#111827")
    add_panel_label(axes_b[0], "b", x=-0.95, y=1.12)

    # Panel c: Clean three-track operational & metrology prescription diagram
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.set_xlim(0, 10)
    ax_c.set_ylim(-0.3, 10.6)
    ax_c.axis("off")

    def draw_box(x0, y0, w0, h0, title, body, fc, ec, title_col):
        box = mpatches.FancyBboxPatch((x0, y0), w0, h0, boxstyle="round,pad=0.18,rounding_size=0.30",
                                      facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax_c.add_patch(box)
        ax_c.text(x0 + 0.20, y0 + h0 - 0.24, title, fontsize=7.4, fontweight="bold", color=title_col, va="top", ha="left")
        ax_c.text(x0 + 0.20, y0 + h0 - 0.90, body, fontsize=6.35, color="#1F2937", va="top", ha="left", linespacing=1.34)

    ax_c.text(0.0, 10.45, "Prescriptions for CSP O&M & Inverse-Rendering R&D",
              fontsize=8.5, fontweight="bold", color="#111827", va="top")

    draw_box(0.12, 6.55, 9.76, 3.05,
             "Track 1 · Plant O&M: Zero-Photo Screening + Deflectometry",
             "1. Rank mirrors offline via zero-photo geometry G = 1 − η_pm (captures\n"
             "   85.3%–95.3% of simulated recoverable loss at 20% budget).\n"
             "2. Focus night-time deflectometry spot-checks on top-risk off-axis /\n"
             "   far-field mirrors (detilt residual incl. uniform defocus dominates loss).",
             fc="#EFF6FF", ec="#3B82F6", title_col="#1E40AF")

    draw_box(0.12, 3.10, 9.76, 2.95,
             "Track 2 · Metrology & Benchmarking Standards",
             "• Report zero-image Prior-Mean alongside Ideal flat mirror baseline.\n"
             "• Do not use unseen-angle 2D flux fit alone as 3D shape validation.\n"
             "• Add cross-campaign focal-curvature audit to deflectometry QC\n"
             "  (~1 mrad/m shifts are invisible to single-mirror residual filters).",
             fc="#F0FDFA", ec="#0F766E", title_col="#115E59")

    draw_box(0.12, -0.05, 9.76, 2.65,
             "Track 3 · Next-Generation Photo Inversion Research",
             "• In our tests the shape prior was not the limit (PCA ceiling 0.34–0.54 mrad).\n"
             "• Prioritize upstream observation-chain & Raw→Flux (UTIS / clipping /\n"
             "  sunshape) joint modeling, or multi-distance / HDR optical targets.",
             fc="#FFFBEB", ec="#D97706", title_col="#92400E")

    add_panel_label(ax_c, "c", x=-0.04, y=1.04)

    save_fig(fig, "fig6_screening_prescription")


if __name__ == "__main__":
    print("Generating polished publication Figures 1–6 into:", OUT_DIR)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("All 6 figures regenerated cleanly.")
