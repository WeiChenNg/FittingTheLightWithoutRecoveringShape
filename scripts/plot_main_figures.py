#!/usr/bin/env python3
"""Main-text Figures 1–6 (PDF + 300 dpi PNG), drawn only from archived local results.

Derived from scripts/plot_paper_figures.py (an earlier version, kept unchanged). Plain names replace archive
codes, no data point is clipped or hidden, and Fig. 6c,d show the post hoc analysis in
results/posthoc_receiver_screening.json.

Zero Test reruns, zero new raytracing, zero cross-split pooling.
    python scripts/plot_main_figures.py [output directory]   (default: docs/figures_main/)
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "docs" / "figures_main"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))

# Global publication styling
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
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
    badge_y: float = 1.095,
):
    """Left-aligned title with non-overlapping right-aligned evidence badge above title."""
    ax.set_title(title, loc="left", fontsize=fontsize, fontweight="bold", pad=pad)
    if badge:
        ax.text(
            1.0, badge_y, badge, transform=ax.transAxes,
            fontsize=6.4, fontweight="bold", va="bottom", ha="right", color=fg,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=bg, edgecolor="none", alpha=0.95),
        )


WIDTH_MM = 180.0  # journal maximum
STRETCH = 1.14     # extra height, so that text keeps clear of data after the reduction


def fit_to_journal(fig):
    """Redraw the canvas at 180 mm width with 5-7 pt text; data and axis limits are untouched."""
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    k = (WIDTH_MM - 1.0) / 25.4 / box.width
    for t in fig.findobj(mpl.text.Text):
        size = t.get_fontsize()
        t.set_fontsize(8.0 if size >= 11 else float(np.clip(size * 0.82, 5.0, 7.0)))
    for ln in fig.findobj(mpl.lines.Line2D):
        ln.set_linewidth(ln.get_linewidth() * 0.75)
        ln.set_markersize(ln.get_markersize() * 0.75)
    for pc in fig.findobj(mpl.collections.PathCollection):
        pc.set_sizes(np.asarray(pc.get_sizes()) * 0.55)
    fig.set_size_inches(w * k, h * k * STRETCH)
    for _ in range(3):  # text does not shrink with the canvas, so settle the outer width
        fig.canvas.draw()
        bw = fig.get_tightbbox(fig.canvas.get_renderer()).width
        a, b = fig.get_size_inches()
        fig.set_size_inches(a - (bw - (WIDTH_MM - 1.0) / 25.4), b)


def save_fig(fig, stem: str):
    fit_to_journal(fig)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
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
        "id_random": "ID-Random (train 148 / val 32 / test 37)",
        "near_far": "Near→Far (26 m gap; test r > 142 m)",
        "east_west": "West→East (15 m buffer; test east)",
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
        ax.scatter(*pts["val"], s=18, c=COL["val"], alpha=0.85, edgecolors="white", lw=0.3, label="Validation" if idx == 0 else None, zorder=4)
        ax.scatter(*pts["test"], s=24, c=COL["test"], alpha=0.95, edgecolors="white", lw=0.35, label="Test" if idx == 0 else None, zorder=5)
        if pts["triple"][0]:
            ax.scatter(*pts["triple"], s=44, c="#F59E0B", marker="*", edgecolors="#78350F", lw=0.45,
                       label="In all three test sets (11)" if idx == 0 else None, zorder=6)
        ax.scatter([0], [0], s=55, c="#111827", marker="^", zorder=7, label="Solar Tower" if idx == 0 else None)

        ax.set_title(split_titles[sp], fontsize=8.2, pad=6)
        ax.set_xlabel("East (m)")
        if idx == 0:
            ax.set_ylabel("North (m)")
            add_panel_label(ax, "a", x=-0.18, y=1.06)
            ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=5, frameon=False, fontsize=6.8, handletextpad=0.2)
        ax.set_xlim(-105, 175)
        ax.set_ylim(-10, 245)
        ax.grid(True)

    # Panel b: Gate B Forward Model Calibration (Exploratory: Val)
    ax_b = fig.add_subplot(gs[1, 0])
    hyps = ["H0", "H1", "H3", "H4", "H5", "H6"]
    hyp_names = ["Linear", "+PSF", "+gamma", "+soft\nclip", "+Buie\nsun", "Flat-\ntop"]
    x = np.arange(len(hyps))
    width = 0.25
    sp_cols = ["#3B82F6", "#10B981", "#8B5CF6"]
    for i, sp in enumerate(SPLITS):
        gb = load_json(f"results/gate_b_{sp}.json")
        kls = [gb["val_summary"][h]["all"]["kl_mean"] for h in hyps]
        ax_b.bar(x + (i - 1) * width, kls, width=width, color=sp_cols[i], alpha=0.88,
                 label=["ID-Random", "Near→Far", "West→East"][i])
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(hyp_names, fontsize=6.2)
    ax_b.set_ylabel("Unseen-angle flux KL (validation) ↓")
    add_title_and_badge(ax_b, "Forward-model calibration", "Exploratory: validation", bg="#FEF3C7", fg="#92400E")
    ax_b.set_ylim(0, 0.30)
    ax_b.grid(True, axis="y")
    ax_b.annotate("Flat-top model lowers KL\nby ~67% and matches spot\nprofile (A50/A10 ≈ 0.44)",
                  xy=(5, 0.083), xytext=(2.6, 0.182),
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
    ax_c.text(1.25, 44, "PC1: 60.6%\n(bowl focus)", fontsize=6.2, color="#1E3A8A",
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88))
    ax_c.text(7.0, 93.5, "7 PCs > 90%", fontsize=6.6, color="#1E3A8A", ha="center", fontweight="bold")
    ax_c.set_xticks(ks)
    ax_c.set_xlabel("PCA mode index (256-D NURBS)")
    ax_c.set_ylabel("Variance explained (%)")
    ax_c.set_ylim(0, 108)
    add_title_and_badge(ax_c, "Low-rank shape variation", "Exploratory: train + validation", bg="#FEF3C7", fg="#92400E")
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
                     label="Ideal flat mirror" if idx == 0 else None)
        ax_d.scatter([idx + 0.16], [pm_vals.mean()], s=48, c=COL["pm"], edgecolors="white", lw=0.8, zorder=5,
                     label="Mean mirror (no image)" if idx == 0 else None)
        ax_d.text(idx - 0.24, id_vals.mean(), f"{id_vals.mean():.2f}", ha="right", va="center", fontsize=6.6, color="#374151", fontweight="bold",
                  zorder=7, bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92))
        ax_d.text(idx + 0.24, pm_vals.mean(), f"{pm_vals.mean():.2f}", ha="left", va="center", fontsize=6.6, color=COL["pm"], fontweight="bold",
                  zorder=7, bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92))

    ax_d.set_xticks(pos)
    ax_d.set_xticklabels([SPLIT_LABELS[s] for s in SPLITS], fontsize=7.4)
    ax_d.set_xlim(-0.62, 2.66)
    ax_d.set_ylabel("3D normal RMSE (mrad) ↓")
    ax_d.set_ylim(0.22, 2.95)
    add_title_and_badge(ax_d, "Zero-image mean mirror", "Test", bg="#CCFBF1", fg="#115E59")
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

    # Panel a: 2D vs 3D scatter (limits cover every point; asserted below)
    Y_LO = -3.0
    all_x, all_y = [], []
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.fill_between([0, 2], -9, 0, color="#FEE2E2", alpha=0.34, zorder=0)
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

        all_x += dx_a1 + dx_a2 + dx_4b
        all_y += dy_a1 + dy_a2 + dy_4b
        lbl_a1 = "Prior-free, linear model" if sp == "id_random" else None
        lbl_a2 = "Prior-free, flat-top model" if sp == "id_random" else None
        lbl_4b = "Low-rank prior, flat-top model" if sp == "id_random" else None
        ax_a.scatter(dx_a1, dy_a1, s=20, c=COL["e1_a1"], marker=mk, alpha=0.68, edgecolors="white", lw=0.3, label=lbl_a1, zorder=3)
        ax_a.scatter(dx_a2, dy_a2, s=20, c=COL["e1_a2"], marker=mk, alpha=0.68, edgecolors="white", lw=0.3, label=lbl_a2, zorder=3)
        ax_a.scatter(dx_4b, dy_4b, s=22, c=COL["map_real"], marker=mk, alpha=0.78, edgecolors="white", lw=0.35, label=lbl_4b, zorder=4)

    ax_a.text(0.30, Y_LO + 0.12, "Better flux fit than the reference\n(prior-free: linear 149/149, flat-top 140/149)\nbut larger 3D error than the mean mirror",
              fontsize=6.8, color="#991B1B", ha="center", va="bottom",
              bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#FCA5A5", alpha=0.93))
    ax_a.set_xscale("symlog", linthresh=0.1, linscale=1.0)
    ax_a.set_xlim(-0.07, 2.0)
    ax_a.set_xticks([-0.05, 0, 0.05, 0.1, 0.3, 1.0])
    ax_a.set_xticklabels(["−0.05", "0", "0.05", "0.1", "0.3", "1"])
    ax_a.set_ylim(Y_LO, 1.6)
    assert min(all_x) > -0.07 and max(all_x) < 2.0 and min(all_y) > Y_LO and max(all_y) < 1.6, (min(all_x), max(all_x), min(all_y), max(all_y))
    ax_a.set_xlabel(r"Unseen-angle flux gain ($\mathrm{KL}_{\mathrm{reference}} - \mathrm{KL}_{\mathrm{method}}$; linear to 0.1, then log) → better fit")
    ax_a.set_ylabel("3D gain over mean mirror (mrad) ↑")
    add_title_and_badge(ax_a, "Flux agreement versus 3D recovery", "Test: 149 evaluations, 93 mirrors", bg="#CCFBF1", fg="#115E59")
    ax_a.grid(True)
    h_col, _ = ax_a.get_legend_handles_labels()
    mk_handles = [plt.Line2D([0], [0], marker=SPLIT_MARKERS[s], color="none", markerfacecolor="#475569", markersize=5.2, label=SPLIT_SHORT[s]) for s in SPLITS]
    ax_a.legend(handles=h_col + mk_handles, loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.93, fontsize=6.2, columnspacing=0.6)
    add_panel_label(ax_a, "a", x=-0.14, y=1.08)

    # Panel b: 3D RMSE across splits & methods
    ax_b = fig.add_subplot(gs[0, 1])
    methods = [
        ("Mean mirror", COL["pm"]),
        ("Ideal flat mirror", COL["ideal"]),
        ("Prior-free, linear (tuned)", COL["e1_a1"]),
        ("Prior-free, linear (default)", COL["e1_a1_def"]),
        ("Prior-free, flat-top (tuned)", COL["e1_a2"]),
    ]
    x = np.arange(3)
    w = 0.155
    for mi, (mname, col) in enumerate(methods):
        means, iqrs_lo, iqrs_hi = [], [], []
        for sp in SPLITS:
            mids = p1["splits"][sp]["mirror_ids"]
            b0 = load_json(f"results/test/baselines_{sp}_H0_test.json")["balanced"]
            if mname == "Mean mirror":
                vals = [b0["prior_mean"]["per_mirror"][m]["normal_rmse_mrad"] for m in mids]
            elif mname == "Ideal flat mirror":
                vals = [b0["ideal"]["per_mirror"][m]["normal_rmse_mrad"] for m in mids]
            elif "linear (tuned)" in mname:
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
    ax_b.set_ylim(0, 3.25)
    add_title_and_badge(ax_b, "3D error of prior-free variants and baselines", "Test", bg="#CCFBF1", fg="#115E59")
    ax_b.grid(True, axis="y")
    ax_b.text(0.02, 0.96, "B: gain over mean mirror below the\n0.05 mrad margin (27/27 cells)",
              transform=ax_b.transAxes, va="top", ha="left", fontsize=6.4,
              bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#FDBA74", lw=0.6))
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.1)
    add_panel_label(ax_b, "b", x=-0.15, y=1.08)

    # Panel c: Same-forward-model Unseen Flux KL
    ax_c = fig.add_subplot(gs[1, 0])
    grp_x = np.arange(6)
    vals_defl, vals_meth, cols_m, win_txt, xlabels = [], [], [], [], []
    for sp in SPLITS:
        s_short = {"id_random": "ID-Random", "near_far": "Near→Far", "east_west": "West→East"}[sp]
        for var, htag, col in [("a1_tuned", "H0", COL["e1_a1"]), ("a2_tuned", "H6", COL["e1_a2"])]:
            fl = pil["EP1"]["by_variant"][var]["descriptive_flux_same_model"][sp]
            ks3 = pil["EP1"]["by_variant"][var]["key_secondary_3_flux_paradox_kl_lt_defl_ref"]["splits"][sp]
            vals_defl.append(fl["kl_defl_ref_mean"])
            vals_meth.append(fl["kl_method_mean"])
            cols_m.append(col)
            win_txt.append(f"{ks3['n_a_lt_b']}/{ks3['n']}")
            xlabels.append(f"{s_short}\n{'linear' if htag == 'H0' else 'flat-top'}")
    ax_c.bar(grp_x - 0.18, vals_defl, width=0.34, color=COL["truth"], alpha=0.82, label="Deflectometry reference (same forward model)")
    ax_c.bar(grp_x + 0.18, vals_meth, width=0.34, color=cols_m, alpha=0.88, label="Prior-free (red: linear; amber: flat-top)")
    for i, (vd, vm, wt) in enumerate(zip(vals_defl, vals_meth, win_txt)):
        ax_c.text(i, max(vd, vm) + 0.007, f"{wt}\nbetter", ha="center", va="bottom", fontsize=6.5, color="#111827", fontweight="bold")
    ax_c.set_xticks(grp_x)
    ax_c.set_xticklabels(xlabels, fontsize=6.6)
    ax_c.set_ylabel("Unseen-angle flux KL ↓")
    ax_c.set_ylim(0, 0.295)
    add_title_and_badge(ax_c, "Unseen-angle flux KL", "Test: all six Holm p ≤ 1.8×10$^{-7}$", bg="#FEE2E2", fg="#991B1B")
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
        (f"Mean mirror\n{pm_e:.2f} mrad", facet_err_grid(pm_cp)),
        (f"Low-rank prior\n{m4_e:.2f} mrad", facet_err_grid(map_cp)),
        (f"Prior-free, linear\n{a1_e:.2f} mrad", facet_err_grid(a1_cp)),
        (f"Prior-free, flat-top\n{a2_e:.2f} mrad", facet_err_grid(a2_cp)),
    ]
    im = None
    for si, (stitle, grid_img) in enumerate(surf_panels):
        ax_s = fig.add_subplot(gs_d[0, si])
        im = ax_s.imshow(grid_img, cmap="inferno", vmin=0.0, vmax=3.5, origin="lower", interpolation="nearest")
        ax_s.set_xticks([]); ax_s.set_yticks([])
        for spn in ax_s.spines.values():
            spn.set_visible(False)
        ax_s.set_title(stitle, fontsize=6.4, pad=4)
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
        "near_far": ("#0F766E", "^", "Near→Far (n=45, A; Holm p = 0.0115)"),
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
    ax_a.text(9.85, 0.005, "Dotted: exploratory validation (all C)\nTest trend p ≤ 3.0×10$^{-5}$", fontsize=6.5, color="#475569", ha="right",
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax_a.set_xticks(ks)
    ax_a.set_xlabel("Number of real calibration images, K")
    ax_a.set_ylabel("Mean 3D gain over mean mirror (mrad) ↑")
    ax_a.set_ylim(-0.008, 0.138)
    add_title_and_badge(ax_a, "Low-rank-prior inversion, real images", "Test", bg="#CCFBF1", fg="#115E59")
    ax_a.grid(True)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.3)
    add_panel_label(ax_a, "a", x=-0.15, y=1.08)

    # Panel b: Signature 3-tier Modal Staircase (Raw -> R8 Detilt -> S-6 Defocus)
    ax_b = fig.add_subplot(gs[0, 1])
    x = np.arange(3)
    w = 0.24
    tiers = [
        ("All shape modes", "#0F766E"),
        ("Facet tilt removed", "#0284C7"),
        ("Tilt and uniform defocus removed", "#64748B"),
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
            vcol = "#15803D" if vd == "A" else ("#B91C1C" if vd == "B" else "#334155")
            if 0.029 < v < 0.045:
                ax_b.text(xi, v - 0.004, f"{v:+.3f}\n({vd})".replace("-", "−"), ha="center", va="top",
                          fontsize=6.2, fontweight="bold", color="white", zorder=6)
            else:
                yoff = v + 0.004 if v >= 0 else v - 0.005
                ax_b.text(xi, yoff, f"{v:+.3f}\n({vd})".replace("-", "−"), ha="center", va="bottom" if v >= 0 else "top",
                          fontsize=6.4, fontweight="bold", color=vcol, zorder=6,
                          bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.9))

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([SPLIT_LABELS[s] for s in SPLITS], fontsize=7.8)
    ax_b.set_ylabel("Mean 3D gain at K = 10 (mrad)")
    ax_b.set_ylim(-0.035, 0.168)
    add_title_and_badge(ax_b, "Where the gain comes from", "Test", bg="#CCFBF1", fg="#115E59")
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
                   label="Gain, non-offset campaigns" if idx == 0 else None, zorder=3)
        ax.scatter(rs[is_off], g_raw[is_off], s=22, c=COL["offset"], marker="D", alpha=0.85, edgecolors="white", lw=0.3,
                   label="Gain, 2022-03-03 (offset)" if idx == 0 else None, zorder=3)
        ax.scatter(rs, g_def, s=14, c="#475569", marker="x", lw=0.8, alpha=0.75,
                   label="Gain, tilt and defocus removed" if idx == 0 else None, zorder=4)

        ax.set_title(SPLIT_SHORT[sp], fontsize=8.3, pad=5)
        ax.set_xlabel("Distance to tower r (m)")
        if idx == 0:
            ax.set_ylabel("Per-mirror 3D gain (mrad)")
            add_panel_label(ax, "c", x=-0.18, y=1.08)
            ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.1, handletextpad=0.3)
        assert min(g_raw.min(), g_def.min()) > -0.62 and max(g_raw.max(), g_def.max()) < 0.68
        ax.set_ylim(-0.62, 0.68)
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
        ax_a.plot(ks, ys, color=c, marker=mk, ms=4.8, lw=1.9, label=f"Synthetic, {SPLIT_SHORT[sp]}: A")
        ax_a.plot(ks, yr, color=c, marker=mk, ms=3.8, lw=1.1, ls="--", alpha=0.65, label="Real images (dashed, same colours)" if sp == "east_west" else None)
        ax_a.fill_between(ks, yr, ys, color=c, alpha=0.07)
    ax_a.text(9.9, 0.335, "Synthetic − real gap at K = 10:\n+0.098 / +0.121 / +0.155 mrad",
              va="top", ha="right", fontsize=6.5,
              bbox=dict(boxstyle="round,pad=0.24", fc="#F0FDF4", ec="#16A34A", lw=0.6))
    ax_a.set_xticks(ks)
    ax_a.set_xlabel("Number of images, K")
    ax_a.set_ylabel("Mean 3D gain over mean mirror (mrad) ↑")
    ax_a.set_ylim(0.0, 0.350)
    add_title_and_badge(ax_a, "Synthetic control versus real images", "Test: synthetic all A", bg="#DCFCE7", fg="#166534")
    ax_a.grid(True)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.2)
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
                  label="Shared-reference null [median, q95]" if i == 0 else None, zorder=1)
        ax_b.plot([q95, q95], [y - 0.22, y + 0.22], color="#475569", lw=1.6, zorder=2)
        pcol = "#0F766E" if passed else "#DC2626"
        ax_b.scatter([rp], [y], s=66, c=pcol, edgecolors="white", lw=0.8, zorder=5,
                     label="Primary $r_p$, above threshold" if i == 0 else ("Primary $r_p$, below threshold" if i == 1 else None))
        ax_b.scatter([s4], [y - 0.22], s=32, c="#2563EB", marker="s", zorder=4,
                     label="Mismatch only (−log M)" if i == 0 else None)
        ax_b.scatter([s5], [y + 0.22], s=34, c="#D97706", marker="^", zorder=4,
                     label="Non-offset campaigns only" if i == 0 else None)
        ax_b.text(rp + 0.03 if passed else q95 + 0.03, y + (0.0 if passed else 0.12), f"{rp:+.3f}\n(q95 = {q95:.3f})", va="center", ha="left",
                  fontsize=6.6, fontweight="bold", color=pcol)

    ax_b.axvline(0.0, color="#374151", ls=":", lw=0.8)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([SPLIT_SHORT[s].replace(" (", "\n(") for s in SPLITS], fontsize=7.8)
    ax_b.set_xlim(-0.34, 0.86)
    ax_b.set_ylim(-0.68, 3.15)
    ax_b.set_xlabel(r"Partial Spearman $r_p$ (controlling for mean-mirror 3D error)")
    add_title_and_badge(ax_b, "Primary hypothesis (ρ = S/M)", "Test: not confirmed", bg="#FEE2E2", fg="#991B1B")
    ax_b.grid(True, axis="x")
    ax_b.text(0.02, 0.03, "Not confirmed: all three splits had to exceed q95; remains exploratory",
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
        (log_rho, g_raw, pm_raw, "Near→Far, all modes", p1["splits"]["near_far"]["P1"]["r_p"]),
        (log_rho, g_def, pm_def, "Tilt, defocus removed", p1["splits"]["near_far"]["S6_defocus_3d"]["P1_defocus"]["r_p"]),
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
        ax.set_title(f"{sub_t} ($r_p$ = {rp_val:+.3f})", loc="left", fontsize=7.0, fontweight="bold", pad=6)
        ax.set_xlabel("Residual rank of log ρ", fontsize=7.3)
        if sub_i == 0:
            ax.set_ylabel("Residual rank of 3D gain", fontsize=7.3)
            add_panel_label(ax, "c", x=-0.30, y=1.10)
            ax.set_ylim(ry.min() - 9.0, None)
            ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.9)
        else:
            ax.text(1.0, 1.095, "Descriptive", transform=ax.transAxes,
                    fontsize=6.2, fontweight="bold", va="bottom", ha="right", color="#92400E",
                    bbox=dict(boxstyle="round,pad=0.18", fc="#FEF3C7", ec="none"))
        ax.grid(True)

    # Panel d: PAINT Deflectometry Campaign Focal Offsets & Test S-5 Stratification
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.52, width_ratios=[1.15, 1.0])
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
    ax_d2.set_xticklabels(["ID-\nRandom", "Near→\nFar", "West→\nEast"], fontsize=6.8)
    ax_d2.set_ylabel("Mean 3D gain, real images (mrad)", fontsize=7.4)
    ax_d2.set_ylim(-0.08, 0.16)
    add_title_and_badge(ax_d2, "Gain by campaign", "Exploratory / descriptive", bg="#FEF3C7", fg="#92400E", fontsize=8.0, pad=6)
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
    ax_a.bar(x - w, sum_tr, width=w, color=COL["truth"], alpha=0.88, label="Total loss, reference surfaces")
    ax_a.bar(x, sum_dt, width=w, color=COL["map_real"], alpha=0.90, label="Detilt residual (incl. uniform defocus)*")
    ax_a.bar(x + w, sum_ti, width=w, color="#F59E0B", alpha=0.90, label="Facet tilt only*")
    for i in range(3):
        pct_dt = sum_dt[i] / (sum_dt[i] + sum_ti[i]) * 100.0
        ax_a.text(i, sum_dt[i] / 2, f"{pct_dt:.0f}%*", ha="center", va="center", fontsize=6.4, fontweight="bold", color="white")
        ax_a.text(i + w * 0.56, sum_ti[i] + 3.5, f"{tilt_counts[i]} tilt-\ndominant", ha="left", fontsize=6.2, color="#92400E")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([SPLIT_LABELS[s] for s in SPLITS], fontsize=7.7)
    ax_a.set_ylabel("Summed annual intercept loss (pp)")
    ax_a.set_ylim(0, 205)
    add_title_and_badge(ax_a, "Detilt residual dominates intercept loss", "Test, simulated receiver", bg="#CCFBF1", fg="#115E59")
    ax_a.grid(True, axis="y")
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.4)
    add_panel_label(ax_a, "a", x=-0.15, y=1.08)

    # Panel b: 2D Consequence Map (ΔL_int MAE vs Peak-Flux Relative Deviation)
    ax_b = fig.add_subplot(gs[0, 1])
    truth_peaks = [pil["EP4"]["splits"][sp]["7a"]["surfaces"]["truth"]["peak_rel_diff_mean"] * 100.0 for sp in SPLITS]
    ax_b.axhspan(min(truth_peaks), max(truth_peaks), color="#E5E7EB", alpha=0.55, zorder=0, label="Reference range (−21% to −38%)")
    ax_b.axhline(0.0, color="#374151", ls=":", lw=0.8, zorder=1)

    method_specs = [
        ("Mean mirror", "prior_mean", False, COL["pm"]),
        ("Low-rank prior", "map300_k10", False, COL["map_real"]),
        ("Prior-free, linear model", "a1_tuned", True, COL["e1_a1"]),
        ("Prior-free, flat-top model", "a2_tuned", True, COL["e1_a2"]),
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

    ax_b.annotate("Linear model: excess defocus,\npeak −54% to −58%", xy=(1.27, -54.3), xytext=(0.60, -49.5),
                  arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.75),
                  fontsize=6.5, color="#991B1B", bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.6))
    ax_b.annotate("Flat-top model: edge spikes,\npeak −0.5% to +1.8%", xy=(0.83, 1.84), xytext=(0.57, 11.0),
                  arrowprops=dict(arrowstyle="->", color="#92400E", lw=0.75),
                  fontsize=6.3, color="#92400E", bbox=dict(boxstyle="round,pad=0.20", fc="#FFFBEB", ec="#FCD34D", lw=0.6))
    ax_b.set_xlabel("Intercept-loss MAE against reference (pp) ↓")
    ax_b.set_ylabel("Mean peak-flux change vs ideal mirror (%)")
    ax_b.set_xlim(0.55, 2.08)
    ax_b.set_ylim(-65, 52)
    add_title_and_badge(ax_b, "Loss error and peak-flux bias by method", "Test, simulated receiver", bg="#CCFBF1", fg="#115E59")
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
    cb.set_label("Annual intercept loss (%)", fontsize=7.4)
    cb.ax.tick_params(labelsize=6.8)
    ax_c.set_xlabel("East (m)")
    ax_c.set_ylabel("North (m)")
    ax_c.set_xlim(-58, 175)
    ax_c.set_ylim(-10, 245)
    add_title_and_badge(ax_c, "Intercept loss across the field", "Test: 93 mirrors, simulated receiver")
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
    ax_d.plot(lim, lim, color="#111827", ls="--", lw=0.9, label="1:1 line")
    ax_d.axhline(0, color="#9CA3AF", ls=":", lw=0.6)
    ax_d.scatter(pk_tr, pk_4b, s=18, c=COL["map_real"], alpha=0.80, edgecolors="white", lw=0.3, label="Low-rank prior")
    ax_d.scatter(pk_tr, pk_a1, s=18, c=COL["e1_a1"], marker="^", alpha=0.72, edgecolors="white", lw=0.3, label="Prior-free, linear model")
    ax_d.scatter(pk_tr, pk_a2, s=18, c=COL["e1_a2"], marker="s", alpha=0.72, edgecolors="white", lw=0.3, label="Prior-free, flat-top model")
    ax_d.set_xlim(-62, 6)
    ax_d.set_ylim(-74, 49)
    ax_d.set_xlabel("Reference peak-flux change vs ideal mirror (%)")
    ax_d.set_ylabel("Predicted peak-flux change (%)")
    add_title_and_badge(ax_d, "Peak flux per mirror (West→East)", "Test: n = 67, simulated receiver", bg="#CCFBF1", fg="#115E59")
    ax_d.grid(True)
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, fontsize=6.4)
    add_panel_label(ax_d, "d", x=-0.13, y=1.08)

    save_fig(fig, "fig5_receiver_consequences")


# ==============================================================================
# FIGURE 6: Maintenance Screening & Operational Prescription (EP-4 / 7b)
# ==============================================================================
def make_fig6():
    pil = load_json("results/test/open9_pillars_verdict.json")

    fig = plt.figure(figsize=(12.2, 8.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.02, 1.0], width_ratios=[1.18, 1.04], wspace=0.28, hspace=0.78)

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

        ax.axhline(1.0, color="#111827", ls=":", lw=0.9, label="Oracle" if idx == 0 else None)
        ax.plot(budgets, y_g, color=COL["pm"], marker="o", ms=5.8, lw=2.2, label="Zero-image geometry score G" if idx == 0 else None)
        ax.plot(budgets, y_s, color=COL["photo_s"], marker="x", ms=6.2, lw=1.4, ls="--", label="G + spot-width feature, S" if idx == 0 else None)
        ax.plot(budgets, y_r, color=COL["rm"], marker="^", ms=4.8, lw=1.5, ls="-.", label="Tower distance" if idx == 0 else None)
        ax.plot(budgets, y_rnd, color="#9CA3AF", marker="d", ms=3.8, lw=1.1, ls=":", label="Random" if idx == 0 else None)

        ax.annotate(f"G = S = {y_g[1]:.4f}", xy=(20, y_g[1]), xytext=(16.0, y_g[1] - 0.30),
                    arrowprops=dict(arrowstyle="->", color=COL["pm"], lw=0.8),
                    fontsize=6.7, fontweight="bold", color="#1E3A8A",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#93C5FD", lw=0.6))
        ax.set_xticks(budgets)
        ax.set_xticklabels(["10%", "20%\n(primary)", "30%"], fontsize=7.5)
        ax.set_ylim(0.0, 1.07)
        if idx == 2:
            add_title_and_badge(ax, SPLIT_SHORT[sp], "Test, simulated receiver: all B", bg="#CCFBF1", fg="#115E59", fontsize=8.6, pad=6, badge_y=1.145)
        else:
            ax.set_title(SPLIT_SHORT[sp], loc="left", fontsize=8.6, fontweight="bold", pad=6)
        ax.set_xlabel("Inspection budget (% of mirrors)")
        if idx == 0:
            ax.set_ylabel("Captured loss ratio (CLR) ↑")
            add_panel_label(ax, "a", x=-0.18, y=1.08)
            ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.30), ncol=5, frameon=False, fontsize=6.4, columnspacing=1.4)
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
        ("Unfitted deflectometry points", "r10"),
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
                           label="Tower distance" if i == 0 and j == 0 else None)
            ax.scatter(g_v, y, s=22, c="#0F766E", zorder=3,
                       label="Zero-image geometry G" if i == 0 and j == 0 else None)
            ax.scatter(s_v, y, s=62, facecolors="none", edgecolors="#B91C1C", lw=1.1, zorder=4,
                       label="G + spot-width feature, S (K = 10)" if i == 0 and j == 0 else None)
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
    axes_b[0].text(-0.02, 1.16, "S and G coincide in all 24 cells (all B)",
                   transform=axes_b[0].transAxes, fontsize=8.2, fontweight="bold", color="#111827")
    add_panel_label(axes_b[0], "b", x=-0.95, y=1.12)

    # Panels c, d: post hoc, descriptive analysis of archived outputs
    post = load_json("results/posthoc_receiver_screening.json")["splits"]
    raw7 = load_json("results/test/ep4_open7_test_raw.json")["splits"]
    gs_r = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.42, width_ratios=[1.12, 1.0])
    ax_c = fig.add_subplot(gs_r[0, 0])
    uniq = {}
    for sp in SPLITS:
        for m, v in raw7[sp]["receiver_7a"]["by_scale"]["1.00"]["per_mirror"].items():
            uniq.setdefault(m, v)
    assert len(uniq) == 93
    dev = [v["warp_3d_mrad"] for v in uniq.values()]
    lss = [v["dl_truth_w"] * 100.0 for v in uniq.values()]
    sc = ax_c.scatter(dev, lss, c=[v["r_m"] for v in uniq.values()], s=17, cmap="viridis_r", edgecolors="#111827", lw=0.3)
    cb = plt.colorbar(sc, ax=ax_c, orientation="horizontal", pad=0.22, fraction=0.05)
    cb.set_label("Distance to tower (m)", fontsize=6.6)
    cb.ax.tick_params(labelsize=6.0)
    ax_c.set_xlabel("3D deviation from ideal (mrad)", fontsize=7.0)
    ax_c.set_ylabel("Annual intercept loss (%)", fontsize=7.0)
    ax_c.tick_params(labelsize=6.4)
    add_title_and_badge(ax_c, "Shape error and loss", "Post hoc", bg="#FEF3C7", fg="#92400E", fontsize=7.2)
    ax_c.texts[-1].set_y(1.16)
    ax_c.grid(True)
    add_panel_label(ax_c, "c", x=-0.26, y=1.08)

    ax_d = fig.add_subplot(gs_r[0, 1])
    specs = [("G_prior_mean", "Mean mirror (G)", COL["pm"], "o"), ("pca_map", "Low-rank prior", COL["map_real"], "s"),
             ("prior_free_H0", "Prior-free, linear", COL["e1_a1"], "^"), ("prior_free_H6", "Prior-free, flat-top", COL["e1_a2"], "D")]
    for mi, (key, lab, col, mk) in enumerate(specs):
        ax_d.scatter([post[sp]["ranking"][key]["spearman_with_loss"] for sp in SPLITS],
                     [2 - i + (1.5 - mi) * 0.17 for i in range(3)], s=24, c=col, marker=mk, edgecolors="white", lw=0.3, label=lab)
    ax_d.scatter([post[sp]["ranking"]["distance"]["spearman_with_loss"] for sp in SPLITS], [2, 1, 0], s=20, facecolors="none",
                 edgecolors="#6B7280", marker="v", label="Tower distance", zorder=1)
    ax_d.set_yticks([2, 1, 0])
    ax_d.set_yticklabels(["ID-\nRandom", "Near→\nFar", "West→\nEast"], fontsize=6.6)
    ax_d.set_ylim(-0.5, 2.5)
    ax_d.set_xlim(0.55, 1.0)
    ax_d.tick_params(axis="x", labelsize=6.4)
    ax_d.set_xlabel("Rank correlation with loss", fontsize=7.0)
    add_title_and_badge(ax_d, "Ranking by loss", "Post hoc", bg="#FEF3C7", fg="#92400E", fontsize=7.2)
    ax_d.texts[-1].set_y(1.12)
    ax_d.grid(True, axis="x")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.42, -0.20), ncol=2, frameon=False, fontsize=5.8, handletextpad=0.2, columnspacing=0.6)
    add_panel_label(ax_d, "d", x=-0.36, y=1.08)

    save_fig(fig, "fig6_screening")


if __name__ == "__main__":
    print("Generating Figures 1–6 into:", OUT_DIR)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("All 6 figures regenerated cleanly.")
