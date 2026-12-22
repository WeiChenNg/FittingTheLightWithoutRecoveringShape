"""Build leakage-free 235-mirror splits (ID-Random & Near->Far) and plot field layout.

Rules enforced:
- Only clean post-renovation heliostats (n_post_ren_defl >= 1, cal_count >= 30 -> 235 mirrors).
- Zero test/val peeking: pilot mirrors {AA28, AP35, BA72} are strictly barred from ALL Train/Val/Test sets (marked excluded_pilot).
- ID-Random (Main): Test (40) and Val (35) drawn exclusively from untouched gap <= 30 days (stratified by r_m);
  remaining 157 -> Train.
- Near->Far (Extrapolation): Natural 26 m ring gap at [116.2, 142.2] m:
  - Near-Train: 146 untouched mirrors with r < 120 m
  - Near-Val:   35 untouched mirrors with r < 120 m and gap <= 30 days (dedicated validation set)
  - Far-Test:   47 untouched mirrors with r >= 140 m and gap <= 30 days (BA72 + 4 gap>30d far mirrors excluded)
  - Pilot mirrors (AA28, AP35, BA72): excluded_pilot (zero contamination of Val or Test)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

AUDIT_CSV = Path("data/audit/paint_post_renovation_audit.csv")
OUT_DIR = Path("data/splits")
FIG_PATH = Path("docs/figures/heliostat_field_splits.png")

SEED = 42
PILOT_MIRRORS = {"AA28", "AP35", "BA72"}
RADIAL_NEAR_MAX = 120.0
RADIAL_FAR_MIN = 140.0
EW_BUFFER_HALF_M = 7.5  # 15 m physical east-west buffer matching 10-15 m variogram range
TEST_GAP_MAX_DAYS = 30.0


def load_clean_235() -> list[dict[str, Any]]:
    rows = []
    with open(AUDIT_CSV) as f:
        for r in csv.DictReader(f):
            if int(r["n_post_ren_defl"]) >= 1 and int(r["cal_count"]) >= 30 and r["post_ren_min_gap_days"] != "":
                east = float(r["east_m"])
                north = float(r["north_m"])
                rows.append({
                    "heliostat_id": r["heliostat_id"],
                    "east_m": east,
                    "north_m": north,
                    "r_m": round(math.hypot(east, north), 2),
                    "cal_count": int(r["cal_count"]),
                    "n_post_ren_defl": int(r["n_post_ren_defl"]),
                    "latest_defl": r["latest_defl"],
                    "gap_days": float(r["post_ren_min_gap_days"]),
                    "is_pilot": r["heliostat_id"] in PILOT_MIRRORS,
                })
    assert len(rows) == 235, f"Expected 235 clean mirrors, got {len(rows)}"
    return sorted(rows, key=lambda x: x["heliostat_id"])


def stratified_sample_ids(items: list[dict[str, Any]], n: int, rng: np.random.Generator) -> set[str]:
    """Sample n heliostat IDs stratified across radial distance quartiles."""
    ordered = sorted(items, key=lambda x: x["r_m"])
    bins = np.array_split(ordered, 4)
    base_k = n // 4
    rem = n % 4
    picked: list[str] = []
    for i, b in enumerate(bins):
        k = base_k + (1 if i < rem else 0)
        idx = rng.choice(len(b), size=k, replace=False)
        picked.extend(b[j]["heliostat_id"] for j in idx)
    return set(picked)


def build_id_random(rows: list[dict[str, Any]]) -> dict[str, str]:
    rng = np.random.default_rng(SEED)
    test_pool = [r for r in rows if r["gap_days"] <= TEST_GAP_MAX_DAYS and not r["is_pilot"]]
    test_ids = stratified_sample_ids(test_pool, 40, rng)

    # Val: 35 untouched mirrors from gap <= 30d (pilot mirrors strictly excluded from Val and Test!)
    val_pool = [r for r in rows if r["gap_days"] <= TEST_GAP_MAX_DAYS and not r["is_pilot"] and r["heliostat_id"] not in test_ids]
    val_ids = stratified_sample_ids(val_pool, 35, rng)

    assign = {}
    for r in rows:
        hid = r["heliostat_id"]
        if r["is_pilot"]:
            assign[hid] = "excluded_pilot"
        elif hid in test_ids:
            assign[hid] = "test"
        elif hid in val_ids:
            assign[hid] = "val"
        else:
            assign[hid] = "train"
    return assign


def build_near_far(rows: list[dict[str, Any]]) -> dict[str, str]:
    rng = np.random.default_rng(SEED + 1)
    near_rows = [r for r in rows if r["r_m"] < RADIAL_NEAR_MAX]
    far_rows = [r for r in rows if r["r_m"] >= RADIAL_FAR_MIN]
    assert len(near_rows) + len(far_rows) == len(rows), "Unexpected mirror inside [120, 140) m buffer!"

    # Dedicated Near-Val (35 untouched mirrors from r < 120m with gap <= 30d; pilot mirrors strictly excluded!)
    near_val_pool = [r for r in near_rows if r["gap_days"] <= TEST_GAP_MAX_DAYS and not r["is_pilot"]]
    val_ids = stratified_sample_ids(near_val_pool, 35, rng)

    assign = {}
    for r in near_rows:
        hid = r["heliostat_id"]
        if r["is_pilot"]:
            assign[hid] = "excluded_pilot"
        elif hid in val_ids:
            assign[hid] = "val"
        else:
            assign[hid] = "train"
    for r in far_rows:
        hid = r["heliostat_id"]
        if r["is_pilot"]:
            assign[hid] = "excluded_pilot"
        elif r["gap_days"] <= TEST_GAP_MAX_DAYS:
            assign[hid] = "test"
        else:
            assign[hid] = "excluded_gap_gt30d"
    return assign


def build_east_west(rows: list[dict[str, Any]]) -> dict[str, str]:
    """West->East spatial block split with 15 m physical buffer [-7.5, +7.5) m.

    Promoted to Main Table per LEDGER.md Settled #5 / Open #3 after Moran's I confirmed
    statistically significant 10-15 m neighborhood autocorrelation (both raw and radial-detrended).
    """
    rng = np.random.default_rng(SEED + 2)
    west_rows = [r for r in rows if r["east_m"] < -EW_BUFFER_HALF_M]
    west_val_pool = [r for r in west_rows if r["gap_days"] <= TEST_GAP_MAX_DAYS and not r["is_pilot"]]
    val_ids = stratified_sample_ids(west_val_pool, 30, rng)

    assign = {}
    for r in rows:
        hid = r["heliostat_id"]
        if r["is_pilot"]:
            assign[hid] = "excluded_pilot"
        elif -EW_BUFFER_HALF_M <= r["east_m"] < EW_BUFFER_HALF_M:
            assign[hid] = "excluded_buffer"
        elif r["east_m"] < -EW_BUFFER_HALF_M:
            assign[hid] = "val" if hid in val_ids else "train"
        else:
            assign[hid] = "test" if r["gap_days"] <= TEST_GAP_MAX_DAYS else "excluded_gap_gt30d"
    return assign


def save_split_csv(path: Path, rows: list[dict[str, Any]], assign: dict[str, str]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    gap30_counts: dict[str, int] = {}
    r_ranges: dict[str, list[float]] = {}
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["heliostat_id", "split", "east_m", "north_m", "r_m", "gap_days", "cal_count", "n_post_ren_defl", "latest_defl", "is_pilot"])
        w.writeheader()
        for r in rows:
            sp = assign[r["heliostat_id"]]
            counts[sp] = counts.get(sp, 0) + 1
            if r["gap_days"] <= TEST_GAP_MAX_DAYS:
                gap30_counts[sp] = gap30_counts.get(sp, 0) + 1
            r_ranges.setdefault(sp, []).append(r["r_m"])
            w.writerow({**r, "split": sp})

    # Safety assertions
    for r in rows:
        sp = assign[r["heliostat_id"]]
        if sp in ("val", "test"):
            assert not r["is_pilot"], f"Pilot mirror {r['heliostat_id']} leaked into {sp}!"
            assert r["gap_days"] <= TEST_GAP_MAX_DAYS, f"{sp} mirror {r['heliostat_id']} has gap={r['gap_days']} > 30d!"

    return {
        "counts": counts,
        "gap_le_30d_counts": gap30_counts,
        "r_m_min_max": {k: [min(v), max(v)] for k, v in r_ranges.items()},
    }


def plot_splits(rows: list[dict[str, Any]], id_rand: dict[str, str], near_far: dict[str, str]) -> None:
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), dpi=180, sharex=True, sharey=True)

    palette = {
        "train": ("#3B7EA1", "o", 28, "Train"),
        "val": ("#E69F00", "s", 34, "Val (gap<=30d)"),
        "test": ("#D55E00", "^", 44, "Test (gap<=30d, untouched)"),
        "excluded_pilot": ("#7F7F7F", "X", 50, "Excluded (3 pilots)"),
        "excluded_gap_gt30d": ("#BBBBBB", "x", 36, "Excluded (far, gap>30d)"),
    }

    titles = [
        "Main Benchmark: ID-Random (Test: 40, gap<=30d)",
        "Extrapolation: Near->Far Radial Split (Buffer 120-140 m)",
    ]
    for ax, assign, title in zip(axes, [id_rand, near_far], titles):
        # Tower at origin
        ax.scatter([0], [0], marker="*", s=180, color="black", zorder=10, label="Jülich Tower (0, 0)")
        # Radial rings
        theta = np.linspace(-np.pi / 2, np.pi / 2, 200)
        for rad, ls in [(120.0, "--"), (140.0, ":")]:
            ax.plot(rad * np.sin(theta), rad * np.cos(theta), color="#666666", linestyle=ls, linewidth=1.0, alpha=0.65)
            ax.text(rad * np.sin(0.95), rad * np.cos(0.95), f"r={int(rad)}m", fontsize=8, color="#555555")

        for sp_key, (col, mk, sz, lbl) in palette.items():
            pts = [r for r in rows if assign[r["heliostat_id"]] == sp_key]
            if not pts:
                continue
            ax.scatter(
                [p["east_m"] for p in pts],
                [p["north_m"] for p in pts],
                c=col, marker=mk, s=sz, alpha=0.88, edgecolors="white", linewidths=0.35,
                label=f"{lbl} (n={len(pts)})",
            )
        # Annotate 3 pilot mirrors
        for p in rows:
            if p["is_pilot"]:
                ax.annotate(p["heliostat_id"], (p["east_m"], p["north_m"]), xytext=(4, 4), textcoords="offset points", fontsize=7.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("East relative to tower (m)")
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    axes[0].set_ylabel("North relative to tower (m)")
    fig.suptitle("Clean Post-Renovation PAINT Pool (N = 235 Heliostats): Leakage-Free Split Design", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(FIG_PATH, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows = load_clean_235()
    id_rand = build_id_random(rows)
    near_far = build_near_far(rows)
    east_west = build_east_west(rows)

    summary = {
        "seed": SEED,
        "total_clean_post_renovation": len(rows),
        "pilot_mirrors_barred_from_test": sorted(PILOT_MIRRORS),
        "id_random": save_split_csv(OUT_DIR / "split_id_random.csv", rows, id_rand),
        "near_far": save_split_csv(OUT_DIR / "split_near_far.csv", rows, near_far),
        "east_west": save_split_csv(OUT_DIR / "split_east_west.csv", rows, east_west),
    }
    (OUT_DIR / "splits_summary.json").write_text(json.dumps(summary, indent=2))
    plot_splits(rows, id_rand, near_far)
    print(json.dumps(summary, indent=2))
    print(f"Saved figure -> {FIG_PATH}")


if __name__ == "__main__":
    main()
