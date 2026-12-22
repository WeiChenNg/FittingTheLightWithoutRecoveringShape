"""Leakage-proof split loader, download allowlist, and deterministic frame selectors.

Enforces LEDGER.md Settled #4-#6 invariants at runtime:
1. Pilot mirrors {AA28, AP35, BA72} can NEVER enter any train/val/test split.
2. Each split (id_random, near_far) is strictly isolated: requesting train/val
   for split S forbids ALL test mirrors of split S even when those mirrors exist
   on disk because they belong to the other split's train/val.
3. Accessing test mirrors raises PermissionError unless allow_test=True is
   passed explicitly (reserved for final one-shot test evaluation).
4. Download allowlist excludes all 3 pilot mirrors AND all 13 dual-test mirrors.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np
import pandas as pd
import paint.util.paint_mappings as paint_mappings
from paint.data.dataset_splits import DatasetSplitter

PILOT_MIRRORS: frozenset[str] = frozenset({"AA28", "AP35", "BA72"})
SPLITS_DIR = Path("data/splits")
DEFL_QC_PATH = Path("data/clean_pool/defl_qc_exclusions.json")
SPLIT_FILES: dict[str, Path] = {
    "id_random": SPLITS_DIR / "split_id_random.csv",
    "near_far": SPLITS_DIR / "split_near_far.csv",
    "east_west": SPLITS_DIR / "split_east_west.csv",
}
SplitName = Literal["id_random", "near_far", "east_west"]
RoleName = Literal["train", "val", "test"]


def load_defl_qc_exclusions(qc_path: Path = DEFL_QC_PATH) -> dict[str, set[str]]:
    """Return {'all_roles': set(...), 'val_test_only': set(...)} from pre-registered Deflectometry QC file.

    - all_roles: mirrors with ZERO post-renovation scans passing QC (fit_rmse > 1.0 mrad AND > 0.5 * warp_mrad).
    - val_test_only: mirrors whose ONLY passing post-renovation scans have gap > 30 days (usable in Train,
      excluded from Val/Test which strictly require gap <= 30 days).
    """
    if not qc_path.exists():
        return {"all_roles": set(), "val_test_only": set()}
    data = json.loads(qc_path.read_text())
    return {
        "all_roles": set(data.get("excluded_all_roles", [])),
        "val_test_only": set(data.get("excluded_val_test_only", [])),
    }


def load_split_table(split_name: SplitName, splits_dir: Path = SPLITS_DIR) -> dict[str, dict[str, Any]]:
    if split_name not in SPLIT_FILES:
        raise ValueError(f"Unknown split_name={split_name!r}; expected one of {sorted(SPLIT_FILES)}")
    csv_path = splits_dir / SPLIT_FILES[split_name].name
    rows: dict[str, dict[str, Any]] = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            hid = r["heliostat_id"].strip()
            rows[hid] = {
                "heliostat_id": hid,
                "split": r["split"].strip(),
                "east_m": float(r["east_m"]),
                "north_m": float(r["north_m"]),
                "r_m": float(r["r_m"]),
                "gap_days": float(r["gap_days"]),
                "cal_count": int(r["cal_count"]),
                "n_post_ren_defl": int(r["n_post_ren_defl"]),
                "latest_defl": r["latest_defl"].strip(),
                "is_pilot": r["is_pilot"].strip().lower() == "true",
            }
    # Verify pilot exclusion in source CSV itself
    for pid in PILOT_MIRRORS:
        if pid in rows and rows[pid]["split"] != "excluded_pilot":
            raise AssertionError(f"Pilot mirror {pid} is marked {rows[pid]['split']!r} in {csv_path}")
    return rows


def get_split_ids(
    split_name: SplitName,
    roles: Iterable[RoleName],
    *,
    allow_test: bool = False,
    apply_defl_qc: bool = True,
    splits_dir: Path = SPLITS_DIR,
    qc_path: Path = DEFL_QC_PATH,
) -> list[str]:
    role_set = set(roles)
    if "test" in role_set and not allow_test:
        raise PermissionError(
            f"Access to test set of {split_name!r} is locked (allow_test=False). "
            "Test mirrors may only be accessed once during final locked evaluation."
        )
    valid_roles = {"train", "val", "test"}
    unknown = role_set - valid_roles
    if unknown:
        raise ValueError(f"Invalid roles {unknown}; expected subset of {valid_roles}")

    table = load_split_table(split_name, splits_dir=splits_dir)
    qc = load_defl_qc_exclusions(qc_path) if apply_defl_qc else {"all_roles": set(), "val_test_only": set()}
    ids = []
    for hid, row in table.items():
        r = row["split"]
        if r not in role_set:
            continue
        if hid in qc["all_roles"]:
            continue
        if r in ("val", "test") and hid in qc["val_test_only"]:
            continue
        ids.append(hid)
    ids.sort()
    assert_no_leakage(
        split_name, ids, allowed_roles=role_set, allow_test=allow_test,
        apply_defl_qc=apply_defl_qc, splits_dir=splits_dir, qc_path=qc_path,
    )
    return ids


def assert_no_leakage(
    split_name: SplitName,
    heliostat_ids: Iterable[str],
    *,
    allowed_roles: Iterable[RoleName] = ("train", "val"),
    allow_test: bool = False,
    apply_defl_qc: bool = True,
    splits_dir: Path = SPLITS_DIR,
    qc_path: Path = DEFL_QC_PATH,
) -> None:
    """Hard runtime guard rejecting pilot mirrors, unauthorized test mirrors, QC-failed mirrors, or unknown IDs."""
    role_set = set(allowed_roles)
    if "test" in role_set and not allow_test:
        raise PermissionError(f"Test access is locked: allowed_roles includes 'test' for {split_name!r} without allow_test=True")

    table = load_split_table(split_name, splits_dir=splits_dir)
    ids = list(heliostat_ids)
    bad_pilots = sorted(set(ids) & PILOT_MIRRORS)
    if bad_pilots:
        raise ValueError(f"LEAKAGE BLOCKED [{split_name}]: pilot mirrors forbidden: {bad_pilots}")

    unknown = sorted(h for h in set(ids) if h not in table)
    if unknown:
        raise ValueError(f"LEAKAGE BLOCKED [{split_name}]: unknown / non-clean-pool mirrors: {unknown}")

    forbidden = sorted(h for h in set(ids) if table[h]["split"] not in role_set)
    if forbidden:
        detail = {h: table[h]["split"] for h in forbidden[:10]}
        raise ValueError(
            f"LEAKAGE BLOCKED [{split_name}]: {len(forbidden)} mirrors outside allowed_roles={sorted(role_set)}; "
            f"examples={detail}"
        )

    if apply_defl_qc:
        qc = load_defl_qc_exclusions(qc_path)
        bad_qc = sorted(set(ids) & qc["all_roles"])
        if bad_qc:
            raise ValueError(f"DEFL QC BLOCKED [{split_name}]: failed-QC mirrors forbidden: {bad_qc}")
        bad_vt = sorted(h for h in set(ids) if h in qc["val_test_only"] and table[h]["split"] in ("val", "test"))
        if bad_vt:
            raise ValueError(f"DEFL QC BLOCKED [{split_name}]: val/test mirrors without passing <=30d scan: {bad_vt}")


def get_clean_download_ids(splits_dir: Path = SPLITS_DIR) -> tuple[list[str], list[str], list[str]]:
    """Return (download_ids, all_splits_test_ids, pilot_ids) for clean-pool download.

    Downloads ONLY the union of Train+Val across the 3 main splits (ID-Random, Near->Far, West->East)
    = 221 mirrors. Physically skips all 3 pilot mirrors AND all 11 triple-test East mirrors.
    """
    t_id = load_split_table("id_random", splits_dir=splits_dir)
    t_nf = load_split_table("near_far", splits_dir=splits_dir)
    t_ew = load_split_table("east_west", splits_dir=splits_dir)
    assert set(t_id) == set(t_nf) == set(t_ew), "Split tables must share identical clean-pool mirror IDs"

    # Download list is pre-QC (QC requires deflectometry HDF5s first!)
    tv_union: set[str] = set()
    for sname in ("id_random", "near_far", "east_west"):
        tv_union |= set(get_split_ids(sname, ("train", "val"), apply_defl_qc=False, splits_dir=splits_dir))
    download_ids = sorted(tv_union)

    triple_test_ids = sorted(
        h for h in t_id
        if h not in tv_union and h not in PILOT_MIRRORS
    )
    pilot_ids = sorted(PILOT_MIRRORS)

    assert not (set(download_ids) & PILOT_MIRRORS), "Pilot mirror leaked into download list"
    assert not (set(download_ids) & set(triple_test_ids)), "Triple-test mirror leaked into download list"
    assert len(download_ids) == 221, f"Expected 221 download mirrors, got {len(download_ids)}"
    assert len(triple_test_ids) == 11, f"Expected 11 triple-test mirrors, got {len(triple_test_ids)}"
    return download_ids, triple_test_ids, pilot_ids


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).replace(tzinfo=None)


def select_best_deflectometry(
    defl_records: list[dict[str, Any]],
    cal_records: list[dict[str, Any]],
    *,
    proximal_days: float = 30.0,
) -> dict[str, Any]:
    """Choose the post-renovation deflectometry closest in time to a mirror's calibration pool.

    Maximizes number of calibration frames within +/- proximal_days; breaks ties by
    smallest min gap, then smallest median gap, then latest deflectometry timestamp.
    """
    assert defl_records, "No post-renovation deflectometry records provided"
    cal_times = [_parse_iso(c["datetime"]) for c in cal_records if c.get("datetime")]
    if not cal_times:
        return max(defl_records, key=lambda d: d["datetime"])

    def score(d: dict[str, Any]) -> tuple[int, float, float, str]:
        dt = _parse_iso(d["datetime"])
        gaps = sorted(abs((ct - dt).total_seconds()) / 86400.0 for ct in cal_times)
        n_near = sum(1 for g in gaps if g <= proximal_days)
        min_gap = gaps[0]
        med_gap = float(np.median(gaps))
        return (n_near, -min_gap, -med_gap, d["datetime"])

    return max(defl_records, key=score)


def select_gate_b_frames(
    cal_records: list[dict[str, Any]],
    defl_datetime: str,
    *,
    max_gap_days: float = 30.0,
    target_n: int = 24,
) -> list[dict[str, Any]]:
    """Deterministic time-proximal + azimuth-stratified frame selection for Gate B.

    1. Keep planar target frames with valid datetime & sun angles.
    2. Prefer frames within +/- max_gap_days of deflectometry (minimizes multi-year mirror drift).
       If fewer than target_n exist inside max_gap_days, take the target_n temporally closest frames.
    3. If more than target_n exist inside max_gap_days, select target_n evenly spaced in
       (sun_azimuth, sun_elevation, id) order so every mirror has equal weight.
    """
    dt_defl = _parse_iso(defl_datetime)
    valid = []
    for c in cal_records:
        if "solar_tower_juelich" not in c.get("target_name", ""):
            continue
        if not c.get("datetime"):
            continue
        gap = abs((_parse_iso(c["datetime"]) - dt_defl).total_seconds()) / 86400.0
        valid.append({**c, "abs_gap_days": round(gap, 3)})

    if not valid:
        raise ValueError("No valid planar-target calibration frames available")

    within = [c for c in valid if c["abs_gap_days"] <= max_gap_days]
    if len(within) >= target_n:
        pool = within
    else:
        pool = sorted(valid, key=lambda c: (c["abs_gap_days"], str(c["id"])))[: min(target_n, len(valid))]

    pool.sort(key=lambda c: (float(c["sun_azimuth"]), float(c["sun_elevation"]), str(c["id"])))
    if len(pool) <= target_n:
        return pool
    idxs = [round(i * (len(pool) - 1) / (target_n - 1)) for i in range(target_n)]
    return [pool[i] for i in idxs]


def build_paint_official_frame_splits(
    heliostat_id: str,
    cal_records: list[dict[str, Any]],
    defl_datetime: str,
    *,
    split_type: Literal["balanced", "azimuth", "high_variance"] = "balanced",
    window_days: float | None = 180.0,
    min_window_frames: int = 30,
    training_size: int = 10,
    validation_size: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """Partition a mirror's calibration frames using PAINT's official DatasetSplitter.

    - Applies time-proximity filter (abs_gap_days <= window_days) when >= min_window_frames
      exist, otherwise falls back to all post-renovation planar frames so DatasetSplitter
      always has >= training_size + 2 * validation_size samples.
    - Returns {"train": [...], "validation": [...], "test": [...]} where K-shot input draws
      come strictly from "train" and unseen-angle evaluation uses "test" (and/or "validation").
    """
    dt_defl = _parse_iso(defl_datetime)
    valid = []
    for c in cal_records:
        if "solar_tower_juelich" not in c.get("target_name", ""):
            continue
        if not c.get("datetime"):
            continue
        gap = abs((_parse_iso(c["datetime"]) - dt_defl).total_seconds()) / 86400.0
        valid.append({**c, "abs_gap_days": round(gap, 3)})

    min_req = training_size + 2 * validation_size
    if len(valid) < min_req:
        raise ValueError(f"{heliostat_id}: only {len(valid)} planar frames (< {min_req} required)")

    if window_days is not None:
        near = [c for c in valid if c["abs_gap_days"] <= window_days]
        pool = near if len(near) >= max(min_window_frames, min_req) else valid
    else:
        pool = valid

    # Build DataFrame in exact schema expected by paint.data.dataset_splits.DatasetSplitter
    rows = []
    by_id: dict[str, dict[str, Any]] = {}
    for c in pool:
        cid = str(c["id"])
        by_id[cid] = c
        rows.append({
            paint_mappings.SAVE_ID_INDEX: cid,
            paint_mappings.HELIOSTAT_ID: heliostat_id,
            paint_mappings.DATETIME: pd.Timestamp(_parse_iso(c["datetime"])),
            paint_mappings.AZIMUTH: float(c["sun_azimuth"]),
            paint_mappings.ELEVATION: float(c["sun_elevation"]),
            paint_mappings.SPLIT_KEY: "",
        })
    df = pd.DataFrame(rows).set_index(paint_mappings.SAVE_ID_INDEX)

    if split_type == "balanced":
        out_df = DatasetSplitter._get_balanced_splits(df, training_size=training_size, validation_size=validation_size)
    elif split_type == "azimuth":
        out_df = DatasetSplitter._get_azimuth_splits(df, training_size=training_size, validation_size=validation_size)
    elif split_type == "high_variance":
        out_df = DatasetSplitter._get_high_variance_splits(df, validation_size=validation_size, training_size=training_size)
    else:
        raise ValueError(f"Unsupported split_type={split_type!r}")

    grouped: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    key_map = {
        paint_mappings.TRAIN_INDEX: "train",
        paint_mappings.VALIDATION_INDEX: "validation",
        paint_mappings.TEST_INDEX: "test",
    }
    for cid, row in out_df.iterrows():
        sk = key_map[row[paint_mappings.SPLIT_KEY]]
        grouped[sk].append(by_id[str(cid)])

    # Assert strict disjointness
    s_tr = {str(c["id"]) for c in grouped["train"]}
    s_va = {str(c["id"]) for c in grouped["validation"]}
    s_te = {str(c["id"]) for c in grouped["test"]}
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "Frame split overlap detected!"
    return grouped


def sample_k_shot_draws(
    train_pool: list[dict[str, Any]],
    k: int,
    n_draws: int = 5,
    seed: int = 42,
) -> list[list[dict[str, Any]]]:
    """Deterministically draw n_draws distinct K-element subsets from a mirror's train pool."""
    if len(train_pool) < k:
        raise ValueError(f"Cannot draw K={k} from pool of size {len(train_pool)}")
    ordered = sorted(train_pool, key=lambda c: str(c["id"]))
    rng = np.random.default_rng(seed)
    seen: set[tuple[int, ...]] = set()
    draws: list[list[dict[str, Any]]] = []
    max_attempts = 200
    for _ in range(max_attempts):
        if len(draws) == n_draws:
            break
        idxs = tuple(sorted(int(i) for i in rng.choice(len(ordered), size=k, replace=False)))
        if idxs in seen:
            continue
        seen.add(idxs)
        draws.append([ordered[i] for i in idxs])
    assert len(draws) == n_draws, f"Only generated {len(draws)} unique K={k} draws from {len(ordered)} items"
    return draws
