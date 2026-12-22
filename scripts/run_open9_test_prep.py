"""Open #9 Section 9-1.2 deterministic pre-inference Test preparation pipeline (SEALED by default).

Executes the exact 4-step deterministic protocol BEFORE any Test model inference or metric calculation:
  1. Download ONLY the 11 triple-Test mirrors (reusing download_clean_pool.py rules; skips all 3 pilots)
     and write augmented data/clean_pool/manifest_with_test.json while preserving all 221 base entries identically.
  2. Fit degree-[3,3] 8x8 NURBS and apply the registered Deflectometry QC gate ONLY to the 11 new mirrors,
     writing data/clean_pool/nurbs_8x8_deg3_cache_with_test.pt and defl_qc_exclusions_with_test.json while
     hard-asserting every existing 221-mirror cache tensor and QC exclusion is bitwise unchanged.
  3. Under fixed PYTHONHASHSEED=0, generate and archive once-and-for-all per-mirror PAINT 'balanced' frame
     splits (train K=10, validation, test unseen) + deterministic K in {1, 2, 5} 5-draw subsets (seed=42)
     into results/test/test_frame_splits_archive.json, asserting strict pairwise frame disjointness.
  4. Deterministically log and exclude any QC-passing Test mirror with < 30 planar frames (never edits window
     or substitutes mirrors), report 9-1.3 post-QC counts & overlaps, and run the S-5 new-campaign check on
     the 11 new mirrors' scan dates/curvatures against Train/Val baseline (zero Test outcomes used).
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from artist.io.paint_scenario_parser import extract_paint_tower_measurements
from artist.nurbs.utils import create_nurbs_evaluation_grid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward_models as fm  # noqa: E402  (import first: artist-csp circular import)
import analyze_open9_p1 as a9  # noqa: E402
import audit_defl_campaign_202203 as adefl  # noqa: E402
import download_clean_pool as dcp  # noqa: E402
import fit_clean_pool_nurbs as fcn  # noqa: E402
import run_open9_test_p1 as r9  # noqa: E402
import split_loader as sl  # noqa: E402
from code_version import require_clean_tree  # noqa: E402
from run_audit_4b import DEG3_CACHE_PATH, SPLITS, require_hash_seed  # noqa: E402

BASE_MANIFEST_PATH = Path("data/clean_pool/manifest.json")
BASE_AUDIT_DEFL_PATH = Path("results/audit_defl_202203/audit_defl_202203.json")
DEFL_META_CSV = Path("data/audit/paint_deflectometry_audit.csv")

TEST_FRAME_ARCHIVE_PATH = Path("results/test/test_frame_splits_archive.json")
TEST_PREP_AUDIT_PATH = Path("results/test/open9_test_prep_audit.json")
K_SUBSETS: tuple[int, ...] = (1, 2, 5)
N_DRAWS_SUB = 5
DRAW_SEED = 42


# ----------------------------------------------------------------------------- pure helpers (unit-tested)
def merge_manifests_preserving_base(
    base_manifest: dict[str, Any],
    new_mirror_manifests: dict[str, dict[str, Any]],
    expected_new_ids: list[str],
) -> dict[str, Any]:
    """Append ONLY expected_new_ids into a copy of base_manifest; hard-assert base entries untouched."""
    base_h = base_manifest["heliostats"]
    exp_set = set(expected_new_ids)
    if set(new_mirror_manifests) != exp_set:
        raise ValueError(f"New mirror manifest keys mismatch: got {sorted(new_mirror_manifests)}, expected {sorted(exp_set)}")
    if exp_set & set(base_h):
        raise ValueError(f"Overlap between new mirrors and existing base manifest: {sorted(exp_set & set(base_h))}")
    if exp_set & set(sl.PILOT_MIRRORS):
        raise ValueError(f"Pilot mirror forbidden in Test manifest: {sorted(exp_set & set(sl.PILOT_MIRRORS))}")

    merged = copy.deepcopy(base_manifest)
    for hid in sorted(exp_set):
        merged["heliostats"][hid] = copy.deepcopy(new_mirror_manifests[hid])

    for hid, orig in base_h.items():
        assert merged["heliostats"][hid] == orig, f"Base manifest entry mutated for {hid}"
    merged["n_heliostats"] = len(merged["heliostats"])
    merged["added_triple_test_ids"] = sorted(exp_set)
    return merged


def evaluate_mirror_qc_entry(
    hid: str,
    scan_evals: list[dict[str, Any]],
) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
    """Apply exact registered Deflectometry QC rule (fit_clean_pool_nurbs.py) to one mirror's scan_evals.

    Returns (selected_fit, status, recovered_record_or_None) where status is one of:
      'pass', 'excluded_val_test_only', 'excluded_all_roles'.
    """
    if not scan_evals:
        raise ValueError(f"{hid}: no post-renovation deflectometry scans to evaluate")
    naive_best = max(scan_evals, key=lambda s: s["score"])
    passing = [s for s in scan_evals if s["fit"]["qc_pass"]]
    if not passing:
        return naive_best["fit"], "excluded_all_roles", None
    chosen = max(passing, key=lambda s: s["score"])
    recovered = None
    if chosen is not naive_best:
        recovered = {
            "heliostat_id": hid,
            "rejected_scan": naive_best["summary"],
            "selected_clean_scan": chosen["summary"],
        }
    fit_sel = chosen["fit"]
    if float(fit_sel["min_cal_gap_days"]) > 30.0:
        return fit_sel, "excluded_val_test_only", recovered
    return fit_sel, "pass", recovered


def augment_cache_and_qc_preserving_base(
    base_cache: dict[str, Any],
    base_qc: dict[str, Any],
    new_fits: dict[str, dict[str, Any]],
    new_statuses: dict[str, str],
    new_recovered: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Add ONLY new mirrors to deg-3 cache & QC exclusions, hard-asserting all base entries bitwise unchanged."""
    fm.assert_cache_degrees_match(base_cache, [3, 3])
    base_mirrors = base_cache["mirrors"]
    new_ids = sorted(new_fits)
    if set(new_ids) != set(new_statuses):
        raise ValueError("new_fits and new_statuses keys must match")
    if set(new_ids) & set(base_mirrors):
        raise ValueError(f"Refusing to overwrite existing cached mirrors: {sorted(set(new_ids) & set(base_mirrors))}")
    if set(new_ids) & set(sl.PILOT_MIRRORS):
        raise ValueError(f"Pilot mirror forbidden in cache: {sorted(set(new_ids) & set(sl.PILOT_MIRRORS))}")

    aug_cache = {k: (dict(v) if k == "mirrors" else v) for k, v in base_cache.items()}
    for hid in new_ids:
        aug_cache["mirrors"][hid] = new_fits[hid]

    # Bitwise preservation assertion for every existing mirror in base_cache
    for hid, orig in base_mirrors.items():
        cur = aug_cache["mirrors"][hid]
        for tk in ("ideal_cp", "fitted_cp", "z_local"):
            assert torch.equal(cur[tk], orig[tk]), f"Base cache tensor {tk} mutated for {hid}"
        assert cur["best_defl_datetime"] == orig["best_defl_datetime"], f"Base cache datetime mutated for {hid}"

    aug_qc = copy.deepcopy(base_qc)
    excl_all = set(aug_qc.get("excluded_all_roles", []))
    excl_vt = set(aug_qc.get("excluded_val_test_only", []))
    orig_all = set(excl_all)
    orig_vt = set(excl_vt)
    for hid in new_ids:
        st = new_statuses[hid]
        if st == "excluded_all_roles":
            excl_all.add(hid)
        elif st == "excluded_val_test_only":
            excl_vt.add(hid)
        elif st != "pass":
            raise ValueError(f"Unknown QC status {st!r} for {hid}")

    assert orig_all.issubset(excl_all) and orig_vt.issubset(excl_vt)
    aug_qc["excluded_all_roles"] = sorted(excl_all)
    aug_qc["excluded_val_test_only"] = sorted(excl_vt)
    aug_qc["n_excluded_all_roles"] = len(aug_qc["excluded_all_roles"])
    aug_qc["n_excluded_val_test_only"] = len(aug_qc["excluded_val_test_only"])
    aug_qc["n_evaluated_mirrors"] = len(aug_cache["mirrors"])
    aug_qc["added_triple_test_ids"] = new_ids
    aug_qc["added_triple_test_statuses"] = {h: new_statuses[h] for h in new_ids}
    aug_qc["recovered_by_alt_scan"] = list(aug_qc.get("recovered_by_alt_scan", [])) + list(new_recovered)
    return aug_cache, aug_qc


def build_test_frame_archive(
    split_test_ids: dict[str, list[str]],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    *,
    k_subsets: tuple[int, ...] = K_SUBSETS,
    n_draws: int = N_DRAWS_SUB,
    draw_seed: int = DRAW_SEED,
) -> dict[str, Any]:
    """Generate once-and-for-all Test frame splits archive (9-1.2 steps 3-4) + 9-1.3 overlap summary."""
    union_ids = sorted(set().union(*split_test_ids.values()))
    mirrors_out: dict[str, dict[str, Any]] = {}
    excluded_frames: dict[str, str] = {}

    for hid in union_ids:
        cals = manifest["heliostats"][hid]["calibrations"]
        best_dt = str(cache["mirrors"][hid]["best_defl_datetime"])
        rec = r9.build_frame_split_record(hid, cals, best_dt)
        if rec["status"] != "ok":
            excluded_frames[hid] = rec["reason"]
            continue
        cal_by_id = {str(c["id"]): c for c in cals}
        train_pool = [cal_by_id[fid] for fid in rec["train"]]
        k_draws: dict[str, list[list[str]]] = {"10": [rec["train"]]}
        for k in k_subsets:
            draws = sl.sample_k_shot_draws(train_pool, k=k, n_draws=n_draws, seed=draw_seed)
            k_draws[str(k)] = [sorted(str(c["id"]) for c in d) for d in draws]
        mirrors_out[hid] = {
            "best_defl_datetime": best_dt,
            "campaign": best_dt[:10],
            "train": rec["train"],
            "validation": rec["validation"],
            "test": rec["test"],
            "k_draws": k_draws,
        }

    # 9-1.3 post-QC & post-frame-filter independence counts
    active_by_split = {
        s: [h for h in split_test_ids[s] if h not in excluded_frames]
        for s in SPLITS
    }
    id_sets = {s: set(active_by_split[s]) for s in SPLITS}
    active_union = set().union(*id_sets.values())
    triple = id_sets["id_random"] & id_sets["near_far"] & id_sets["east_west"]
    return {
        "artifact": "open9_test_frame_splits_archive",
        "protocol_ref": "docs/OPEN9_TEST_PREREG_DRAFT.md#9-1.2",
        "split_type": "balanced",
        "window_days": 180.0,
        "min_window_frames": 30,
        "training_size": r9.K_SHOT,
        "validation_size": 10,
        "k_subsets": list(k_subsets),
        "n_draws_subsets": int(n_draws),
        "draw_seed": int(draw_seed),
        "per_split_active_ids": active_by_split,
        "excluded_insufficient_frames": excluded_frames,
        "independence_summary": {
            "per_split_n": {s: len(active_by_split[s]) for s in SPLITS},
            "n_unique_test_mirrors": len(active_union),
            "n_total_split_evaluations": sum(len(v) for v in active_by_split.values()),
            "n_triple_overlap": len(triple),
            "pairwise_overlaps": {
                "id_random_cap_near_far": len(id_sets["id_random"] & id_sets["near_far"]),
                "id_random_cap_east_west": len(id_sets["id_random"] & id_sets["east_west"]),
                "near_far_cap_east_west": len(id_sets["near_far"] & id_sets["east_west"]),
            },
        },
        "mirrors": mirrors_out,
    }


def scan_new_mirrors_for_s5(
    new_ids: list[str],
    manifest: dict[str, Any],
    base_audit_path: Path = BASE_AUDIT_DEFL_PATH,
    meta_csv_path: Path = DEFL_META_CSV,
) -> dict[str, Any]:
    """Run S-5 offset-campaign classifier on Train/Val audit + new triple-Test mirror scans (zero Test outcomes)."""
    base_audit = json.loads(base_audit_path.read_text())
    meta = {r["heliostat_id"]: r for r in csv.DictReader(open(meta_csv_path))}
    new_scans: list[dict[str, Any]] = []
    new_pairs: list[dict[str, Any]] = []
    for hid in sorted(new_ids):
        hinfo = manifest["heliostats"][hid]
        files = sorted(str(d["path"]) for d in hinfo["deflectometry"])
        scans = {}
        for fp in files:
            s = adefl.load(fp)
            scans[fp] = s
            fits = [adefl.facet_fit(*s[k])[0] for k in s]
            dt = adefl.scan_date(fp)
            new_scans.append({
                "hid": hid, "date": dt, "campaign": dt[:10],
                "canting": meta.get(hid, {}).get("canting_type", "?"),
                "east_m": float(meta[hid]["east_m"]) if hid in meta else None,
                "north_m": float(meta[hid]["north_m"]) if hid in meta else None,
                "k_mean": float(np.mean([x["k"] for x in fits])),
                "kx_mean": float(np.mean([x["kx"] for x in fits])),
                "ky_mean": float(np.mean([x["ky"] for x in fits])),
                "resid_rms_mean": float(np.mean([x["resid_rms"] for x in fits])),
                "facets": fits,
            })
        for fa, fb in itertools.combinations(files, 2):
            da, db = adefl.scan_date(fa), adefl.scan_date(fb)
            diffs = adefl.pair_diff(scans[fa], scans[fb])
            new_pairs.append({
                "hid": hid, "a": da, "b": db, "category": adefl.category(da, db),
                "canting": meta.get(hid, {}).get("canting_type", "?"),
                "dk_mean": float(np.mean([x["dk"] for x in diffs])),
                "dtilt_mean": float(np.mean([x["dtilt"] for x in diffs])),
            })
    return a9.classify_offset_campaigns(base_audit["per_scan"] + new_scans, base_audit["pairs"] + new_pairs)


# ----------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="Open #9 9-1.2 Test prep pipeline (SEALED by default).")
    ap.add_argument("--allow-test", action="store_true", default=False, help="Explicitly unseal Test prep.")
    ap.add_argument("--prereg-ref", default=None, help="External Zenodo/OSF DOI or URL (required when formal).")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-download", action="store_true", help="Use already-downloaded 11 triple-Test directories.")
    ap.add_argument("--out-manifest", type=Path, default=r9.TEST_MANIFEST_PATH)
    ap.add_argument("--out-cache", type=Path, default=r9.TEST_CACHE_PATH)
    ap.add_argument("--out-qc", type=Path, default=r9.TEST_QC_PATH)
    ap.add_argument("--out-frames", type=Path, default=TEST_FRAME_ARCHIVE_PATH)
    ap.add_argument("--out-audit", type=Path, default=TEST_PREP_AUDIT_PATH)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    formal = not args.smoke
    r9.require_test_unsealed(args.allow_test, formal=formal, prereg_ref=args.prereg_ref)
    hash_seed = require_hash_seed()
    code_ver = require_clean_tree(formal=formal)

    t0 = time.perf_counter()
    download_ids, triple_test_ids, pilot_ids = sl.get_clean_download_ids()
    assert len(download_ids) == 221 and len(triple_test_ids) == 11
    assert not (set(triple_test_ids) & set(pilot_ids))

    # Step 1: Download 11 triple-Test mirrors using exact download_clean_pool.py rules
    ren_dates = dcp.load_renovation_dates()
    new_manifests: dict[str, dict[str, Any]] = {}
    if not args.skip_download:
        with ThreadPoolExecutor(max_workers=args.workers) as cal_pool:
            for hid in triple_test_ids:
                print(f"[9-1.2 step 1] downloading triple-Test mirror {hid} ...", flush=True)
                new_manifests[hid] = dcp.download_mirror(hid, ren_dates[hid], dcp.OUT_ROOT, cal_pool)
    else:
        for hid in triple_test_ids:
            mp = dcp.OUT_ROOT / hid / "mirror_manifest.json"
            if not mp.exists():
                raise FileNotFoundError(f"Missing mirror_manifest.json for {hid}: {mp}")
            new_manifests[hid] = json.loads(mp.read_text())

    base_manifest = json.loads(BASE_MANIFEST_PATH.read_text())
    aug_manifest = merge_manifests_preserving_base(base_manifest, new_manifests, triple_test_ids)
    args.out_manifest.write_text(json.dumps(aug_manifest, indent=2) + "\n")

    # Step 2: Fit deg-[3,3] NURBS & Deflectometry QC ONLY for the 11 new mirrors (221 base bitwise untouched)
    device = torch.device("cpu")
    base_cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    base_qc = json.loads(sl.DEFL_QC_PATH.read_text())
    tower_path = Path(aug_manifest["tower_measurements"])
    pp_cfg, _, _ = extract_paint_tower_measurements(tower_path, device=device)
    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0).unsqueeze(0).expand(1, 4, -1, -1)
    )
    degrees = torch.tensor([3, 3], device=device)

    new_fits: dict[str, dict[str, Any]] = {}
    new_statuses: dict[str, str] = {}
    new_recovered: list[dict[str, Any]] = []
    for hid in triple_test_ids:
        hinfo = aug_manifest["heliostats"][hid]
        cal_times = [fcn._parse_iso(c["datetime"]) for c in hinfo["calibrations"] if c.get("datetime")]
        prop_path = Path(hinfo["properties"])
        scan_evals = []
        for d in hinfo["deflectometry"]:
            fit = fm.fit_nurbs_lstsq_local(
                hid=hid, prop_path=prop_path, defl_path=Path(d["path"]),
                power_plant_position=pp_cfg.power_plant_position, n_ctrl=8, step_size=20,
                device=device, degrees=(3, 3),
            )
            warp_mrad = fcn.compute_mirror_warp_mrad(fit, eval_pts, degrees)
            ratio = fit["fit_normal_rmse_mrad"] / max(warp_mrad, 1e-6)
            qc_fail = (fit["fit_normal_rmse_mrad"] > fcn.QC_ABS_MRAD) and (ratio > fcn.QC_REL_RATIO)
            dt = fcn._parse_iso(d["datetime"])
            gaps = sorted(abs((ct - dt).total_seconds()) / 86400.0 for ct in cal_times)
            n_near = sum(1 for g in gaps if g <= 30.0)
            min_gap = gaps[0] if gaps else 9999.0
            med_gap = float(np.median(gaps)) if gaps else 9999.0
            fit.update({
                "warp_normal_rmse_mrad": warp_mrad,
                "fit_to_warp_ratio": ratio,
                "qc_pass": not qc_fail,
                "best_defl_datetime": d["datetime"],
                "best_defl_path": d["path"],
                "best_defl_asset_key": d["asset_key"],
                "min_cal_gap_days": round(min_gap, 3),
                "n_cal_within_30d": n_near,
            })
            scan_evals.append({
                "fit": fit,
                "score": (n_near, -min_gap, -med_gap, d["datetime"]),
                "summary": {
                    "datetime": d["datetime"], "asset_key": d["asset_key"],
                    "fit_normal_rmse_mrad": round(fit["fit_normal_rmse_mrad"], 4),
                    "warp_normal_rmse_mrad": round(warp_mrad, 4),
                    "fit_to_warp_ratio": round(ratio, 4),
                    "min_cal_gap_days": round(min_gap, 2),
                    "n_cal_within_30d": n_near, "qc_pass": not qc_fail,
                },
            })
        fit_sel, st, recov = evaluate_mirror_qc_entry(hid, scan_evals)
        new_fits[hid] = fit_sel
        new_statuses[hid] = st
        if recov is not None:
            new_recovered.append(recov)
        print(f"[9-1.2 step 2] {hid}: status={st} rmse={fit_sel['fit_normal_rmse_mrad']:.3f} mrad gap={fit_sel['min_cal_gap_days']:.1f}d", flush=True)

    aug_cache, aug_qc = augment_cache_and_qc_preserving_base(base_cache, base_qc, new_fits, new_statuses, new_recovered)
    torch.save(aug_cache, args.out_cache)
    args.out_qc.write_text(json.dumps(aug_qc, indent=2) + "\n")

    # Step 3 & 4: Build one-time Test frame splits archive + S-5 campaign check
    split_test_ids = {
        s: sl.get_split_ids(s, ("test",), allow_test=args.allow_test, qc_path=args.out_qc)
        for s in SPLITS
    }
    frame_archive = build_test_frame_archive(split_test_ids, aug_manifest, aug_cache)
    frame_archive["code_version"] = code_ver
    frame_archive["prereg_ref"] = args.prereg_ref
    frame_archive["pythonhashseed"] = hash_seed
    args.out_frames.parent.mkdir(parents=True, exist_ok=True)
    args.out_frames.write_text(json.dumps(frame_archive, indent=2) + "\n")

    s5_campaign_check = scan_new_mirrors_for_s5(triple_test_ids, aug_manifest)
    audit = {
        "experiment": "open9_test_prep_9_1_2",
        "prereg_ref": args.prereg_ref,
        "code_version": code_ver,
        "pythonhashseed": hash_seed,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "outputs": {
            "manifest_with_test": str(args.out_manifest),
            "cache_with_test": str(args.out_cache),
            "qc_with_test": str(args.out_qc),
            "frame_splits_archive": str(args.out_frames),
            "frame_splits_sha256": a9.sha256_file(args.out_frames),
        },
        "triple_test_qc_statuses": new_statuses,
        "independence_summary": frame_archive["independence_summary"],
        "excluded_insufficient_frames": frame_archive["excluded_insufficient_frames"],
        "s5_campaign_classification": s5_campaign_check,
    }
    args.out_audit.parent.mkdir(parents=True, exist_ok=True)
    args.out_audit.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Saved 9-1.2 Test prep archive -> {args.out_frames} & {args.out_audit} ({audit['elapsed_s']}s)")


if __name__ == "__main__":
    main()
