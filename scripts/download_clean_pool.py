"""Download clean post-renovation PAINT dataset for the 219 non-pilot Train/Val mirrors.

Strict leakage & scope rules:
- Mirror allowlist comes from split_loader.get_clean_download_ids() (= 219 mirrors).
- Physically SKIPS all 3 excluded_pilot mirrors (AA28, AP35, BA72) and all 13 dual-Test mirrors.
- Downloads per mirror:
  - Heliostat properties JSON
  - ALL post-renovation deflectometry HDF5 files (dt[:10] >= ren_end; filled_measurement preferred)
  - ALL available planar-target calibration items: calibration-properties.json + flux-centered.png
    (NO subsampling by date or sun angle during download; NO raw/cropped/full-flux images).
- Resumable per mirror via <OUT_ROOT>/<hid>/mirror_manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, str(Path(__file__).resolve().parent))
import split_loader as sl

BASE_URL = "https://paint-database.org/WRI1030197"
TOWER_STAC_URL = f"{BASE_URL}/WRI1030197-tower-measurements-item-stac.json"
AUDIT_CSV = Path("data/audit/paint_post_renovation_audit.csv")
OUT_ROOT = Path("data/clean_pool")

_TLS = threading.local()


def get_session() -> requests.Session:
    s = getattr(_TLS, "session", None)
    if s is None:
        s = requests.Session()
        retry = Retry(
            total=4,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=retry)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _TLS.session = s
    return s


def download_file(url: str, dest: Path, timeout: int = 60) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size
    s = get_session()
    r = s.get(url, timeout=timeout, stream=True)
    r.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + f".{threading.get_ident()}.part")
    total = 0
    try:
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
                    total += len(chunk)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return total


def fetch_json(url: str, timeout: int = 30) -> dict[str, Any]:
    r = get_session().get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()


def load_renovation_dates() -> dict[str, str]:
    with open(AUDIT_CSV, newline="") as f:
        return {r["heliostat_id"]: r["ren_end"] for r in csv.DictReader(f)}


def download_one_cal_item(hid: str, item_href: str, cal_dir: Path) -> tuple[dict[str, Any] | None, int]:
    """Fetch STAC item + calibration-properties.json; if planar target, download flux-centered.png."""
    item = fetch_json(item_href)
    assets = item.get("assets", {})
    if "calibration_properties" not in assets or "flux_centered_image" not in assets:
        return None, 0

    cid = item["id"].split("-")[0]
    dt = item.get("properties", {}).get("datetime", "")
    p_path = cal_dir / f"{cid}-calibration-properties.json"
    fc_path = cal_dir / f"{cid}-flux-centered.png"

    sz_p = download_file(assets["calibration_properties"]["href"], p_path)
    prop_j = json.loads(p_path.read_text())
    tname = prop_j.get("target_name", "")
    if "solar_tower_juelich" not in tname:
        # Non-planar target: remove property file and skip image
        p_path.unlink(missing_ok=True)
        return None, 0

    sz_fc = download_file(assets["flux_centered_image"]["href"], fc_path)
    rec = {
        "id": cid,
        "datetime": dt,
        "sun_azimuth": float(prop_j["sun_azimuth"]),
        "sun_elevation": float(prop_j["sun_elevation"]),
        "target_name": tname,
        "properties": str(p_path),
        "flux_centered": str(fc_path),
    }
    return rec, sz_p + sz_fc


def download_mirror(
    hid: str,
    ren_end: str,
    out_root: Path,
    cal_pool: ThreadPoolExecutor,
) -> dict[str, Any]:
    h_dir = out_root / hid
    m_path = h_dir / "mirror_manifest.json"
    if m_path.exists():
        data = json.loads(m_path.read_text())
        if data.get("complete") is True:
            return data

    total_bytes = 0
    # 1. Heliostat properties
    prop_url = f"{BASE_URL}/{hid}/Properties/{hid}-heliostat-properties.json"
    prop_dest = h_dir / "Properties" / f"{hid}-heliostat-properties.json"
    total_bytes += download_file(prop_url, prop_dest)

    # 2. All post-renovation deflectometry HDF5s
    defl_col = fetch_json(f"{BASE_URL}/{hid}/Deflectometry/{hid}-deflectometry-collection-stac.json")
    defl_hrefs = sorted(l["href"] for l in defl_col.get("links", []) if l.get("rel") == "item")
    defl_records = []
    for href in defl_hrefs:
        item = fetch_json(href)
        dt = item["properties"]["datetime"]
        if dt[:10] < ren_end:
            continue
        assets = item.get("assets", {})
        asset_key = "filled_measurement" if "filled_measurement" in assets else "raw_measurement"
        asset_href = assets[asset_key]["href"]
        fname = asset_href.split("/")[-1]
        dest = h_dir / "Deflectometry" / fname
        sz = download_file(asset_href, dest, timeout=120)
        total_bytes += sz
        defl_records.append({
            "datetime": dt,
            "asset_key": asset_key,
            "available_keys": list(assets.keys()),
            "path": str(dest),
            "bytes": sz,
        })
    assert defl_records, f"{hid}: zero post-renovation deflectometry files found!"

    # 3. ALL available planar calibration frames (properties JSON + flux-centered.png)
    cal_col = fetch_json(f"{BASE_URL}/{hid}/Calibration/{hid}-calibration-collection-stac.json")
    cal_hrefs = sorted(l["href"] for l in cal_col.get("links", []) if l.get("rel") == "item")
    cal_dir = h_dir / "Calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)

    futs = [cal_pool.submit(download_one_cal_item, hid, href, cal_dir) for href in cal_hrefs]
    cal_records = []
    skipped_non_planar = 0
    for fut in as_completed(futs):
        rec, sz = fut.result()
        if rec is None:
            skipped_non_planar += 1
        else:
            cal_records.append(rec)
            total_bytes += sz

    cal_records.sort(key=lambda c: (c["datetime"], c["id"]))
    info = {
        "heliostat_id": hid,
        "ren_end": ren_end,
        "properties": str(prop_dest),
        "deflectometry": defl_records,
        "calibrations": cal_records,
        "n_cal_stac_total": len(cal_hrefs),
        "n_cal_planar": len(cal_records),
        "n_cal_skipped": skipped_non_planar,
        "bytes": total_bytes,
        "complete": True,
    }
    tmp = m_path.with_suffix(".json.part")
    tmp.write_text(json.dumps(info, indent=2))
    tmp.replace(m_path)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--workers", type=int, default=48, help="Concurrent HTTP worker threads for calibration items")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of mirrors (for smoke testing)")
    args = ap.parse_args()

    download_ids, dual_test_ids, pilot_ids = sl.get_clean_download_ids()
    if args.limit > 0:
        download_ids = download_ids[: args.limit]
    ren_dates = load_renovation_dates()
    args.out_root.mkdir(parents=True, exist_ok=True)

    # 0. Tower measurements
    tower_stac = fetch_json(TOWER_STAC_URL)
    tower_dest = args.out_root / "WRI1030197-tower-measurements.json"
    tower_bytes = download_file(tower_stac["assets"]["measurements"]["href"], tower_dest)
    print(f"Tower measurements ready: {tower_dest} ({tower_bytes / 1024:.1f} KB)")
    print(
        f"Download plan: {len(download_ids)} mirrors "
        f"(physically skipping {len(pilot_ids)} pilots + {len(dual_test_ids)} dual-test mirrors), "
        f"workers={args.workers}",
        flush=True,
    )

    t0 = time.perf_counter()
    heliostats: dict[str, Any] = {}
    total_bytes = tower_bytes
    total_cals = 0
    total_defls = 0

    with ThreadPoolExecutor(max_workers=args.workers) as cal_pool:
        for idx, hid in enumerate(download_ids, 1):
            t_m = time.perf_counter()
            info = download_mirror(hid, ren_dates[hid], args.out_root, cal_pool)
            heliostats[hid] = info
            total_bytes += info["bytes"]
            total_cals += info["n_cal_planar"]
            total_defls += len(info["deflectometry"])
            elapsed = time.perf_counter() - t0
            rate = idx / max(elapsed, 1e-6)
            eta_min = (len(download_ids) - idx) / max(rate, 1e-6) / 60.0
            if idx <= 5 or idx % 10 == 0 or idx == len(download_ids):
                print(
                    f"[{idx:3d}/{len(download_ids)}] {hid}: defl={len(info['deflectometry'])}, "
                    f"cal={info['n_cal_planar']}/{info['n_cal_stac_total']} "
                    f"({info['bytes'] / (1024*1024):.2f} MB in {time.perf_counter()-t_m:.1f}s) | "
                    f"cum={total_bytes / (1024**3):.2f} GB, cals={total_cals}, ETA={eta_min:.1f}m",
                    flush=True,
                )

    manifest = {
        "tower_measurements": str(tower_dest),
        "downloaded_mirror_count": len(heliostats),
        "skipped_pilot_mirrors": pilot_ids,
        "skipped_dual_test_mirrors": dual_test_ids,
        "total_defl_files": total_defls,
        "total_cal_planar_frames": total_cals,
        "total_bytes": total_bytes,
        "heliostats": heliostats,
    }
    manifest_path = args.out_root / "manifest.json"
    tmp = manifest_path.with_suffix(".json.part")
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(manifest_path)
    print(
        f"\nDONE in {(time.perf_counter()-t0)/60.0:.1f} min: "
        f"{len(heliostats)} mirrors, {total_defls} defl HDF5s, {total_cals} planar cal frames, "
        f"{total_bytes / (1024**3):.2f} GB -> {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
