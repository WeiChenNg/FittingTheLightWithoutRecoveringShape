"""Download a minimal 3-mirror post-renovation pilot subset from PAINT for Open #3.

Mirrors: AA28 (near-west ~43m), AP35 (mid-center ~96m), BA72 (far-east ~233m).
Downloads ONLY:
  - Tower measurements JSON
  - Heliostat properties JSON
  - Post-renovation deflectometry HDF5 files (filled_measurement preferred, else raw)
  - 12 azimuth-stratified calibration samples per mirror (properties JSON + flux.png + flux-centered.png)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HELIOSTATS = ["AA28", "AP35", "BA72"]
N_CAL_PER_MIRROR = 12
OUT_ROOT = Path("data/pilot_open3")
BASE_URL = "https://paint-database.org/WRI1030197"
TOWER_STAC_URL = f"{BASE_URL}/WRI1030197-tower-measurements-item-stac.json"


def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def download_file(s: requests.Session, url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size
    r = s.get(url, timeout=60, stream=True)
    r.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    total = 0
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 16):
            if chunk:
                f.write(chunk)
                total += len(chunk)
    tmp.replace(dest)
    return total


def load_renovation_dates() -> dict[str, str]:
    with open("data/audit/paint_post_renovation_audit.csv") as f:
        return {r["heliostat_id"]: r["ren_end"] for r in csv.DictReader(f)}


def main() -> None:
    s = make_session()
    ren_dates = load_renovation_dates()
    manifest: dict[str, Any] = {"heliostats": {}, "total_bytes": 0}

    # 1. Tower measurements
    tower_stac = s.get(TOWER_STAC_URL, timeout=30).json()
    tower_href = tower_stac["assets"]["measurements"]["href"]
    tower_dest = OUT_ROOT / "WRI1030197-tower-measurements.json"
    sz = download_file(s, tower_href, tower_dest)
    manifest["tower_measurements"] = str(tower_dest)
    manifest["total_bytes"] += sz
    print(f"Tower measurements: {tower_dest} ({sz / 1024:.1f} KB)")

    # 2. Per heliostat
    for hid in HELIOSTATS:
        ren_end = ren_dates[hid]
        h_info: dict[str, Any] = {"ren_end": ren_end, "deflectometry": [], "calibrations": []}
        h_dir = OUT_ROOT / hid

        # Properties
        prop_url = f"{BASE_URL}/{hid}/Properties/{hid}-heliostat-properties.json"
        prop_dest = h_dir / "Properties" / f"{hid}-heliostat-properties.json"
        sz = download_file(s, prop_url, prop_dest)
        h_info["properties"] = str(prop_dest)
        manifest["total_bytes"] += sz

        # Post-renovation deflectometry HDF5s
        defl_col = s.get(f"{BASE_URL}/{hid}/Deflectometry/{hid}-deflectometry-collection-stac.json", timeout=30).json()
        item_hrefs = sorted(l["href"] for l in defl_col.get("links", []) if l.get("rel") == "item")
        for href in item_hrefs:
            item = s.get(href, timeout=30).json()
            dt = item["properties"]["datetime"]
            if dt[:10] < ren_end:
                continue
            assets = item.get("assets", {})
            # Prefer filled_measurement (used by ARTIST/iDLR), fallback to raw_measurement
            asset_key = "filled_measurement" if "filled_measurement" in assets else "raw_measurement"
            asset_href = assets[asset_key]["href"]
            fname = asset_href.split("/")[-1]
            dest = h_dir / "Deflectometry" / fname
            sz = download_file(s, asset_href, dest)
            manifest["total_bytes"] += sz
            h_info["deflectometry"].append({
                "datetime": dt,
                "asset_key": asset_key,
                "available_keys": list(assets.keys()),
                "path": str(dest),
                "bytes": sz,
            })
            print(f"[{hid}] Defl {dt} ({asset_key}): {fname} ({sz / (1024*1024):.2f} MB)")

        # Calibration collection -> select N_CAL_PER_MIRROR stratified across available items
        cal_col = s.get(f"{BASE_URL}/{hid}/Calibration/{hid}-calibration-collection-stac.json", timeout=30).json()
        cal_hrefs = [l["href"] for l in cal_col.get("links", []) if l.get("rel") == "item"]
        # Sample ~30 evenly spaced items first to stratify by sun azimuth without downloading all 180 STAC JSONs
        probe_step = max(1, len(cal_hrefs) // 36)
        probe_hrefs = cal_hrefs[::probe_step][:36]
        candidates = []
        for href in probe_hrefs:
            item = s.get(href, timeout=30).json()
            assets = item.get("assets", {})
            if not all(k in assets for k in ("calibration_properties", "flux_centered_image", "flux_image")):
                continue
            prop_j = s.get(assets["calibration_properties"]["href"], timeout=30).json()
            # Keep only planar calibration targets (STJ upper/lower) with valid sun angles
            tname = prop_j.get("target_name", "")
            if "solar_tower_juelich" not in tname:
                continue
            candidates.append({
                "id": item["id"].split("-")[0],
                "datetime": item["properties"].get("datetime", ""),
                "sun_azimuth": float(prop_j["sun_azimuth"]),
                "sun_elevation": float(prop_j["sun_elevation"]),
                "target_name": tname,
                "assets": assets,
            })

        candidates.sort(key=lambda c: (c["sun_azimuth"], c["sun_elevation"]))
        assert len(candidates) >= N_CAL_PER_MIRROR, f"{hid}: only {len(candidates)} valid candidates"
        # Pick N_CAL_PER_MIRROR evenly spaced in azimuth order
        idxs = [round(i * (len(candidates) - 1) / (N_CAL_PER_MIRROR - 1)) for i in range(N_CAL_PER_MIRROR)]
        selected = [candidates[i] for i in idxs]

        cal_bytes = 0
        for c in selected:
            cid = c["id"]
            c_dir = h_dir / "Calibration"
            p_path = c_dir / f"{cid}-calibration-properties.json"
            fc_path = c_dir / f"{cid}-flux-centered.png"
            f_path = c_dir / f"{cid}-flux.png"
            sz1 = download_file(s, c["assets"]["calibration_properties"]["href"], p_path)
            sz2 = download_file(s, c["assets"]["flux_centered_image"]["href"], fc_path)
            sz3 = download_file(s, c["assets"]["flux_image"]["href"], f_path)
            cal_bytes += sz1 + sz2 + sz3
            h_info["calibrations"].append({
                "id": cid,
                "datetime": c["datetime"],
                "sun_azimuth": c["sun_azimuth"],
                "sun_elevation": c["sun_elevation"],
                "target_name": c["target_name"],
                "properties": str(p_path),
                "flux_centered": str(fc_path),
                "flux": str(f_path),
            })
        manifest["total_bytes"] += cal_bytes
        print(
            f"[{hid}] Downloaded {len(selected)} calibrations "
            f"(az {selected[0]['sun_azimuth']:.1f}°..{selected[-1]['sun_azimuth']:.1f}°, "
            f"{cal_bytes / 1024:.1f} KB)"
        )
        manifest["heliostats"][hid] = h_info

    manifest_path = OUT_ROOT / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nDone. Total downloaded: {manifest['total_bytes'] / (1024*1024):.2f} MB -> {manifest_path}")


if __name__ == "__main__":
    main()
