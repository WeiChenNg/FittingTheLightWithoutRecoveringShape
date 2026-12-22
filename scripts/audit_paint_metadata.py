"""Audit PAINT STAC metadata: deflectometry vs calibration dates, renovation status, and spatial layout.

Downloads ONLY lightweight STAC JSON files (no PNG images, no HDF5 point clouds).
Outputs:
  - data/audit/paint_all_heliostats.csv
  - data/audit/paint_deflectometry_audit.csv
"""

from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT_URL = "https://paint-database.org/WRI1030197/WRI1030197-catalog-stac.json"
OUT_DIR = Path("data/audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Jülich tower approximate reference (receiver center from paint_mappings.py)
TOWER_LAT = 50.91341660151
TOWER_LON = 6.387825304776098

DEFL_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z)")


def make_session(pool_size: int = 48) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.3,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(
        pool_connections=pool_size,
        pool_maxsize=pool_size,
        max_retries=retry,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def get_json(session: requests.Session, url: str, timeout: int = 30) -> dict[str, Any] | None:
    try:
        r = session.get(url, timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None
    return None


def parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    ts = ts.strip()
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def parse_defl_link_ts(href: str) -> datetime | None:
    m = DEFL_TS_RE.search(href)
    if not m:
        return None
    raw = m.group(1)  # YYYY-MM-DDTHH-MM-SSZ
    iso = raw[:11] + raw[11:19].replace("-", ":") + "+00:00"
    try:
        return datetime.fromisoformat(iso)
    except ValueError:
        return None


def latlon_to_local_en(lat: float, lon: float) -> tuple[float, float]:
    """Approximate local East, North in meters relative to Jülich tower."""
    r_earth = 6371000.0
    dlat = math.radians(lat - TOWER_LAT)
    dlon = math.radians(lon - TOWER_LON)
    north = dlat * r_earth
    east = dlon * r_earth * math.cos(math.radians(TOWER_LAT))
    return east, north


def inspect_heliostat(session: requests.Session, hid: str, cat_href: str) -> dict[str, Any]:
    cat = get_json(session, cat_href)
    row: dict[str, Any] = {
        "heliostat_id": hid,
        "catalog_ok": cat is not None,
        "has_deflectometry": False,
        "has_calibration": False,
        "has_properties": False,
        "defl_count": 0,
        "defl_dates": "",
        "defl_min_date": None,
        "defl_max_date": None,
        "cal_count": 0,
        "cal_min_date": None,
        "cal_max_date": None,
        "lat": np.nan,
        "lon": np.nan,
        "alt": np.nan,
        "east_m": np.nan,
        "north_m": np.nan,
        "renovation_raw": "",
        "canting_type": "",
    }
    if not cat:
        return row

    child_links = {l.get("href", ""): l for l in cat.get("links", []) if l.get("rel") == "child"}
    defl_url = next((u for u in child_links if "deflectometry-collection" in u), None)
    cal_url = next((u for u in child_links if "calibration-collection" in u), None)
    prop_url = next((u for u in child_links if "properties-collection" in u), None)

    row["has_deflectometry"] = defl_url is not None
    row["has_calibration"] = cal_url is not None
    row["has_properties"] = prop_url is not None

    # Always check calibration collection count/interval (lightweight single JSON)
    if cal_url:
        cc = get_json(session, cal_url)
        if cc:
            items = [l for l in cc.get("links", []) if l.get("rel") == "item"]
            row["cal_count"] = len(items)
            intervals = cc.get("extent", {}).get("temporal", {}).get("interval", [])
            if intervals and intervals[0]:
                row["cal_min_date"] = intervals[0][0]
                row["cal_max_date"] = intervals[0][1]

    # Fetch properties JSON directly for coordinates + renovation (only for deflectometry or sample; fast enough for all!)
    if prop_url:
        # Properties JSON URL follows deterministic pattern
        pjson_url = f"https://paint-database.org/WRI1030197/{hid}/Properties/{hid}-heliostat-properties.json"
        pj = get_json(session, pjson_url)
        if pj:
            pos = pj.get("heliostat_position")
            if pos and len(pos) >= 3:
                row["lat"], row["lon"], row["alt"] = pos[0], pos[1], pos[2]
                e, n = latlon_to_local_en(pos[0], pos[1])
                row["east_m"], row["north_m"] = round(e, 2), round(n, 2)
            ren = pj.get("renovation")
            if ren is not None:
                row["renovation_raw"] = json.dumps(ren, ensure_ascii=False) if not isinstance(ren, str) else ren
            fp = pj.get("facet_properties", {})
            if isinstance(fp, dict):
                row["canting_type"] = str(fp.get("canting_type", ""))

    # For deflectometry heliostats, get exact measurement timestamps
    if defl_url:
        dc = get_json(session, defl_url)
        if dc:
            item_hrefs = [l["href"] for l in dc.get("links", []) if l.get("rel") == "item"]
            row["defl_count"] = len(item_hrefs)
            dts: list[datetime] = []
            for href in item_hrefs:
                dt = parse_defl_link_ts(href)
                if dt is None:
                    # Fallback: fetch the item JSON itself
                    item_json = get_json(session, href)
                    if item_json:
                        dt = parse_iso(item_json.get("properties", {}).get("datetime"))
                if dt is not None:
                    dts.append(dt)
            if not dts:
                intervals = dc.get("extent", {}).get("temporal", {}).get("interval", [])
                if intervals and intervals[0]:
                    for t in intervals[0]:
                        dt = parse_iso(t)
                        if dt:
                            dts.append(dt)
            dts.sort()
            if dts:
                row["defl_dates"] = ";".join(d.strftime("%Y-%m-%dT%H:%M:%SZ") for d in dts)
                row["defl_min_date"] = dts[0].strftime("%Y-%m-%dT%H:%M:%SZ")
                row["defl_max_date"] = dts[-1].strftime("%Y-%m-%dT%H:%M:%SZ")

    return row


def compute_gap_metrics(row: pd.Series) -> pd.Series:
    """Compute date gap (in days) between deflectometry date(s) and calibration interval [cal_min, cal_max]."""
    if not row["defl_dates"] or not row["cal_min_date"] or not row["cal_max_date"]:
        return pd.Series({
            "cal_overlaps_defl": False,
            "min_gap_days": np.nan,
            "signed_cal_start_minus_defl_days": np.nan,
            "signed_cal_end_minus_defl_days": np.nan,
        })

    defl_dts = [parse_iso(s) for s in str(row["defl_dates"]).split(";")]
    defl_dts = [d for d in defl_dts if d is not None]
    c_min = parse_iso(str(row["cal_min_date"]))
    c_max = parse_iso(str(row["cal_max_date"]))
    if not defl_dts or not c_min or not c_max:
        return pd.Series({
            "cal_overlaps_defl": False,
            "min_gap_days": np.nan,
            "signed_cal_start_minus_defl_days": np.nan,
            "signed_cal_end_minus_defl_days": np.nan,
        })

    # Distance from each deflectometry date to [c_min, c_max]
    best_gap = float("inf")
    overlaps = False
    for d in defl_dts:
        if c_min <= d <= c_max:
            overlaps = True
            best_gap = 0.0
        else:
            gap = min(abs((c_min - d).total_seconds()), abs((c_max - d).total_seconds())) / 86400.0
            best_gap = min(best_gap, gap)

    # Signed offset relative to latest deflectometry date
    d_latest = defl_dts[-1]
    start_diff = (c_min - d_latest).total_seconds() / 86400.0
    end_diff = (c_max - d_latest).total_seconds() / 86400.0
    return pd.Series({
        "cal_overlaps_defl": overlaps,
        "min_gap_days": round(best_gap, 1),
        "signed_cal_start_minus_defl_days": round(start_diff, 1),
        "signed_cal_end_minus_defl_days": round(end_diff, 1),
    })


def main() -> None:
    session = make_session(pool_size=48)
    root = get_json(session, ROOT_URL)
    if not root:
        raise RuntimeError(f"Failed to fetch root catalog: {ROOT_URL}")

    heliostats: list[tuple[str, str]] = []
    for link in root.get("links", []):
        if link.get("rel") != "child":
            continue
        href = link["href"]
        if "heliostat-catalog-stac.json" not in href:
            continue
        hid = href.split("/")[-2]
        heliostats.append((hid, href))

    print(f"Found {len(heliostats)} heliostat catalogs in PAINT root.")

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=32) as ex:
        futs = {ex.submit(inspect_heliostat, session, hid, href): hid for hid, href in heliostats}
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 400 == 0 or done == len(heliostats):
                print(f"  Processed {done}/{len(heliostats)} heliostats...")

    df = pd.DataFrame(rows).sort_values("heliostat_id").reset_index(drop=True)
    df.to_csv(OUT_DIR / "paint_all_heliostats.csv", index=False)

    defl_df = df[df["has_deflectometry"]].copy()
    gaps = defl_df.apply(compute_gap_metrics, axis=1)
    defl_df = pd.concat([defl_df, gaps], axis=1)
    defl_df.to_csv(OUT_DIR / "paint_deflectometry_audit.csv", index=False)

    print("\n================ PAINT METADATA AUDIT SUMMARY ================")
    print(f"Total heliostats inspected:        {len(df)} (ok: {df['catalog_ok'].sum()})")
    print(f"With Calibration collection:       {df['has_calibration'].sum()}")
    print(f"With Deflectometry collection:     {len(defl_df)}")
    both = defl_df[defl_df["cal_count"] > 0]
    print(f"With BOTH Defl + Cal (>0 imgs):    {len(both)}")
    print(f"With BOTH Defl + Cal (>=10 imgs):  {(defl_df['cal_count'] >= 10).sum()}")
    print(f"With BOTH Defl + Cal (>=20 imgs):  {(defl_df['cal_count'] >= 20).sum()}")
    print(f"With BOTH Defl + Cal (>=30 imgs):  {(defl_df['cal_count'] >= 30).sum()}")

    print("\n--- Deflectometry Measurement Count per Heliostat ---")
    print(defl_df["defl_count"].value_counts().sort_index().to_string())

    # Extract all deflectometry years/months
    all_defl_dts: list[str] = []
    for s in defl_df["defl_dates"].dropna():
        for part in str(s).split(";"):
            if part:
                all_defl_dts.append(part[:7])  # YYYY-MM
    print("\n--- Deflectometry Campaigns (YYYY-MM) ---")
    print(pd.Series(all_defl_dts).value_counts().sort_index().to_string())

    print("\n--- Calibration Date Span (across all Defl+Cal heliostats) ---")
    print(f"Earliest cal_min_date: {both['cal_min_date'].min()}")
    print(f"Latest   cal_max_date: {both['cal_max_date'].max()}")

    print("\n--- Temporal Alignment: Deflectometry Date vs Calibration Interval ---")
    print(f"Cal interval overlaps Defl date (gap = 0): {both['cal_overlaps_defl'].sum()} / {len(both)}")
    for thresh in [30, 90, 180, 365, 730]:
        cnt = (both["min_gap_days"] <= thresh).sum()
        cnt20 = ((both["min_gap_days"] <= thresh) & (both["cal_count"] >= 20)).sum()
        print(f"  min_gap <= {thresh:3d} days: {cnt:3d} heliostats (and cal_count >= 20: {cnt20:3d})")
    print("\nmin_gap_days quantiles (days):")
    print(both["min_gap_days"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).to_string())

    print("\nsigned (cal_start - latest_defl) days quantiles:")
    print(both["signed_cal_start_minus_defl_days"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).to_string())

    print("\n--- Renovation Status (within Defl heliostats) ---")
    print(defl_df["renovation_raw"].value_counts().head(15).to_string())

    print("\n--- Spatial Extent (East/North meters rel. to tower) ---")
    print("All heliostats with coords:", df["east_m"].notna().sum())
    print(df[["east_m", "north_m"]].describe().to_string())
    print("\nDeflectometry heliostats with coords:", defl_df["east_m"].notna().sum())
    print(defl_df[["east_m", "north_m"]].describe().to_string())


if __name__ == "__main__":
    main()
