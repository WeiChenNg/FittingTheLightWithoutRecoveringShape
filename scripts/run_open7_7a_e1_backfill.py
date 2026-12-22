"""Backfill Open #7 §7-4 (7a receiver-intercept consequence table) E1 columns (A1/A2, K=10).

Strictly reuses Open #7's locked pure-physics convex-cylinder receiver setup (receiver_loss.py):
- Native ARTIST convex-cylinder receiver at scale=1.00, aim at patch center, N_RAYS=100,
  Klein 12d x 1h solar grid (T=116, el >= 10 deg), energy-weighted & unweighted, Gaussian 2.09 mrad,
  seed=42, PYTHONHASHSEED=0, allow_test=False.
- Evaluates saved 7x7 E1 K=10 Val surfaces (a1_tuned, a2_tuned, plus a1_default, a2_default, a1_rays1500)
  with exact Common Random Numbers against Ideal, asserting exact parity of eta_ideal_w and peak_ideal_w
  against results/open7_val/open7_val_raw.json (Job 9352).
- Writes standalone results/open7_val/open7_7a_e1_backfill.json without modifying E1 or Open #7 raw files.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward_models as fm
import receiver_loss as rl
import split_loader as sl
from run_gate_b import MANIFEST_PATH, build_split_scenario
from run_open7_7a_train import DEG3_CACHE_PATH, GAUSS_H0, SPLITS, require_hash_seed

OPEN7_RAW_PATH = Path("results/open7_val/open7_val_raw.json")
E1_SURF_DIR = Path("results/e1/surfaces")
OUT_PATH = Path("results/open7_val/open7_7a_e1_backfill.json")
E1_VARIANTS: tuple[str, ...] = ("a1_tuned", "a2_tuned", "a1_default", "a2_default", "a1_rays1500")


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def _summarize_against_truth(
    eta_v: np.ndarray,
    dl_v: np.ndarray,
    pk_rel: np.ndarray,
    pk_abs: np.ndarray,
    dl_truth: np.ndarray,
) -> dict[str, Any]:
    err = dl_v - dl_truth
    return {
        "eta_mean": round(float(eta_v.mean()), 6),
        "dl_mean": round(float(dl_v.mean()), 6),
        "dl_median": round(float(np.median(dl_v)), 6),
        "dl_p80": round(float(np.quantile(dl_v, 0.80)), 6),
        "dl_max": round(float(dl_v.max()), 6),
        "dl_sum": round(float(dl_v.sum()), 6),
        "peak_rel_diff_mean": round(float(pk_rel.mean()), 6),
        "peak_rel_diff_median": round(float(np.median(pk_rel)), 6),
        "peak_abs_rel_diff_mean": round(float(pk_abs.mean()), 6),
        "peak_abs_rel_diff_median": round(float(np.median(pk_abs)), 6),
        "err_vs_truth_bias": round(float(err.mean()), 6),
        "err_vs_truth_mae": round(float(np.abs(err).mean()), 6),
        "err_vs_truth_rmse": round(float(np.sqrt(np.mean(err ** 2))), 6),
        "err_vs_truth_max_abs": round(float(np.abs(err).max()), 6),
        "spearman_vs_truth_dl": round(_safe_spearman(dl_v, dl_truth), 5),
    }


def main() -> None:
    require_hash_seed()
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(fm.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fm.SEED)
    np.random.seed(fm.SEED)

    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, [3, 3])
    open7_raw = json.loads(OPEN7_RAW_PATH.read_text())
    grid = rl.build_solar_grid(mode="12d", dt_hours=1.0, min_elev_deg=10.0)
    assert int(grid["n_times"]) == 116, grid["n_times"]

    out: dict[str, Any] = {
        "experiment": "Open7_7a_E1_Backfill",
        "pythonhashseed": require_hash_seed(),
        "source_open7_raw": str(OPEN7_RAW_PATH),
        "n_rays": 100,
        "solar_grid": {"mode": "12d", "dt_hours": 1.0, "min_elev_deg": 10.0, "n_times": 116},
        "sunshape": {"type": GAUSS_H0[0], "params": GAUSS_H0[1]},
        "scale": 1.0,
        "splits": {},
    }

    for split in SPLITS:
        ts = time.perf_counter()
        val_ids = sl.get_split_ids(split, ("val",), allow_test=False, apply_defl_qc=True)
        sl.assert_no_leakage(split, val_ids, allowed_roles=("val",), allow_test=False, apply_defl_qc=True)
        o7_sp = open7_raw["splits"][split]
        assert list(o7_sp["mirror_ids"]) == val_ids, f"Val ID mismatch on {split}"
        pm_100 = o7_sp["receiver_7a"]["by_scale"]["1.00"]["per_mirror"]

        sc = build_split_scenario(val_ids, manifest, cache, n_rays=100, device=device, use_fitted=False)
        hg = sc.heliostat_field.heliostat_groups[0]
        hg_names = list(hg.names)
        assert set(hg_names) == set(val_ids), (split, len(hg_names), len(val_ids))

        cp_variants: dict[str, torch.Tensor] = {
            "ideal": torch.stack([cache["mirrors"][h]["ideal_cp"] for h in hg_names], dim=0),
        }
        for vname in E1_VARIANTS:
            sp_pt = E1_SURF_DIR / f"e1_{vname}_{split}_K10_cp.pt"
            assert sp_pt.exists(), f"Missing E1 K=10 surface file: {sp_pt}"
            sd = torch.load(sp_pt, map_location="cpu", weights_only=False)
            assert sd["split"] == split and int(sd["k_shot"]) == 10 and list(sd["nurbs_degrees"]) == [3, 3]
            s_ids = list(sd["mirror_ids"])
            assert s_ids == val_ids, f"E1 mirror_ids mismatch for {vname}/{split}"
            idx_map = {h: i for i, h in enumerate(s_ids)}
            cp_raw = sd["final_cp"][:, 0]  # [N, 4, 7, 7, 3]
            cp_variants[vname] = torch.stack([cp_raw[idx_map[h]] for h in hg_names], dim=0)

        tr = rl.trace_receiver_grid(
            sc,
            cp_variants,
            grid,
            GAUSS_H0[0],
            GAUSS_H0[1],
            device,
            use_axis_center=False,
            batch_size=16,
            seed=fm.SEED,
        )
        v_res = tr["variants"]

        # Exact parity check against Job 9352 Open #7 Val ideal reference
        max_eta_diff = 0.0
        max_pk_diff = 0.0
        for i, h in enumerate(hg_names):
            ref_eta = float(pm_100[h]["eta_ideal_w"])
            ref_pk = float(pm_100[h]["peak_ideal_w"])
            max_eta_diff = max(max_eta_diff, abs(float(v_res["ideal"]["eta_weighted"][i]) - ref_eta))
            max_pk_diff = max(max_pk_diff, abs(float(v_res["ideal"]["peak_weighted"][i]) - ref_pk))
        assert max_eta_diff < 5e-6, f"Ideal eta parity mismatch [{split}]: {max_eta_diff}"
        assert max_pk_diff < 5e-5, f"Ideal peak parity mismatch [{split}]: {max_pk_diff}"

        idx_by_h = {h: i for i, h in enumerate(hg_names)}
        dl_truth = np.array([float(pm_100[h]["dl_truth_w"]) for h in val_ids], dtype=np.float64)

        per_mirror: dict[str, dict[str, Any]] = {}
        summaries: dict[str, dict[str, Any]] = {}
        for vname in E1_VARIANTS:
            eta_w_arr, dl_w_arr, pk_rel_arr, pk_abs_arr = [], [], [], []
            for h in val_ids:
                i = idx_by_h[h]
                e_id_w = float(v_res["ideal"]["eta_weighted"][i])
                e_v_w = float(v_res[vname]["eta_weighted"][i])
                e_id_u = float(v_res["ideal"]["eta_unweighted"][i])
                e_v_u = float(v_res[vname]["eta_unweighted"][i])
                pk_id = float(v_res["ideal"]["peak_weighted"][i])
                pk_v = float(v_res[vname]["peak_weighted"][i])
                dl_w = e_id_w - e_v_w
                pk_r = (pk_v - pk_id) / max(pk_id, 1e-12)
                pk_a = abs(pk_v - pk_id) / max(pk_id, 1e-12)
                eta_w_arr.append(e_v_w)
                dl_w_arr.append(dl_w)
                pk_rel_arr.append(pk_r)
                pk_abs_arr.append(pk_a)
                per_mirror.setdefault(h, {})[vname] = {
                    "eta_w": round(e_v_w, 6),
                    "dl_w": round(dl_w, 6),
                    "eta_u": round(e_v_u, 6),
                    "dl_u": round(e_id_u - e_v_u, 6),
                    "peak_w": round(pk_v, 6),
                    "peak_rel_diff_w": round(pk_r, 6),
                    "peak_abs_rel_diff_w": round(pk_a, 6),
                }
            summaries[vname] = _summarize_against_truth(
                np.array(eta_w_arr, dtype=np.float64),
                np.array(dl_w_arr, dtype=np.float64),
                np.array(pk_rel_arr, dtype=np.float64),
                np.array(pk_abs_arr, dtype=np.float64),
                dl_truth,
            )

        el = round(time.perf_counter() - ts, 2)
        out["splits"][split] = {
            "n_mirrors": len(val_ids),
            "mirror_ids": val_ids,
            "elapsed_s": el,
            "ideal_parity_max_eta_diff": max_eta_diff,
            "ideal_parity_max_peak_diff": max_pk_diff,
            "summaries": summaries,
            "per_mirror": per_mirror,
        }
        print(
            f"[{split}] done in {el:.1f}s (ideal_eta_diff={max_eta_diff:.2e}): "
            f"A1_tuned dl={summaries['a1_tuned']['dl_mean']:.5f} (MAE={summaries['a1_tuned']['err_vs_truth_mae']:.5f}, rho={summaries['a1_tuned']['spearman_vs_truth_dl']:.4f}) | "
            f"A2_tuned dl={summaries['a2_tuned']['dl_mean']:.5f} (MAE={summaries['a2_tuned']['err_vs_truth_mae']:.5f}, rho={summaries['a2_tuned']['spearman_vs_truth_dl']:.4f})",
            flush=True,
        )

    out["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {OUT_PATH} ({out['total_elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
