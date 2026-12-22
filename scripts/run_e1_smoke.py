"""E1 train-only smoke test (docs/E1_PREREG_DRAFT.md 6-7): ray-count comparison, convergence profile, & GPU timing.

STRICTLY TRAIN-ONLY:
- Uses 6 QC-passed pure-Train mirrors spanning 25.3 m to 257.3 m (AA36, AG37, AJ37, AM35, AP41, BD73).
- Hard runtime assertion verifies ZERO Val, ZERO Test, ZERO Pilot mirrors across ALL THREE splits
  (id_random, near_far, east_west).
- Compares N_RAYS_OPT in {20, 100, 1500} at K=10 (A1 H0, Peer A default lr=1e-4, w_reg=0.2, 2500 epochs).
- Logs every 100 epochs: training L1 loss, relative 100-epoch loss change, max 100-epoch & 1-step |dz| (mm),
  and descriptive 3D normal RMSE (primary & R8 detilt) + unseen-angle H0 KL to calibrate tau_cp and N_RAYS_OPT.
- Optionally runs a 100-epoch batched throughput benchmark (M=1, 6, 32) for exact dual-4090 budget accounting.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_peer_a as e1
import forward_models as fm
import split_loader as sl
from artist.nurbs.surfaces import NURBSSurfaces
from artist.nurbs.utils import create_nurbs_evaluation_grid
from run_gate_a import MANIFEST_PATH, N_RAYS_EVAL
from run_gate_b import load_mirror_cal_batch, trace_one_mirror_in_group

DEG3_CACHE_PATH = Path("data/clean_pool/nurbs_8x8_deg3_cache.pt")
SMOKE_MIRRORS = ("AA36", "AG37", "AJ37", "AM35", "AP41", "BD73")


def require_hash_seed() -> str:
    hs = os.environ.get("PYTHONHASHSEED")
    if hs is None or hs == "random":
        raise RuntimeError("PYTHONHASHSEED must be explicitly fixed (e.g. PYTHONHASHSEED=0).")
    return hs


def assert_pure_train_smoke_mirrors(mirror_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Hard guard: smoke mirrors must NEVER be Val, Test, or Pilot in ANY of the 3 splits."""
    tables = {s: sl.load_split_table(s) for s in ("id_random", "near_far", "east_west")}
    qc_id_train = set(sl.get_split_ids("id_random", ("train",)))
    meta: dict[str, dict[str, Any]] = {}
    for hid in mirror_ids:
        assert hid in qc_id_train, f"{hid} is not a QC-passed id_random Train mirror!"
        roles = {}
        for s, tbl in tables.items():
            role = tbl[hid]["split"]
            assert role not in ("val", "test", "excluded_pilot"), f"LEAKAGE BLOCKED: {hid} has role {role!r} in {s}!"
            roles[s] = role
        meta[hid] = {"r_m": round(float(tables["id_random"][hid]["r_m"]), 2), "roles": roles}
    return meta


def load_smoke_mirror_pools(
    mirror_ids: list[str],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    sc_parse: Any,
    device: torch.device,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, dict[str, torch.Tensor]], dict[str, list[str]], dict[str, list[str]]]:
    """Load deterministic K=10 balanced train & disjoint unseen test pools per smoke mirror."""
    tr_map: dict[str, dict[str, torch.Tensor]] = {}
    te_map: dict[str, dict[str, torch.Tensor]] = {}
    tr_fids: dict[str, list[str]] = {}
    te_fids: dict[str, list[str]] = {}
    for hid in mirror_ids:
        hinfo = manifest["heliostats"][hid]
        best_dt = cache["mirrors"][hid]["best_defl_datetime"]
        sp = sl.build_paint_official_frame_splits(
            hid, hinfo["calibrations"], best_dt, split_type="balanced", window_days=180.0
        )
        tr_frames = sorted(sp["train"], key=lambda c: str(c["id"]))[:10]
        assert len(tr_frames) == 10, (hid, len(tr_frames))
        t_ids = [str(c["id"]) for c in tr_frames]
        t_set = set(t_ids)
        te_frames = [c for c in sp["test"] if str(c["id"]) not in t_set]
        te_frames = sorted(te_frames, key=lambda c: (float(c["sun_azimuth"]), float(c["sun_elevation"]), str(c["id"])))
        u_ids = [str(c["id"]) for c in te_frames]
        fm.assert_disjoint_frame_ids(t_ids, u_ids, label=f"e1_smoke/{hid}")
        tr_fids[hid] = t_ids
        te_fids[hid] = u_ids
        tr_map[hid] = load_mirror_cal_batch(hid, tr_frames, sc_parse, device)
        te_map[hid] = load_mirror_cal_batch(hid, te_frames, sc_parse, device)
    return tr_map, te_map, tr_fids, te_fids


def eval_7x7_snapshot(
    snap_cp: torch.Tensor,           # [M, 4, 7, 7, 3] CPU
    m_ids: list[str],
    cache: dict[str, Any],
    sc_eval: Any,
    te_map: dict[str, dict[str, torch.Tensor]],
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Descriptive evaluation of 7x7 snapshot: 3D vs deg-[3,3] 8x8 truth (primary + R8) & unseen H0 KL/FluxAcc."""
    hg = sc_eval.heliostat_field.heliostat_groups[0]
    gt_cp = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in m_ids], dim=0)
    cant = torch.stack([cache["mirrors"][h]["canting"] for h in m_ids], dim=0)
    tr = torch.stack([cache["mirrors"][h]["facet_translations"] for h in m_ids], dim=0)
    m3 = fm.compute_surface_3d_metrics(snap_cp, gt_cp, cant, tr, hg.nurbs_degrees, device)

    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0).unsqueeze(0)
        .expand(len(m_ids), hg.number_of_facets_per_heliostat, -1, -1)
    )
    out: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        pts, nrms = NURBSSurfaces(hg.nurbs_degrees, snap_cp.to(device), device=device).calculate_surface_points_and_normals(
            eval_pts, canting=hg.canting, facet_translations=hg.facet_translations, device=device
        )
        hg.surface_points = pts.reshape(len(m_ids), -1, 4)
        hg.surface_normals = nrms.reshape(len(m_ids), -1, 4)
        for vi, hid in enumerate(m_ids):
            cd = te_map[hid]
            raw = trace_one_mirror_in_group(
                sc_eval, vi, len(m_ids), cd, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=fm.SEED
            )
            pred = fm.apply_post_optics(raw, fwd_h, fwd_cfg["post_params"])
            gt_t = cd["gt"].to(device)
            fl = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred, gt_t))
            l1_unseen = float(e1.peer_a_l1_loss(pred, gt_t).mean().item())
            out[hid] = {
                "normal_rmse_mrad": round(float(m3["normal_rmse_mrad"][vi]), 5),
                "surf_z_mae_mm": round(float(m3["surf_z_mae_mm"][vi]), 5),
                "normal_rmse_detilt_mrad": round(float(m3["normal_rmse_detilt_mrad"][vi]), 5),
                "unseen_kl": round(float(fl["kl"]), 5),
                "unseen_flux_acc_pct": round(float(fl["flux_acc_pct"]), 3),
                "unseen_l1": round(l1_unseen, 5),
            }
    return out


def run_ray_sweep(
    mirror_ids: list[str],
    n_rays: int,
    max_epochs: int,
    log_every: int,
    manifest: dict[str, Any],
    cache: dict[str, Any],
    tr_map: dict[str, dict[str, torch.Tensor]],
    te_map: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
    out_path: Path,
    surf_path: Path,
    per_mirror_sequential: bool,
) -> dict[str, Any]:
    """Run A1 (H0) default (lr=1e-4, w_reg=0.2) for n_rays across mirror_ids, checkpointing surfaces."""
    print(
        f"\n=== E1 Smoke Sweep [N_RAYS_OPT={n_rays} | H0 | lr=1e-4 w_reg=0.2 | epochs={max_epochs} | seq={per_mirror_sequential}] ===",
        flush=True,
    )
    results_by_m: dict[str, Any] = {}
    cps_by_m: dict[str, torch.Tensor] = {}

    if out_path.exists() and surf_path.exists():
        prev = json.loads(out_path.read_text())
        if prev.get("n_rays_opt") == n_rays and prev.get("max_epochs") == max_epochs:
            results_by_m = prev.get("per_mirror", {})
            cps_by_m = torch.load(surf_path, map_location="cpu", weights_only=False).get("final_cp", {})
            if results_by_m:
                print(f"  Resuming checkpoint: done={sorted(results_by_m.keys())}", flush=True)

    groups = [[h] for h in mirror_ids] if per_mirror_sequential else [list(mirror_ids)]
    for grp in groups:
        if all(h in results_by_m and h in cps_by_m for h in grp):
            print(f"  [SKIP] {grp} already complete", flush=True)
            continue

        sc_opt, ideal_cp = e1.build_7x7_scenario(grp, manifest, n_rays=n_rays, device=device)
        sc_ev, _ = e1.build_7x7_scenario(grp, manifest, n_rays=N_RAYS_EVAL, device=device)

        gt_k = torch.stack([tr_map[h]["gt"] for h in grp], dim=0)
        inc_k = torch.stack([tr_map[h]["inc"] for h in grp], dim=0)
        tidx_k = torch.stack([tr_map[h]["tidx"] for h in grp], dim=0)
        aim_k = torch.stack([tr_map[h]["tc"] for h in grp], dim=0)

        # Baseline epoch 0 (ideal flat)
        ev0 = eval_7x7_snapshot(ideal_cp.cpu(), grp, cache, sc_ev, te_map, "H0", e1.H0_CFG, device)

        def _cb(ep: int, snap_cp: torch.Tensor) -> dict[str, dict[str, float]]:
            return eval_7x7_snapshot(snap_cp, grp, cache, sc_ev, te_map, "H0", e1.H0_CFG, device)

        run = e1.run_peer_a_batched(
            sc_opt, ideal_cp, gt_k, inc_k, tidx_k, aim_k, "H0", e1.H0_CFG,
            n_rays_opt=n_rays, lr=1e-4, w_reg=0.2, max_epochs=max_epochs,
            log_every=log_every, tau_cp_m=None, seed=fm.SEED, eval_cb=_cb, device=device,
        )

        for i, hid in enumerate(grp):
            traj_m = []
            for rec in run["trajectory"]:
                traj_m.append({
                    "epoch": rec["epoch"],
                    "elapsed_s": rec["elapsed_s"],
                    "l1_flux_loss": rec["l1_flux_loss"][i],
                    "l1_reg_term": rec["l1_reg_term"][i],
                    "total_loss": rec["total_loss"][i],
                    "rel_loss_change_100": rec["rel_loss_change_100"][i],
                    "max_dz_100_mm": rec["max_dz_100_mm"][i],
                    "max_dz_step_mm": rec["max_dz_step_mm"][i],
                    "eval": rec["eval"][hid],
                })
            results_by_m[hid] = {
                "epoch0_ideal": ev0[hid],
                "final": traj_m[-1]["eval"],
                "final_l1_flux": traj_m[-1]["l1_flux_loss"],
                "final_l1_reg": traj_m[-1]["l1_reg_term"],
                "final_rel_loss_change_100": traj_m[-1]["rel_loss_change_100"],
                "final_max_dz_100_mm": traj_m[-1]["max_dz_100_mm"],
                "group_elapsed_s": run["elapsed_s"],
                "per_mirror_equiv_s": round(run["elapsed_s"] / len(grp), 2),
                "peak_vram_gb": run["peak_vram_gb"],
                "k_micro": run["k_micro"],
                "trajectory": traj_m,
            }
            cps_by_m[hid] = run["final_cp"][i].cpu()
            f = traj_m[-1]["eval"]
            print(
                f"  [{hid} | rays={n_rays:4d}] ideal3D={ev0[hid]['normal_rmse_mrad']:.4f} -> "
                f"final3D={f['normal_rmse_mrad']:.4f} (detilt {f['normal_rmse_detilt_mrad']:.4f}) | "
                f"L1_tr={traj_m[-1]['l1_flux_loss']:.4f} reg={traj_m[-1]['l1_reg_term']:.4f} | "
                f"dL100={traj_m[-1]['rel_loss_change_100']} dz100={traj_m[-1]['max_dz_100_mm']:.4f}mm | "
                f"{run['elapsed_s']:.1f}s (VRAM {run['peak_vram_gb']:.2f}GB)",
                flush=True,
            )

        out_obj = {
            "n_rays_opt": n_rays,
            "max_epochs": max_epochs,
            "log_every": log_every,
            "per_mirror_sequential": per_mirror_sequential,
            "mirror_ids": mirror_ids,
            "per_mirror": results_by_m,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        surf_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_obj, indent=2))
        torch.save({"n_rays_opt": n_rays, "final_cp": cps_by_m}, surf_path)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return json.loads(out_path.read_text())


def run_batch_throughput_bench(
    mirror_ids: list[str],
    manifest: dict[str, Any],
    tr_map: dict[str, dict[str, torch.Tensor]],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Measure 100-epoch GPU throughput for realistic E1 batch sizes (M=6, 18, 30 at K=10) for exact GPU-hour budgeting."""
    print("\n=== E1 Batched GPU Throughput Benchmark (100 epochs, K=10, H0) ===", flush=True)
    rows: list[dict[str, Any]] = []
    for n_rays, reps_list in ((20, (1, 3, 5)), (100, (1, 3))):
        for n_reps in reps_list:
            m_sz = len(mirror_ids) * n_reps
            sc, ideal_cp = e1.build_7x7_scenario(mirror_ids, manifest, n_rays=n_rays, device=device, n_reps=n_reps)
            rep_ids = [h for h in mirror_ids for _ in range(n_reps)]
            gt_k = torch.stack([tr_map[h]["gt"] for h in rep_ids], dim=0)
            inc_k = torch.stack([tr_map[h]["inc"] for h in rep_ids], dim=0)
            tidx_k = torch.stack([tr_map[h]["tidx"] for h in rep_ids], dim=0)
            aim_k = torch.stack([tr_map[h]["tc"] for h in rep_ids], dim=0)
            k_micro = 10 if (n_rays == 20 and m_sz <= 18) else (5 if n_rays == 20 else 1)
            run = e1.run_peer_a_batched(
                sc, ideal_cp, gt_k, inc_k, tidx_k, aim_k, "H0", e1.H0_CFG,
                n_rays_opt=n_rays, lr=1e-4, w_reg=0.2, max_epochs=100,
                log_every=100, tau_cp_m=None, seed=fm.SEED, k_micro=k_micro, device=device,
            )
            s_per_2500 = round(run["elapsed_s"] * 25.0, 1)
            row = {
                "n_rays_opt": n_rays,
                "batch_mirrors": m_sz,
                "k_shot": 10,
                "k_micro": run["k_micro"],
                "elapsed_100ep_s": run["elapsed_s"],
                "est_2500ep_s": s_per_2500,
                "est_2500ep_per_mirror_s": round(s_per_2500 / m_sz, 2),
                "peak_vram_gb": run["peak_vram_gb"],
            }
            rows.append(row)
            print(
                f"  [bench rays={n_rays:3d} M={m_sz:2d} k_micro={run['k_micro']:2d}] "
                f"100ep={run['elapsed_s']:.2f}s -> est 2500ep={s_per_2500:.0f}s ({s_per_2500/60.0:.2f}min, "
                f"{row['est_2500ep_per_mirror_s']:.1f}s/mirror) | VRAM={run['peak_vram_gb']:.2f}GB",
                flush=True,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rays", type=int, nargs="*", default=[20, 100])
    ap.add_argument("--max-epochs", type=int, default=2500)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--n-mirrors", type=int, default=6)
    ap.add_argument("--mirror-ids", nargs="+", default=None, help="Explicit subset of SMOKE_MIRRORS")
    ap.add_argument("--bench", action="store_true", help="Also run 100-epoch batched throughput benchmark")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", type=Path, default=Path("results/e1_smoke"))
    args = ap.parse_args()

    hash_seed = require_hash_seed()
    device = torch.device(args.device)
    mirror_ids = list(args.mirror_ids) if args.mirror_ids else list(SMOKE_MIRRORS[: args.n_mirrors])
    meta = assert_pure_train_smoke_mirrors(mirror_ids)

    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, [3, 3])

    sc_parse, _ = e1.build_7x7_scenario(mirror_ids, manifest, n_rays=20, device=device)
    tr_map, te_map, tr_fids, te_fids = load_smoke_mirror_pools(mirror_ids, manifest, cache, sc_parse, device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "smoke_meta.json").write_text(
        json.dumps(
            {
                "pythonhashseed": hash_seed,
                "device": str(device),
                "torch_version": torch.__version__,
                "mirror_ids": mirror_ids,
                "mirror_roles_verified_zero_val_test": meta,
                "train_k10_frame_ids": tr_fids,
                "unseen_balanced_frame_ids": te_fids,
            },
            indent=2,
        )
    )

    for nr in args.rays:
        seq = bool(nr >= 1000)
        run_ray_sweep(
            mirror_ids, nr, args.max_epochs, args.log_every, manifest, cache, tr_map, te_map, device,
            out_path=args.out_dir / f"smoke_rays{nr}.json",
            surf_path=args.out_dir / f"smoke_rays{nr}_cp.pt",
            per_mirror_sequential=seq,
        )

    if args.bench:
        rows = run_batch_throughput_bench(mirror_ids, manifest, tr_map, device)
        (args.out_dir / "throughput_bench.json").write_text(json.dumps(rows, indent=2))

    print("\n=== E1 SMOKE RUN COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
