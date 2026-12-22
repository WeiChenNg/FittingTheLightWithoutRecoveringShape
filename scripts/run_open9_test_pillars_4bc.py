"""Open #9 Test runner for Prior-Mean/DeflRef baselines (H0 & H6), EP-2 (#4b K=1,2,5,10), and EP-3 (#4c K=1,2,5,10 + CRN).

SEALED BY DEFAULT: requires --allow-test (and --prereg-ref + clean git tree when formal).
Reuses:
  - Frozen per-split H6 and (d, beta) verified against protocol 9-2.2
  - Full-Train PCA prior & Prior-Mean (zero Val/Test leakage)
  - Archived Test frame_ids (9-1.2 step 3) with strict train/unseen disjointness
  - K=10 real-photo (#4b) MAP-300 surfaces directly from run_open9_test_p1.py (zero duplicate compute, 9-3)
  - run_audit_4b.run_pca_map_with_conv, run_sim2sim_val.evaluate_k10_optimizer_diagnostic, and
    run_open4_val.evaluate_unseen_flux_and_uncertainty for exact parity with Val rules.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward_models as fm  # noqa: E402  (import first: artist-csp circular import)
import analyze_open9_p1 as a9  # noqa: E402
import e1_peer_a as e1  # noqa: E402
import pca_prior as pp  # noqa: E402
import run_open8_homotopy_train as r8  # noqa: E402
import run_open9_test_p1 as r9  # noqa: E402
import split_loader as sl  # noqa: E402
from artist.nurbs.surfaces import NURBSSurfaces  # noqa: E402
from artist.nurbs.utils import create_nurbs_evaluation_grid  # noqa: E402
from artist.optim.loss import KLDivergenceLoss  # noqa: E402
from code_version import require_clean_tree  # noqa: E402
from run_audit_4b import CONV_TOL, MAP_STEPS_PRIMARY, SPLITS, attach_unified_3d_metrics, require_hash_seed, run_pca_map_with_conv  # noqa: E402
from run_gate_a import N_DRAWS, N_RAYS_EVAL, N_RAYS_OPT  # noqa: E402
from run_gate_b import build_split_scenario, load_mirror_cal_batch, trace_one_mirror_in_group  # noqa: E402
from run_kcurve_val import KS, MAP_ETA  # noqa: E402
from run_open4_val import build_chunk_scenarios, evaluate_3d_uncertainty, evaluate_unseen_flux_and_uncertainty  # noqa: E402
from run_sim2sim_val import DIAG_SEED, OPT_SEED, SYNTH_SEED, evaluate_k10_optimizer_diagnostic, evaluate_train_kl_synth  # noqa: E402

assert len({OPT_SEED, SYNTH_SEED, DIAG_SEED}) == 3


# ----------------------------------------------------------------------------- pure helpers
def extract_p1_alpha1_surfaces(
    p1_surf_path: Path,
    active_ids: list[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble [N, 4, 8, 8, 3] alpha=1 MAP-300 cp and [N, d] theta from run_open9_test_p1.py surface store."""
    if not p1_surf_path.exists():
        raise FileNotFoundError(f"Missing P-1 surface checkpoint (run run_open9_test_p1.py first): {p1_surf_path}")
    store = torch.load(p1_surf_path, map_location="cpu", weights_only=False)
    cp_by_id: dict[str, torch.Tensor] = {}
    th_by_id: dict[str, torch.Tensor] = {}
    for _, batch in sorted(store["batches"].items(), key=lambda kv: int(kv[0])):
        bids = list(batch["batch_ids"])
        cps = batch["by_alpha"]["1"]["cp"]
        ths = batch["by_alpha"]["1"]["theta"]
        for i, h in enumerate(bids):
            cp_by_id[h] = cps[i]
            th_by_id[h] = ths[i]
    missing = [h for h in active_ids if h not in cp_by_id]
    if missing:
        raise KeyError(f"P-1 surface checkpoint missing {len(missing)} active mirrors: {missing[:5]}")
    return (
        torch.stack([cp_by_id[h] for h in active_ids], dim=0),
        torch.stack([th_by_id[h] for h in active_ids], dim=0),
    )


def build_real_k_tensors(
    active_ids: list[str],
    k_draws_by_mirror: dict[str, dict[str, list[list[str]]]],
    manifest: dict[str, Any],
    sc_parse: Any,
    k: int,
    n_draws_use: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, list[list[str]]]]:
    batches: dict[str, list[torch.Tensor]] = {"gt": [], "inc": [], "tidx": [], "tc": []}
    frame_ids: dict[str, list[list[str]]] = {}
    for hid in active_ids:
        cal_by_id = {str(c["id"]): c for c in manifest["heliostats"][hid]["calibrations"]}
        draws_fids = [[str(fid) for fid in d] for d in k_draws_by_mirror[hid][str(k)][:n_draws_use]]
        assert len(draws_fids) == n_draws_use, (hid, k, len(draws_fids), n_draws_use)
        frame_ids[hid] = draws_fids
        for d in draws_fids:
            assert len(d) == k, (hid, k, len(d))
            cd = load_mirror_cal_batch(hid, [cal_by_id[fid] for fid in d], sc_parse, device)
            for key in batches:
                batches[key].append(cd[key])
    return {key: torch.cat(v, dim=0).to(device) for key, v in batches.items()}, frame_ids


def compute_test_baselines_h0_h6(
    split: str,
    active_ids: list[str],
    unseen_fids: dict[str, list[str]],
    prior: pp.PCAGaussianPrior,
    fwd_h6_cfg: dict[str, Any],
    manifest: dict[str, Any],
    cache: dict[str, Any],
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Compute Ideal, full-Train Prior-Mean, and DeflRef 3D & unseen-angle flux under H0 and H6."""
    sc_ev = build_split_scenario(active_ids, manifest, cache, n_rays=N_RAYS_EVAL, device=device, use_fitted=False)
    hg = sc_ev.heliostat_field.heliostat_groups[0]
    assert list(hg.names) == active_ids
    deg = hg.nurbs_degrees
    fm.assert_cache_degrees_match(cache, deg)

    gt_cp = torch.stack([cache["mirrors"][h]["fitted_cp"] for h in active_ids], dim=0)
    id_cp = torch.stack([cache["mirrors"][h]["ideal_cp"] for h in active_ids], dim=0)
    pm_cp = r8.prior_mean_cp(active_ids, cache, prior)
    cant = torch.stack([cache["mirrors"][h]["canting"] for h in active_ids], dim=0)
    tr = torch.stack([cache["mirrors"][h]["facet_translations"] for h in active_ids], dim=0)

    unseen_cal = {
        h: load_mirror_cal_batch(
            h, [{str(c["id"]): c for c in manifest["heliostats"][h]["calibrations"]}[fid] for fid in unseen_fids[h]],
            sc_ev, device,
        )
        for h in active_ids
    }
    eval_pts = (
        create_nurbs_evaluation_grid(torch.tensor(fm.SURF_PTS, device=device), device=device)
        .unsqueeze(0).unsqueeze(0).expand(len(active_ids), 4, -1, -1)
    )

    out: dict[str, dict[str, Any]] = {}
    for fwd_h, fwd_cfg in (("H0", e1.H0_CFG), ("H6", fwd_h6_cfg)):
        bal: dict[str, Any] = {}
        for name, cp_t in (("ideal", id_cp), ("prior_mean", pm_cp), ("defl_ref", gt_cp)):
            m3 = fm.compute_surface_3d_metrics(cp_t, gt_cp, cant, tr, deg, device)
            pm_dict: dict[str, dict[str, float]] = {}
            with torch.no_grad():
                pts, nrms = NURBSSurfaces(deg, cp_t.to(device), device=device).calculate_surface_points_and_normals(
                    eval_pts, canting=hg.canting, facet_translations=hg.facet_translations, device=device
                )
                hg.surface_points = pts.reshape(len(active_ids), -1, 4)
                hg.surface_normals = nrms.reshape(len(active_ids), -1, 4)
                for i, hid in enumerate(active_ids):
                    cd = unseen_cal[hid]
                    raw = trace_one_mirror_in_group(
                        sc_ev, i, len(active_ids), cd, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=fm.SEED
                    )
                    pred = fm.apply_post_optics(raw, fwd_h, fwd_cfg["post_params"])
                    fl = fm.summarize_mirror_metrics(fm.compute_flux_metrics_per_image(pred, cd["gt"].to(device)))
                    pm_dict[hid] = {
                        **fl,
                        "normal_rmse_mrad": round(float(m3["normal_rmse_mrad"][i]), 6),
                        "surf_z_mae_mm": round(float(m3["surf_z_mae_mm"][i]), 6),
                        "normal_rmse_detilt_mrad": round(float(m3["normal_rmse_detilt_mrad"][i]), 6),
                        "surf_z_mae_detilt_mm": round(float(m3["surf_z_mae_detilt_mm"][i]), 6),
                    }
            bal[name] = {"per_mirror": pm_dict}
        out[fwd_h] = {
            "split": split,
            "roles": ["test"],
            "locked_forward_hypothesis": fwd_h,
            "locked_forward_config": fwd_cfg,
            "mirror_ids": active_ids,
            "unseen_balanced_frame_ids": unseen_fids,
            "balanced": bal,
        }
    return out


def render_test_synthetic_pools(
    active_ids: list[str],
    train_fids: dict[str, list[str]],
    unseen_fids: dict[str, list[str]],
    manifest: dict[str, Any],
    sc_synth: Any,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, torch.Tensor]], float]:
    """Render observation-noise-free synthetic flux from deg-[3,3] fitted_cp for locked train(10) & unseen pools."""
    train_pools: dict[str, dict[str, Any]] = {}
    unseen_pools: dict[str, dict[str, torch.Tensor]] = {}
    kl_fn = KLDivergenceLoss()
    self_check_kl = -1.0

    with torch.no_grad():
        for vi, hid in enumerate(active_ids):
            cal_by_id = {str(c["id"]): c for c in manifest["heliostats"][hid]["calibrations"]}
            tr_ids = train_fids[hid]
            u_ids = unseen_fids[hid]
            fm.assert_disjoint_frame_ids(tr_ids, u_ids, label=f"test_4c/{hid}")

            tr_frames = [cal_by_id[fid] for fid in tr_ids]
            cd_tr = load_mirror_cal_batch(hid, tr_frames, sc_synth, device)
            raw_tr = trace_one_mirror_in_group(
                sc_synth, vi, len(active_ids), cd_tr, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=SYNTH_SEED
            )
            synth_tr = fm.apply_post_optics(raw_tr, fwd_h, fwd_cfg["post_params"]).detach().cpu()
            if vi == 0:
                raw_tr2 = trace_one_mirror_in_group(
                    sc_synth, vi, len(active_ids), cd_tr, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=SYNTH_SEED
                )
                synth_tr2 = fm.apply_post_optics(raw_tr2, fwd_h, fwd_cfg["post_params"]).detach().cpu()
                self_check_kl = float(kl_fn(prediction=synth_tr2, ground_truth=synth_tr, reduction_dimensions=(1, 2)).mean().item())
                assert abs(self_check_kl) < 1e-6, f"Synthetic self-check KL={self_check_kl}"

            train_pools[hid] = {
                "frames": tr_frames,
                "frame_ids": tr_ids,
                "id_to_idx": {fid: i for i, fid in enumerate(tr_ids)},
                "gt": synth_tr,
                "inc": cd_tr["inc"].cpu(),
                "tidx": cd_tr["tidx"].cpu(),
                "tc": cd_tr["tc"].cpu(),
            }

            cd_te = load_mirror_cal_batch(hid, [cal_by_id[fid] for fid in u_ids], sc_synth, device)
            raw_te = trace_one_mirror_in_group(
                sc_synth, vi, len(active_ids), cd_te, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=SYNTH_SEED
            )
            synth_te = fm.apply_post_optics(raw_te, fwd_h, fwd_cfg["post_params"]).detach().cpu()
            unseen_pools[hid] = {"gt": synth_te, "inc": cd_te["inc"].cpu(), "tidx": cd_te["tidx"].cpu(), "tc": cd_te["tc"].cpu()}

    return train_pools, unseen_pools, self_check_kl


def build_synth_k_tensors(
    active_ids: list[str],
    train_pools: dict[str, dict[str, Any]],
    k_draws_by_mirror: dict[str, dict[str, list[list[str]]]],
    k: int,
    n_draws_use: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, list[list[str]]]]:
    batches: dict[str, list[torch.Tensor]] = {"gt": [], "inc": [], "tidx": [], "tc": []}
    frame_ids: dict[str, list[list[str]]] = {}
    for hid in active_ids:
        pool = train_pools[hid]
        id_to_pos = pool["id_to_idx"]
        draws_fids = [[str(fid) for fid in d] for d in k_draws_by_mirror[hid][str(k)][:n_draws_use]]
        frame_ids[hid] = draws_fids
        for d in draws_fids:
            idx = torch.tensor([id_to_pos[fid] for fid in d], dtype=torch.long)
            for key in batches:
                batches[key].append(pool[key][idx])
    return {key: torch.cat(v, dim=0).to(device) for key, v in batches.items()}, frame_ids


# ----------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="Open #9 Test runner for baselines (H0/H6), EP-2 (#4b), EP-3 (#4c) (SEALED).")
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--allow-test", action="store_true", default=False)
    ap.add_argument("--prereg-ref", default=None)
    ap.add_argument("--frame-splits", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=r9.TEST_MANIFEST_PATH)
    ap.add_argument("--cache", type=Path, default=r9.TEST_CACHE_PATH)
    ap.add_argument("--qc-path", type=Path, default=r9.TEST_QC_PATH)
    ap.add_argument("--out-dir", type=Path, default=r9.OUT_DIR)
    ap.add_argument("--p1-surfaces", type=Path, default=None, help="Override path to open9_p1_{split}_test_cp.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    formal = not args.smoke
    r9.require_test_unsealed(args.allow_test, formal=formal, prereg_ref=args.prereg_ref)
    hash_seed = require_hash_seed()
    code_ver = require_clean_tree(formal=formal)

    device = torch.device(args.device)
    torch.manual_seed(OPT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(OPT_SEED)
    np.random.seed(OPT_SEED)

    fwd_h, fwd_cfg, d_lat, beta, src_path = r9.load_frozen_split_config(args.split)
    test_ids = sl.get_split_ids(args.split, ("test",), allow_test=args.allow_test, qc_path=args.qc_path)
    train_ids = r9.assert_test_role_isolation(args.split, test_ids, allow_test=args.allow_test, qc_path=args.qc_path)
    r9.verify_frozen_split_config(args.split, fwd_h, fwd_cfg, d_lat, beta, n_train=len(train_ids))

    active_ids, train_fids, unseen_fids, k_draws, excluded = r9.load_archived_frame_splits_full(args.frame_splits, test_ids)
    manifest = json.loads(args.manifest.read_text())
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, [3, 3])
    prior = pp.fit_pca_prior(args.split, cache, d_lat, mode="pca", exclude_ids=None)
    assert prior.n_train == len(train_ids)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "surfaces").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. H0 and H6 baselines (Ideal, Prior-Mean, DeflRef) on Test
    print(f"=== Open #9 Test baselines H0/H6 [{args.split} | n={len(active_ids)}] ===", flush=True)
    baselines = compute_test_baselines_h0_h6(args.split, active_ids, unseen_fids, prior, fwd_cfg, manifest, cache, device)
    for tag_h in ("H0", "H6"):
        baselines[tag_h]["code_version"] = code_ver
        baselines[tag_h]["prereg_ref"] = args.prereg_ref
        baselines[tag_h]["pythonhashseed"] = hash_seed
        (args.out_dir / f"baselines_{args.split}_{tag_h}_test.json").write_text(json.dumps(baselines[tag_h], indent=2) + "\n")

    # 2. EP-2 (#4b real-photo MAP-300 for K in {1, 2, 5, 10}; K=10 reuses run_open9_test_p1.py surfaces)
    sc_ev = build_split_scenario(active_ids, manifest, cache, n_rays=N_RAYS_EVAL, device=device, use_fitted=True)
    deg = sc_ev.heliostat_field.heliostat_groups[0].nurbs_degrees.detach().clone()
    sc_diag = build_split_scenario(active_ids, manifest, cache, n_rays=N_RAYS_EVAL, device=device, use_fitted=False)
    unseen_real = {
        h: load_mirror_cal_batch(
            h, [{str(c["id"]): c for c in manifest["heliostats"][h]["calibrations"]}[fid] for fid in unseen_fids[h]],
            sc_ev, device,
        )
        for h in active_ids
    }
    p1_surf_path = args.p1_surfaces or (args.out_dir / "surfaces" / f"open9_p1_{args.split}_test_cp.pt")
    cp_k10_p1, th_k10_p1 = extract_p1_alpha1_surfaces(p1_surf_path, active_ids)

    chunks_5 = build_chunk_scenarios(active_ids, 3, N_DRAWS, 1, manifest, N_RAYS_OPT, device)
    chunks_1 = build_chunk_scenarios(active_ids, 3, 1, 1, manifest, N_RAYS_OPT, device)

    ep2_by_k: dict[str, Any] = {}
    ep2_surfs: dict[str, Any] = {"split": args.split, "mirror_ids": active_ids, "nurbs_degrees": [3, 3], "by_k": {}}
    for k in KS:
        n_d = 1 if k == 10 else N_DRAWS
        ch_map = chunks_1 if k == 10 else chunks_5
        if k == 10:
            cp_map = cp_k10_p1.unsqueeze(1).unsqueeze(1)  # [N, 1, 1, 4, 8, 8, 3]
            th_map = th_k10_p1.unsqueeze(1)
            fids_k = {h: [train_fids[h]] for h in active_ids}
            opt_t = 0.0
        else:
            tk, fids_k = build_real_k_tensors(active_ids, k_draws, manifest, sc_ev, k, n_d, device)
            mres = run_pca_map_with_conv(
                ch_map, active_ids, cache, prior, tk, k, n_d, fwd_h, fwd_cfg, beta,
                MAP_STEPS_PRIMARY, MAP_STEPS_PRIMARY, MAP_ETA, CONV_TOL, device,
            )
            cp_map = mres["cp_300"]
            th_map = mres["theta_300"]
            opt_t = mres["opt_time_300_s"]
        geom = evaluate_3d_uncertainty(cp_map, active_ids, cache, deg, device)
        full = evaluate_unseen_flux_and_uncertainty(cp_map, ch_map, active_ids, unseen_real, geom, fwd_h, fwd_cfg, device)
        attach_unified_3d_metrics(cp_map, active_ids, cache, deg, full, device)
        ep2_by_k[str(k)] = {
            "k": k, "n_draws": n_d, "frame_ids": fids_k,
            "reused_from_p1": (k == 10), "opt_time_s": opt_t,
            "map": {"per_mirror": full},
        }
        ep2_surfs["by_k"][str(k)] = {"cp": cp_map.cpu(), "theta": th_map.cpu()}
        print(f"  [EP-2 #4b K={k}] mean 3D={np.mean([full[h]['normal_rmse_mrad'] for h in active_ids]):.4f} mrad", flush=True)

    ep2_out = {
        "experiment": "open9_test_ep2_4b",
        "protocol_doc": "docs/OPEN9_TEST_PREREG_DRAFT.md",
        "prereg_ref": args.prereg_ref,
        "code_version": code_ver,
        "pythonhashseed": hash_seed,
        "split": args.split,
        "roles": ["test"],
        "nurbs_degrees": [3, 3],
        "forward_hypothesis": fwd_h,
        "forward_config": fwd_cfg,
        "config_source": str(src_path),
        "latent_dim": d_lat,
        "beta": beta,
        "mirror_ids": active_ids,
        "excluded_insufficient_frames": excluded,
        "unseen_frame_ids": unseen_fids,
        "by_k": ep2_by_k,
    }
    (args.out_dir / f"ep2_4b_{args.split}_test.json").write_text(json.dumps(ep2_out, indent=2) + "\n")
    torch.save(ep2_surfs, args.out_dir / "surfaces" / f"ep2_4b_{args.split}_test_cp.pt")

    # 3. EP-3 (#4c synthetic MAP-300 for K in {1, 2, 5, 10} + K=10 CRN DIAG_SEED=20042 diagnostic)
    print(f"=== Open #9 Test EP-3 #4c [{args.split} | n={len(active_ids)}] ===", flush=True)
    train_pools, unseen_synth, self_check_kl = render_test_synthetic_pools(
        active_ids, train_fids, unseen_fids, manifest, sc_ev, fwd_h, fwd_cfg, device
    )
    ep3_by_k: dict[str, Any] = {}
    ep3_surfs: dict[str, Any] = {"split": args.split, "mirror_ids": active_ids, "nurbs_degrees": [3, 3], "by_k": {}}
    crn_diag: dict[str, Any] = {}
    for k in KS:
        n_d = 1 if k == 10 else N_DRAWS
        ch_map = chunks_1 if k == 10 else chunks_5
        tk_s, fids_k = build_synth_k_tensors(active_ids, train_pools, k_draws, k, n_d, device)
        mres = run_pca_map_with_conv(
            ch_map, active_ids, cache, prior, tk_s, k, n_d, fwd_h, fwd_cfg, beta,
            MAP_STEPS_PRIMARY, MAP_STEPS_PRIMARY, MAP_ETA, CONV_TOL, device,
        )
        cp_map = mres["cp_300"]
        th_map = mres["theta_300"]
        geom = evaluate_3d_uncertainty(cp_map, active_ids, cache, deg, device)
        full = evaluate_unseen_flux_and_uncertainty(cp_map, ch_map, active_ids, unseen_synth, geom, fwd_h, fwd_cfg, device)
        attach_unified_3d_metrics(cp_map, active_ids, cache, deg, full, device)
        tr_kl = evaluate_train_kl_synth(cp_map, active_ids, train_pools, fids_k, sc_diag, fwd_h, fwd_cfg, device)
        for h in active_ids:
            full[h]["train_kl_synth"] = tr_kl[h]
        ep3_by_k[str(k)] = {
            "k": k, "n_draws": n_d, "frame_ids": fids_k, "opt_time_s": mres["opt_time_300_s"],
            "train_kl_synth_mean": round(float(np.mean(list(tr_kl.values()))), 6),
            "map": {"per_mirror": full},
        }
        ep3_surfs["by_k"][str(k)] = {"cp": cp_map.cpu(), "theta": th_map.cpu()}
        if k == 10:
            cp_diag = cp_map.expand(-1, N_DRAWS, -1, -1, -1, -1, -1) if cp_map.shape[1] == 1 else cp_map
            crn_diag = evaluate_k10_optimizer_diagnostic(
                cp_diag, active_ids, cache, prior, train_pools, sc_diag, deg, fwd_h, fwd_cfg, beta, device
            )
        print(f"  [EP-3 #4c K={k}] mean 3D={np.mean([full[h]['normal_rmse_mrad'] for h in active_ids]):.4f} mrad", flush=True)

    ep3_out = {
        "experiment": "open9_test_ep3_4c",
        "protocol_doc": "docs/OPEN9_TEST_PREREG_DRAFT.md",
        "prereg_ref": args.prereg_ref,
        "code_version": code_ver,
        "pythonhashseed": hash_seed,
        "split": args.split,
        "roles": ["test"],
        "nurbs_degrees": [3, 3],
        "forward_hypothesis": fwd_h,
        "forward_config": fwd_cfg,
        "latent_dim": d_lat,
        "beta": beta,
        "opt_seed": OPT_SEED,
        "synth_seed": SYNTH_SEED,
        "diag_seed": DIAG_SEED,
        "synth_self_check_kl": self_check_kl,
        "mirror_ids": active_ids,
        "unseen_frame_ids": unseen_fids,
        "by_k": ep3_by_k,
        "k10_optimizer_diagnostic_crn": crn_diag,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / f"ep3_4c_{args.split}_test.json").write_text(json.dumps(ep3_out, indent=2) + "\n")
    torch.save(ep3_surfs, args.out_dir / "surfaces" / f"ep3_4c_{args.split}_test_cp.pt")
    print(f"Saved EP-2 & EP-3 Test outputs for {args.split} ({ep3_out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
