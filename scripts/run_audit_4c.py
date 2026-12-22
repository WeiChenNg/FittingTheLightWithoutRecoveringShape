"""Audited Open #4c sim-to-sim rerun on deg-[3,3] truth cache (docs/AUDIT_PLAN_truth_degree.md Step 5).

Re-renders observation-noise-free synthetic flux from degree-[3,3] fitted_cp through split-own H6 (N_RAYS_EVAL=100),
reuses exact audited #4b train frame_ids and Step-3 disjoint unseen frame_ids (with zero-overlap assertion),
preserves strict 3-seed isolation (OPT=42, SYNTH=10042, DIAG=20042), saves reconstructed control points (.pt),
and runs the exact pre-registered 4c-2/4c-3/4c-4 verdict & diagnostics against audited #4b & deg-[3,3] Prior-Mean.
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
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_kcurve as ak
import analyze_sim2sim as a4c
import forward_models as fm
import pca_prior as pp
import split_loader as sl
from artist.optim.loss import KLDivergenceLoss
from run_audit_4b import (
    CONV_TOL,
    DEG3_CACHE_PATH,
    MAP_STEPS_PRIMARY,
    PRIOR_MEAN_H6_DEG3_PATH,
    SPLITS,
    attach_unified_3d_metrics,
    require_hash_seed,
    run_pca_map_with_conv,
)
from run_gate_a import MANIFEST_PATH, N_DRAWS, N_RAYS_EVAL, N_RAYS_OPT
from run_gate_b import build_split_scenario, load_mirror_cal_batch, trace_one_mirror_in_group
from run_kcurve_val import CLIP, KS, MAP_ETA
from run_open4_val import (
    build_chunk_scenarios,
    evaluate_3d_uncertainty,
    evaluate_unseen_flux_and_uncertainty,
    summarize_open4_by_bin,
)
from run_sim2sim_val import (
    DIAG_SEED,
    OPT_SEED,
    SYNTH_SEED,
    evaluate_k10_optimizer_diagnostic,
    evaluate_train_kl_synth,
)

assert len({OPT_SEED, SYNTH_SEED, DIAG_SEED}) == 3


def render_deg3_synthetic_pools(
    val_ids: list[str],
    manifest: dict[str, Any],
    real_4b: dict[str, Any],
    pm_deg3_split: dict[str, Any],
    sc_synth: Any,
    fwd_h: str,
    fwd_cfg: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, torch.Tensor]], dict[str, list[str]], float]:
    """Render observation-noise-free synthetic flux from deg-[3,3] fitted_cp for locked train(10) & disjoint unseen pools."""
    train_pools: dict[str, dict[str, Any]] = {}
    unseen_pools: dict[str, dict[str, torch.Tensor]] = {}
    unseen_fids_out: dict[str, list[str]] = {}
    kl_loss_fn = KLDivergenceLoss()
    self_check_kl = -1.0
    unseen_ref = pm_deg3_split["unseen_balanced_frame_ids"]

    with torch.no_grad():
        for vi, hid in enumerate(val_ids):
            cal_by_id = {str(c["id"]): c for c in manifest["heliostats"][hid]["calibrations"]}
            tr_ids_10 = [str(fid) for fid in real_4b["by_k"]["10"]["frame_ids"][hid][0]]
            u_ids = [str(fid) for fid in unseen_ref[hid]]
            fm.assert_disjoint_frame_ids(tr_ids_10, u_ids, label=f"4c/{hid}")
            unseen_fids_out[hid] = u_ids

            tr_frames = [cal_by_id[fid] for fid in tr_ids_10]
            cd_tr = load_mirror_cal_batch(hid, tr_frames, sc_synth, device)
            raw_tr = trace_one_mirror_in_group(
                sc_synth, vi, len(val_ids), cd_tr, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=SYNTH_SEED
            )
            synth_tr = fm.apply_post_optics(raw_tr, fwd_h, fwd_cfg["post_params"]).detach().cpu()

            if vi == 0:
                raw_tr2 = trace_one_mirror_in_group(
                    sc_synth, vi, len(val_ids), cd_tr, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=SYNTH_SEED
                )
                synth_tr2 = fm.apply_post_optics(raw_tr2, fwd_h, fwd_cfg["post_params"]).detach().cpu()
                self_check_kl = float(kl_loss_fn(prediction=synth_tr2, ground_truth=synth_tr, reduction_dimensions=(1, 2)).mean().item())
                assert abs(self_check_kl) < 1e-6, f"Synthetic self-check KL={self_check_kl}"

            train_pools[hid] = {
                "frames": tr_frames,
                "frame_ids": tr_ids_10,
                "id_to_idx": {fid: idx for idx, fid in enumerate(tr_ids_10)},
                "gt": synth_tr,
                "inc": cd_tr["inc"].cpu(),
                "tidx": cd_tr["tidx"].cpu(),
                "tc": cd_tr["tc"].cpu(),
            }

            cd_te = load_mirror_cal_batch(hid, [cal_by_id[fid] for fid in u_ids], sc_synth, device)
            raw_te = trace_one_mirror_in_group(
                sc_synth, vi, len(val_ids), cd_te, fwd_cfg["sun_type"], fwd_cfg["sun_params"], device, seed=SYNTH_SEED
            )
            synth_te = fm.apply_post_optics(raw_te, fwd_h, fwd_cfg["post_params"]).detach().cpu()
            unseen_pools[hid] = {"gt": synth_te, "inc": cd_te["inc"].cpu(), "tidx": cd_te["tidx"].cpu(), "tc": cd_te["tc"].cpu()}

    return train_pools, unseen_pools, unseen_fids_out, self_check_kl


def build_synth_k_tensors(
    val_ids: list[str],
    train_pools: dict[str, dict[str, Any]],
    real_4b: dict[str, Any],
    k: int,
    n_draws_use: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, list[list[str]]]]:
    batches: dict[str, list[torch.Tensor]] = {"gt": [], "inc": [], "tidx": [], "tc": []}
    frame_ids: dict[str, list[list[str]]] = {}
    saved_fids = real_4b["by_k"][str(k)]["frame_ids"]
    for hid in val_ids:
        pool = train_pools[hid]
        id_to_pos = pool["id_to_idx"]
        draws_fids = [[str(fid) for fid in d] for d in saved_fids[hid][:n_draws_use]]
        frame_ids[hid] = draws_fids
        for d in draws_fids:
            idx = torch.tensor([id_to_pos[fid] for fid in d], dtype=torch.long)
            for key in batches:
                batches[key].append(pool[key][idx])
    return {key: torch.cat(v, dim=0).to(device) for key, v in batches.items()}, frame_ids


def analyze_audited_sim2sim(suffix: str = "_H6_deg3_map300") -> dict[str, Any]:
    pm_all = json.loads(PRIOR_MEAN_H6_DEG3_PATH.read_text())["splits"]
    out: dict[str, Any] = {
        "experiment": "open4c_sim2sim_deg3_audited",
        "audit_truth_cache": str(DEG3_CACHE_PATH),
        "nurbs_degrees": [3, 3],
        "delta_min": ak.DELTA_MIN,
        "alpha": ak.ALPHA,
        "k_primary": ak.K_PRIMARY,
        "splits": {},
    }
    for split in SPLITS:
        r = json.loads(Path(f"results/sim2sim_{split}{suffix}.json").read_text())
        real = json.loads(Path(f"results/kcurve_{split}{suffix}.json").read_text())
        assert r["forward_hypothesis"] == "H6" and real["forward_hypothesis"] == "H6"
        assert r["nurbs_degrees"] == [3, 3] and real["nurbs_degrees"] == [3, 3]
        assert r["val_ids"] == real["val_ids"]
        assert len({r["opt_seed"], r["synth_seed"], r["diag_seed"]}) == 3

        ids = r["val_ids"]
        pm_dict = pm_all[split]["balanced"]["prior_mean"]["per_mirror"]
        pm = np.array([pm_dict[h]["normal_rmse_mrad"] for h in ids])
        pm_dt = np.array([pm_dict[h]["normal_rmse_detilt_mrad"] for h in ids])
        ks = sorted(int(k) for k in r["by_k"])
        err = {0: pm, **{k: np.array([r["by_k"][str(k)]["map"]["per_mirror"][h]["normal_rmse_mrad"] for h in ids]) for k in ks}}
        err_dt10 = np.array([r["by_k"][str(ak.K_PRIMARY)]["map"]["per_mirror"][h]["normal_rmse_detilt_mrad"] for h in ids])

        gain_sim = pm - err[ak.K_PRIMARY]
        prim = ak.split_verdict(gain_sim)

        diag = r["k10_optimizer_diagnostic"]
        n_not = int(sum(1 for h in ids if diag[h]["optimizer_not_reached"]))
        n_tot = len(ids)
        b_interp = a4c.b_interpretation_for_split(prim["verdict"], n_not, n_tot)
        ceiling = np.array([diag[h]["ceiling_3d_mrad"] for h in ids])
        headroom = pm - ceiling
        headroom_mean_ratio = float(gain_sim.mean() / headroom.mean()) if headroom.mean() > 1e-12 else float("nan")
        valid_hr = headroom > 1e-6
        headroom_med_ratio = float(np.median(gain_sim[valid_hr] / headroom[valid_hr])) if valid_hr.any() else float("nan")

        cols = sorted(err, reverse=True)
        page_p = float(stats.page_trend_test(np.column_stack([err[k] for k in cols])).pvalue)
        curve: dict[int, dict[str, float]] = {}
        for k in [0] + ks:
            row: dict[str, float] = {"map_3d": float(err[k].mean()), "map_gain_mean": float((pm - err[k]).mean())}
            if k:
                bk = r["by_k"][str(k)]["map"]
                pm_m = bk["per_mirror"]
                row["unseen_kl_synth"] = float(np.mean([pm_m[h]["kl"] for h in ids]))
                row["train_kl_synth"] = float(np.mean([pm_m[h]["train_kl_synth"] for h in ids]))
                row["last_step_norm_max"] = float(bk["last_step_norm_max"])
            curve[k] = row

        real_err10 = np.array([real["by_k"][str(ak.K_PRIMARY)]["map"]["per_mirror"][h]["normal_rmse_mrad"] for h in ids])
        gain_real = pm - real_err10
        diff_sr = gain_sim - gain_real
        p_sr = float(stats.wilcoxon(diff_sr, alternative="two-sided").pvalue) if np.any(np.abs(diff_sr) > 1e-12) else 1.0

        res: dict[str, Any] = {
            "primary": prim,
            "sensitivity_detilt_r8": ak.split_verdict(pm_dt - err_dt10),
            "b_interpretation": b_interp,
            "optimizer_diagnostic": {
                "diag_seed": r["diag_seed"],
                "synth_seed": r["synth_seed"],
                "opt_seed": r["opt_seed"],
                "n_not_reached": n_not,
                "n_total": n_tot,
                "frac_not_reached": float(n_not / n_tot),
                "opt_limited_over_half": bool(n_not > n_tot / 2.0),
                "j_star_mean": float(np.mean([diag[h]["j_star"] for h in ids])),
                "j_map_mean": float(np.mean([diag[h]["j_map_mean"] for h in ids])),
            },
            "ceiling_gap": {
                "ceiling_3d_mean": float(ceiling.mean()),
                "map_k10_3d_mean": float(err[ak.K_PRIMARY].mean()),
                "remaining_gap_mean": float((err[ak.K_PRIMARY] - ceiling).mean()),
                "headroom_recovered_ratio_of_means": headroom_mean_ratio,
                "headroom_recovered_per_mirror_median": headroom_med_ratio,
            },
            "low_warp_subgroup_sim": a4c.summarize_low_warp_subgroup(pm, gain_sim),
            "low_warp_subgroup_real_4b": a4c.summarize_low_warp_subgroup(pm, gain_real),
            "sim_minus_real_k10": {
                "mean_diff": float(diff_sr.mean()),
                "median_diff": float(np.median(diff_sr)),
                "n_sim_higher": int(np.sum(diff_sr > 0)),
                "p_two_sided_descriptive": p_sr,
            },
            "page_trend_p": page_p,
            "curve": curve,
        }
        if "normal_rmse_raw_defl_mrad" in r["by_k"][str(ak.K_PRIMARY)]["map"]["per_mirror"][ids[0]]:
            pm_raw = np.array([pm_dict[h]["normal_rmse_raw_defl_mrad"] for h in ids])
            err_raw = np.array([r["by_k"][str(ak.K_PRIMARY)]["map"]["per_mirror"][h]["normal_rmse_raw_defl_mrad"] for h in ids])
            res["sensitivity_raw_defl_r10"] = ak.split_verdict(pm_raw - err_raw)

        out["splits"][split] = res
        print(
            f"[4c audited] {split:10s} K=10 sim_gain={prim['mean_gain']:+.4f} ({prim['n_better']}/{prim['n']}) "
            f"p(>0.05)={prim['p_gain_above_delta']:.3g} -> {prim['verdict']} | "
            f"opt_not={n_not}/{n_tot} | ceil_rec={headroom_mean_ratio:.1%} | sim-real={diff_sr.mean():+.4f}",
            flush=True,
        )

    verdicts = [out["splits"][s]["primary"]["verdict"] for s in SPLITS]
    adj = ak.holm([out["splits"][s]["primary"]["p_gain_above_delta"] for s in SPLITS])
    for s, a in zip(SPLITS, adj):
        out["splits"][s]["primary"]["p_gain_above_delta_holm"] = a
    out["overall"] = a4c.overall_4c(verdicts)
    print(f"[4c audited] OVERALL: {out['overall']} (splits={verdicts}; Holm p(>0.05)={[round(a, 4) for a in adj]})", flush=True)
    Path(f"results/sim2sim_verdict{suffix}.json").write_text(json.dumps(out, indent=2))
    return out


def patch_raw_defl_4c_local(suffix: str = "_H6_deg3_map300") -> None:
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    deg3 = torch.tensor([3, 3], dtype=torch.int32)
    fm.assert_cache_degrees_match(cache, deg3)
    for split in SPLITS:
        r_path = Path(f"results/sim2sim_{split}{suffix}.json")
        s_path = Path(f"results/surfaces/sim2sim_{split}{suffix}_cp.pt")
        r = json.loads(r_path.read_text())
        surf = torch.load(s_path, map_location="cpu", weights_only=False)
        val_ids = r["val_ids"]
        cp10 = surf["by_k"]["10"]["map300_cp"]
        for vi, hid in enumerate(val_ids):
            mrec = cache["mirrors"][hid]
            defl_path = Path(mrec["best_defl_path"])
            vals = [
                fm.compute_normal_rmse_vs_raw_defl(
                    cp10[vi, dr, 0], mrec["ideal_cp"], mrec["canting"], mrec["facet_translations"], deg3, defl_path
                )
                for dr in range(cp10.shape[1])
            ]
            r["by_k"]["10"]["map"]["per_mirror"][hid]["normal_rmse_raw_defl_mrad"] = float(np.mean(vals))
        r["r10_raw_defl_k10_patched_locally"] = True
        r_path.write_text(json.dumps(r, indent=2))
    analyze_audited_sim2sim(suffix)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=SPLITS, default=None)
    ap.add_argument("--ks", type=int, nargs="+", default=list(KS))
    ap.add_argument("--map-steps", type=int, default=MAP_STEPS_PRIMARY)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--patch-raw-defl", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    hash_seed = require_hash_seed()
    if args.patch_raw_defl:
        patch_raw_defl_4c_local()
        return
    if args.analyze:
        analyze_audited_sim2sim()
        return
    if args.split is None:
        raise ValueError("--split is required unless --analyze or --patch-raw-defl is set")

    device = torch.device(args.device)
    torch.manual_seed(OPT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(OPT_SEED)
    np.random.seed(OPT_SEED)

    gb = json.loads(Path(f"results/gate_b_{args.split}.json").read_text())
    assert gb["split"] == args.split
    use_h6_file = gb["selected_hypothesis"] != "H6"
    src_name = f"open4_pca_langevin_{args.split}{'_H6' if use_h6_file else ''}.json"
    src_path = Path("results") / src_name
    if not src_path.exists():
        src_path = Path("results/archive/2026-12_biased_truth") / src_name
    src = json.loads(src_path.read_text())
    fwd_h, fwd_cfg = src["forward_hypothesis"], src["forward_config"]
    assert fwd_h == "H6" and fwd_cfg == gb["candidates"]["H6"]
    sel = src["selected_balanced"]["K2"]["params"]
    d_lat, beta = int(sel["latent_dim"]), float(sel["beta"])

    val_ids = sl.get_split_ids(args.split, ("val",))
    sl.assert_no_leakage(args.split, val_ids, allowed_roles=("val",))
    real_4b_path = Path(f"results/kcurve_{args.split}_H6_deg3_map{args.map_steps}.json")
    if not real_4b_path.exists():
        real_4b_path = Path(f"results/archive/2026-12_biased_truth/kcurve_{args.split}_H6_map300.json")
    real_4b = json.loads(real_4b_path.read_text())
    assert real_4b["val_ids"] == val_ids

    pm_deg3 = json.loads(PRIOR_MEAN_H6_DEG3_PATH.read_text())["splits"][args.split]
    map_steps = 5 if args.smoke else args.map_steps
    if args.smoke:
        val_ids = val_ids[:2]

    split_table = sl.load_split_table(args.split)
    manifest = json.loads(MANIFEST_PATH.read_text())
    cache = torch.load(DEG3_CACHE_PATH, map_location="cpu", weights_only=False)
    fm.assert_cache_degrees_match(cache, [3, 3])
    prior = pp.fit_pca_prior(args.split, cache, d_lat, mode="pca")

    tag = "_smoke" if args.smoke else ""
    out_path = Path(f"results/sim2sim_{args.split}_H6_deg3_map{map_steps}{tag}.json")
    surf_path = Path(f"results/surfaces/sim2sim_{args.split}_H6_deg3_map{map_steps}{tag}_cp.pt")
    surf_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Audited #4c Sim-to-Sim [{args.split} | deg=[3,3] | H6 | d={d_lat} beta={beta} | steps={map_steps}] ===",
        flush=True,
    )

    t_all = time.perf_counter()
    sc_synth = build_split_scenario(val_ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=True)
    nurbs_degrees = sc_synth.heliostat_field.heliostat_groups[0].nurbs_degrees.detach().clone()
    fm.assert_cache_degrees_match(cache, nurbs_degrees)

    train_pools, unseen_synth, unseen_fids, self_check_kl = render_deg3_synthetic_pools(
        val_ids, manifest, real_4b, pm_deg3, sc_synth, fwd_h, fwd_cfg, device
    )
    print(f"  Synthetic pools rendered ({time.perf_counter() - t_all:.1f}s) | self-check KL={self_check_kl:.2e}", flush=True)

    sc_diag = build_split_scenario(val_ids, manifest, cache, N_RAYS_EVAL, device, use_fitted=False)
    chunks_map_d5 = build_chunk_scenarios(val_ids, 3, N_DRAWS, 1, manifest, N_RAYS_OPT, device)
    chunks_map_d1 = build_chunk_scenarios(val_ids, 3, 1, 1, manifest, N_RAYS_OPT, device)

    report: dict[str, Any] = {
        "experiment": "open4c_sim2sim_deg3_audited",
        "cache_path": str(DEG3_CACHE_PATH),
        "nurbs_degrees": nurbs_degrees.detach().cpu().tolist(),
        "pythonhashseed": hash_seed,
        "split": args.split,
        "forward_hypothesis": fwd_h,
        "forward_config": fwd_cfg,
        "config_source": str(src_path),
        "train_frame_ids_source": str(real_4b_path),
        "unseen_frame_ids_source": str(PRIOR_MEAN_H6_DEG3_PATH),
        "surfaces_path": str(surf_path),
        "latent_dim": d_lat,
        "beta": beta,
        "map_steps": map_steps,
        "map_eta": MAP_ETA,
        "grad_clip": CLIP,
        "n_rays_opt": N_RAYS_OPT,
        "n_rays_eval": N_RAYS_EVAL,
        "n_draws_sub": N_DRAWS,
        "n_draws_k10": 1,
        "opt_seed": OPT_SEED,
        "synth_seed": SYNTH_SEED,
        "diag_seed": DIAG_SEED,
        "self_check_fitted_cp_kl": self_check_kl,
        "torch_version": torch.__version__,
        "device": str(device),
        "smoke": args.smoke,
        "val_ids": val_ids,
        "unseen_frame_ids": unseen_fids,
        "by_k": {},
    }
    surf_store: dict[str, Any] = {
        "split": args.split,
        "nurbs_degrees": nurbs_degrees.detach().cpu().tolist(),
        "val_ids": val_ids,
        "by_k": {},
    }

    for k in args.ks:
        nd = 1 if k == 10 else N_DRAWS
        ch_map = chunks_map_d1 if k == 10 else chunks_map_d5
        train_k, frame_ids = build_synth_k_tensors(val_ids, train_pools, real_4b, k, nd, device)

        mres = run_pca_map_with_conv(
            ch_map, val_ids, cache, prior, train_k, k, nd, fwd_h, fwd_cfg, beta, map_steps, map_steps, MAP_ETA, CONV_TOL, device
        )
        cp = mres["cp_300"]
        geom = evaluate_3d_uncertainty(cp, val_ids, cache, nurbs_degrees, device)
        full = evaluate_unseen_flux_and_uncertainty(cp, ch_map, val_ids, unseen_synth, geom, fwd_h, fwd_cfg, device)
        attach_unified_3d_metrics(cp, val_ids, cache, nurbs_degrees, full, device)
        tr_kl = evaluate_train_kl_synth(cp, val_ids, train_pools, frame_ids, sc_diag, fwd_h, fwd_cfg, device)
        for hid in val_ids:
            full[hid]["train_kl_synth"] = tr_kl[hid]
        s = summarize_open4_by_bin(full, val_ids, split_table)["all"]
        tr_kl_mean = float(np.mean(list(tr_kl.values())))

        report["by_k"][str(k)] = {
            "frame_ids": frame_ids,
            "map": {
                "opt_time_s": mres["opt_time_300_s"],
                "last_step_norm_max": mres["last_step_norm_max_300"],
                "train_kl_synth_mean": round(tr_kl_mean, 6),
                "per_mirror": full,
            },
        }
        surf_store["by_k"][str(k)] = {"map300_cp": cp, "map300_theta": mres["theta_300"]}
        print(
            f"  [K={k:2d} MAP-sim] 3D={s['normal_rmse_mrad_mean']:.4f} unseen_KL={s['kl_mean']:.5f} "
            f"train_KL={tr_kl_mean:.5f} last|dth|={mres['last_step_norm_max_300']:.2e} ({mres['opt_time_300_s']:.0f}s)",
            flush=True,
        )

        if k == 10:
            cp_diag = cp.expand(-1, N_DRAWS, -1, -1, -1, -1, -1) if cp.shape[1] == 1 else cp
            diag = evaluate_k10_optimizer_diagnostic(
                cp_diag, val_ids, cache, prior, train_pools, sc_diag, nurbs_degrees, fwd_h, fwd_cfg, beta, device
            )
            n_not = sum(1 for v in diag.values() if v["optimizer_not_reached"])
            report["k10_optimizer_diagnostic"] = diag
            print(
                f"  [K=10 CRN diag] J(theta_MAP)>J(theta*): {n_not}/{len(val_ids)} "
                f"| mean J*={np.mean([v['j_star'] for v in diag.values()]):.4f} "
                f"vs J_MAP={np.mean([v['j_map_mean'] for v in diag.values()]):.4f}",
                flush=True,
            )

        report["elapsed_s"] = round(time.perf_counter() - t_all, 1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        torch.save(surf_store, surf_path)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"Saved audited #4c -> {out_path} & {surf_path} ({report['elapsed_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
