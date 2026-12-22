"""Open #9 Test runner for EP-1 (E1 Peer-A independent reproduction, K=10 pruned tier, SEALED by default).

Locked Test execution range (docs/OPEN9_TEST_PREREG_DRAFT.md 9-6 & 9-9):
  - K = 10 ONLY (1 draw from the 9-1.2 archived Test frame splits)
  - Variants: a1_tuned (H0, lr=3e-5, w_reg=0.2), a2_tuned (split-own H6, lr=3e-5, w_reg=0.2),
              a1_default (H0, lr=1e-4, w_reg=0.2).
  - Omitted by researcher decision: K in {1,2,5}, a2_default, a1_rays1500.
  - Reuses run_e1_val.run_mirror_shard_tier & aggregate_shards_to_report with exact Val convergence
    criteria (TAU_CP_M=1e-4, LOSS_REL_TOL=1e-3, skip_converged_in_trace=True, 2500 -> 5000 -> 10000).
  - Supports --slice lo:hi for dual-GPU sharding + --aggregate-only to merge completed shards cleanly.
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
import e1_peer_a as e1  # noqa: E402
import run_e1_val as e1v  # noqa: E402
import run_open9_test_p1 as r9  # noqa: E402
import split_loader as sl  # noqa: E402
from code_version import require_clean_tree  # noqa: E402
from run_audit_4b import SPLITS, require_hash_seed  # noqa: E402

E1_TEST_VARIANTS: tuple[str, ...] = ("a1_tuned", "a2_tuned", "a1_default")
FROZEN_E1_HYPERPARAMS: dict[str, tuple[str, float, float]] = {
    "a1_tuned": ("H0", 3e-5, 0.2),
    "a2_tuned": ("H6", 3e-5, 0.2),
    "a1_default": ("H0", 1e-4, 0.2),
}


def resolve_e1_test_variant(split: str, variant: str) -> tuple[str, dict[str, Any], float, float]:
    """Return frozen (fwd_h, fwd_cfg, lr, w_reg) for a Test E1 variant and verify against protocol 9-2.2."""
    if variant not in FROZEN_E1_HYPERPARAMS:
        raise ValueError(f"Unsupported Open #9 Test E1 variant={variant!r}; locked set is {E1_TEST_VARIANTS}")
    fwd_h, lr, w_reg = FROZEN_E1_HYPERPARAMS[variant]
    if fwd_h == "H0":
        fwd_cfg = e1.H0_CFG
    else:
        h6_h, fwd_cfg, d_lat, beta, _ = r9.load_frozen_split_config(split)
        r9.verify_frozen_split_config(split, h6_h, fwd_cfg, d_lat, beta)
    return fwd_h, fwd_cfg, lr, w_reg


def main() -> None:
    ap = argparse.ArgumentParser(description="Open #9 Test runner for EP-1 E1 K=10 (SEALED by default).")
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--variant", choices=E1_TEST_VARIANTS, required=True)
    ap.add_argument("--allow-test", action="store_true", default=False)
    ap.add_argument("--prereg-ref", default=None)
    ap.add_argument("--frame-splits", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=r9.TEST_MANIFEST_PATH)
    ap.add_argument("--cache", type=Path, default=r9.TEST_CACHE_PATH)
    ap.add_argument("--qc-path", type=Path, default=r9.TEST_QC_PATH)
    ap.add_argument("--out-dir", type=Path, default=r9.OUT_DIR / "e1")
    ap.add_argument("--slice", default=None, help="Optional mirror slice lo:hi for multi-GPU sharding")
    ap.add_argument("--target-epochs", type=int, default=2500, choices=list(e1v.EPOCH_TIERS))
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    formal = not args.smoke
    r9.require_test_unsealed(args.allow_test, formal=formal, prereg_ref=args.prereg_ref)
    hash_seed = require_hash_seed()
    code_ver = require_clean_tree(formal=formal)

    device = torch.device(args.device)
    torch.manual_seed(fm.SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(fm.SEED)
    np.random.seed(fm.SEED)

    fwd_h, fwd_cfg, lr, w_reg = resolve_e1_test_variant(args.split, args.variant)
    test_ids = sl.get_split_ids(args.split, ("test",), allow_test=args.allow_test, qc_path=args.qc_path)
    r9.assert_test_role_isolation(args.split, test_ids, allow_test=args.allow_test, qc_path=args.qc_path)
    active_ids, train_fids, unseen_fids, _, excluded = r9.load_archived_frame_splits_full(args.frame_splits, test_ids)

    draws_by_m = {h: [train_fids[h]] for h in active_ids}
    shard_dir = args.out_dir / "shards" / f"e1_{args.variant}_{args.split}_K10"
    out_json = args.out_dir / f"e1_{args.variant}_{args.split}_K10_test.json"
    out_surf = args.out_dir.parent / "surfaces" / f"e1_{args.variant}_{args.split}_K10_test_cp.pt"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_surf.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if not args.aggregate_only:
        manifest = json.loads(args.manifest.read_text())
        cache = torch.load(args.cache, map_location="cpu", weights_only=False)
        fm.assert_cache_degrees_match(cache, [3, 3])
        if args.slice:
            lo, hi = e1v.parse_slice(args.slice, len(active_ids))
            run_ids = active_ids[lo:hi]
        else:
            run_ids = active_ids

        # Auto tier continuation 2500 -> 5000 -> 10000 when running the full split un-sliced
        target_ep = args.target_epochs
        while True:
            recs = e1v.run_mirror_shard_tier(
                mirror_ids=run_ids,
                draws_by_m={h: draws_by_m[h] for h in run_ids},
                unseen_by_m={h: unseen_fids[h] for h in run_ids},
                manifest=manifest,
                cache=cache,
                fwd_h=fwd_h,
                fwd_cfg=fwd_cfg,
                n_rays_opt=e1v.N_RAYS_OPT_PRIMARY,
                lr=lr,
                w_reg=w_reg,
                target_epochs=target_ep,
                shard_dir=shard_dir,
                device=device,
                eval_traj_unseen=False,
                eval_final_unseen=True,
                skip_converged_in_trace=True,
            )
            if args.slice is not None:
                print(f"[E1 Test shard {args.split}/{args.variant} {args.slice}] done up to {target_ep} ep", flush=True)
                return
            conv_map = {h: [rs["converged_epoch"][0] for rs in recs[h]["draw_resume_states"]] for h in run_ids}
            unconv = e1v.compute_unconverged_mirror_flags(run_ids, conv_map, unit="mirror_any")
            nxt = e1v.should_continue_epochs(unconv, target_ep)
            if nxt is None:
                break
            print(f"[E1 Test {args.split}/{args.variant}] unconverged={sum(unconv)}/{len(unconv)} > 10% -> continuing to {nxt} ep", flush=True)
            target_ep = nxt

    report = e1v.aggregate_shards_to_report(
        split=args.split,
        variant=args.variant,
        fwd_h=fwd_h,
        fwd_cfg=fwd_cfg,
        n_rays_opt=e1v.N_RAYS_OPT_PRIMARY,
        lr=lr,
        w_reg=w_reg,
        k_shot=10,
        mirror_ids=active_ids,
        shard_dir=shard_dir,
        out_json=out_json,
        out_surf_pt=out_surf,
        frame_source=str(args.frame_splits),
        config_source="docs/OPEN9_TEST_PREREG_DRAFT.md#9-2.2",
        extra_meta={
            "roles": ["test"],
            "prereg_ref": args.prereg_ref,
            "code_version": code_ver,
            "pythonhashseed": hash_seed,
            "excluded_insufficient_frames": excluded,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
    )
    print(f"Saved EP-1 E1 Test [{args.split}/{args.variant}] -> {out_json} (unconv={report['n_unconverged']}/{report['n_mirrors']})")


if __name__ == "__main__":
    main()
