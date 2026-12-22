"""Reproducible cross-split audit & summary table generator for Open #4 Val experiments.

Reads all locked Gate B/A, Prior-Mean, H6-baseline, and Open #4 JSONs directly from results/,
recomputes every directional paired Wilcoxon & LEDGER v6.4 non-inferiority test from per-mirror arrays,
and prints exact Markdown tables covering:
1. Primary 3-split Val benchmark (PAINT balanced): Ideal, Prior-Mean, Pure ARTIST (Val-3D & KL),
   DeflRef, ARTIST-Ensemble, PCA+OU-Langevin, PCA+SVGD.
2. Near->Far radial [1/r, r] detrended residual PCA ablation (Langevin & SVGD).
3. Direct paired uncertainty & CRPS battle: PCA+OU-Langevin vs ARTIST-Ensemble and vs Prior-Mean.
4. Cross-angle robustness (PAINT azimuth & high_variance).
5. Mandatory unified H6 sensitivity analysis across all 3 splits (id_random, near_far, east_west).
6. HighWarp vs LowWarp diagnostic explaining 3D-vs-Prior-Mean behavior.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posterior_samplers as ps
import split_loader as sl

DELTA_KL = 0.015
DELTA_ACC = 2.0
DELTA_TOP1 = 2.0


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.1e}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def mean_of(pm: dict[str, dict[str, float]], ids: list[str], key: str) -> float:
    return float(np.mean([pm[h][key] for h in ids]))


def med_of(pm: dict[str, dict[str, float]], ids: list[str], key: str) -> float:
    return float(np.median([pm[h][key] for h in ids]))


def ni_badge(
    pm_cand: dict[str, dict[str, float]],
    pm_pa: dict[str, dict[str, float]],
    ids: list[str],
    top1_active: bool,
) -> str:
    w_kl = ps.paired_wilcoxon_directional([pm_cand[h]["kl"] for h in ids], [pm_pa[h]["kl"] for h in ids], non_inferiority_delta=DELTA_KL)
    w_ac = ps.paired_wilcoxon_directional([pm_cand[h]["flux_acc_pct"] for h in ids], [pm_pa[h]["flux_acc_pct"] for h in ids], higher_is_better=True, non_inferiority_delta=DELTA_ACC)
    s_kl = f"P({fmt_p(w_kl['p_non_inferiority'])})" if w_kl["pass_non_inferiority"] else f"**F**({fmt_p(w_kl['p_non_inferiority'])})"
    s_ac = f"P({fmt_p(w_ac['p_non_inferiority'])})" if w_ac["pass_non_inferiority"] else f"**F**({fmt_p(w_ac['p_non_inferiority'])})"
    if not top1_active:
        s_t1 = "demoted"
    else:
        w_t1 = ps.paired_wilcoxon_directional([pm_cand[h]["top1_rel_err_pct"] for h in ids], [pm_pa[h]["top1_rel_err_pct"] for h in ids], non_inferiority_delta=DELTA_TOP1)
        s_t1 = f"P({fmt_p(w_t1['p_non_inferiority'])})" if w_t1["pass_non_inferiority"] else f"**F**({fmt_p(w_t1['p_non_inferiority'])})"
    return f"{s_kl} / {s_ac} / {s_t1}"


def main() -> None:
    pm_all = load_json("results/prior_mean_val.json")["splits"]

    print("# SECTION 1: PRIMARY 3-SPLIT VAL RESULTS (PAINT balanced, Locked Gate B Forward Models)\n")
    for split in ("id_random", "near_far", "east_west"):
        ga = load_json(f"results/gate_a_{split}.json")
        gb = load_json(f"results/gate_b_{split}.json")
        fwd = ga["locked_forward_hypothesis"]
        top1_active = not bool(gb["floor_vs_signal_by_bin"]["all"]["top1_demoted_to_auxiliary"])
        ids = sl.get_split_ids(split, ("val",))
        assert set(ids) == set(ga["baselines_balanced"]["ideal"]["per_mirror"].keys())
        id_pm = ga["baselines_balanced"]["ideal"]["per_mirror"]
        df_pm = ga["baselines_balanced"]["defl_ref"]["per_mirror"]
        pr_pm = pm_all[split]["balanced"]["prior_mean"]["per_mirror"]

        print(f"## {split} (Fwd={fwd}, Val n={len(ids)}, Top-1% NI active={top1_active})\n")
        for k in ("K1", "K2"):
            cid3 = ga["selected_configs_balanced"][k]["oracle_best_3d_reference"]["config_id"]
            pa3_pm = ga["grid_results_balanced"][k][cid3]["per_mirror"]
            cidkl = ga["selected_configs_balanced"][k]["selected_by_val_unseen_kl"]["config_id"]
            pakl_pm = ga["grid_results_balanced"][k][cidkl]["per_mirror"]

            print(f"### {split} — {k}\n")
            print("| Method | Val-3D Cfg | 3D RMSE (mrad) | vs Prior-Mean 3D (diff, wins, p) | KL | FluxAcc (%) | Top-1% Med (%) | A50% Med (%) | Cov90-z (emp/t %) | Cov90-sl (t %) | Cov90-T1 (t %) | CRPS-z (mm) | CRPS-T1 (%) | NI vs PA-3D (KL / Acc / Top1) |")
            print("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

            for name, d in [
                ("Ideal Mirror", id_pm),
                ("Prior-Mean (K=0)", pr_pm),
                ("Pure ARTIST (Val-3D)", pa3_pm),
                ("Pure ARTIST (KL-sel)", pakl_pm),
                ("DeflRef (GT 3D)", df_pm),
            ]:
                ni_s = ni_badge(d, pa3_pm, ids, top1_active) if name in ("Prior-Mean (K=0)", "DeflRef (GT 3D)") else "—"
                print(
                    f"| {name} | — | {mean_of(d,ids,'normal_rmse_mrad'):.4f} | — | "
                    f"{mean_of(d,ids,'kl'):.5f} | {mean_of(d,ids,'flux_acc_pct'):.2f} | {med_of(d,ids,'top1_rel_err_pct'):.2f} | {med_of(d,ids,'a50_rel_err_pct'):.2f} | "
                    f"— | — | — | {mean_of(d,ids,'z_mae_mm'):.3f}* | {mean_of(d,ids,'top1_rel_err_pct'):.2f}* | {ni_s} |"
                )

            methods = ["artist_ensemble", "pca_langevin", "pca_svgd"]
            if split == "near_far":
                methods += ["radial_pca_langevin", "radial_pca_svgd"]
            for m in methods:
                d = load_json(f"results/open4_{m}_{split}.json")
                sel = d["selected_balanced"][k]
                md = sel["per_mirror"]
                w_pm = ps.paired_wilcoxon_directional([md[h]["normal_rmse_mrad"] for h in ids], [pr_pm[h]["normal_rmse_mrad"] for h in ids])
                pm_str = f"{w_pm['mean_diff']:+.4f} ({w_pm['n_a_better']}/{w_pm['n']}, p={fmt_p(w_pm['p_two_sided'])})"
                ni_s = ni_badge(md, pa3_pm, ids, top1_active)
                print(
                    f"| `{m}` | `{sel['config_id']}` | **{mean_of(md,ids,'normal_rmse_mrad'):.4f}** | {pm_str} | "
                    f"{mean_of(md,ids,'kl'):.5f} | {mean_of(md,ids,'flux_acc_pct'):.2f} | {med_of(md,ids,'top1_rel_err_pct'):.2f} | {med_of(md,ids,'a50_rel_err_pct'):.2f} | "
                    f"{mean_of(md,ids,'cov90_z_emp_pct'):.1f}/{mean_of(md,ids,'cov90_z_t_pct'):.1f} | {mean_of(md,ids,'cov90_slope_t_pct'):.1f} | {mean_of(md,ids,'cov90_top1_t_pct'):.1f} | "
                    f"{mean_of(md,ids,'crps_z_mm'):.3f} | {mean_of(md,ids,'crps_top1_rel_pct'):.2f} | {ni_s} |"
                )
            print()

    print("\n# SECTION 2: PAIRED UNCERTAINTY & CRPS TESTS (PCA+OU-Langevin vs ARTIST-Ensemble & vs Prior-Mean)\n")
    print("| Split | K | 3D RMSE (Lang vs AE, p) | Cov90-z t% (Lang vs AE, wins, p) | Cov90-T1 t% (Lang vs AE, wins, p) | CRPS-z mm (Lang vs AE, p) | CRPS-T1% (Lang vs AE, p) | CRPS-z vs PM-zMAE (p) | CRPS-T1 vs PM-T1 (p) | KL vs PM (diff, wins, p) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for split in ("id_random", "near_far", "east_west"):
        ids = sl.get_split_ids(split, ("val",))
        dl = load_json(f"results/open4_pca_langevin_{split}.json")
        de = load_json(f"results/open4_artist_ensemble_{split}.json")
        pr_pm = pm_all[split]["balanced"]["prior_mean"]["per_mirror"]
        for k in ("K1", "K2"):
            ml = dl["selected_balanced"][k]["per_mirror"]
            me = de["selected_balanced"][k]["per_mirror"]
            w3 = ps.paired_wilcoxon_directional([ml[h]["normal_rmse_mrad"] for h in ids], [me[h]["normal_rmse_mrad"] for h in ids])
            wcz = ps.paired_wilcoxon_directional([ml[h]["cov90_z_t_pct"] for h in ids], [me[h]["cov90_z_t_pct"] for h in ids], higher_is_better=True)
            wct = ps.paired_wilcoxon_directional([ml[h]["cov90_top1_t_pct"] for h in ids], [me[h]["cov90_top1_t_pct"] for h in ids], higher_is_better=True)
            wrz = ps.paired_wilcoxon_directional([ml[h]["crps_z_mm"] for h in ids], [me[h]["crps_z_mm"] for h in ids])
            wrt = ps.paired_wilcoxon_directional([ml[h]["crps_top1_rel_pct"] for h in ids], [me[h]["crps_top1_rel_pct"] for h in ids])
            wpm_z = ps.paired_wilcoxon_directional([ml[h]["crps_z_mm"] for h in ids], [pr_pm[h]["z_mae_mm"] for h in ids])
            wpm_t = ps.paired_wilcoxon_directional([ml[h]["crps_top1_rel_pct"] for h in ids], [pr_pm[h]["top1_rel_err_pct"] for h in ids])
            wpm_kl = ps.paired_wilcoxon_directional([ml[h]["kl"] for h in ids], [pr_pm[h]["kl"] for h in ids])
            print(
                f"| `{split}` | {k} | {mean_of(ml,ids,'normal_rmse_mrad'):.3f} vs {mean_of(me,ids,'normal_rmse_mrad'):.3f} (`{fmt_p(w3['p_two_sided'])}`) | "
                f"{mean_of(ml,ids,'cov90_z_t_pct'):.1f} vs {mean_of(me,ids,'cov90_z_t_pct'):.1f} ({wcz['n_a_better']}/{wcz['n']}, `{fmt_p(wcz['p_two_sided'])}`) | "
                f"{mean_of(ml,ids,'cov90_top1_t_pct'):.1f} vs {mean_of(me,ids,'cov90_top1_t_pct'):.1f} ({wct['n_a_better']}/{wct['n']}, `{fmt_p(wct['p_two_sided'])}`) | "
                f"{mean_of(ml,ids,'crps_z_mm'):.3f} vs {mean_of(me,ids,'crps_z_mm'):.3f} (`{fmt_p(wrz['p_two_sided'])}`) | "
                f"{mean_of(ml,ids,'crps_top1_rel_pct'):.2f} vs {mean_of(me,ids,'crps_top1_rel_pct'):.2f} (`{fmt_p(wrt['p_two_sided'])}`) | "
                f"{wpm_z['mean_diff']:+.3f} (`{fmt_p(wpm_z['p_two_sided'])}`) | {wpm_t['mean_diff']:+.2f} (`{fmt_p(wpm_t['p_two_sided'])}`) | "
                f"{wpm_kl['mean_diff']:+.5f} ({wpm_kl['n_a_better']}/{wpm_kl['n']}, `{fmt_p(wpm_kl['p_two_sided'])}`) |"
            )

    print("\n# SECTION 3: CROSS-ANGLE ROBUSTNESS (PAINT azimuth & high_variance, K=2)\n")
    print("| Split | PAINT Split | Ideal KL | Prior-Mean KL | ARTIST-Ens KL (3D / c90z) | PCA+Langevin KL (3D / c90z / c90T1) | PCA+SVGD KL (3D / c90z) | Lang vs Ideal KL (p) | Lang vs PM KL (p) |")
    print("|---|---|---:|---:|---|---|---|---|---|")
    for split in ("id_random", "near_far", "east_west"):
        ids = sl.get_split_ids(split, ("val",))
        dl = load_json(f"results/open4_pca_langevin_{split}.json")
        ds = load_json(f"results/open4_pca_svgd_{split}.json")
        de = load_json(f"results/open4_artist_ensemble_{split}.json")
        for pst in ("azimuth", "high_variance"):
            id_ca = pm_all[split]["cross_angle"][pst]["ideal"]["per_mirror"]
            pm_ca = pm_all[split]["cross_angle"][pst]["prior_mean"]["per_mirror"]
            ml = dl["cross_angle_eval"][pst]["K2"]["per_mirror"]
            ms = ds["cross_angle_eval"][pst]["K2"]["per_mirror"]
            me = de["cross_angle_eval"][pst]["K2"]["per_mirror"]
            w_id = ps.paired_wilcoxon_directional([ml[h]["kl"] for h in ids], [id_ca[h]["kl"] for h in ids])
            w_pm = ps.paired_wilcoxon_directional([ml[h]["kl"] for h in ids], [pm_ca[h]["kl"] for h in ids])
            print(
                f"| `{split}` | `{pst}` | {mean_of(id_ca,ids,'kl'):.5f} | {mean_of(pm_ca,ids,'kl'):.5f} | "
                f"{mean_of(me,ids,'kl'):.5f} ({mean_of(me,ids,'normal_rmse_mrad'):.3f} / {mean_of(me,ids,'cov90_z_t_pct'):.1f}%) | "
                f"**{mean_of(ml,ids,'kl'):.5f}** ({mean_of(ml,ids,'normal_rmse_mrad'):.3f} / {mean_of(ml,ids,'cov90_z_t_pct'):.1f}% / {mean_of(ml,ids,'cov90_top1_t_pct'):.1f}%) | "
                f"{mean_of(ms,ids,'kl'):.5f} ({mean_of(ms,ids,'normal_rmse_mrad'):.3f} / {mean_of(ms,ids,'cov90_z_t_pct'):.1f}%) | "
                f"`{fmt_p(w_id['p_two_sided'])}` ({w_id['n_a_better']}/{w_id['n']}) | "
                f"`{fmt_p(w_pm['p_two_sided'])}` ({w_pm['n_a_better']}/{w_pm['n']}) |"
            )

    print("\n# SECTION 4: MANDATORY UNIFIED H6 SENSITIVITY ANALYSIS (ALL 3 SPLITS UNDER H6)\n")
    print("| Split | K | Method (H6) | Cfg | 3D (mrad) | KL | FluxAcc (%) | Top-1% Med (%) | Cov90-z t% | Cov90-T1 t% | CRPS-z (mm) | CRPS-T1 (%) | NI vs PA-3D(H6) (KL/Acc/T1) | Lang vs AE CRPS-T1 (p) |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for split in ("id_random", "near_far", "east_west"):
        ids = sl.get_split_ids(split, ("val",))
        if split == "near_far":
            ga = load_json(f"results/gate_a_{split}.json")
            pr_h6 = pm_all[split]["balanced"]["prior_mean"]["per_mirror"]
            dl = load_json(f"results/open4_pca_langevin_{split}.json")
            de = load_json(f"results/open4_artist_ensemble_{split}.json")
            pa_map = {k: ga["grid_results_balanced"][k][ga["selected_configs_balanced"][k]["oracle_best_3d_reference"]["config_id"]]["per_mirror"] for k in ("K1", "K2")}
        else:
            hb = load_json(f"results/h6_baselines_{split}.json")
            pr_h6 = hb["baselines_balanced"]["prior_mean"]["per_mirror"]
            pa_map = {k: hb["pure_artist_val3d_balanced"][k]["per_mirror"] for k in ("K1", "K2")}
            dl = load_json(f"results/open4_pca_langevin_{split}_H6.json")
            de = load_json(f"results/open4_artist_ensemble_{split}_H6.json")
        for k in ("K1", "K2"):
            pa = pa_map[k]
            ml = dl["selected_balanced"][k]["per_mirror"]
            me = de["selected_balanced"][k]["per_mirror"]
            wrt = ps.paired_wilcoxon_directional([ml[h]["crps_top1_rel_pct"] for h in ids], [me[h]["crps_top1_rel_pct"] for h in ids])
            for name, md, cfg in [
                ("Prior-Mean (H6)", pr_h6, "—"),
                ("Pure ARTIST-3D (H6)", pa, "—"),
                ("ARTIST-Ensemble (H6)", me, de["selected_balanced"][k]["config_id"]),
                ("**PCA+OU-Langevin (H6)**", ml, dl["selected_balanced"][k]["config_id"]),
            ]:
                if "PCA" in name or "Ensemble" in name:
                    c90z = f"{mean_of(md,ids,'cov90_z_t_pct'):.1f}"
                    c90t = f"{mean_of(md,ids,'cov90_top1_t_pct'):.1f}"
                    cz = f"{mean_of(md,ids,'crps_z_mm'):.3f}"
                    ct = f"{mean_of(md,ids,'crps_top1_rel_pct'):.2f}"
                else:
                    c90z, c90t = "—", "—"
                    cz = f"{mean_of(md,ids,'z_mae_mm'):.3f}*"
                    ct = f"{mean_of(md,ids,'top1_rel_err_pct'):.2f}*"
                ni_s = ni_badge(md, pa, ids, True) if name != "Pure ARTIST-3D (H6)" else "—"
                p_col = f"{wrt['mean_diff']:+.2f} (`{fmt_p(wrt['p_two_sided'])}`)" if "PCA" in name else "—"
                print(
                    f"| `{split}` | {k} | {name} | `{cfg}` | {mean_of(md,ids,'normal_rmse_mrad'):.4f} | "
                    f"{mean_of(md,ids,'kl'):.5f} | {mean_of(md,ids,'flux_acc_pct'):.2f} | {med_of(md,ids,'top1_rel_err_pct'):.2f} | "
                    f"{c90z} | {c90t} | {cz} | {ct} | {ni_s} | {p_col} |"
                )


if __name__ == "__main__":
    main()
