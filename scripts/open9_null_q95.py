"""Open #9 P-1 null threshold table q95(n) per split (protocol 9-5.2), from the frozen formal null files.

For each split and each candidate Test size n, run open9_null_model.null_rp with a fresh
np.random.default_rng(60042) and 200 permutations per draw, and take the 95th percentile. At unsealing, the value for
the split's actual evaluated n is read from this table (or recomputed with this script; same seed, same result).
Also records SHA-256 of each null file, the train-side observed r_p (all train, and gap <= 30 d), and a consistency
check of the recomputed base quantities against Open #8. Train mirrors only; no Val/Test access.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from open9_null_model import null_rp, partial_spearman  # noqa: E402

SPLITS = ("id_random", "near_far", "east_west")
N_GRID = range(15, 81)
SEED, N_PERM = 60042, 200
OUT = Path("results/open9_null/q95_table.json")


def main() -> None:
    out = {"seed": SEED, "n_perm_per_draw": N_PERM, "quantile": 0.95, "splits": {}}
    for s in SPLITS:
        p = Path(f"results/open9_null/null_deltas_{s}.json")
        d = json.loads(p.read_text())
        assert d["code_version"]["git_dirty"] is False, s
        ids = sorted(d["per_mirror"])
        base_arr = np.array([d["per_mirror"][h]["base"] for h in ids])
        deltas = np.stack([np.array(d["per_mirror"][h]["deltas"]) for h in ids], axis=1)  # [D, N, 4]
        chk = np.array([d["per_mirror"][h]["check_open8"] for h in ids])  # (M_kl, gain at alpha=1)
        base = {"logS": base_arr[:, 0], "logM": base_arr[:, 1], "gain": base_arr[:, 2], "pmerr": base_arr[:, 3]}
        gap = {r["heliostat_id"]: float(r["gap_days"]) for r in csv.DictReader(open(f"data/splits/split_{s}.csv"))}
        lr = base["logS"] - base["logM"]
        g30 = np.array([gap[h] <= 30 for h in ids])
        table = {}
        for n in N_GRID:
            if n > len(ids):
                break
            r = null_rp(base, deltas, n, N_PERM, np.random.default_rng(SEED))
            table[str(n)] = {"q95": float(np.quantile(r, 0.95)), "median": float(np.median(r))}
        out["splits"][s] = {
            "null_file": str(p),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "null_git_sha": d["code_version"]["git_sha"],
            "n_train": len(ids),
            "n_draws": int(deltas.shape[0]),
            "max_abs_dev_vs_open8": {"logM": float(np.max(np.abs(base["logM"] - np.log(chk[:, 0])))),
                                     "gain": float(np.max(np.abs(base["gain"] - chk[:, 1])))},
            "train_rp_all": partial_spearman(lr, base["gain"], base["pmerr"]),
            "train_rp_gap_le_30": partial_spearman(lr[g30], base["gain"][g30], base["pmerr"][g30]),
            "n_gap_le_30": int(g30.sum()),
            "q95_by_n": table,
        }
        print(s, {k: v for k, v in out["splits"][s].items() if k != "q95_by_n"})
        for n in (25, 37, 45, 56, 67, 75):
            if str(n) in table:
                print(f"  n={n}: q95={table[str(n)]['q95']:.3f} median={table[str(n)]['median']:.3f}")
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
