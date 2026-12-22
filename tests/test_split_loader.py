"""Unit tests for leakage-proof split loader and deterministic frame selectors.

Runnable with both `python -m unittest discover -s tests` and `pytest`.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import split_loader as sl


class TestSplitLoader(unittest.TestCase):
    def test_pilot_mirrors_strictly_excluded_everywhere(self) -> None:
        for split_name in ("id_random", "near_far", "east_west"):
            tr = set(sl.get_split_ids(split_name, ("train",), apply_defl_qc=False))
            va = set(sl.get_split_ids(split_name, ("val",), apply_defl_qc=False))
            te = set(sl.get_split_ids(split_name, ("test",), allow_test=True, apply_defl_qc=False))
            self.assertFalse(tr & sl.PILOT_MIRRORS)
            self.assertFalse(va & sl.PILOT_MIRRORS)
            self.assertFalse(te & sl.PILOT_MIRRORS)
            self.assertFalse(tr & va)
            self.assertFalse(tr & te)
            self.assertFalse(va & te)

            for pid in sl.PILOT_MIRRORS:
                with self.assertRaisesRegex(ValueError, "pilot mirrors forbidden"):
                    sl.assert_no_leakage(split_name, [pid], allowed_roles=("train", "val"), apply_defl_qc=False)
                with self.assertRaisesRegex(ValueError, "pilot mirrors forbidden"):
                    sl.assert_no_leakage(split_name, [pid], allowed_roles=("test",), allow_test=True, apply_defl_qc=False)

    def test_exact_split_counts(self) -> None:
        self.assertEqual(len(sl.get_split_ids("id_random", ("train",), apply_defl_qc=False)), 157)
        self.assertEqual(len(sl.get_split_ids("id_random", ("val",), apply_defl_qc=False)), 35)
        self.assertEqual(len(sl.get_split_ids("id_random", ("test",), allow_test=True, apply_defl_qc=False)), 40)

        self.assertEqual(len(sl.get_split_ids("near_far", ("train",), apply_defl_qc=False)), 146)
        self.assertEqual(len(sl.get_split_ids("near_far", ("val",), apply_defl_qc=False)), 35)
        self.assertEqual(len(sl.get_split_ids("near_far", ("test",), allow_test=True, apply_defl_qc=False)), 47)

        self.assertEqual(len(sl.get_split_ids("east_west", ("train",), apply_defl_qc=False)), 76)
        self.assertEqual(len(sl.get_split_ids("east_west", ("val",), apply_defl_qc=False)), 30)
        self.assertEqual(len(sl.get_split_ids("east_west", ("test",), allow_test=True, apply_defl_qc=False)), 75)

    def test_test_access_locked_by_default(self) -> None:
        for split_name in ("id_random", "near_far", "east_west"):
            with self.assertRaisesRegex(PermissionError, "locked"):
                sl.get_split_ids(split_name, ("test",))
            with self.assertRaisesRegex(PermissionError, "locked"):
                sl.assert_no_leakage(split_name, ["AA23"], allowed_roles=("test",))

    def test_cross_split_overlap_mirrors_blocked_in_other_split(self) -> None:
        """Mirrors on disk for split A's train/val MUST be blocked when running split B."""
        id_test = set(sl.get_split_ids("id_random", ("test",), allow_test=True, apply_defl_qc=False))
        nf_tv = set(sl.get_split_ids("near_far", ("train", "val"), apply_defl_qc=False))
        ew_tv = set(sl.get_split_ids("east_west", ("train", "val"), apply_defl_qc=False))
        ew_test = set(sl.get_split_ids("east_west", ("test",), allow_test=True, apply_defl_qc=False))

        overlap_id_test_in_nf_tv = sorted(id_test & nf_tv)
        self.assertEqual(len(overlap_id_test_in_nf_tv), 27)
        sl.assert_no_leakage("near_far", overlap_id_test_in_nf_tv, allowed_roles=("train", "val"), apply_defl_qc=False)
        with self.assertRaisesRegex(ValueError, "LEAKAGE BLOCKED"):
            sl.assert_no_leakage("id_random", overlap_id_test_in_nf_tv, allowed_roles=("train", "val"), apply_defl_qc=False)

        nf_test = set(sl.get_split_ids("near_far", ("test",), allow_test=True, apply_defl_qc=False))
        id_tv = set(sl.get_split_ids("id_random", ("train", "val"), apply_defl_qc=False))
        overlap_nf_test_in_id_tv = sorted(nf_test & id_tv)
        self.assertEqual(len(overlap_nf_test_in_id_tv), 34)
        sl.assert_no_leakage("id_random", overlap_nf_test_in_id_tv, allowed_roles=("train", "val"), apply_defl_qc=False)
        with self.assertRaisesRegex(ValueError, "LEAKAGE BLOCKED"):
            sl.assert_no_leakage("near_far", overlap_nf_test_in_id_tv, allowed_roles=("train", "val"), apply_defl_qc=False)

        # East-Test mirrors present in ID-Random Train/Val MUST be blocked in east_west!
        overlap_ew_test_in_id_tv = sorted(ew_test & id_tv)
        self.assertGreater(len(overlap_ew_test_in_id_tv), 20)
        sl.assert_no_leakage("id_random", overlap_ew_test_in_id_tv, allowed_roles=("train", "val"), apply_defl_qc=False)
        with self.assertRaisesRegex(ValueError, "LEAKAGE BLOCKED"):
            sl.assert_no_leakage("east_west", overlap_ew_test_in_id_tv, allowed_roles=("train", "val"), apply_defl_qc=False)

        # West-Train mirrors AY26/AY27 MUST be blocked in both id_random and near_far!
        for h in ("AY26", "AY27"):
            self.assertIn(h, ew_tv)
            with self.assertRaisesRegex(ValueError, "LEAKAGE BLOCKED"):
                sl.assert_no_leakage("id_random", [h], allowed_roles=("train", "val"), apply_defl_qc=False)
            with self.assertRaisesRegex(ValueError, "LEAKAGE BLOCKED"):
                sl.assert_no_leakage("near_far", [h], allowed_roles=("train", "val"), apply_defl_qc=False)

    def test_download_allowlist_excludes_pilots_and_triple_test(self) -> None:
        dl_ids, triple_test, pilots = sl.get_clean_download_ids()
        self.assertEqual(len(dl_ids), 221)
        self.assertEqual(len(triple_test), 11)
        self.assertEqual(set(pilots), sl.PILOT_MIRRORS)
        self.assertFalse(set(dl_ids) & set(triple_test))
        self.assertFalse(set(dl_ids) & sl.PILOT_MIRRORS)
        self.assertEqual(len(dl_ids) + len(triple_test) + len(pilots), 235)

    def test_defl_qc_exclusion_enforcement(self) -> None:
        import json, tempfile
        with tempfile.TemporaryDirectory() as td:
            qcp = Path(td) / "qc.json"
            # AB35 is id_random train; AD43 is id_random val; AC29 is near_far val & id_random train
            qcp.write_text(json.dumps({
                "excluded_all_roles": ["AB35", "AD43"],
                "excluded_val_test_only": ["AC29"],
            }))
            id_tr = sl.get_split_ids("id_random", ("train",), qc_path=qcp)
            id_va = sl.get_split_ids("id_random", ("val",), qc_path=qcp)
            nf_va = sl.get_split_ids("near_far", ("val",), qc_path=qcp)
            self.assertNotIn("AB35", id_tr)
            self.assertNotIn("AD43", id_va)
            self.assertIn("AC29", id_tr)       # clean alt scan allowed in Train
            self.assertNotIn("AC29", nf_va)    # blocked in Val because clean scan gap > 30d
            with self.assertRaisesRegex(ValueError, "DEFL QC BLOCKED"):
                sl.assert_no_leakage("id_random", ["AB35"], allowed_roles=("train",), qc_path=qcp)
            with self.assertRaisesRegex(ValueError, "DEFL QC BLOCKED"):
                sl.assert_no_leakage("near_far", ["AC29"], allowed_roles=("val",), qc_path=qcp)

    def test_frame_selectors_and_paint_official_splits(self) -> None:
        defls = [
            {"datetime": "2021-09-09T10:00:00Z", "path": "old.h5"},
            {"datetime": "2023-06-15T10:00:00Z", "path": "close.h5"},
        ]
        cals = []
        for i in range(28):
            day = 1 + (i % 28)
            cals.append({
                "id": f"100{i:02d}",
                "datetime": f"2023-06-{day:02d}T{8 + (i % 8):02d}:00:00Z",
                "sun_azimuth": -80.0 + i * (160.0 / 27.0),
                "sun_elevation": 25.0 + (i % 5) * 8.0,
                "target_name": "solar_tower_juelich_upper",
            })
        for i in range(12):
            cals.append({
                "id": f"200{i:02d}",
                "datetime": f"2023-10-{10 + i:02d}T11:00:00Z",
                "sun_azimuth": -60.0 + i * 10.0,
                "sun_elevation": 20.0 + (i % 3) * 5.0,
                "target_name": "solar_tower_juelich_lower",
            })
        cals.append({
            "id": "99999",
            "datetime": "2023-06-15T11:00:00Z",
            "sun_azimuth": 0.0,
            "sun_elevation": 45.0,
            "target_name": "receiver_cylinder",
        })

        best_d = sl.select_best_deflectometry(defls, cals)
        self.assertEqual(best_d["path"], "close.h5")

        gb = sl.select_gate_b_frames(cals, best_d["datetime"], max_gap_days=30.0, target_n=24)
        self.assertEqual(len(gb), 24)
        self.assertTrue(all(c["abs_gap_days"] <= 30.0 for c in gb))
        self.assertTrue(all("solar_tower_juelich" in c["target_name"] for c in gb))
        gb2 = sl.select_gate_b_frames(cals, best_d["datetime"], max_gap_days=30.0, target_n=24)
        self.assertEqual([c["id"] for c in gb], [c["id"] for c in gb2])

        for stype in ("balanced", "azimuth", "high_variance"):
            sp = sl.build_paint_official_frame_splits("AA23", cals, best_d["datetime"], split_type=stype)
            self.assertEqual(len(sp["train"]), 10)
            self.assertEqual(len(sp["validation"]), 10)
            self.assertGreaterEqual(len(sp["test"]), 10)
            draws_k1 = sl.sample_k_shot_draws(sp["train"], k=1, n_draws=5, seed=42)
            draws_k2 = sl.sample_k_shot_draws(sp["train"], k=2, n_draws=5, seed=42)
            self.assertEqual(len(draws_k1), 5)
            self.assertTrue(all(len(d) == 1 for d in draws_k1))
            self.assertEqual(len(draws_k2), 5)
            self.assertTrue(all(len(d) == 2 for d in draws_k2))
            unseen_ids = {c["id"] for c in sp["test"]}
            for d in draws_k1 + draws_k2:
                self.assertFalse({c["id"] for c in d} & unseen_ids)


if __name__ == "__main__":
    unittest.main()
