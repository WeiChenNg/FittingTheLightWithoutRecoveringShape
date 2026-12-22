import sys, unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import code_version as cv


class TestCodeVersion(unittest.TestCase):
    def test_record_has_sha(self):
        v = cv.code_version()
        self.assertEqual(len(v["git_sha"]), 40)

    def test_formal_refuses_dirty(self):
        with mock.patch.object(cv, "code_version", return_value={"git_sha": "x" * 40, "git_dirty": True, "git_dirty_files": [" M a.py"]}):
            with self.assertRaises(RuntimeError):
                cv.require_clean_tree(formal=True)
            self.assertTrue(cv.require_clean_tree(formal=False)["git_dirty"])

    def test_clean_passes(self):
        with mock.patch.object(cv, "code_version", return_value={"git_sha": "x" * 40, "git_dirty": False, "git_dirty_files": []}):
            self.assertFalse(cv.require_clean_tree(formal=True)["git_dirty"])


if __name__ == "__main__":
    unittest.main()
