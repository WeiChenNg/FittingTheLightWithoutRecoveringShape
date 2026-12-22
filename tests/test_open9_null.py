import sys, unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import open9_null_model as nm


class TestNullHelpers(unittest.TestCase):
    def test_add_spherical_slope(self):
        g = torch.linspace(-0.8, 0.8, 8, dtype=torch.float64)
        x, y = torch.meshgrid(g, g, indexing="ij")
        cp = torch.stack([x, y, torch.zeros_like(x)], -1).expand(1, 4, 8, 8, 3).clone()
        out = nm.add_spherical(cp, torch.tensor([2.0]))
        z = out[0, 0, :, 0, 2]
        slope = torch.diff(z) / torch.diff(g)
        k = torch.diff(slope) / (g[2] - g[0]) * 2  # d(slope)/dx
        self.assertTrue(torch.allclose(k, torch.full_like(k, 2e-3), rtol=1e-9))

    def test_strata_permutation_stays_in_bins(self):
        rng = np.random.default_rng(0)
        z = np.arange(100.0)
        pi = nm.strata_permutation(z, rng)
        self.assertEqual(sorted(pi.tolist()), list(range(100)))
        self.assertTrue(np.all(np.abs(z[pi] - z) < 20))

    def test_partial_spearman_removes_confounder(self):
        rng = np.random.default_rng(1)
        z = rng.normal(size=400)
        x = z + 0.01 * rng.normal(size=400)
        y = z + rng.normal(size=400)
        self.assertGreater(abs(nm.partial_spearman(x, y, z)), -1)
        self.assertLess(abs(nm.partial_spearman(x, y, z)), 0.15)

    def test_null_without_coupling_centres_at_zero(self):
        rng = np.random.default_rng(2)
        N = 120
        base = {"logS": rng.normal(size=N), "logM": rng.normal(size=N), "gain": rng.normal(size=N), "pmerr": rng.normal(size=N)}
        r = nm.null_rp(base, np.zeros((3, N, 4)), 60, 30, rng)
        self.assertLess(abs(np.median(r)), 0.1)


if __name__ == "__main__":
    unittest.main()
