"""Leakage-proof PCA Low-Rank Gaussian Prior (standard & radial [1/r, r]-detrended) on 4x8x8 local NURBS z.

Strictly fits ONLY on QC-passed Train mirrors of a single split (verified by split_loader.assert_no_leakage).
Parameterizes surfaces in whitened latent space theta ~ N(0, I_d) so SVGD and OU-Langevin operate on an
isotropic, well-conditioned prior:
    z_local(theta | r) = mu(r) + W @ theta,   W = V[:, :d] * sqrt(lambda[:d]).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal

import numpy as np
import torch

import split_loader as sl

PriorMode = Literal["pca", "radial_pca"]
Z_SHAPE = (4, 8, 8)
Z_DIM = 4 * 8 * 8


@dataclass
class PCAGaussianPrior:
    split_name: sl.SplitName
    mode: PriorMode
    n_train: int
    latent_dim: int
    explained_variance_ratio: float
    # Buffers on CPU; move via .to(device)
    mean_z: torch.Tensor              # [256] (used when mode == "pca")
    basis_w: torch.Tensor             # [256, d] = V[:, :d] * sqrt(eigvals[:d])
    eigvals: torch.Tensor             # [d]
    # Radial [1, (1/r - m1)/s1, (r - m2)/s2] linear regression weights [3, 256] (used when mode == "radial_pca")
    radial_beta: torch.Tensor | None = None
    radial_stats: tuple[float, float, float, float] | None = None  # (mean_inv_r, std_inv_r, mean_r, std_r)

    def to(self, device: torch.device) -> "PCAGaussianPrior":
        return PCAGaussianPrior(
            split_name=self.split_name,
            mode=self.mode,
            n_train=self.n_train,
            latent_dim=self.latent_dim,
            explained_variance_ratio=self.explained_variance_ratio,
            mean_z=self.mean_z.to(device),
            basis_w=self.basis_w.to(device),
            eigvals=self.eigvals.to(device),
            radial_beta=self.radial_beta.to(device) if self.radial_beta is not None else None,
            radial_stats=self.radial_stats,
        )

    def prior_mean_flat(self, r_m: torch.Tensor | None = None) -> torch.Tensor:
        """Return prior mean [..., 256] (constant for 'pca', conditional on r_m for 'radial_pca')."""
        if self.mode == "pca":
            if r_m is None:
                return self.mean_z
            return self.mean_z.expand(*r_m.shape, Z_DIM)
        assert r_m is not None and self.radial_beta is not None and self.radial_stats is not None, (
            "radial_pca requires r_m tensor"
        )
        m_inv, s_inv, m_r, s_r = self.radial_stats
        r_f = r_m.to(dtype=self.basis_w.dtype, device=self.basis_w.device)
        x1 = (1.0 / r_f.clamp(min=1.0) - m_inv) / s_inv
        x2 = (r_f - m_r) / s_r
        feats = torch.stack([torch.ones_like(r_f), x1, x2], dim=-1)  # [..., 3]
        return feats @ self.radial_beta  # [..., 256]

    def decode(self, theta: torch.Tensor, r_m: torch.Tensor | None = None) -> torch.Tensor:
        """Differentiably map whitened latent theta [..., d] -> local NURBS z [..., 4, 8, 8]."""
        mu = self.prior_mean_flat(r_m)
        if mu.ndim == 1:
            z_flat = mu + theta @ self.basis_w.T
        else:
            # Broadcast mu [..., 256] against theta [..., d] (e.g. [M, 1, 256] vs [M, P, d])
            z_flat = mu + theta @ self.basis_w.T
        return z_flat.reshape(*theta.shape[:-1], *Z_SHAPE)

    def encode(self, z_local: torch.Tensor, r_m: torch.Tensor | None = None) -> torch.Tensor:
        """Project z_local [..., 4, 8, 8] into whitened latent coordinates [..., d]."""
        z_flat = z_local.reshape(*z_local.shape[:-3], Z_DIM)
        mu = self.prior_mean_flat(r_m)
        residual = z_flat - mu
        # Since W = V * sqrt(lam), pseudoinverse W^+ = diag(1/sqrt(lam)) @ V^T = diag(1/lam) @ W^T
        return (residual @ self.basis_w) / self.eigvals.clamp(min=1e-12)


def fit_pca_prior(
    split_name: sl.SplitName,
    cache: dict[str, Any],
    latent_dim: int,
    *,
    mode: PriorMode = "pca",
    ridge_lambda: float = 1e-4,
    exclude_ids: Iterable[str] | None = None,
) -> PCAGaussianPrior:
    """Fit a PCA or radial [1/r, r]-detrended residual PCA Gaussian prior strictly on split Train mirrors.

    exclude_ids (Open #8 cross-fitting): Train mirrors left out of the fit. Must be a subset of the split's
    QC-passed Train mirrors; None or empty reproduces the original fit exactly.
    """
    train_ids = sl.get_split_ids(split_name, ("train",))
    sl.assert_no_leakage(split_name, train_ids, allowed_roles=("train",))
    if exclude_ids:
        excl = set(exclude_ids)
        not_train = sorted(excl - set(train_ids))
        if not_train:
            raise ValueError(f"exclude_ids must be QC-passed Train mirrors of {split_name!r}; got {not_train[:10]}")
        train_ids = [h for h in train_ids if h not in excl]
    table = sl.load_split_table(split_name)

    z_mat = np.stack(
        [cache["mirrors"][hid]["z_local"].numpy().reshape(-1) for hid in train_ids],
        axis=0,
    ).astype(np.float64)
    n_train, dim = z_mat.shape
    assert dim == Z_DIM, f"Expected {Z_DIM} z control points, got {dim}"
    if latent_dim < 1 or latent_dim >= n_train:
        raise ValueError(f"latent_dim={latent_dim} must satisfy 1 <= d < n_train={n_train}")

    mean_z = z_mat.mean(axis=0)
    radial_beta = None
    radial_stats = None

    if mode == "pca":
        z_res = z_mat - mean_z[None, :]
    elif mode == "radial_pca":
        r = np.array([table[hid]["r_m"] for hid in train_ids], dtype=np.float64)
        inv_r = 1.0 / r
        m_inv, s_inv = float(inv_r.mean()), float(inv_r.std())
        m_r, s_r = float(r.mean()), float(r.std())
        x_mat = np.column_stack([np.ones(n_train), (inv_r - m_inv) / s_inv, (r - m_r) / s_r])
        # Mild ridge on non-intercept features for numerical stability
        reg = np.diag([0.0, ridge_lambda, ridge_lambda])
        beta = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ z_mat)  # [3, 256]
        z_res = z_mat - x_mat @ beta
        radial_beta = torch.tensor(beta, dtype=torch.float32)
        radial_stats = (m_inv, s_inv, m_r, s_r)
    else:
        raise ValueError(f"Unsupported prior mode={mode!r}")

    # Exact float64 SVD of residual matrix (unbiased covariance eigenvalues = s^2 / (N - 1))
    _, sv, vt = np.linalg.svd(z_res, full_matrices=False)
    eigvals_all = (sv ** 2) / float(n_train - 1)
    total_var = float(eigvals_all.sum())
    eigvals = np.maximum(eigvals_all[:latent_dim], 1e-12)
    evr = float(eigvals.sum() / max(total_var, 1e-12))

    basis_w = vt[:latent_dim].T * np.sqrt(eigvals)[None, :]  # [256, d]
    return PCAGaussianPrior(
        split_name=split_name,
        mode=mode,
        n_train=n_train,
        latent_dim=latent_dim,
        explained_variance_ratio=round(evr, 6),
        mean_z=torch.tensor(mean_z, dtype=torch.float32),
        basis_w=torch.tensor(basis_w, dtype=torch.float32),
        eigvals=torch.tensor(eigvals, dtype=torch.float32),
        radial_beta=radial_beta,
        radial_stats=radial_stats,
    )
