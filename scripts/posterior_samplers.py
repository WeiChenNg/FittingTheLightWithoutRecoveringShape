"""Batched posterior samplers (SVGD & OU-Langevin) and uncertainty/statistical evaluation utilities.

All batched samplers operate on theta of shape [M, P, d] where each of the M problems
(mirror x draw) evolves its P particles completely independently (zero cross-problem coupling).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy import stats


def clip_score_per_particle(grad: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Clip per-particle gradient L2 norm without changing direction when above max_norm."""
    if max_norm <= 0.0:
        return grad
    norms = grad.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = torch.clamp(max_norm / norms, max=1.0)
    return grad * scale


def svgd_velocity(
    theta: torch.Tensor,       # [M, P, d]
    score: torch.Tensor,       # [M, P, d] = grad_theta log p(theta | y)
    min_bandwidth: float = 1e-4,
) -> torch.Tensor:
    """Exact batched Stein Variational Gradient Descent velocity field (Liu & Wang, 2016).

    Uses median-heuristic RBF kernel independently per problem m in [0, M).
    """
    m, p, _ = theta.shape
    if p == 1:
        return score

    # Pairwise differences diff[m, j, i, :] = theta[m, i] - theta[m, j]
    diff = theta.unsqueeze(1) - theta.unsqueeze(2)          # [M, P, P, d]
    sq_dist = (diff * diff).sum(dim=-1)                     # [M, P, P]

    # Median of strictly upper-triangular pairwise squared distances per problem m
    tri_i, tri_j = torch.triu_indices(p, p, offset=1, device=theta.device)
    upper = sq_dist[:, tri_i, tri_j]                        # [M, P*(P-1)/2]
    med_sq = upper.median(dim=-1).values                    # [M]
    h = (med_sq / max(2.0 * math.log(p + 1.0), 1e-6)).clamp(min=min_bandwidth)  # [M]

    k_mat = torch.exp(-sq_dist / (2.0 * h.view(m, 1, 1)))   # [M, P, P], k_mat[:, j, i] = k(x_j, x_i)
    # Attractive term: (1/P) sum_j k(x_j, x_i) * score(x_j)
    attract = torch.einsum("mji,mjd->mid", k_mat, score) / float(p)
    # Repulsive term: (1/P) sum_j grad_{x_j} k(x_j, x_i) = (1/P) sum_j k(x_j, x_i) * (x_i - x_j) / h
    repulse = (k_mat.unsqueeze(-1) * diff).sum(dim=1) / (float(p) * h.view(m, 1, 1))
    return attract + repulse


class BatchedSVGDUpdater:
    """RMSprop-preconditioned SVGD updater on batched particles [M, P, d]."""

    def __init__(
        self,
        shape: tuple[int, int, int],
        lr: float,
        device: torch.device,
        alpha: float = 0.9,
        eps: float = 1e-6,
        max_grad_norm: float = 20.0,
    ) -> None:
        self.lr = float(lr)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.max_grad_norm = float(max_grad_norm)
        self.sq_avg = torch.zeros(shape, dtype=torch.float32, device=device)
        self.step_count = 0

    @torch.no_grad()
    def step(self, theta: torch.Tensor, score: torch.Tensor, lr_scale: float = 1.0) -> torch.Tensor:
        self.step_count += 1
        clipped_score = clip_score_per_particle(score, self.max_grad_norm)
        phi = svgd_velocity(theta, clipped_score)
        if self.step_count == 1:
            self.sq_avg.copy_(phi * phi)
        else:
            self.sq_avg.mul_(self.alpha).addcmul_(phi, phi, value=1.0 - self.alpha)
        return theta + (self.lr * lr_scale) * phi / (self.sq_avg.sqrt() + self.eps)


@torch.no_grad()
def ou_langevin_step(
    theta: torch.Tensor,       # [M, P, d]
    lik_grad: torch.Tensor,    # [M, P, d] = grad_theta log p(y | theta) = -beta * grad_theta loss
    eta: float,
    max_lik_grad_norm: float = 20.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Exact prior Ornstein-Uhlenbeck Exponential Integrator for Langevin SDE:
        d theta = 0.5 * (-theta + lik_grad) dt + dW_t.

    For lik_grad == 0, stationary distribution is EXACTLY N(0, I_d) for any step size eta > 0.
    """
    g_lik = clip_score_per_particle(lik_grad, max_lik_grad_norm)
    decay = math.exp(-0.5 * eta)
    drift_coeff = 1.0 - decay
    noise_std = math.sqrt(max(1.0 - math.exp(-eta), 0.0))
    eps = torch.randn(theta.shape, dtype=theta.dtype, device=theta.device, generator=generator)
    return decay * theta + drift_coeff * g_lik + noise_std * eps


def ensemble_crps(samples: np.ndarray, target: np.ndarray | float) -> np.ndarray:
    """Exact empirical CRPS over ensemble axis 0: samples [P, ...], target [...] -> [...].

    CRPS(F_P, y) = (1/P) sum_i |x_i - y| - (1/(2 P^2)) sum_{i,j} |x_i - x_j|.
    Reduces identically to MAE |x - y| when P == 1 (deterministic point estimate).
    """
    x = np.asarray(samples, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    p = x.shape[0]
    term1 = np.mean(np.abs(x - y[None, ...]), axis=0)
    if p == 1:
        return term1
    # Fast exact O(P log P) computation of (1/(2 P^2)) sum_{i,j} |x_i - x_j| via sorting along axis 0:
    # sum_{i,j} |x_i - x_j| = 2 * sum_{k=0}^{P-1} (2*k - P + 1) * x_(k)
    xs = np.sort(x, axis=0)
    weights = (2.0 * np.arange(p, dtype=np.float64) - p + 1.0).reshape((p,) + (1,) * (x.ndim - 1))
    term2 = np.sum(weights * xs, axis=0) / float(p * p)
    return np.maximum(term1 - term2, 0.0)


def interval_coverage_90(samples: np.ndarray, target: np.ndarray | float) -> dict[str, np.ndarray]:
    """Compute 90% predictive interval coverage indicators (0/1) and widths along ensemble axis 0.

    Returns both:
    - empirical ('weibull' unbiased order-statistic quantile, equals [min, max] for P <= 19)
    - student_t (mean +/- t_{0.95, P-1} * sqrt(1 + 1/P) * s, exact 90% under Gaussian for any P >= 2)
    """
    x = np.asarray(samples, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    p = x.shape[0]

    lo_emp = np.quantile(x, 0.05, axis=0, method="weibull")
    hi_emp = np.quantile(x, 0.95, axis=0, method="weibull")
    cov_emp = ((y >= lo_emp) & (y <= hi_emp)).astype(np.float64)
    width_emp = hi_emp - lo_emp

    if p >= 2:
        mu = np.mean(x, axis=0)
        sd = np.std(x, axis=0, ddof=1)
        half = float(stats.t.ppf(0.95, df=p - 1)) * math.sqrt(1.0 + 1.0 / float(p)) * sd
        lo_t, hi_t = mu - half, mu + half
        cov_t = ((y >= lo_t) & (y <= hi_t)).astype(np.float64)
        width_t = 2.0 * half
    else:
        cov_t = np.zeros_like(cov_emp)
        width_t = np.zeros_like(width_emp)

    return {
        "cov90_emp": cov_emp,
        "width90_emp": width_emp,
        "cov90_t": cov_t,
        "width90_t": width_t,
    }


def paired_wilcoxon_directional(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    *,
    higher_is_better: bool = False,
    non_inferiority_delta: float | None = None,
) -> dict[str, Any]:
    """Paired Wilcoxon test comparing method A against baseline B with explicit metric direction.

    - diff_raw = a - b
    - loss_diff = (b - a) if higher_is_better else (a - b), so loss_diff < 0 ALWAYS means A is better than B.
    - Non-inferiority (when delta is provided): one-sided test of H0: loss_diff >= delta vs H1: loss_diff < delta.
    """
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    assert arr_a.shape == arr_b.shape and arr_a.ndim == 1
    diff_raw = arr_a - arr_b
    loss_diff = -diff_raw if higher_is_better else diff_raw

    n = int(arr_a.size)
    n_a_better = int(np.sum(loss_diff < -1e-12))
    n_b_better = int(np.sum(loss_diff > 1e-12))
    if np.sum(np.abs(loss_diff) > 1e-12) == 0:
        p_two, stat_two = 1.0, 0.0
    else:
        res = stats.wilcoxon(loss_diff, alternative="two-sided", zero_method="wilcox")
        p_two, stat_two = float(res.pvalue), float(res.statistic)

    out: dict[str, Any] = {
        "n": n,
        "higher_is_better": higher_is_better,
        "mean_diff": round(float(diff_raw.mean()), 6),
        "median_diff": round(float(np.median(diff_raw)), 6),
        "n_a_better": n_a_better,
        "n_b_better": n_b_better,
        "stat": round(stat_two, 4),
        "p_two_sided": p_two,
        "a_sig_better": bool(p_two < 0.05 and float(np.median(loss_diff)) < 0.0 and n_a_better > n_b_better),
        "a_sig_worse": bool(p_two < 0.05 and float(np.median(loss_diff)) > 0.0 and n_b_better > n_a_better),
    }

    if non_inferiority_delta is not None:
        shifted = loss_diff - float(non_inferiority_delta)
        if np.sum(np.abs(shifted) > 1e-12) == 0:
            p_ni = 1.0
        else:
            p_ni = float(stats.wilcoxon(shifted, alternative="less", zero_method="wilcox").pvalue)
        out["non_inferiority_delta"] = float(non_inferiority_delta)
        out["p_non_inferiority"] = p_ni
        out["pass_non_inferiority"] = bool(p_ni < 0.05)

    return out
