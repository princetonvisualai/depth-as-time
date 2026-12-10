"""Differentiable Frechet distance, vendored from FD-Loss (https://github.com/Jiawei-Yang/FD-loss,
frechet_distance/losses.py, commit 5c03b81; MIT License, Copyright (c) 2026 FD-Loss Authors, see
THIRD_PARTY_LICENSES.md). Only the two functions we use; the code path is unchanged."""
import torch


def precompute_sigma_ref_sqrt(sigma_ref):
    """sigma_ref^{1/2} via eigendecomposition (computed once; the reference is fixed)."""
    eigvals, eigvecs = torch.linalg.eigh(sigma_ref)
    return eigvecs @ torch.diag(eigvals.clamp(min=0).sqrt()) @ eigvecs.T


def frechet_distance_loss(mu_ref, sigma_ref, mu, sigma, sigma_ref_sqrt):
    """|mu - mu_ref|^2 + tr(sigma) + tr(sigma_ref) - 2 tr((sigma_ref^1/2 sigma sigma_ref^1/2)^1/2),
    differentiable in (mu, sigma)."""
    dt = sigma.dtype
    mu_ref, sigma_ref, sigma_ref_sqrt = mu_ref.to(dt), sigma_ref.to(dt), sigma_ref_sqrt.to(dt)
    diff = mu - mu_ref
    M = sigma_ref_sqrt @ sigma @ sigma_ref_sqrt
    tr_covmean = torch.linalg.eigvalsh(0.5 * (M + M.T)).clamp(min=0).sqrt().sum()
    trace = torch.diagonal(sigma).sum() + torch.diagonal(sigma_ref).sum() - 2.0 * tr_covmean
    return (diff.dot(diff) + trace).float()
