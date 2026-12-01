"""Ghost construction, norm matching, and sanity checks."""

import torch

from . import train as T


def ghost(a_sd, b_sd, coef=1.0):
    return {k: coef * (a_sd[k].float() - b_sd[k].float()) for k in a_sd}


def tensor_norms(sd):
    return {k: float(v.float().norm()) for k, v in sd.items()}


def total_norm(sd):
    return float(torch.sqrt(sum(v.float().pow(2).sum() for v in sd.values())))


def norm_mismatch(a_sd, b_sd):
    """Max relative per-tensor norm difference."""
    na, nb = tensor_norms(a_sd), tensor_norms(b_sd)
    worst = 0.0
    for k in na:
        worst = max(worst, abs(na[k] - nb[k]) / (na[k] + 1e-12))
    return worst


def identity_check(h_sd, n_sd, tol=1e-5):
    r = T.combine_weights(n_sd, [(h_sd, 1.0), (n_sd, -1.0)], 1.0)
    return max(float((r[k] - h_sd[k]).abs().max()) for k in h_sd)