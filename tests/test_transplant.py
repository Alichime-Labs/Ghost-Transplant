import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from ghost import train as T, transplant as G
from ghost.model import build_model


def _pair():
    torch.manual_seed(0)
    h = {k: v.clone() for k, v in build_model({}).state_dict().items()}
    torch.manual_seed(1)
    n = {k: v.clone() for k, v in build_model({}).state_dict().items()}
    return h, n


def test_identity_reconstructs_h():
    h, n = _pair()
    assert G.identity_check(h, n) < 1e-5


def test_norm_matching_exact():
    h, n = _pair()
    torch.manual_seed(2)
    p = {k: v.clone() for k, v in build_model({}).state_dict().items()}
    g = G.ghost(h, n)
    gx = G.ghost(p, n)
    assert G.norm_mismatch(g, gx) > 0.01
    zero = {k: torch.zeros_like(v) for k, v in n.items()}
    out = T.combine_weights(zero, [(gx, 1.0)], 1.0, ref=g)
    assert G.norm_mismatch(out, g) < 1e-4


def test_noise_norm_matched_and_deterministic():
    h, n = _pair()
    g = G.ghost(h, n)
    zero = {k: torch.zeros_like(v) for k, v in n.items()}
    a = T.combine_weights(zero, [], 1.0, ref=g, noise_seed=7)
    b = T.combine_weights(zero, [], 1.0, ref=g, noise_seed=7)
    c = T.combine_weights(zero, [], 1.0, ref=g, noise_seed=8)
    assert G.norm_mismatch(a, g) < 1e-4
    assert max(float((a[k] - b[k]).abs().max()) for k in a) == 0
    assert max(float((a[k] - c[k]).abs().max()) for k in a) > 0


def test_lambda_scales_linearly():
    h, n = _pair()
    r1 = T.combine_weights(n, [(h, 1.0), (n, -1.0)], 0.5)
    r2 = T.combine_weights(n, [(h, 1.0), (n, -1.0)], 1.0)
    err = max(float((r2[k] - n[k] - 2 * (r1[k] - n[k])).abs().max()) for k in n)
    assert err < 1e-5