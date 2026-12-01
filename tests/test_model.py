import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from ghost import tasks
from ghost.model import build_model


def test_param_budget():
    m = build_model({})
    assert m.n_params() < 1_000_000
    assert 350_000 < m.n_params() < 450_000


def test_forward_shape():
    m = build_model({})
    x = torch.randint(0, tasks.N_TOK, (3, tasks.TOTAL_LEN))
    assert m(x).shape == (3, tasks.TOTAL_LEN, tasks.N_TOK)


def test_causal():
    torch.manual_seed(0)
    m = build_model({})
    m.eval()
    x = torch.randint(0, tasks.N_TOK, (1, tasks.TOTAL_LEN))
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 3) % tasks.N_TOK
    with torch.no_grad():
        a, b = m(x), m(x2)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)


def test_greedy_shape():
    m = build_model({})
    prompt = torch.randint(0, tasks.N_TOK, (4, tasks.LOSS_START + 1))
    out = m.greedy(prompt, tasks.N_TARGETS)
    assert out.shape == (4, tasks.N_TARGETS)