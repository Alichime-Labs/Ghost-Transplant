import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from ghost import tasks, train as T
from ghost.model import build_model


def test_resume_is_bit_exact():
    # production runs are single-threaded; fix the thread count so this test cannot depend on
    # whatever a previous test left behind
    T.set_threads(1)
    torch.manual_seed(0)
    m1 = build_model({})
    s1 = tasks.BatchStream('rev', 5, 'train', 16, 3)
    o1 = T.make_optimizer(m1, 1e-3)
    T.train_phase(m1, s1, o1, 60, 1e-3, 0.01)

    with tempfile.TemporaryDirectory() as td:
        ck = os.path.join(td, 'ckpt.pt')
        torch.manual_seed(0)
        m2 = build_model({})
        s2 = tasks.BatchStream('rev', 5, 'train', 16, 3)
        o2 = T.make_optimizer(m2, 1e-3)
        T.train_phase(m2, s2, o2, 30, 1e-3, 0.01)
        T.save_ckpt(ck, m2, o2, s2, 0, 30)
        st = torch.load(ck, map_location='cpu', weights_only=False)
        m3 = build_model({})
        m3.load_state_dict(st['model'])
        s3 = tasks.BatchStream('rev', 5, 'train', 16, 3)
        s3.load_state_dict(st['stream'])
        o3 = T.make_optimizer(m3, 1e-3)
        o3.load_state_dict(st['opt'])
        T.train_phase(m3, s3, o3, 60, 1e-3, 0.01, start_step=30)
    for k, v1 in m1.state_dict().items():
        assert torch.equal(v1, m3.state_dict()[k]), f'mismatch in {k}'


def test_fresh_optimizer_has_no_state():
    m = build_model({})
    assert len(T.make_optimizer(m, 1e-3).state) == 0