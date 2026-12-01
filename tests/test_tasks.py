import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from ghost import tasks


def test_ops_exact():
    d = torch.tensor([[1, 2, 3, 4, 5, 6]])
    assert tasks.apply_op('rev', d).tolist() == [[6, 5, 4, 3, 2, 1]]
    assert tasks.apply_op('sort', torch.tensor([[9, 1, 5, 3, 7, 2]])).tolist() == [[1, 2, 3, 5, 7, 9]]
    assert tasks.apply_op('shift', d).tolist() == [[2, 3, 4, 5, 6, 1]]
    assert tasks.apply_op('add3', d).tolist() == [[4, 5, 6, 7, 8, 9]]
    assert tasks.apply_op('add7', d).tolist() == [[8, 9, 0, 1, 2, 3]]
    assert tasks.apply_op('swap', d).tolist() == [[2, 1, 4, 3, 6, 5]]
    assert tasks.apply_op('runsum', d).tolist() == [[1, 3, 6, 0, 5, 1]]


def test_shapes_and_mask():
    x, y, m = tasks.build_xy('rev', torch.arange(tasks.L).reshape(1, -1))
    assert x.shape == (1, tasks.TOTAL_LEN)
    assert y.shape == (1, tasks.TOTAL_LEN - 1)
    assert int(m.sum()) == tasks.N_TARGETS == tasks.L + 1
    assert torch.equal(y[m], x[0, tasks.LOSS_START + 1:])
    assert x[0, 0] == tasks.CMD['rev'] and x[0, 1 + tasks.L] == tasks.SEP
    assert x[0, -1] == tasks.EOS


def test_splits_disjoint():
    ia = set(tasks.split_indices(7, 'train', 2000).tolist())
    ib = set(tasks.split_indices(7, 'dev', 2000).tolist())
    ic = set(tasks.split_indices(7, 'test', 2000).tolist())
    assert not (ia & ib) and not (ia & ic) and not (ib & ic)
    # cross-seed: no evaluation input may ever appear in any training pool
    train_pools = set()
    for s in [7, 8, 4242, 4343, 1101, 1201, 2701]:
        train_pools |= set(tasks.split_indices(s, 'train', 2000).tolist())
    for ev in [4242, 4343, 7, 101]:
        assert not (train_pools & set(tasks.split_indices(ev, 'dev', 2000).tolist()))
        assert not (train_pools & set(tasks.split_indices(ev, 'test', 2000).tolist()))
    a = tasks.split_indices(7, 'train', 2000).tolist()
    b = tasks.split_indices(8, 'train', 2000).tolist()
    assert a != b  # different seeds order the training pool differently
    # and the global holdout is exactly 5% of all inputs
    assert int(tasks._HOLDOUT.sum()) == 50000


def test_stream_deterministic():
    s1 = tasks.BatchStream('rev', 3, 'train', 8, 11)
    s2 = tasks.BatchStream('rev', 3, 'train', 8, 11)
    for _ in range(5):
        x1, y1, m1 = s1.next()
        x2, y2, m2 = s2.next()
        assert torch.equal(x1, x2) and torch.equal(y1, y2) and torch.equal(m1, m2)
    s3 = tasks.BatchStream('rev', 3, 'train', 8, 12)
    assert not torch.equal(s1.next()[0], s3.next()[0])


def test_stream_state_roundtrip():
    s = tasks.BatchStream('sort', 3, 'train', 8, 11)
    for _ in range(3):
        s.next()
    st = s.state_dict()
    a = s.next()[0]
    s2 = tasks.BatchStream('sort', 3, 'train', 8, 11)
    s2.load_state_dict(st)
    assert torch.equal(a, s2.next()[0])