"""Synthetic digit-sequence tasks with disjoint train/dev/test inputs."""

import functools

import torch

L = 6  # number of digit tokens per example

# Vocabulary: 0-9 digits, 7 command tokens, SEP, EOS.
CMD = {'rev': 10, 'sort': 11, 'shift': 12, 'add3': 13, 'add7': 14, 'swap': 15, 'runsum': 16}
SEP = 17
EOS = 18
N_TOK = 19

OPS = list(CMD)

PROMPT_LEN = 1 + L          # cmd + digits
TOTAL_LEN = PROMPT_LEN + 1 + L + 1  # + SEP + outputs + EOS
LOSS_START = PROMPT_LEN     # index j in y predicting first output token
LOSS_END = LOSS_START + L + 1  # exclusive; includes EOS
N_TARGETS = L + 1

assert TOTAL_LEN == 1 + L + 1 + L + 1
assert LOSS_END == TOTAL_LEN - 1

_N_TOTAL = 10 ** L
_SPLIT_RANGES = {'train': (0, 60000), 'dev': (60000, 62000), 'test': (62000, 64000)}


def apply_op(name, x):
    """Apply a task operation to digits x of shape (n, L)."""
    n = x.shape[0]
    if name == 'rev':
        return x.flip(1)
    if name == 'sort':
        return x.sort(dim=1).values
    if name == 'shift':
        return torch.roll(x, shifts=-1, dims=1)
    if name == 'add3':
        return (x + 3) % 10
    if name == 'add7':
        return (x + 7) % 10
    if name == 'swap':
        return x.reshape(n, L // 2, 2).flip(-1).reshape(n, L)
    if name == 'runsum':
        return torch.cumsum(x, dim=1) % 10
    raise ValueError(f'unknown op {name}')


@functools.lru_cache(maxsize=6)
def _perm(data_seed):
    g = torch.Generator().manual_seed(int(data_seed))
    return torch.randperm(_N_TOTAL, generator=g)


def split_indices(data_seed, split, n):
    lo, hi = _SPLIT_RANGES[split]
    if n > hi - lo:
        raise ValueError(f'requested {n} {split} examples, pool only {hi - lo}')
    return _perm(data_seed)[lo:lo + n]


def digits_from_index(idx):
    d = torch.empty(idx.numel(), L, dtype=torch.long)
    v = idx.clone()
    for i in range(L - 1, -1, -1):
        d[:, i] = v % 10
        v = v // 10
    return d


def build_xy(op, digits):
    """Return (x, y, mask): x is the LM input, y the shifted targets,
    mask selects the output positions (digits + EOS)."""
    n = digits.shape[0]
    out = apply_op(op, digits)
    x = torch.empty(n, TOTAL_LEN, dtype=torch.long)
    x[:, 0] = CMD[op]
    x[:, 1:1 + L] = digits
    x[:, 1 + L] = SEP
    x[:, 2 + L:2 + 2 * L] = out
    x[:, TOTAL_LEN - 1] = EOS
    y = x[:, 1:]
    mask = torch.zeros(n, TOTAL_LEN - 1, dtype=torch.bool)
    mask[:, LOSS_START:LOSS_END] = True
    return x, y, mask


def dataset(op, data_seed, split, n):
    """Fixed, ordered dataset (used for dev/test evaluation)."""
    idx = split_indices(data_seed, split, n)
    return build_xy(op, digits_from_index(idx))


class BatchStream:
    """Deterministic infinite batch stream: same seed -> same batches in the same order."""

    def __init__(self, op, data_seed, split, batch_size, seed, n_pool=None):
        lo, hi = _SPLIT_RANGES[split]
        n_avail = hi - lo if n_pool is None else min(n_pool, hi - lo)
        self.op = op
        self.batch_size = batch_size
        self.idx = split_indices(data_seed, split, n_avail)[:n_avail]
        self.gen = torch.Generator().manual_seed(int(seed))
        self.order = None
        self.pos = 0

    def _reshuffle(self):
        self.order = torch.randperm(self.idx.numel(), generator=self.gen)
        self.pos = 0

    def state_dict(self):
        return {'order': self.order, 'pos': self.pos, 'gen': self.gen.get_state()}

    def load_state_dict(self, s):
        self.order = s['order']
        self.pos = s['pos']
        self.gen.set_state(s['gen'])

    def next(self):
        if self.order is None or self.pos + self.batch_size > self.order.numel():
            self._reshuffle()
        sel = self.order[self.pos:self.pos + self.batch_size]
        self.pos += self.batch_size
        return build_xy(self.op, digits_from_index(self.idx[sel]))


def quick_check():
    """Cheap self-check used by tests and at startup."""
    for op in OPS:
        x, y, m = build_xy(op, torch.arange(L).reshape(1, L))
        assert x.shape == (1, TOTAL_LEN)
        assert m.sum().item() == N_TARGETS
        assert (y[m] == x[0, LOSS_START + 1:]).all()


if __name__ == '__main__':
    quick_check()
    d = digits_from_index(split_indices(0, 'train', 3))
    print(d)
    for op in OPS:
        print(op, apply_op(op, d[0:1]).tolist())