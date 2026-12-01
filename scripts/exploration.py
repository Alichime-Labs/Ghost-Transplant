"""Exploratory ghosts (labelled exploratory; never used for decisions).

Builds masked / projected versions of g from the main donors and writes relearning specs.
Each variant is stored as a pseudo-run directory holding the displacement vector, and added
to R exactly like a ghost.
"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost import train as T
from ghost.transplant import total_norm, tensor_norms
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_manifest as bm

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', default='101')
ap.add_argument('--lam', type=float, default=None)
ap.add_argument('--selection', default='results/lambda_selection.json')
ap.add_argument('--root', default='results/runs')
ap.add_argument('--out', default='manifests/explore.jsonl')
args = ap.parse_args()
lam = args.lam
if lam is None:
    lam = json.load(open(args.selection))['g']['lambda']
seeds = [int(x) for x in args.seeds.split(',')]
cfg = json.load(open('configs/main.json'))
specs = []


def load(seed, name):
    return torch.load(os.path.join(args.root, bm.pre_of(cfg, seed) + f'_{name}', 'weights.pt'),
                      map_location='cpu', weights_only=False)


def scale_to(v, ref):
    """Rescale v tensor by tensor to match ref's tensor norms."""
    nv, nr = tensor_norms(v), tensor_norms(ref)
    return {k: v[k] * (nr[k] / (nv[k] + 1e-12)) for k in v}


for s in seeds:
    H, N, P, Q, R = load(s, 'H'), load(s, 'N'), load(s, 'P'), load(s, 'Q'), load(s, 'R')
    g = {k: H[k] - N[k] for k in H}
    gX = {k: P[k] - N[k] for k in H}
    gn = {k: N[k] - Q[k] for k in H}
    variants = {}
    for li in (0, 1):
        for part in ('attn', 'mlp'):
            tag = f'l{li}_{part}'
            variants[tag] = {k: (v if (f'blocks.{li}.{part}' in k) else torch.zeros_like(v))
                             for k, v in g.items()}
    flat = torch.cat([g[k].flatten() for k in sorted(g)])
    for q in (0.10, 0.25):
        thr = torch.quantile(flat.abs(), 1.0 - q)
        variants[f'top{int(q*100)}'] = {k: torch.where(v.abs() >= thr, v, torch.zeros_like(v))
                                        for k, v in g.items()}
    # remove the component shared with gX and gnull, per tensor (scalar projection)
    orth = {}
    for k in g:
        v = g[k].flatten()
        for other in (gX, gn):
            u = other[k].flatten()
            denom = float(u @ u) + 1e-12
            v = v - (float(v @ u) / denom) * u
        orth[k] = v.reshape(g[k].shape)
    variants['orth'] = orth
    for tag, v in variants.items():
        rid = f'xg_{tag}_s{s}'
        d = os.path.join(args.root, rid)
        os.makedirs(d, exist_ok=True)
        torch.save({k: t.clone() for k, t in v.items()}, os.path.join(d, 'weights.pt'))
        json.dump({'note': 'exploratory displacement vector, not a model', 'lambda': lam,
                   'variant': tag, 'norm': total_norm(v), 'g_norm': total_norm(g)},
                  open(os.path.join(d, 'meta.json'), 'w'))
        sp = bm.relearn_spec(cfg, s, f'x_{tag}', bm.pre_of(cfg, s) + '_R', [(rid, 1.0)], lam,
                             'test', norm_ref_terms=None,
                             eval_ops=[cfg['ops']['A'], cfg['ops']['B'], cfg['ops']['C']])
        sp['run_id'] = f'x_{tag}_s{s}'
        specs.append(sp)
with open(args.out, 'w') as f:
    for sp in specs:
        f.write(json.dumps(sp) + '\n')
print(f'{len(specs)} exploratory runs -> {args.out} (lambda={lam})')