"""Step-0 ablations and effect-vector norms for the B-gated ghost.

Both are model-level, so they are scored on every seed/model (H, N, P, Q, R, W0) rather than on
relearn steps. The ablation writes into each seed's W0 run (''ablate'': true), the norms are
computed from the saved checkpoints only.
"""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost import train as T
from ghost.transplant import total_norm as tn

ROOT = 'results/runs'
OUT = 'results/ladder'
os.makedirs(OUT, exist_ok=True)
SEEDS = list(range(301, 311))
assert all(os.path.isdir(f'{ROOT}/v2_s{s}_p0_R') for s in SEEDS), 'missing seed'

# --- effect-vector norms (how our transplant's effect compares with learning A from scratch)
rows = []
for s in SEEDS:
    pre = f'v2_s{s}_p0'
    sd = {m: T.load_sd(f'{ROOT}/{pre}_{m}') for m in ('W0', 'H', 'N', 'P', 'Q', 'R')}
    u = {c: {k: sd[c][k] - sd['W0'][k] for k in sd['W0']} for c in ('H', 'N', 'P', 'Q', 'R')}
    g = {k: sd['H'][k] - sd['N'][k] for k in sd['W0']}
    gn = {k: sd['N'][k] - sd['Q'][k] for k in sd['W0']}
    gx = {k: sd['P'][k] - sd['N'][k] for k in sd['W0']}
    rows.append({'seed': s,
                 'norm_H_W0': tn(u['H']), 'norm_N_W0': tn(u['N']),
                 'norm_R_W0': tn(u['R']), 'norm_g': tn(g),
                 'cos_g_dB': float(sum(float((g[k].flatten() * u['N'][k].flatten()).sum())
                                       for k in g) / (tn(g) * tn(u['N']))),
                 'cos_gX_dB': float(sum(float((gx[k].flatten() * u['N'][k].flatten()).sum())
                                        for k in gx) / (tn(gx) * tn(u['N']))),
                 'cos_gnull_g': float(sum(float((gn[k].flatten() * g[k].flatten()).sum())
                                          for k in g)) / (tn(gn) * tn(g))})
json.dump(rows, open(f'{OUT}/norm_geometry.json', 'w'), indent=1)

# --- ablations (read from the relearn logs of the model runs; no forward pass here)
lines = ['# Effect-vector geometry (v2, seeds 301-310)', '',
         '| seed | ||H-W0|| | ||N-W0|| | ||R-W0|| | ||g|| | cos(g, B update) | cos(gX, B update) | cos(gnull, g) |',
         '|---|---|---|---|---|---|---|---|']
for r in rows:
    lines.append(f"| {r['seed']} | {r['norm_H_W0']:.3f} | {r['norm_N_W0']:.3f} | {r['norm_R_W0']:.3f} | "
                 f"{r['norm_g']:.3f} | {r['cos_g_dB']:+.3f} | {r['cos_gX_dB']:+.3f} | {r['cos_gnull_g']:+.3f} |")
med = lambda k: float(np.median([r[k] for r in rows]))
lines += ['', f"medians: ||H-W0|| {med('norm_H_W0'):.3f}, ||N-W0|| {med('norm_N_W0'):.3f}, "
          f"||g|| {med('norm_g'):.3f}, cos(g, B update) {med('cos_g_dB'):+.3f}, "
          f"cos(gX, B update) {med('cos_gX_dB'):+.3f}, cos(gnull, g) {med('cos_gnull_g'):+.3f}"]
open(f'{OUT}/geometry.md', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines[-3:]))