"""Rebuild the figure set from the committed tables: dose curve, ladder forest, geometry.
Every panel reads a JSON written by an analysis script; no number is typed in by hand."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'results/figures'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})

# ---------- 1. dose response ----------
rows = json.load(open('results/dose/dose_rows.json'))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for lam, style in ((1.0, '-o'), (0.1, '--s')):
    pts = sorted((r['dose'], np.mean([r[k]['steps'] for k in r if k.startswith('g_')]))
                 for r in rows if abs(r['lambda'] - lam) < 1e-9)
    ax[0].plot(*zip(*pts), style, ms=3.5, label=f'g, lambda={lam}')
    pts = sorted((r['dose'], np.mean([r[k]['B0'] for k in r if k.startswith('g_')]))
                 for r in rows if abs(r['lambda'] - lam) < 1e-9)
    ax[1].plot(*zip(*pts), style, ms=3.5, label=f'g, lambda={lam}')
ax[0].set_xlabel('B steps the donor took (forgetting dose)')
ax[0].set_ylabel('steps to relearn A in R')
ax[0].set_title('Speed of the transplant vs forgetting dose', fontsize=8)
ax[1].axhline(95, color='grey', lw=0.8, ls=':')
ax[1].set_xlabel('forgetting dose (B steps)')
ax[1].set_ylabel('B accuracy at step 0 (%)')
ax[1].set_title('Collateral damage to the kept skill', fontsize=8)
for a in ax:
    a.set_ylim(bottom=0)
    a.legend(fontsize=6.5, frameon=False)
fig.tight_layout()
fig.savefig(f'{OUT}/dose_curve.png', dpi=190)
plt.close(fig)

# ---------- 2. ladder forest ----------
lad = json.load(open('results/ladder/ladder.json'))
rows = lad['rows'] if isinstance(lad, dict) and 'rows' in lad else lad
names, med, lo, hi = [], [], [], []
for r in rows:
    if r['name'].startswith('R ('):
        continue
    names.append(r['name'])
    cell = r['cells'].get('R')
    med.append(cell[0] if cell else np.nan)
    lo.append(cell[1] if cell else np.nan)
    hi.append(cell[2] if cell else np.nan)
y = np.arange(len(names))[::-1]
fig, ax = plt.subplots(figsize=(6.2, 0.27 * len(names) + 1.1))
ax.errorbar(med, y, xerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)],
            fmt='o', ms=3.5, lw=1, color='tab:blue')
ax.axvline(1.0, color='k', lw=0.8)
ax.axvline(0.8, color='tab:red', lw=0.8, ls='--')
ax.set_yticks(y)
ax.set_yticklabels(names, fontsize=6.2)
ax.set_xlabel('steps relative to R (median, 95% CI); dashed = the pre-registered 20% gain')
ax.set_xscale('log')
ax.set_title('Ladder: every variant tried vs the untouched recipient (exploratory, 10 seeds)', fontsize=7.5)
fig.tight_layout()
fig.savefig(f'{OUT}/ladder_forest.png', dpi=190, bbox_inches='tight')
plt.close(fig)

# ---------- 3. geometry ----------
geo = json.load(open('results/ladder/norm_geometry.json'))
per = {r['seed']: r for r in geo} if isinstance(geo, list) else geo['per_seed']
seeds = sorted(per)
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.5))
vals = [[per[s][k] for s in seeds] for k in ('norm_H_W0', 'norm_N_W0', 'norm_R_W0', 'norm_g')]
ax[0].boxplot(vals, tick_labels=['|H-W0|', '|N-W0|', '|R-W0|', '|g|'], showfliers=False)
ax[0].set_title('weight distance from the shared init W0', fontsize=8)
c = [[per[s][k] for s in seeds] for k in ('cos_g_dB', 'cos_gX_dB', 'cos_gnull_g')]
ax[1].boxplot(c, tick_labels=['cos(g, B-upd)', 'cos(gX, B-upd)', 'cos(gnull, g)'], showfliers=False)
ax[1].axhline(0, color='k', lw=0.7)
ax[1].tick_params(axis='x', labelsize=6.4)
ax[1].set_ylim(-1, 1)
ax[1].set_title('the ghost points against the B update', fontsize=8)
fig.tight_layout()
fig.savefig(f'{OUT}/geometry.png', dpi=190)
plt.close(fig)
print('wrote', sorted(os.listdir(OUT)))