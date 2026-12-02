"""Figures for the v2 README and paper, drawn only from files the analysis scripts wrote."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'results/figures'
os.makedirs(OUT, exist_ok=True)
L = json.load(open('results/ladder/ladder.json'))
G = json.load(open('results/ladder/norm_geometry.json'))
D = json.load(open('results/dose/dose_rows.json'))
S = json.load(open('results/analysis_v2_prereg/tables/summary.json'))

# 1. ladder forest plot: median ratio vs R with 95% CI, per variant
rows = [r for r in L if 'R' in r['cells'] and r['name'] != 'R (no transplant)']
rows = sorted(rows, key=lambda r: r['cells']['R'][0])
fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(rows) + 0.9))
for i, r in enumerate(rows):
    m, lo, hi = r['cells']['R']
    colour = 'tab:red' if 'gated' in r['name'] or 'preregistered lambda' == r['name'].split(' (')[0].replace('g at the ', '') else 'tab:blue'
    ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt='o', color=colour, capsize=3)
ax.axvline(1.0, color='k', lw=0.8, ls='--')
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r['name'] for r in rows], fontsize=7)
ax.set_xlabel('median relearning steps / R relearning steps (lower is better)')
ax.set_title('Every transplant variant tried in v2 (seeds 301-310)', fontsize=9)
fig.tight_layout()
fig.savefig(f'{OUT}/ladder_forest.png', dpi=170)

# 2. geometry: cos(g, B update) per seed
fig, ax = plt.subplots(figsize=(6.4, 3.0))
seeds = [g['seed'] for g in G]
ax.plot(seeds, [g['cos_g_dB'] for g in G], 'o-', label='cos(g, B update)')
ax.plot(seeds, [g['cos_gX_dB'] for g in G], 's--', label='cos(g_X, B update)', alpha=0.7)
ax.plot(seeds, [g['cos_gnull_g'] for g in G], '^:', label='cos(g_null, g)', alpha=0.7)
ax.axhline(0, color='k', lw=0.6)
ax.set_xlabel('test seed')
ax.set_ylabel('cosine')
ax.set_title('Why the ghost helps: it points opposite to the B update that R also makes', fontsize=8.5)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f'{OUT}/geometry.png', dpi=170)

# 3. dose curve is drawn by analyse_dose.py; copy into figures for one place
import shutil
shutil.copy('results/dose/dose_curve.png', f'{OUT}/dose_curve.png')
print('wrote', sorted(os.listdir(OUT)))
