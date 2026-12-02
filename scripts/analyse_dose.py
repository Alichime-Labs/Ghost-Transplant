"""Dose-response of transplantability (v2, seeds 201-202).

For each forgetting dose d (number of B steps after A): H_d = A then B for d steps,
N_d = C then B for d steps, g_d = H_d - N_d, R = C then B (600 steps, different data).
The transplant R + lambda*g_d is compared with the norm-matched noise control at the same lambda.
Two lambdas are reported: lambda=1.0 (maximum step-0 transfer, but it overwrites B) and
lambda=0.1 (B preserved at step 0).
"""
import glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = 'results/runs'
OUT = 'results/dose'
os.makedirs(OUT, exist_ok=True)
DOSES = [0, 25, 50, 100, 200, 400, 600]
SEEDS = [201, 202]
LAMS = {1.0: '', 0.1: '_l0.1'}


def log(rid):
    fp = os.path.join(ROOT, rid, 'relearn_log.json')
    return json.load(open(fp)) if os.path.exists(fp) else None


rows = []
for d in DOSES:
    for lam, suf in LAMS.items():
        rec = {'dose': d, 'lambda': lam}
        for s in SEEDS:
            H = log(f'v2_s{s}_p0_re_Hd{d}')
            g = log(f'v2_s{s}_p0_re_g_d{d}{suf}')
            n = log(f'v2_s{s}_p0_re_noise_d{d}{suf}')
            rec[f'H_{s}'] = None if H is None else {
                'steps': H['steps_to_target'], 'A0': H['step0']['runsum']['exact'] * 100}
            rec[f'g_{s}'] = None if g is None else {
                'steps': g['steps_to_target'], 'A0': g['step0']['runsum']['exact'] * 100,
                'B0': g['step0']['add3']['exact'] * 100}
            rec[f'noise_{s}'] = None if n is None else {
                'steps': n['steps_to_target'], 'A0': n['step0']['runsum']['exact'] * 100,
                'B0': n['step0']['add3']['exact'] * 100}
        rows.append(rec)
json.dump(rows, open(f'{OUT}/dose_rows.json', 'w'), indent=1)


def agg(rec, key, field):
    vals = [rec[f'{key}_{s}'][field] for s in SEEDS if rec.get(f'{key}_{s}') is not None]
    return float(np.mean(vals)) if vals else float('nan')


lines = ['# Forgetting dose (v2, seeds 201-202, exploratory)', '',
         'H_d learned A then B for d steps; g_d = H_d - N_d; transplanted into R at lambda.',
         'Censored runs count as 500 steps.', '']
for lam in LAMS:
    lines += [f'## lambda = {lam}', '',
              '| dose | H relearn steps | H A@0 (pp) | g transplant steps | g A@0 (pp) | g B@0 (pp) | noise steps | noise B@0 (pp) |',
              '|---|---|---|---|---|---|---|---|']
    for rec in [r for r in rows if r['lambda'] == lam]:
        hs = [rec[f'H_{s}']['steps'] for s in SEEDS if rec.get(f'H_{s}')]
        gs = [rec[f'g_{s}']['steps'] for s in SEEDS if rec.get(f'g_{s}')]
        ns = [rec[f'noise_{s}']['steps'] for s in SEEDS if rec.get(f'noise_{s}')]
        fmt = lambda v: '-'.join(str(x) for x in v) if v else '-'
        lines.append(f"| {rec['dose']} | {fmt(hs)} | {agg(rec, 'H', 'A0'):.1f} | {fmt(gs)} | "
                     f"{agg(rec, 'g', 'A0'):.1f} | {agg(rec, 'g', 'B0'):.1f} | {fmt(ns)} | "
                     f"{agg(rec, 'noise', 'B0'):.1f} |")
    lines.append('')
open(f'{OUT}/dose.md', 'w').write('\n'.join(lines))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (field, ylab, title) in zip(
        axes,
        [('A0', 'A accuracy at step 0 (%)', 'Skill present right after the transplant'),
         ('B0', 'B accuracy at step 0 (%)', 'Collateral damage to the kept skill B'),
         ('steps', 'steps to relearn A (censored = 500)', 'Relearning speed')]):
    for lam, style in [(1.0, '-o'), (0.1, '--s')]:
        for key, colour in [('g', 'tab:red'), ('noise', 'tab:gray')]:
            ys = [agg(r, key, field) for r in rows if r['lambda'] == lam]
            ax.plot(DOSES, ys, style, color=colour, alpha=1.0 if key == 'g' else 0.55,
                    label=f"{key} (lambda={lam})")
    ax.axhline(100, color='k', lw=0.5, ls=':')
    ax.set_xlabel('forgetting dose (B steps after A)')
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=6.5)
axes[0].plot(DOSES, [agg(r, 'H', 'A0') for r in rows if r['lambda'] == 1.0], '-^',
             color='tab:blue', label='H (donor, no transplant)')
axes[0].legend(fontsize=6.5)
fig.tight_layout()
fig.savefig(f'{OUT}/dose_curve.png', dpi=160)
print('\n'.join(lines))
