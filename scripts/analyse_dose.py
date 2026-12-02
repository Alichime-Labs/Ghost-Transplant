"""Dose-response analysis: A accuracy retained in H_d, relearning speed of H_d and of R+g_d."""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--manifest', default='manifests/dose.jsonl')
ap.add_argument('--root', default='results/runs')
ap.add_argument('--out', default='results/dose')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
specs = [json.loads(l) for l in open(a.manifest) if l.strip()]
doses = sorted({int(sp['run_id'].split('_Hd')[-1]) for sp in specs if '_Hd' in sp['run_id']})


def rl(rid):
    fp = os.path.join(a.root, rid, 'relearn_log.json')
    return json.load(open(fp)) if os.path.exists(fp) else None


def tr(rid):
    fp = os.path.join(a.root, rid, 'train_log.json')
    return json.load(open(fp)) if os.path.exists(fp) else None


rows = []
for s in sorted({sp['exp_seed'] for sp in specs}):
    pre = f'v2_s{s}_p0'
    for d in doses:
        h = tr(f'{pre}_Hd{d}')
        nd = tr(f'{pre}_Nd{d}')
        hr = rl(f'{pre}_re_Hd{d}')
        tg = rl(f'{pre}_re_g_d{d}')
        nz = rl(f'{pre}_re_noise_d{d}')
        if not (h and hr and tg):
            continue
        rows.append({'seed': s, 'dose': d,
                     'A_H': h['final']['runsum']['exact'] * 100,
                     'A_N': nd['final']['runsum']['exact'] * 100 if nd else None,
                     'H_steps': hr['steps_to_target'], 'H_cens': hr['censored'],
                     'g_steps': tg['steps_to_target'], 'g_cens': tg['censored'],
                     'g_A0': tg['step0']['runsum']['exact'] * 100,
                     'g_B0': tg['step0']['add3']['exact'] * 100,
                     'noise_steps': nz['steps_to_target'] if nz else None})
json.dump(rows, open(f'{a.out}/dose_rows.json', 'w'), indent=1)
L = ['# Forgetting dose scan', '',
     'H_d = A then B for d steps; N_d = C then B for d steps; g_d = H_d - N_d; transplant at',
     'lambda=1.0 into R (C then B, 600 steps, different data).', '',
     '| dose | H A after B (%) | H relearn steps | g relearn steps | g A@0 (%) | noise steps |',
     '|---|---|---|---|---|---|']
for d in doses:
    v = [r for r in rows if r['dose'] == d]
    if not v:
        continue
    def med(k):
        xs = [r[k] for r in v if r[k] is not None]
        return np.median(xs) if xs else float('nan')
    L.append(f"| {d} | {med('A_H'):.1f} | {med('H_steps'):.0f} | {med('g_steps'):.0f} | "
             f"{med('g_A0'):.1f} | {med('noise_steps'):.0f} |")
open(f'{a.out}/dose.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
if rows:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for s in sorted({r['seed'] for r in rows}):
        v = [r for r in rows if r['seed'] == s]
        ax[0].plot([r['dose'] for r in v], [r['A_H'] for r in v], 'o-', label=f'seed {s}')
        ax[0].plot([r['dose'] for r in v], [r['g_A0'] for r in v], 's--', alpha=0.6)
        ax[1].plot([r['dose'] for r in v], [r['H_steps'] for r in v], 'o-', label='H')
        ax[1].plot([r['dose'] for r in v], [r['g_steps'] for r in v], 's-', label='R+g')
        ax[1].plot([r['dose'] for r in v], [r['noise_steps'] for r in v], '^--', label='R+noise')
    ax[0].set_xlabel('B steps after A (forgetting dose)')
    ax[0].set_ylabel('A exact accuracy (%)')
    ax[0].set_title('solid: H_d after B; dashed: transplant at step 0')
    ax[1].set_xlabel('B steps after A')
    ax[1].set_ylabel('steps to 90% on A')
    ax[1].set_title('relearning speed')
    ax[1].legend(fontsize=7)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{a.out}/dose_curve.png', dpi=130)
print('wrote', a.out)
