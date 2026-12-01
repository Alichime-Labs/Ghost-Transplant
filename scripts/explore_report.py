"""Exploratory variants report (labelled exploratory; not part of any decision)."""
import json, os
import numpy as np

ROOT = 'results/runs'


def log(rid):
    fp = os.path.join(ROOT, rid, 'relearn_log.json')
    return json.load(open(fp)) if os.path.exists(fp) else None


def steps(d):
    return d['steps_to_target'] if d else None


rows = []
for d in sorted(os.listdir(ROOT)):
    if not d.startswith('x_'):
        continue
    L = log(d)
    if L is None:
        continue
    rows.append({'run_id': d, 'variant': d.split('_s')[0][2:], 'seed': int(d.rsplit('_s', 1)[1]),
                 'steps': steps(L), 'censored': L['censored'],
                 'A0': L['step0']['runsum']['exact'] * 100,
                 'B0': L['step0']['add3']['exact'] * 100,
                 'Afinal': L['final']['runsum']['exact'] * 100})
by = {}
for r in rows:
    by.setdefault(r['variant'], []).append(r)
seeds = sorted({r['seed'] for r in rows})
base = {}
for s in seeds:
    for cond, rid in [('R', f'm_s{s}_p0_re_R'), ('g', f'm_s{s}_p0_re_g'),
                      ('gX', f'm_s{s}_p0_re_gX'), ('gnull', f'm_s{s}_p0_re_gnull'),
                      ('noise', f'm_s{s}_p0_re_noise')]:
        L = log(rid)
        if L is not None:
            base.setdefault(cond, []).append(steps(L))
L = ['# Exploratory variants (not pre-registered, not used for any decision)', '',
     f'Seeds: {seeds}. Lambda fixed at the value selected for g on dev seeds (0.1).', '',
     '| variant | median steps | per-seed | B@0 (mean) | A@0 (mean) | A final (mean) |',
     '|---|---|---|---|---|---|']
for v, rs in sorted(by.items(), key=lambda kv: np.median([r['steps'] for r in kv[1]])):
    L.append(f"| {v} | {np.median([r['steps'] for r in rs]):.0f} | {[r['steps'] for r in rs]} | "
             f"{np.mean([r['B0'] for r in rs]):.1f} | {np.mean([r['A0'] for r in rs]):.1f} | "
             f"{np.mean([r['Afinal'] for r in rs]):.1f} |")
for c, st in base.items():
    L.append(f'| ref {c} (same seeds) | {np.median(st):.0f} | {st} | | | |')
L.append('')
os.makedirs('results/tables', exist_ok=True)
open('results/tables/exploration.md', 'w').write('\n'.join(L) + '\n')
json.dump({'seeds': seeds, 'rows': rows, 'base': base}, open('results/tables/exploration.json', 'w'), indent=1)
print('\n'.join(L))