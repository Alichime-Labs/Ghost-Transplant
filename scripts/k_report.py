"""K-averaging report: ghosts averaged over 3 and 5 donor pairs (seeds 101-103)."""
import json, os
import numpy as np

ROOT = 'results/runs'
SEEDS = [101, 102, 103]


def steps(rid):
    fp = os.path.join(ROOT, rid, 'relearn_log.json')
    if not os.path.exists(fp):
        return None
    d = json.load(open(fp))
    return d['steps_to_target'], d['censored'], d['step0']['add3']['exact'] * 100


rows, missing = [], []
for s in SEEDS:
    for cond in ['g', 'gX', 'gnull']:
        base = steps(f'm_s{s}_p0_re_{cond}')
        for K in (3, 5):
            r = steps(f'm_s{s}_p0_re_{cond}_K{K}')
            if r is None:
                missing.append(f'm_s{s}_p0_re_{cond}_K{K}')
                continue
            rows.append({'seed': s, 'cond': cond, 'K': K, 'steps': r[0], 'cens': r[1],
                         'B0': r[2], 'K1': base[0] if base else None})
L = ['# Donor-averaged ghosts (declared before the test: K in {3,5}, seeds 101-103)', '',
     'g_K averages the ghost over K donor pairs, with the same lambda and recipient as the main',
     'run. The K=1 column is the main-run result on the same seeds, for reference.', '',
     '| seed | ghost | K | steps | B@0 | K=1 steps |',
     '|---|---|---|---|---|---|']
for r in sorted(rows, key=lambda r: (r['seed'], r['cond'], r['K'])):
    L.append(f"| {r['seed']} | {r['cond']} | {r['K']} | {r['steps']} | {r['B0']:.1f} | {r['K1']} |")
L.append('')
if rows:
    L += ['| ghost | K | median steps | median K=1 steps | ratio |', '|---|---|---|---|---|']
    for cond in ['g', 'gX', 'gnull']:
        for K in (3, 5):
            v = [r for r in rows if r['cond'] == cond and r['K'] == K]
            if not v:
                continue
            md = np.median([r['steps'] for r in v])
            m1 = np.median([r['K1'] for r in v])
            L.append(f'| {cond} | {K} | {md:.0f} | {m1:.0f} | {md/m1:.2f} |')
    L.append('')
os.makedirs('results/tables', exist_ok=True)
open('results/tables/k_variant.md', 'w').write('\n'.join(L) + '\n')
json.dump({'rows': rows, 'missing': missing}, open('results/tables/k_variant.json', 'w'), indent=1)
print('\n'.join(L))
