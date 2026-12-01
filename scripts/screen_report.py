"""Report from the screening manifests: forgetting + H0 signal per combo."""

import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost.analysis import load_json

MAN = 'manifests/screen_all.jsonl'
ROOT = 'results/runs'

specs = [json.loads(l) for l in open(MAN) if l.strip()]
rows = {}
for sp in specs:
    p = os.path.join(ROOT, sp['run_id'], 'relearn_log.json' if sp['kind'] == 'relearn' else 'train_log.json')
    if os.path.exists(p):
        rows[sp['run_id']] = (sp, load_json(p))

out = []
print('| combo | A after H(B) | A after N(B) | gap pp | B acc H / N | H steps | N steps | H/N | cens |')
print('|---|---|---|---|---|---|---|---|---|')
for combo in ['c1', 'c2', 'c3', 'c4']:
    h = rows.get(f'{combo}_s0_p0_H')
    n = rows.get(f'{combo}_s0_p0_N')
    rh = rows.get(f'{combo}_s0_p0_re_H')
    rn = rows.get(f'{combo}_s0_p0_re_N')
    if not all([h, n, rh, rn]):
        print(f'| {combo} | MISSING | | | | | | | |')
        continue
    A = h[0]['phases'][0]['op']
    B = h[0]['phases'][1]['op']
    C = n[0]['phases'][0]['op']
    aH = h[1]['final'][A]['exact'] * 100
    aN = n[1]['final'][A]['exact'] * 100
    bH = h[1]['final'][B]['exact'] * 100
    bN = n[1]['final'][B]['exact'] * 100
    sh = rh[1]['steps_to_target']; sn = rn[1]['steps_to_target']
    ratio = sh / sn
    cens = int(rh[1]['censored']) + int(rn[1]['censored'])
    print(f'| {combo} ({A}/{B}/{C}) | {aH:.1f} | {aN:.1f} | {aH-aN:+.1f} | {bH:.1f} / {bN:.1f} | {sh} | {sn} | {ratio:.2f} | {cens} |')
    out.append({'combo': combo, 'A': A, 'B': B, 'C': C, 'A_H_after_B': aH, 'A_N_after_B': aN,
                'gap_pp': aH - aN, 'B_H': bH, 'B_N': bN, 'H_steps': sh, 'N_steps': sn,
                'ratio': ratio, 'censored': cens,
                'A_after_phase1': h[1]['phases'][0]['eval']['exact'] * 100,
                'C_after_phase1': n[1]['phases'][0]['eval']['exact'] * 100,
                'B_after_phase2_H': h[1]['phases'][1]['eval']['exact'] * 100,
                'B_after_phase2_N': n[1]['phases'][1]['eval']['exact'] * 100,
                'H_curve': rh[1]['curve'], 'N_curve': rn[1]['curve']})
os.makedirs('results/tables', exist_ok=True)
with open('results/tables/screen.csv', 'w') as f:
    keys = [k for k in out[0] if k not in ('H_curve', 'N_curve')] if out else []
    f.write(','.join(keys) + '\n')
    for r in out:
        f.write(','.join(str(r[k]) for k in keys) + '\n')
json.dump(out, open('results/tables/screen.json', 'w'), indent=1)