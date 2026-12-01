"""Select lambda per condition on dev seeds, with an equal budget for every condition."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost.analysis import select_lambda, load_json

MAN = sys.argv[1] if len(sys.argv) > 1 else 'manifests/dev.jsonl'
ROOT = 'results/runs'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'results/lambda_selection.json'
specs = [json.loads(l) for l in open(MAN) if l.strip()]
cfgs = {sp['config'] for sp in specs}
lam_grid = None
for sp in specs:
    if sp['kind'] != 'relearn':
        continue
    p = os.path.join(ROOT, sp['run_id'], 'relearn_log.json')
    if os.path.exists(p):
        lam_grid = sorted({float(k.split('_l')[1]) for k in cfgs if False}) or lam_grid
lams = sorted({float(sp['condition'].split('_l')[1]) for sp in specs
               if sp['kind'] == 'relearn' and '_l' in sp.get('condition', '')})
seeds = sorted({sp['exp_seed'] for sp in specs if sp['kind'] == 'relearn'})
rows = {}
for sp in specs:
    if sp['kind'] != 'relearn':
        continue
    p = os.path.join(ROOT, sp['run_id'], 'relearn_log.json')
    if not os.path.exists(p):
        print('MISSING', sp['run_id']); continue
    d = load_json(p)
    rows[(sp['exp_seed'], sp['condition'])] = {'steps_to_target': d['steps_to_target'],
                                               'censored': d['censored']}
sel = {}
lines = ['| condition | lambda | median steps | censored | per-seed steps |', '|---|---|---|---|---|']
for cond in ['g', 'noise', 'gX', 'gnull']:
    lam, table = select_lambda(rows, cond, lams, seeds)
    sel[cond] = {'lambda': lam, 'dev_seeds': seeds,
                 'table': [{k: v for k, v in t.items() if k != 'steps'} | {'steps_list': t['steps']}
                           for t in table]}
    for t in table:
        mark = ' <--' if t['lambda'] == lam else ''
        lines.append(f"| {cond} | {t['lambda']} | {t['median_steps']:.0f} | {t['censored']} | {t['steps']} |{mark}")
json.dump(sel, open(OUT, 'w'), indent=1)
os.makedirs('results/tables', exist_ok=True)
open('results/tables/lambda_sweep.md', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('selected:', {k: v['lambda'] for k, v in sel.items()})