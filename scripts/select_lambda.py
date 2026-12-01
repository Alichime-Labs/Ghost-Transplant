"""Select lambda per condition on dev seeds, with an equal budget for every condition."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost.analysis import select_lambda, load_json

MAN = sys.argv[1] if len(sys.argv) > 1 else 'manifests/dev.jsonl'
ROOT = 'results/runs'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'results/lambda_selection.json'
specs = [json.loads(l) for l in open(MAN) if l.strip()]

re_ = [sp for sp in specs if sp['kind'] == 'relearn']
lams = sorted({float(sp['condition'].split('_l')[1]) for sp in re_ if '_l' in sp['condition']})
seeds = sorted({sp['exp_seed'] for sp in re_})
rows = {}
missing = []
for sp in re_:
    fp = os.path.join(ROOT, sp['run_id'], 'relearn_log.json')
    if not os.path.exists(fp):
        missing.append(sp['run_id']); continue
    d = load_json(fp)
    rows[(sp['exp_seed'], sp['condition'])] = {'steps_to_target': d['steps_to_target'],
                                               'censored': d['censored']}
print(f'{len(rows)} relearning runs loaded, {len(missing)} missing: {missing[:5]}')
sel = {}
lines = ['| condition | lambda | median steps | censored | per-seed steps |', '|---|---|---|---|---|']
for cond in ['g', 'noise', 'gX', 'gnull']:
    lam, table = select_lambda(rows, cond, lams, seeds)
    sel[cond] = {'lambda': lam, 'dev_seeds': seeds, 'table': table}
    for t in table:
        mark = ' <--' if t['lambda'] == lam else ''
        lines.append(f"| {cond} | {t['lambda']} | {t['median_steps']:.0f} | {t['censored']} | {t['steps']} |{mark}")
json.dump(sel, open(OUT, 'w'), indent=1)
os.makedirs('results/tables', exist_ok=True)
open('results/tables/lambda_sweep.md', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('selected:', {k: v['lambda'] for k, v in sel.items()})