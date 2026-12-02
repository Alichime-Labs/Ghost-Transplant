"""Select lambda per condition on dev seeds, with an equal budget for every condition.

Rule (prereg section 4): among lambdas whose B step-0 accuracy is within 5 pp of the
untransplanted recipient R, minimise (#censored, median steps), then the smaller lambda.
If no lambda qualifies, take the one with the smallest B drop and flag it.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost.analysis import load_json

MAN = sys.argv[1] if len(sys.argv) > 1 else 'manifests/dev.jsonl'
ROOT = 'results/runs'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'results/lambda_selection.json'
specs = [json.loads(l) for l in open(MAN) if l.strip()]
re_ = [sp for sp in specs if sp['kind'] == 'relearn']
lams = sorted({float(sp['condition'].split('_l')[1]) for sp in re_ if '_l' in sp['condition']})
seeds = sorted({sp['exp_seed'] for sp in re_})

rows, bacc, bop = {}, {}, {}
for sp in re_:
    fp = os.path.join(ROOT, sp['run_id'], 'relearn_log.json')
    if not os.path.exists(fp):
        continue
    d = load_json(fp)
    bop[sp['exp_seed']] = sp['eval_ops'][1]
    if '_l' in sp['condition']:
        lam = float(sp['condition'].split('_l')[1])
        condname = sp['condition'].rsplit('_l', 1)[0]
    else:
        lam, condname = 1.0, sp['condition']
    rows[(sp['exp_seed'], condname, lam)] = {'steps': d['steps_to_target'], 'cens': d['censored']}
    bacc[(sp['exp_seed'], condname, lam)] = d['step0'][sp['eval_ops'][1]]['exact'] * 100

lines = ['| condition | lambda | median steps | censored | mean B drop (pp) | B ok | per-seed steps |',
         '|---|---|---|---|---|---|---|']
sel = {}
for cond in ['g', 'noise', 'gX', 'gnull']:
    table, qualify = [], []
    for lam in lams:
        steps, cens, drops = [], 0, []
        for s in seeds:
            r = rows.get((s, cond, lam))
            if r is None:
                continue
            steps.append(r['steps'])
            cens += int(r['cens'])
            b = bacc.get((s, cond, lam))
            br = bacc.get((s, 'R', 1.0)) or bacc.get((s, 'R', None))
            if b is not None and br is not None:
                drops.append(b - br)
        if not steps:
            continue
        md = float(np.median(steps))
        drop = float(np.mean(drops)) if drops else float('nan')
        ok = drops and drop >= -5.0
        table.append({'lambda': lam, 'median_steps': md, 'censored': cens, 'steps': steps,
                      'B_drop_pp': drop, 'B_ok': bool(ok)})
        if ok:
            qualify.append(table[-1])
    if qualify:
        best = sorted(qualify, key=lambda t: (t['censored'], t['median_steps'], t['lambda']))[0]
        flagged = False
    elif table:
        best = sorted(table, key=lambda t: -t['B_drop_pp'])[0]
        flagged = True
    else:
        best, flagged = None, True
    sel[cond] = {'lambda': best['lambda'] if best else None, 'B_guard_met': not flagged,
                 'dev_seeds': seeds, 'table': table}
    for t in table:
        mark = ' <-- selected' if best and t['lambda'] == best['lambda'] else ''
        lines.append(f"| {cond} | {t['lambda']} | {t['median_steps']:.0f} | {t['censored']} | "
                     f"{t['B_drop_pp']:+.1f} | {'yes' if t['B_ok'] else 'no'} | {t['steps']} |{mark}")
    print(cond, 'selected lambda', sel[cond]['lambda'], 'B-guard met:', not flagged)
json.dump(sel, open(OUT, 'w'), indent=1)
os.makedirs('results/tables', exist_ok=True)
open('results/tables/lambda_sweep.md', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('selected:', {k: v['lambda'] for k, v in sel.items()})