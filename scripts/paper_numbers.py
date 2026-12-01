"""Collect every number the paper needs into one JSON, straight from saved logs."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost.analysis import load_json

AN = 'results/analysis_main'
dec = json.load(open(f'{AN}/decisions.json'))
summ = json.load(open(f'{AN}/tables/summary.json'))
out = {'decisions': dec, 'summary': summ}

# per-seed table
logs = {}
for d in os.listdir('results/runs'):
    fp = os.path.join('results/runs', d, 'relearn_log.json')
    if os.path.exists(fp):
        L = load_json(fp)
        logs[(L['spec']['exp_seed'], d.split('_re_')[-1])] = L
# (kept simple: conditions were parsed in analyse_main; reuse summary lists)

# compute totals from the ledger
tot, n = 0.0, 0
conds = {}
if os.path.exists('results/ledger.jsonl'):
    for line in open('results/ledger.jsonl'):
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get('status') == 'done' and 'elapsed' in ev:
            tot += ev['elapsed']; n += 1
            k = ev['run_id'].split('_re_')[-1] if '_re_' in ev['run_id'] else 'train'
            conds[k] = conds.get(k, 0) + ev['elapsed']
out['compute'] = {'n_done_runs': n, 'total_cpu_seconds': tot, 'total_cpu_hours': tot / 3600,
                  'wall_hours_at_4_workers': tot / 3600 / 4, 'by_kind': conds}
if os.path.exists('results/audit.json'):
    out['audit'] = json.load(open('results/audit.json'))
if os.path.exists('results/lambda_selection.json'):
    out['lambda'] = {k: v['lambda'] for k, v in json.load(open('results/lambda_selection.json')).items()}
json.dump(out, open('results/paper_numbers.json', 'w'), indent=1)
print(json.dumps({k: (v if k != 'summary' else '...') for k, v in out.items()}, indent=1)[:3000])