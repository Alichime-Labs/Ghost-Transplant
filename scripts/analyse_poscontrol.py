"""Positive-control table: unforgotten task vector into R0, by lambda."""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument('--manifest', default='manifests/poscontrol.jsonl')
ap.add_argument('--root', default='results/runs')
ap.add_argument('--out', default='results/tables/poscontrol.md')
a = ap.parse_args()
specs = [json.loads(l) for l in open(a.manifest) if l.strip()]
rows = []
for sp in specs:
    if sp['kind'] != 'relearn':
        continue
    fp = os.path.join(a.root, sp['run_id'], 'relearn_log.json')
    if not os.path.exists(fp):
        continue
    d = json.load(open(fp))
    rows.append({'seed': sp['exp_seed'], 'cond': sp['condition'],
                 'steps': d['steps_to_target'], 'cens': d['censored'],
                 'A0': d['step0']['runsum']['exact'] * 100,
                 'B0': d['step0']['add3']['exact'] * 100,
                 'Afinal': d['final']['runsum']['exact'] * 100})
rows.sort(key=lambda r: (r['cond'], r['seed']))
L = ['# Positive control: unforgotten task vector (H0 - N0) into R0', '',
     '| seed | condition | steps | censored | A@0 | B@0 | A final |',
     '|---|---|---|---|---|---|---|']
for r in rows:
    L.append(f"| {r['seed']} | {r['cond']} | {r['steps']} | {r['cens']} | "
             f"{r['A0']:.1f} | {r['B0']:.1f} | {r['Afinal']:.1f} |")
os.makedirs(os.path.dirname(a.out), exist_ok=True)
open(a.out, 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
