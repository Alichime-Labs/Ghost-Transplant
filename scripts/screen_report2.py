"""Report screening runs from any manifest: learning, forgetting, and H0 ratio per tag."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost.analysis import load_json

MAN = sys.argv[1] if len(sys.argv) > 1 else 'manifests/screen2.jsonl'
ROOT = 'results/runs'
specs = [json.loads(l) for l in open(MAN) if l.strip()]

def get(run_id, fname):
    p = os.path.join(ROOT, run_id, fname)
    return load_json(p) if os.path.exists(p) else None

names = sorted({sp['run_id'].split('_s')[0] for sp in specs})
print('| tag | A | B | C | A@H after B | A@N after B | gap pp | B acc H/N | H steps | N steps | H/N |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
rows = []
for tag in names:
    h, n = get(f'{tag}_s0_p0_H', 'train_log.json'), get(f'{tag}_s0_p0_N', 'train_log.json')
    rh, rn = get(f'{tag}_s0_p0_re_H', 'relearn_log.json'), get(f'{tag}_s0_p0_re_N', 'relearn_log.json')
    if not (h and n and rh and rn):
        print(f'| {tag} | (incomplete) | | | | | | | | | |')
        continue
    A, B = h['phases'][0]['op'], h['phases'][1]['op']
    C = n['phases'][0]['op']
    aH = h['final'][A]['exact'] * 100
    aN = n['final'][A]['exact'] * 100
    bH = h['final'][B]['exact'] * 100
    bN = n['final'][B]['exact'] * 100
    sh, sn = rh['steps_to_target'], rn['steps_to_target']
    print(f'| {tag} | {A} | {B} | {C} | {aH:.1f} | {aN:.1f} | {aH-aN:+.1f} | {bH:.1f} / {bN:.1f} | {sh} | {sn} | {sh/sn:.2f} |')
    rows.append({'tag': tag, 'A': A, 'B': B, 'C': C, 'A_H': aH, 'A_N': aN, 'gap': aH - aN,
                 'B_H': bH, 'B_N': bN, 'H_steps': sh, 'N_steps': sn, 'ratio': sh / sn,
                 'B_steps': h['phases'][1]['steps']})
os.makedirs('results/tables', exist_ok=True)
json.dump(rows, open('results/tables/screen2.json', 'w'), indent=1)