"""Build the v1 comparison arm: same manifest, independent initialisations."""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument('--manifest', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--suffix', default='_indep')
a = ap.parse_args()
specs = [json.loads(l) for l in open(a.manifest) if l.strip()]
SUF = a.suffix
keep = []
for sp in specs:
    if sp['kind'] == 'w0':
        continue
    sp = json.loads(json.dumps(sp))
    sp['run_id'] = sp['run_id'] + SUF
    sp.pop('init_from', None)
    src = sp.get('source')
    if src:
        src['base'] = src['base'] + SUF
        src['terms'] = [[t[0] + SUF, t[1]] for t in src['terms']]
        if src.get('norm_ref_terms'):
            src['norm_ref_terms'] = [[t[0] + SUF, t[1]] for t in src['norm_ref_terms']]
    keep.append(sp)
with open(a.out, 'w') as f:
    for sp in keep:
        f.write(json.dumps(sp) + '\n')
print(f'{len(keep)} specs -> {a.out}')
