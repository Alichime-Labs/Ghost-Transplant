"""Ladder rung 1: ghost cleaned by projecting out the forgetting direction."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_manifest as B

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/v2.json')
ap.add_argument('--seeds', required=True)
ap.add_argument('--lambda-file', default='results/lambda_selection_v2.json')
ap.add_argument('--out', required=True)
ap.add_argument('--basis', default='gnull', choices=['gnull', 'gnull_gX', 'gX', 'all'])
ap.add_argument('--tag', default='proj')
a = ap.parse_args()
cfg = json.load(open(a.config))
cfg['name'] = os.path.basename(a.config).replace('.json', '')
lam = json.load(open(a.lambda_file))
seeds = [int(x) for x in a.seeds.split(',')]
specs = []
for s in seeds:
    pre = B.pre_of(cfg, s)
    R = f'{pre}_R'
    basis = []
    if a.basis in ('gnull', 'gnull_gX', 'all'):
        basis.append([[f'{pre}_N', 1.0], [f'{pre}_Q', -1.0]])
    if a.basis in ('gX', 'gnull_gX', 'all'):
        basis.append([[f'{pre}_P', 1.0], [f'{pre}_N', -1.0]])
    if a.basis == 'all':
        basis.append([[f'{pre}_H', 1.0], [f'{pre}_R', -1.0]])
    for cond, (terms, ref, nseed) in B.cond_sources(cfg, s).items():
        if cond == 'gnull' and a.basis in ('gnull', 'gnull_gX'):
            continue  # projecting gnull on itself leaves the zero vector, i.e. R
        sp = B.relearn_spec(cfg, s, f'{cond}_{a.tag}', R, terms, lam[cond]['lambda'], 'test',
                            norm_ref_terms=ref, noise_seed=nseed)
        sp['source']['project'] = basis
        specs.append(sp)
with open(a.out, 'w') as f:
    for sp in specs:
        f.write(json.dumps(sp) + '\n')
print(f'{len(specs)} runs -> {a.out}')
