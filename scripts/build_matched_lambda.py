"""Matched-lambda sensitivity arm: all four perturbations at lambda=0.25."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_manifest as B

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/v2.json')
ap.add_argument('--seeds', required=True)
ap.add_argument('--lambda', dest='lam', type=float, default=0.25)
ap.add_argument('--out', required=True)
a = ap.parse_args()
cfg = json.load(open(a.config))
cfg['name'] = os.path.basename(a.config).replace('.json', '')
seeds = [int(x) for x in a.seeds.split(',')]
specs = []
for s in seeds:
    R = f'{B.pre_of(cfg, s)}_R'
    for cond, (terms, ref, nseed) in B.cond_sources(cfg, s).items():
        specs.append(B.relearn_spec(cfg, s, f'{cond}_m{a.lam}', R, terms, a.lam, 'test',
                                    norm_ref_terms=ref, noise_seed=nseed))
with open(a.out, 'w') as f:
    for sp in specs:
        f.write(json.dumps(sp) + '\n')
print(f'{len(specs)} runs -> {a.out}')
