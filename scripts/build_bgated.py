"""Ladder rung 1: ghost multiplied by the shared (sign-agreeing) component of B's update."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_manifest as B

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/v2.json')
ap.add_argument('--seeds', required=True)
ap.add_argument('--lambda-file', default='results/lambda_selection_v2.json')
ap.add_argument('--out', required=True)
ap.add_argument('--mode', default='gated')          # gated = project onto B direction
ap.add_argument('--self', dest='self_', action='store_true')  # also clean gX and gnull
a = ap.parse_args()
cfg = json.load(open(a.config))
cfg['name'] = os.path.basename(a.config).replace('.json', '')
lam = json.load(open(a.lambda_file))
seeds = [int(x) for x in a.seeds.split(',')]
specs = []
for s in seeds:
    pre = B.pre_of(cfg, s)
    R = f'{pre}_R'
    g = [[f'{pre}_H', 1.0], [f'{pre}_N', -1.0]]
    for cond, (terms, ref, nseed) in B.cond_sources(cfg, s).items():
        sp = B.relearn_spec(cfg, s, f'{cond}_{a.mode}', R, terms, lam[cond]['lambda'], 'test',
                            norm_ref_terms=ref, noise_seed=nseed)
        sp['source']['bdir'] = g
        if a.self_:
            sp['source']['bdir_self'] = (cond == 'g')
        specs.append(sp)
with open(a.out, 'w') as f:
    for sp in specs:
        f.write(json.dumps(sp) + '\n')
print(f'{len(specs)} runs -> {a.out}')
