"""Extra dose-scan transplants at a B-preserving lambda."""
import argparse, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_manifest as B

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/v2.json')
ap.add_argument('--seeds', default='201,202')
ap.add_argument('--lambdas', default='0.1')
ap.add_argument('--out', default='manifests/dose_l01.jsonl')
a = ap.parse_args()
cfg = json.load(open(a.config))
cfg['name'] = os.path.basename(a.config).replace('.json', '')
cfg['tag'] = 'v2'
seeds = [int(x) for x in a.seeds.split(',')]
lams = [float(x) for x in a.lambdas.split(',')]
specs = []
for s in seeds:
    R = f'{B.pre_of(cfg, s)}_R'
    for d in cfg['doses']:
        for lam in lams:
            for cond in ('g', 'noise'):
                terms = ([(f'{B.pre_of(cfg, s)}_Hd{d}', 1.0), (f'{B.pre_of(cfg, s)}_Nd{d}', -1.0)]
                         if cond == 'g' else [])
                specs.append(B.relearn_spec(cfg, s, f'{cond}_d{d}_l{lam}', R, terms, lam, 'dev',
                                            eval_ops=[cfg['ops']['A'], cfg['ops']['B']],
                                            noise_seed=(9091 + s if cond == 'noise' else None)))
with open(a.out, 'w') as f:
    for sp in specs:
        f.write(json.dumps(sp) + '\n')
print(f'{len(specs)} runs -> {a.out}')
