"""Does the ghost beat transplanting *the donor model itself*?

Step 0 was identical for H_gated and g at the same lambda (both 0.0% A, same B accuracy on every
seed), so the relearning difference has to come from the training dynamics. This script runs the
missing comparator: H (a model that actually knows A) transplanted into R at the same lambda and
tensor-by-tensor norm as g, relearning on the same batches. If g beats H at equal norm, the ghost
is carrying something specific; if H beats g, g is just a cheaper version of "start closer".
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost.analysis import load_json, bootstrap_median_ratio

build = '--build' in sys.argv
SEEDS = list(range(401, 411))

if build:
    sys.path.insert(0, 'scripts')
    import build_manifest as bm
    cfg = json.load(open('configs/v2.json'))
    cfg['name'] = 'v2'
    cfg['tag'] = 'v2c'
    out = []
    main = {(s['exp_seed'], s['condition']): s for s in
            (json.loads(l) for l in open('manifests/v2confirm.jsonl')) if s['kind'] == 'relearn'}
    for s in SEEDS:
        pre = f'v2c_s{s}_p0'
        src = main[(s, 'g')]
        spec = json.loads(json.dumps(src))
        spec['run_id'] = f'{pre}_re_H_tp'
        spec['condition'] = 'H_tp'
        spec['source']['terms'] = [[f'{pre}_H', 1.0]]
        spec['source']['norm_ref_terms'] = src['source']['terms']      # same per-tensor norms as g
        out.append(spec)
    open('manifests/v2confH.jsonl', 'w').write(''.join(json.dumps(s) + '\n' for s in out))
    print('wrote manifests/v2confH.jsonl', len(out))

ROOT = 'results/runs'
logs = {}
for s in SEEDS:
    for c in ('g', 'H_tp', 'R', 'H'):
        fp = f'{ROOT}/v2c_s{s}_p0_re_{c}/relearn_log.json'
        if os.path.exists(fp):
            logs[(s, c)] = load_json(fp)
    fp = f'{ROOT}/v2c_s{s}_p0_re_H/relearn_log.json'
seeds = [s for s in SEEDS if (s, 'g') in logs and (s, 'H_tp') in logs]
print('seeds with both', len(seeds))
st = lambda s, c: float(logs[(s, c)]['steps_to_target'])
a0 = lambda s, c, op: logs[(s, c)]['step0'][op]['exact'] * 100
if seeds:
    a = [st(s, 'g') for s in seeds]
    b = [st(s, 'H_tp') for s in seeds]
    r = bootstrap_median_ratio(a, b)
    rows = {'seeds': seeds, 'g': a, 'H_tp': b, 'ratio': r,
            'A0_g': float(np.mean([a0(s, 'g', 'runsum') for s in seeds])),
            'A0_Htp': float(np.mean([a0(s, 'H_tp', 'runsum') for s in seeds])),
            'B0_g': float(np.mean([a0(s, 'g', 'add3') for s in seeds])),
            'B0_Htp': float(np.mean([a0(s, 'H_tp', 'add3') for s in seeds]))}
    json.dump(rows, open('results/confirm/h_vs_g.json', 'w'), indent=1)
    print(json.dumps(rows, indent=1))
