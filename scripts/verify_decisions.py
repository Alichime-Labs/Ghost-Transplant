"""Independent recomputation of the headline decisions from raw relearning logs.

Written as a cross-check of scripts/analyse_main.py: it reads only relearn_log.json files,
uses its own bootstrap (numpy default_rng), and prints the numbers the decision rules use.
"""
import json, os, sys
import numpy as np

MAN = sys.argv[1] if len(sys.argv) > 1 else 'manifests/main.jsonl'
ROOT = sys.argv[2] if len(sys.argv) > 2 else 'results/runs'
specs = [json.loads(l) for l in open(MAN) if l.strip()]


def steps(sp):
    fp = os.path.join(ROOT, sp['run_id'], 'relearn_log.json')
    if not os.path.exists(fp):
        return None
    d = json.load(open(fp))
    return float(d['steps_to_target']), bool(d['censored'])


def boot_ratio(x, y, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    k = len(x)
    out = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, k, k)
        out[i] = np.median(x[idx]) / np.median(y[idx])
    return float(np.median(x) / np.median(y)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


seeds = sorted({sp['exp_seed'] for sp in specs if sp['kind'] == 'relearn'})
by = {}
for sp in specs:
    if sp['kind'] != 'relearn':
        continue
    r = steps(sp)
    if r is None:
        continue
    by[(sp['exp_seed'], sp['condition'])] = r
conds = sorted({c for (_, c) in by})
print('seeds', seeds)
for c in conds:
    xs = [by[(s, c)][0] for s in seeds if (s, c) in by]
    cs = sum(by[(s, c)][1] for s in seeds if (s, c) in by)
    print(f'{c:8s} n={len(xs)} median={np.median(xs):.0f} censored={cs} steps={xs}')

# H0
if 'H' in conds and 'N' in conds:
    H = [by[(s, 'H')][0] for s in seeds if (s, 'H') in by and (s, 'N') in by]
    N = [by[(s, 'N')][0] for s in seeds if (s, 'H') in by and (s, 'N') in by]
    print('H0 ratio of medians', np.median(H) / np.median(N), 'mean diff', np.mean(H) - np.mean(N))
    print('H0 boot', boot_ratio(H, N))

# H1
for ctl in ['noise', 'gX', 'gnull', 'R']:
    if 'g' in conds and ctl in conds:
        G = [by[(s, 'g')][0] for s in seeds if (s, 'g') in by and (s, ctl) in by]
        C = [by[(s, ctl)][0] for s in seeds if (s, 'g') in by and (s, ctl) in by]
        med, lo, hi = boot_ratio(G, C)
        print(f"H1 g/{ctl:6s} median={med:.3f} CI=({lo:.3f},{hi:.3f}) mean_diff={np.mean(G)-np.mean(C):+.1f}")

# H2: step-0 accuracy on A
def acc0(sp, op):
    fp = os.path.join(ROOT, sp['run_id'], 'relearn_log.json')
    if not os.path.exists(fp):
        return None
    return json.load(open(fp))['step0'][op]['exact'] * 100

aop = None
for sp in specs:
    if sp['kind'] == 'relearn':
        aop = sp['eval_ops'][0]
        break
for c in conds:
    vals = [acc0(sp, aop) for sp in specs if sp['kind'] == 'relearn' and sp['condition'] == c]
    vals = [v for v in vals if v is not None]
    if vals:
        print(f'A@0 {c:8s} mean={np.mean(vals):.2f} max={np.max(vals):.2f} vals={[round(v,1) for v in vals]}')