"""Pre-registered audit: leakage, optimizer state, batches, norm controls, seeds, censoring."""
import ast, glob, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost import tasks
from ghost.transplant import norm_mismatch, total_norm, tensor_norms
from ghost.analysis import load_json, bootstrap_median_ratio

MAN = sys.argv[1] if len(sys.argv) > 1 else 'manifests/main.jsonl'
ROOT = os.environ.get('AUDIT_ROOT', 'results/runs')
assert os.path.isdir(ROOT), ROOT
OUT = sys.argv[2] if len(sys.argv) > 2 else 'results/audit.json'
specs = [json.loads(l) for l in open(MAN) if l.strip()]
checks = {}

def rec(name, ok, detail):
    checks[name] = {'pass': bool(ok), 'detail': detail}
    print(('PASS ' if ok else 'FAIL ') + name + ': ' + str(detail)[:300])

# ---- 1. global input isolation ----
train_seeds = sorted({ph['data_seed'] for sp in specs if sp['kind'] == 'train' for ph in sp['phases']})
eval_seeds = sorted({sp['eval_seed'] for sp in specs if sp['kind'] == 'relearn'})
bad = []
for ts in train_seeds:
    tr = np.sort(tasks.split_indices(ts, 'train', 60000).numpy())
    for es in eval_seeds:
        for split in ('dev', 'test'):
            ev = np.sort(tasks.split_indices(es, split, 2000).numpy())
            if np.intersect1d(tr, ev, assume_unique=True).size:
                bad.append((ts, es, split))
rec('input_isolation', not bad, {'train_seeds': len(train_seeds), 'eval_seeds': eval_seeds,
                                  'overlapping_pairs': bad[:5], 'n_bad': len(bad),
                                  'holdout_size': int(tasks._HOLDOUT.sum())})

# ---- 2. identical relearning batches across conditions ----
bads = []
for s in sorted({sp['exp_seed'] for sp in specs if sp['kind'] == 'relearn'}):
    rs = [sp for sp in specs if sp['kind'] == 'relearn' and sp['exp_seed'] == s]
    keys = {(sp['op'], sp['data_seed'], sp['batch_seed'], sp['batch']) for sp in rs}
    if len(keys) != 1:
        bads.append((s, list(keys)))
    st = tasks.BatchStream(rs[0]['op'], rs[0]['data_seed'], 'train', rs[0]['batch'], rs[0]['batch_seed'])
    b1 = st.next()[0].clone()
    st2 = tasks.BatchStream(rs[0]['op'], rs[0]['data_seed'], 'train', rs[0]['batch'], rs[0]['batch_seed'])
    b2 = st2.next()[0].clone()
    if not torch.equal(b1, b2):
        bads.append((s, 'nondeterministic stream'))
rec('identical_relearn_batches', not bads, {'violations': bads[:3]})

# ---- 3. step counts, phase seeds, transplant source integrity ----
sb = []
for sp in specs:
    if sp['kind'] == 'train':
        if sp['run_id'].endswith('_H') or sp['run_id'].endswith('_N'):
            if [ph['steps'] for ph in sp['phases']] != [600, 600]:
                sb.append((sp['run_id'], 'steps'))
    else:
        if sp['max_steps'] != 500 or sp['eval_every'] != 5:
            sb.append((sp['run_id'], 'relearn params'))
for s in sorted({sp['exp_seed'] for sp in specs}):
    H = next((sp for sp in specs if sp['run_id'].endswith(f's{s}_p0_H')), None)
    N = next((sp for sp in specs if sp['run_id'].endswith(f's{s}_p0_N')), None)
    R = next((sp for sp in specs if sp['run_id'].endswith(f's{s}_p0_R')), None)
    if H and N:
        if (H['phases'][0]['data_seed'], H['phases'][0]['batch_seed'], H['phases'][1]['data_seed'],
            H['phases'][1]['batch_seed']) != (N['phases'][0]['data_seed'], N['phases'][0]['batch_seed'],
                                              N['phases'][1]['data_seed'], N['phases'][1]['batch_seed']):
            sb.append((s, 'H/N batch mismatch'))
        if H['phases'][1]['data_seed'] != N['phases'][1]['data_seed']:
            sb.append((s, 'B data mismatch'))
    if N and R:
        if (N['phases'][0]['data_seed'] == R['phases'][0]['data_seed']
                or N['phases'][0]['batch_seed'] == R['phases'][0]['batch_seed']
                or N['phases'][1]['data_seed'] == R['phases'][1]['data_seed']):
            sb.append((s, 'recipient not independent'))
rec('step_counts_and_seeds', not sb, {'violations': sb[:5]})

# transplant source == saved base weights, bit for bit
src_bad = []
for sp in specs:
    if sp['kind'] != 'relearn':
        continue
    d = os.path.join(ROOT, sp['run_id'])
    wi = os.path.join(d, 'weights_init.pt')
    base = os.path.join(ROOT, sp['source']['base'], 'weights.pt')
    if not (os.path.exists(wi) and os.path.exists(base)):
        continue
    a = torch.load(wi, map_location='cpu', weights_only=False)
    b = torch.load(base, map_location='cpu', weights_only=False)
    if sp['source']['terms'] or sp['source'].get('noise_seed') is not None:
        continue  # composed or perturbed, checked below
    if any(not torch.equal(a[k], b[k]) for k in a):
        src_bad.append(sp['run_id'])
rec('relearn_base_weights_exact', not src_bad, {'mismatched': src_bad[:5], 'n': len(src_bad)})

# ---- 4. norm matching of the *saved* transplants ----
# Loads weights_init.pt of each relearning run, forms u = weights_init - R and checks the
# per-tensor norms of u against the per-tensor norms of g = H - N, which is what every
# condition is supposed to match.
nm = {}
for s in sorted({sp['exp_seed'] for sp in specs if sp['kind'] == 'relearn'}):
    pre = None
    for sp in specs:
        if sp['kind'] == 'relearn' and sp['exp_seed'] == s and sp['condition'] == 'g':
            pre = sp['run_id'].rsplit('_re_g', 1)[0]
    if pre is None:
        continue
    fpR = os.path.join(ROOT, f'{pre}_R', 'weights.pt')
    fpH = os.path.join(ROOT, f'{pre}_H', 'weights.pt')
    fpN = os.path.join(ROOT, f'{pre}_N', 'weights.pt')
    if not all(os.path.exists(p) for p in (fpR, fpH, fpN)):
        continue
    R = torch.load(fpR, map_location='cpu', weights_only=False)
    H = torch.load(fpH, map_location='cpu', weights_only=False)
    N = torch.load(fpN, map_location='cpu', weights_only=False)
    g = {k: H[k] - N[k] for k in H}
    gn = tensor_norms(g)
    per = {}
    for cond in ['g', 'gX', 'gnull', 'noise']:
        sp = next((x for x in specs if x['kind'] == 'relearn' and x['exp_seed'] == s
                   and x['condition'] == cond), None)
        if sp is None:
            continue
        wi = os.path.join(ROOT, sp['run_id'], 'weights_init.pt')
        if not os.path.exists(wi):
            continue
        W = torch.load(wi, map_location='cpu', weights_only=False)
        lam = float(sp['source']['scale'])
        u = {k: (W[k] - R[k]) / lam for k in R}  # divide out lambda before comparing to g
        un = tensor_norms(u)
        per[cond] = max(abs(un[k] - gn[k]) / (gn[k] + 1e-12) for k in gn)
    if per:
        nm[s] = per
worst = max((max(v.values()) for v in nm.values()), default=None)
rec('control_norms_match', worst is not None and worst < 1e-4, {'max_rel_mismatch': worst, 'per_seed': nm})

# ---- 5. weight scale only? ----
sc = {}
for sp in specs:
    if sp['kind'] != 'relearn' or sp['condition'] != 'g':
        continue
    s = sp['exp_seed']
    pre = sp['run_id'].rsplit('_re_g', 1)[0]
    fpR = os.path.join(ROOT, f'{pre}_R', 'weights.pt')
    fpH = os.path.join(ROOT, f'{pre}_H', 'weights.pt')
    if not (os.path.exists(fpR) and os.path.exists(fpH)):
        continue
    R = torch.load(fpR, map_location='cpu', weights_only=False)
    H = torch.load(fpH, map_location='cpu', weights_only=False)
    lamp = sp['source']['scale']
    comp = {k: R[k] + lamp * (H[k] - R[k]) for k in R}  # == R + lam*g
    sc[s] = {'norm_R': total_norm(R), 'norm_H': total_norm(H),
             'norm_transplant': total_norm(comp), 'ratio_to_R': total_norm(comp) / total_norm(R)}
rec('weight_scale_reported', True, {'mean_ratio_to_R': float(np.mean([v['ratio_to_R'] for v in sc.values()])) if sc else None,
                                    'per_seed': sc})

# ---- 6. seed independence ----
sys.path.insert(0, 'scripts')
import importlib
bm = importlib.import_module('build_manifest')
si = []
for s in sorted({sp['exp_seed'] for sp in specs}):
    p = bm.seed_params(s)
    inits = [p['init_h'], p['init_n'], p['init_p'], p['init_q'], p['init_r']]
    if len(set(inits)) != 5:
        si.append((s, 'init collision'))
    if p['data1'] == p['dataB'] or p['data1r'] == p['dataBr']:
        si.append((s, 'phase data collision'))
rec('seed_independence', not si, {'violations': si[:5]})

# ---- 7. censoring ----
cen = {}
for sp in specs:
    if sp['kind'] != 'relearn':
        continue
    fp = os.path.join(ROOT, sp['run_id'], 'relearn_log.json')
    if not os.path.exists(fp):
        continue
    d = load_json(fp)
    cen.setdefault(sp['condition'], [0, 0])
    cen[sp['condition']][0] += int(d['censored'])
    cen[sp['condition']][1] += 1
rec('censoring_recorded', True, cen)

# ---- 8. H1 sensitivity without censored pairs ----
def steps_of(sp):
    return load_json(os.path.join(ROOT, sp['run_id'], 'relearn_log.json'))['steps_to_target']
def cens_of(sp):
    return load_json(os.path.join(ROOT, sp['run_id'], 'relearn_log.json'))['censored']
by = {}
for sp in specs:
    if sp['kind'] == 'relearn':
        by[(sp['exp_seed'], sp['condition'])] = sp
sens = {}
for ctrl in ['noise', 'gX', 'R', 'gnull']:
    a, b, drop = [], [], 0
    for (s, c), sp in by.items():
        if c != 'g' or (s, ctrl) not in by:
            continue
        sg, sc = by[(s, 'g')], by[(s, ctrl)]
        if cens_of(sg) and cens_of(sc):
            drop += 1
            continue
        a.append(steps_of(sg)); b.append(steps_of(sc))
    sens[ctrl] = {'n_pairs': len(a), 'dropped_both_censored': drop,
                  'median_ratio': float(np.median(np.array(a) / np.array(b))) if a else None,
                  'bootstrap': bootstrap_median_ratio(a, b) if len(a) >= 2 else None}
rec('h1_censoring_sensitivity', True, sens)

json.dump(checks, open(OUT, 'w'), indent=1)
print('wrote', OUT)