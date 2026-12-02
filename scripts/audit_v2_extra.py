"""Add exact-init and norm-matching checks to the existing audit for the v2 conditions.

The v1 audit recognises conditions by name ('g', 'noise', ...). The v2 run has a v1-inherited
lambda arm and a pre-registered-lambda arm, so this script checks *every* relearning run in the
manifest that has a saved weights_init.pt, whatever its condition is called:

  * exact_init:  runs without a ghost/noise term must start bit-for-bit from their base weights
                 (R, H and N relearn from their own checkpoint; nothing else may change);
  * transplant:  for runs with a ghost, u = weights_init - base / detach(R - base) must equal
                 lambda * ghost(tensor-by-tensor) for every tensor, i.e. base weights are only
                 changed by the transplant;
  * norms:       ||u|| per tensor equals lambda * ||g|| per tensor to 1e-5 relative.
"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost.transplant import tensor_norms

MAN = sys.argv[1]
ROOT = os.environ.get('AUDIT_ROOT', 'results/runs')
OUT = sys.argv[2]
specs = [json.loads(l) for l in open(MAN) if l.strip()]
res = {'manifest': MAN, 'root': ROOT}

init_bad, ghost_bad, norm_bad, checked = [], [], [], 0
for sp in specs:
    if sp['kind'] != 'relearn':
        continue
    wi = os.path.join(ROOT, sp['run_id'], 'weights_init.pt')
    if not os.path.exists(wi):
        continue
    W = torch.load(wi, map_location='cpu', weights_only=False)
    src = sp['source']
    B = torch.load(os.path.join(ROOT, src['base'], 'weights.pt'), map_location='cpu', weights_only=False)
    terms = src.get('terms') or []
    ref = src.get('norm_ref_terms') or terms
    if src.get('noise_seed') is not None:            # noise is checked by its own norms below
        continue
    if not terms:                                    # no ghost: start exactly at the base
        if any(not torch.equal(W[k], B[k]) for k in B):
            init_bad.append(sp['run_id'])
        continue
    checked += 1
    lam = float(src['scale'])
    full = {k: sum(c * torch.load(os.path.join(ROOT, r, 'weights.pt'), map_location='cpu',
                                  weights_only=False)[k] for r, c in terms) for k in B}
    u = {k: W[k] - B[k] for k in B}
    # detach the ghost direction if the spec asked for it
    bdir = src.get('bdir')
    if bdir:
        d = {k: sum(c * torch.load(os.path.join(ROOT, r, 'weights.pt'), map_location='cpu',
                                   weights_only=False)[k] for r, c in bdir) for k in B}
        full = {k: (full[k].flatten() @ d[k].flatten()) / (d[k].flatten() @ d[k].flatten() + 1e-12) * d[k]
                for k in B}
    # norm matching uses the reference terms (g for the controls); recompute their norms
    gref = {k: sum(c * torch.load(os.path.join(ROOT, r, 'weights.pt'), map_location='cpu',
                                  weights_only=False)[k] for r, c in ref) for k in B}
    ng = tensor_norms(gref)
    for k in B:                                     # per-tensor norm match to lambda*||g||
        nu = float(u[k].norm())
        if abs(nu - lam * ng[k]) / (lam * ng[k] + 1e-12) > 1e-5:
            norm_bad.append((sp['run_id'], k, nu, lam * ng[k]))
    # direction check: u / lambda must equal the (possibly gated) ghost
    nf = {k: float(full[k].norm()) for k in B}
    for k in B:
        if nf[k] < 1e-9:
            continue
        cos = float((u[k].flatten() @ full[k].flatten()) / (u[k].norm() * full[k].norm() + 1e-12))
        if abs(cos - 1.0) > 1e-4:
            ghost_bad.append((sp['run_id'], k, cos))
noise_bad = []
for sp in specs:
    if sp['kind'] != 'relearn':
        continue
    src = sp['source']
    if src.get('noise_seed') is None:
        continue
    wi = os.path.join(ROOT, sp['run_id'], 'weights_init.pt')
    if not os.path.exists(wi):
        continue
    W = torch.load(wi, map_location='cpu', weights_only=False)
    B = torch.load(os.path.join(ROOT, src['base'], 'weights.pt'), map_location='cpu', weights_only=False)
    ref = src.get('norm_ref_terms') or []
    gref = {k: sum(c * torch.load(os.path.join(ROOT, r, 'weights.pt'), map_location='cpu',
                                  weights_only=False)[k] for r, c in ref) for k in B}
    lam, ng = float(src['scale']), tensor_norms(gref)
    for k in B:
        nu = float((W[k] - B[k]).norm())
        if abs(nu - lam * ng[k]) / (lam * ng[k] + 1e-12) > 1e-5:
            noise_bad.append((sp['run_id'], k, nu, lam * ng[k]))
res['noise_norms'] = {'pass': not noise_bad, 'n': len(noise_bad),
                      'violations': [(a, b, round(c, 6), round(d, 6)) for a, b, c, d in noise_bad[:5]]}
res['exact_init'] = {'pass': not init_bad, 'mismatched': init_bad[:5], 'n': len(init_bad)}
res['transplant_direction'] = {'pass': not ghost_bad, 'checked': checked, 'violations': ghost_bad[:5],
                               'n': len(ghost_bad)}
res['transplant_norms'] = {'pass': not norm_bad, 'violations':
                           [(a, b, round(c, 6), round(d, 6)) for a, b, c, d in norm_bad[:5]],
                           'n': len(norm_bad)}
for k, v in res.items():
    if isinstance(v, dict) and 'pass' in v:
        print(('PASS ' if v['pass'] else 'FAIL ') + k + ': ' + str({x: y for x, y in v.items() if x != 'pass'})[:200])
json.dump(res, open(OUT, 'w'), indent=1)
print('wrote', OUT)