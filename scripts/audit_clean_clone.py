"""Clean-clone audit: does the headline result reproduce from the committed code?

Re-runs the exact specs of the headline comparisons (one seed, both of the two lambdas that
matter) from the committed manifests into a fresh results directory, and compares the
relearning curve, the step count and the final weights hash with the committed run logs.

Usage:  python scripts/audit_clean_clone.py --manifest manifests/v2main_lsel.jsonl             --ids v2_s301_p0_re_g_lsel --workdir /tmp/clean --out results/audit_clean.json
The clone itself is made by the shell wrapper (scripts/audit_clean.sh) so that nothing is written
into the repository being audited.
"""
import argparse, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost.analysis import load_json

ap = argparse.ArgumentParser()
ap.add_argument('--manifest', required=True)
ap.add_argument('--ids', nargs='+', required=True)
ap.add_argument('--workdir', default='/tmp/gt_clean')
ap.add_argument('--reference', default='results/runs')
ap.add_argument('--out', default='results/audit_clean.json')
a = ap.parse_args()
os.makedirs(a.workdir, exist_ok=True)
specs = [json.loads(l) for l in open(a.manifest)]
want = set(a.ids)
# every model the runs depend on is pulled in whether or not it is listed
def deps(sp, acc):
    acc.add(sp['run_id'])
    for rid in [sp.get('init_from')] + ([sp['source']['base']] if sp.get('source') else []) + \
               [t[0] for t in (sp.get('source') or {}).get('terms', [])] + \
               [t[0] for t in ((sp.get('source') or {}).get('norm_ref_terms') or [])]:
        if rid and rid not in acc:
            acc.add(rid)
            nxt = next((x for x in specs if x['run_id'] == rid), None)
            if nxt:
                deps(nxt, acc)
need = set()
for rid in want:
    deps(next(x for x in specs if x['run_id'] == rid), need)
# a training run with init_from depends on its W0, and the W0 is itself a spec: pull it in even
# though deps() only walks init_from/terms (the W0 has none of its own)
for rid in list(need):
    hit = next((x for x in specs if x['run_id'] == rid), None)
    if hit and hit.get('init_from'):
        need.add(hit['init_from'])
subset = [sp for sp in specs if sp['run_id'] in need]
# W0 first, then the training runs in dependency order (a run with init_from after its W0),
# then the relearning runs. Sorting by kind alone put the W0 last and deadlocked the runner.
order = {'w0': 0, 'train': 1, 'relearn': 2}
subset.sort(key=lambda s: order[s['kind']])
def depth(sp):
    d, cur = 0, sp
    while cur.get('init_from'):
        nxt = next((x for x in specs if x['run_id'] == cur['init_from']), None)
        if nxt is None:   # init_from already exists on disk; cannot be ordered further
            return 99
        cur, d = nxt, d + 1
    return d
subset.sort(key=lambda s: (0, 0) if s['kind'] == 'w0' else
             (1, depth(s)) if s['kind'] == 'train' else (2, 0))
man = os.path.join(a.workdir, 'manifest.jsonl')
with open(man, 'w') as f:
    for sp in subset:
        f.write(json.dumps(sp) + '\n')
# sanity: the W0 every training run branches from must be in the subset, or the runner deadlocks
for sp in subset:
    if sp['kind'] == 'train' and sp.get('init_from') and sp['init_from'] not in {x['run_id'] for x in subset}:
        raise SystemExit(f"dependency walk missed {sp['init_from']} needed by {sp['run_id']}")
print(f'{len(subset)} runs to reproduce: {sorted(need)}')
cmd = [sys.executable, 'scripts/run_manifest.py', '--manifest', os.path.abspath(man),
       '--root', os.path.join(a.workdir, 'runs'), '--shard', '0', '--nshards', '1',
       # one thread, exactly as the original runs: torch sums in thread order, so a different
       # thread count changes the last bits and, through the optimiser, the whole trajectory
       '--threads', '1', '--ledger', os.path.join(a.workdir, 'ledger.jsonl')]
print(' '.join(cmd[:6]), '...')
subprocess.run(cmd, check=True, cwd='.')
import hashlib
import torch

def sd_hash(root, rid):
    sd = torch.load(os.path.join(root, rid, 'weights.pt'), map_location='cpu', weights_only=False)
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].numpy().tobytes())
    return h.hexdigest()

res = {'manifest': a.manifest, 'ids': a.ids, 'runs': {}, 'reproduced': True}
for rid in sorted(want):
    new_root, old_root = os.path.join(a.workdir, 'runs'), a.reference
    new = load_json(os.path.join(new_root, rid, 'relearn_log.json'))
    old = load_json(os.path.join(old_root, rid, 'relearn_log.json'))
    # identical steps requires identical batches, identical transplant and identical init, so it
    # already covers the three things that could have drifted; the curves and the final weights
    # are hashed as well rather than trusted.
    same_steps = new['steps_to_target'] == old['steps_to_target']
    same_curve = new['curve'] == old['curve']
    new_curve = new
    same_weights = sd_hash(new_root, rid) == sd_hash(old_root, rid)
    res['runs'][rid] = {'steps_new': new['steps_to_target'], 'steps_old': old['steps_to_target'],
                        'curve_identical': same_curve, 'weights_identical': same_weights,
                        'pass': bool(same_steps and same_curve and same_weights)}
    res['reproduced'] = res['reproduced'] and res['runs'][rid]['pass']
json.dump(res, open(a.out, 'w'), indent=1)
print(json.dumps(res, indent=1))