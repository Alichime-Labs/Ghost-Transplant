import argparse, json, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from ghost import train as T

p = argparse.ArgumentParser()
p.add_argument('--manifest', required=True)
p.add_argument('--root', default='results/runs')
p.add_argument('--shard', type=int, default=0)
p.add_argument('--nshards', type=int, default=1)
p.add_argument('--threads', type=int, default=2)
p.add_argument('--max-seconds', type=float, default=1e9)
p.add_argument('--ledger', default='results/ledger.jsonl')
args = p.parse_args()
T.set_threads(args.threads)
specs = [json.loads(l) for l in open(args.manifest) if l.strip()]
specs = [s for s in specs if s.get('kind') in ('train', 'relearn', 'w0')]
mine = specs[args.shard::args.nshards]
t_start = time.time()
os.makedirs(os.path.dirname(args.ledger) or '.', exist_ok=True)


def log_event(ev):
    ev['ts'] = time.time()
    with open(args.ledger, 'a') as f:
        f.write(json.dumps(ev) + '\n')


def deps_ready(spec):
    """A relearning run needs the weights of every model it composes or references."""
    if spec.get('kind') == 'train' and spec.get('init_from'):
        return os.path.exists(os.path.join(T.run_dir_for(args.root, spec['init_from']), 'weights.pt'))
    if spec.get('kind') != 'relearn':
        return True
    src = spec['source']
    need = [src['base']]
    need += [t[0] for t in src['terms']]
    need += [t[0] for t in (src.get('norm_ref_terms') or [])]
    return all(os.path.exists(os.path.join(T.run_dir_for(args.root, r), 'weights.pt'))
               for r in set(need))
pending = list(mine)
stalled = 0
while pending:
    if time.time() - t_start > args.max_seconds:
        print('time budget reached', flush=True)
        break
    pick = None
    for i, spec in enumerate(pending):
        rd = T.run_dir_for(args.root, spec['run_id'])
        if T.status_of(rd).get('status') == 'done':
            pick = i
            break
        if deps_ready(spec):
            pick = i
            break
    if pick is None:
        stalled += 1
        if stalled > 120:
            for sp in pending:
                log_event({'run_id': sp['run_id'], 'kind': sp['kind'], 'status': 'blocked'})
                print(f"BLOCKED {sp['run_id']}: dependencies never ready", flush=True)
            break
        time.sleep(5)
        continue
    stalled = 0
    spec = pending.pop(pick)
    rd = T.run_dir_for(args.root, spec['run_id'])
    if T.status_of(rd).get('status') == 'done':
        continue
    t0 = time.time()
    try:
        os.makedirs(rd, exist_ok=True)
        print(f"START {spec['run_id']}", flush=True)
        T.execute(spec, args.root)
        dt = time.time() - t0
        stj = T.status_of(rd)
        log_event({'run_id': spec['run_id'], 'kind': spec['kind'], 'status': 'done',
                   'elapsed': dt, 'steps_to_target': stj.get('steps_to_target'),
                   'censored': stj.get('censored'), 'n_params': None})
        print(f"DONE {spec['run_id']} {dt:.1f}s", flush=True)
    except Exception as e:
        dt = time.time() - t0
        tb = traceback.format_exc()
        T.write_json(os.path.join(rd, 'status.json'),
                     {'status': 'error', 'error': str(e), 'traceback': tb})
        log_event({'run_id': spec['run_id'], 'kind': spec['kind'], 'status': 'error',
                   'elapsed': dt, 'error': str(e)})
        print(f"ERROR {spec['run_id']}: {e}\n{tb}", flush=True)
print('shard finished', flush=True)
