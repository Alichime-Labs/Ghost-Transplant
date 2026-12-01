import argparse, json, os, time
import torch
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost import tasks, train as T
from ghost.model import build_model

p = argparse.ArgumentParser()
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--steps', type=int, default=600)
p.add_argument('--threads', type=int, default=1)
p.add_argument('--batch', type=int, default=64)
p.add_argument('--out', required=True)
args = p.parse_args()
T.set_threads(args.threads)
res = {}
for op in tasks.OPS:
    torch.manual_seed(0)
    m = build_model({})
    stream = tasks.BatchStream(op, 1000, 'train', args.batch, 42)
    opt = T.make_optimizer(m, args.lr)
    t0 = time.time()
    hist = T.train_phase(m, stream, opt, args.steps, args.lr, 0.01, log_every=100)
    ev = T.evaluate(m, op, 1000, 'dev', 512)
    res[op] = {'exact': ev['exact'], 'token': ev['token'], 'loss': ev['loss'],
               'sec': time.time() - t0, 'curve': hist}
    print(op, round(ev['exact'], 3), round(ev['loss'], 3), round(time.time() - t0, 1), flush=True)
json.dump({'args': vars(args), 'ops': res}, open(args.out, 'w'), indent=1)