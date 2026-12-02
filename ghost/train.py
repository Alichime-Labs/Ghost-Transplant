"""Training, evaluation, transplant composition, and run execution."""

import hashlib
import json
import os
import time

import torch
import torch.nn.functional as F

from . import tasks
from .model import build_model


def set_threads(n):
    torch.set_num_threads(int(n))


def make_optimizer(model, lr, wd=0.01):
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=wd)


@torch.no_grad()
def evaluate(model, op, data_seed, split, n=512):
    x, y, m = tasks.dataset(op, data_seed, split, n)
    logits = model(x)
    sel = logits[:, tasks.LOSS_START:tasks.LOSS_END]
    tgt = y[:, tasks.LOSS_START:tasks.LOSS_END]
    loss = F.cross_entropy(sel.reshape(-1, sel.shape[-1]), tgt.reshape(-1)).item()
    token_acc = (sel.argmax(-1) == tgt).float().mean().item()
    pred = model.greedy(x[:, :tasks.LOSS_START + 1], tasks.N_TARGETS)
    exact = (pred == x[:, tasks.LOSS_START + 1:]).all(dim=1).float().mean().item()
    return {'exact': exact, 'token': token_acc, 'loss': loss}


def train_phase(model, stream, opt, steps, lr, wd, start_step=0, log_every=0,
                ckpt_path=None, phase_idx=0, warmup=40, clip=1.0):
    hist = []
    t0 = time.time()
    for step in range(start_step, steps):
        x, y, m = stream.next()
        logits = model(x)
        sel = logits[:, tasks.LOSS_START:tasks.LOSS_END]
        tgt = y[:, tasks.LOSS_START:tasks.LOSS_END]
        loss = F.cross_entropy(sel.reshape(-1, sel.shape[-1]), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        cur_lr = lr * min(1.0, (step + 1) / max(1, warmup))
        for g in opt.param_groups:
            g['lr'] = cur_lr
        opt.step()
        if log_every and (step + 1) % log_every == 0:
            hist.append({'step': step + 1, 'loss': float(loss.item()), 'lr': cur_lr,
                         'elapsed': time.time() - t0})
        if ckpt_path and (step + 1) % 100 == 0:
            save_ckpt(ckpt_path, model, opt, stream, phase_idx, step + 1)
    return hist


def save_ckpt(path, model, opt, stream, phase_idx, step, meta=None):
    tmp = path + '.tmp'
    torch.save({'model': model.state_dict(),
                'opt': opt.state_dict() if opt is not None else None,
                'stream': stream.state_dict() if stream is not None else None,
                'phase': phase_idx, 'step': step, 'meta': meta}, tmp)
    os.replace(tmp, path)


def sum_sd(terms):
    """terms: list of (state_dict, coef) -> weighted sum of tensors."""
    out = {}
    for sd, coef in terms:
        for k, v in sd.items():
            out[k] = out.get(k, 0) + coef * v.float()
    return out


def combine_weights(base_sd, terms, scale, ref=None, noise_seed=None, basis=None, bdir=None):
    """Return base + scale*u with u = sum(coef*weights) or Gaussian noise.

    If basis is given, u is projected per tensor onto the orthogonal complement
    of the span of those vectors (the projection is applied before norm
    matching). If ref is given, each tensor of u is then rescaled to the norm of
    the corresponding tensor of ref. Returns float32 tensors.
    """
    if noise_seed is not None:
        gen = torch.Generator().manual_seed(int(noise_seed))
        u = {k: torch.randn(v.shape, generator=gen) * (v.float().std().item() + 1e-8)
             for k, v in base_sd.items()}
    else:
        u = sum_sd(terms)
    if bdir:
        # keep only the component of u that agrees with the shared B update
        for k in list(u):
            d = bdir[k].float().reshape(-1)
            dd = float(d @ d) + 1e-24
            x = u[k].float().reshape(-1)
            u[k] = ((x @ d) / dd * d).reshape(u[k].shape)
    if basis:
        for k in list(u):
            vecs = [b[k].float().reshape(-1) for b in basis]
            x = u[k].float().reshape(-1)
            for _ in range(2):  # re-orthogonalise once for stability
                for v in vecs:
                    nv = v.norm()
                    if float(nv) > 0:
                        x = x - (x @ v) / (nv * nv) * v
            u[k] = x.reshape(u[k].shape)
    if ref is not None:
        for k in u:
            rn = ref[k].float().norm()
            u[k] = u[k] * (rn / (u[k].norm() + 1e-12))
    return {k: v.float() + scale * u[k] for k, v in base_sd.items()}


def load_sd(run_dir):
    return torch.load(os.path.join(run_dir, 'weights.pt'), map_location='cpu', weights_only=False)


def run_dir_for(root, run_id):
    return os.path.join(root, run_id)


def status_of(rd):
    p = os.path.join(rd, 'status.json')
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            return {'status': 'unknown'}
    return {'status': 'pending'}


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def execute_w0(spec, root):
    """Materialise a shared starting checkpoint W0 (random init at a fixed seed)."""
    rd = run_dir_for(root, spec['run_id'])
    os.makedirs(rd, exist_ok=True)
    torch.manual_seed(int(spec['seed']))
    model = build_model(spec.get('model', {}))
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    torch.save(sd, os.path.join(rd, 'weights.pt'))
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].numpy().tobytes())
    meta = {'run_id': spec['run_id'], 'kind': 'w0', 'seed': int(spec['seed']),
            'n_params': model.n_params(), 'sha256': h.hexdigest(),
            'config': spec.get('config'), 'exp_seed': spec.get('exp_seed')}
    write_json(os.path.join(rd, 'w0.json'), meta)
    write_json(os.path.join(rd, 'status.json'), {'status': 'done', 'elapsed': 0.0})
    write_json(os.path.join(rd, 'train_log.json'), {'run_id': spec['run_id'], 'phases': [],
                                                    'w0': True, 'elapsed': 0.0,
                                                    'n_params': model.n_params()})


def execute_train(spec, root):
    rd = run_dir_for(root, spec['run_id'])
    os.makedirs(rd, exist_ok=True)
    torch.manual_seed(int(spec.get('seed', 0)))
    cfg = spec.get('model', {})
    model = build_model(cfg)
    init_from = spec.get('init_from')
    if init_from and not os.path.exists(os.path.join(rd, 'ckpt.pt')):
        src = torch.load(os.path.join(run_dir_for(root, init_from), 'weights.pt'),
                         map_location='cpu', weights_only=False)
        model.load_state_dict(src)
    ckpt_path = os.path.join(rd, 'ckpt.pt')
    phases = spec['phases']
    state = None
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    phase_start, step_start = 0, 0
    if state is not None:
        model.load_state_dict(state['model'])
        phase_start, step_start = state['phase'], state['step']
    log = {'run_id': spec['run_id'], 'phases': [], 'init_from': init_from}
    t0 = time.time()
    for i, ph in enumerate(phases):
        if i < phase_start:
            continue
        stream = tasks.BatchStream(ph['op'], ph['data_seed'], 'train',
                                   spec.get('batch', 64), ph['batch_seed'])
        s0 = step_start if i == phase_start else 0
        if state is not None and i == phase_start:
            if state.get('stream') is not None:
                stream.load_state_dict(state['stream'])
            if state.get('opt') is not None:
                opt = make_optimizer(model, ph.get('lr', spec.get('lr', 1e-3)), spec.get('wd', 0.01))
                opt.load_state_dict(state['opt'])
            else:
                opt = make_optimizer(model, ph.get('lr', spec.get('lr', 1e-3)), spec.get('wd', 0.01))
        else:
            opt = make_optimizer(model, ph.get('lr', spec.get('lr', 1e-3)), spec.get('wd', 0.01))
        hist = train_phase(model, stream, opt, ph['steps'], ph.get('lr', spec.get('lr', 1e-3)),
                           spec.get('wd', 0.01), start_step=s0, log_every=ph.get('log_every', 100),
                           ckpt_path=ckpt_path, phase_idx=i, warmup=ph.get('warmup', spec.get('warmup', 40)))
        ev = evaluate(model, ph['op'], ph['data_seed'], 'dev', ph.get('eval_n', 512))
        log['phases'].append({'phase': i, 'op': ph['op'], 'steps': ph['steps'], 'hist': hist,
                              'eval': ev, 'elapsed': time.time() - t0})
        save_ckpt(ckpt_path, model, None, None, i + 1, 0)
        step_start = 0
    final = {}
    for op in spec.get('eval_after_all', []):
        final[op] = evaluate(model, op, spec.get('eval_seed', 4242), 'dev', 512)
    log['final'] = final
    log['elapsed'] = time.time() - t0
    log['n_params'] = model.n_params()
    torch.save({k: v.clone() for k, v in model.state_dict().items()},
               os.path.join(rd, 'weights.pt'))
    write_json(os.path.join(rd, 'train_log.json'), log)
    write_json(os.path.join(rd, 'status.json'), {'status': 'done', 'elapsed': log['elapsed']})


def execute_relearn(spec, root):
    rd = run_dir_for(root, spec['run_id'])
    os.makedirs(rd, exist_ok=True)
    ckpt_path = os.path.join(rd, 'ckpt.pt')
    model = build_model(spec.get('model', {}))
    src = spec['source']
    state = None
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    log = {'run_id': spec['run_id'], 'spec': spec, 'curve': []}
    if state is not None:
        model.load_state_dict(state['model'])
        log = state.get('meta', log)
    else:
        base_sd = load_sd(run_dir_for(root, src['base']))
        if src.get('terms') or src.get('noise_seed') is not None:
            ref = None
            if src.get('norm_ref_terms'):
                ref = sum_sd([(load_sd(run_dir_for(root, rid)), c)
                              for rid, c in src['norm_ref_terms']])
            terms = [(load_sd(run_dir_for(root, rid)), c) for rid, c in src.get('terms', [])]
            basis = None
            if src.get('project'):
                basis = [sum_sd([(load_sd(run_dir_for(root, rid)), c) for rid, c in vec])
                         for vec in src['project']]
            bdir = None
            if src.get('bdir'):
                bdir = sum_sd([(load_sd(run_dir_for(root, rid)), c) for rid, c in src['bdir']])
            weights = combine_weights(base_sd, terms, src.get('scale', 1.0),
                                      ref=ref, noise_seed=src.get('noise_seed'),
                                      basis=basis, bdir=bdir)
            model.load_state_dict(weights)
        else:
            model.load_state_dict(base_sd)
    torch.save({k: v.clone() for k, v in model.state_dict().items()},
               os.path.join(rd, 'weights_init.pt'))
    op = spec['op']
    data_seed = spec['data_seed']
    ev_seed = spec.get('eval_seed', data_seed)
    split = spec.get('eval_split', 'test')
    eval_n = spec.get('eval_n', 512)
    eval_ops = spec.get('eval_ops', [op])
    eval_n_final = spec.get('eval_n_final', 512)
    if state is None:
        log['step0'] = {k: evaluate(model, k, ev_seed, split, eval_n_final) for k in eval_ops}
        if spec.get('ablate'):
            for mode in ('attn_only', 'mlp_only'):
                for b in model.blocks:
                    b.attn_only = (mode == 'attn_only')
                    b.mlp_disabled = (mode == 'mlp_only')
                log.setdefault('ablation', {})[mode] = {
                    k: evaluate(model, k, ev_seed, split, eval_n_final) for k in eval_ops}
                for b in model.blocks:
                    b.attn_only = False
                    b.mlp_disabled = False
    max_steps = spec['max_steps']
    eval_every = spec.get('eval_every', 10)
    target = spec.get('target', 0.9)
    stream = tasks.BatchStream(op, data_seed, 'train', spec.get('batch', 64), spec['batch_seed'])
    lr = spec.get('lr', 1e-3)
    opt = make_optimizer(model, lr, spec.get('wd', 0.01))
    start_step = 0
    if state is not None:
        start_step = state['step']
        if state.get('stream') is not None:
            stream.load_state_dict(state['stream'])
        if state.get('opt') is not None:
            opt.load_state_dict(state['opt'])
    t0 = time.time()
    done = False
    for rec in log.get('curve', []):
        if rec['exact'] >= target:
            done = True
            break
    for step in range(start_step, max_steps):
        if done:
            break
        x, y, m = stream.next()
        logits = model(x)
        sel = logits[:, tasks.LOSS_START:tasks.LOSS_END]
        tgt = y[:, tasks.LOSS_START:tasks.LOSS_END]
        loss = F.cross_entropy(sel.reshape(-1, sel.shape[-1]), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        cur_lr = lr * min(1.0, (step + 1) / spec.get('warmup', 40))
        for g in opt.param_groups:
            g['lr'] = cur_lr
        opt.step()
        if (step + 1) % eval_every == 0:
            ev = evaluate(model, op, ev_seed, split, eval_n)
            log['curve'].append({'step': step + 1, 'exact': ev['exact'],
                                 'token': ev['token'], 'loss': ev['loss'],
                                 'train_loss': float(loss.item())})
            if ev['exact'] >= target:
                done = True
        if (step + 1) % 100 == 0:
            save_ckpt(ckpt_path, model, opt, stream, 0, step + 1, log)
    steps = [r['step'] for r in log['curve'] if r['exact'] >= target]
    log['censored'] = not bool(steps)
    log['steps_to_target'] = int(steps[0]) if steps else int(max_steps)
    log['final'] = {k: evaluate(model, k, ev_seed, split, eval_n_final) for k in eval_ops}
    log['elapsed'] = time.time() - t0
    log['max_steps'] = max_steps
    torch.save({k: v.clone() for k, v in model.state_dict().items()},
               os.path.join(rd, 'weights.pt'))
    write_json(os.path.join(rd, 'relearn_log.json'), log)
    write_json(os.path.join(rd, 'status.json'), {'status': 'done',
                                                 'steps_to_target': log['steps_to_target'],
                                                 'censored': log['censored'],
                                                 'elapsed': log['elapsed']})


def execute(spec, root):
    kind = spec['kind']
    if kind == 'w0':
        return execute_w0(spec, root)
    if kind == 'train':
        return execute_train(spec, root)
    if kind == 'relearn':
        return execute_relearn(spec, root)
    raise ValueError(kind)