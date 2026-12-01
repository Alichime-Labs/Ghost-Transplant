"""Build run manifests for screening, lambda sweep, main, and K-averaged variants."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def seed_params(s, offset=0):
    b = 1000 * (1 + offset)
    return {
        'init_h': b + 1 + s, 'init_n': b + 2 + s, 'init_p': b + 3 + s,
        'init_q': b + 4 + s, 'init_r': b + 5 + s,
        'data1': b + 100 + s, 'dataB': b + 200 + s,
        'data1r': b + 300 + s, 'dataBr': b + 400 + s,
        'data1q': b + 500 + s, 'dataBq': b + 600 + s,
        'data1x': b + 700 + s, 'dataBx': b + 800 + s,
        'bs1': b + 900 + s, 'bsB': b + 1000 + s,
        'bs1r': b + 1100 + s, 'bsBr': b + 1200 + s,
        'bs1q': b + 1300 + s, 'bsBq': b + 1400 + s,
        'data_rel': b + 1600 + s, 'bs_rel': b + 1700 + s,
    }


def pre_of(cfg, s, pair=0):
    t = cfg.get('tag', '')
    t = (t + '_') if t else ''
    return f'{t}s{s}_p{pair}'


def donor_specs(cfg, s, pair=0, which=('H', 'N', 'P', 'Q')):
    ops = cfg['ops']
    p = seed_params(s, offset=pair)
    A, B, C, X = ops['A'], ops['B'], ops['C'], ops['X']
    p1, p2 = cfg['phase1_steps'], cfg['phase2_steps']
    pre = pre_of(cfg, s, pair)
    ev = [A, B, C]
    specs = []
    def mk(name, op1, d1, b1, op2, d2, b2, init):
        specs.append({'run_id': f'{pre}_{name}', 'kind': 'train',
                      'phases': [
                          {'op': op1, 'data_seed': d1, 'batch_seed': b1, 'steps': p1},
                          {'op': op2, 'data_seed': d2, 'batch_seed': b2, 'steps': p2},
                      ],
                      'eval_after_all': ev, 'eval_seed': cfg['eval_seed_dev'],
                      'model': cfg['model'], 'batch': cfg['batch'], 'lr': cfg['lr'],
                      'wd': cfg['wd'], 'seed': init, 'config': cfg['name'], 'exp_seed': s})
    if 'H' in which:
        mk('H', A, p['data1'], p['bs1'], B, p['dataB'], p['bsB'], p['init_h'])
    if 'N' in which:
        mk('N', C, p['data1'], p['bs1'], B, p['dataB'], p['bsB'], p['init_n'])
    if 'P' in which:
        mk('P', X, p['data1x'], p['bs1'], B, p['dataBx'], p['bsB'], p['init_p'])
    if 'Q' in which:
        mk('Q', C, p['data1q'], p['bs1q'], B, p['dataBq'], p['bsBq'], p['init_q'])
    return specs


def recipient_spec(cfg, s):
    ops = cfg['ops']
    p = seed_params(s)
    return {'run_id': f'{pre_of(cfg, s)}_R', 'kind': 'train',
            'phases': [
                {'op': ops['C'], 'data_seed': p['data1r'], 'batch_seed': p['bs1r'],
                 'steps': cfg['phase1_steps']},
                {'op': ops['B'], 'data_seed': p['dataBr'], 'batch_seed': p['bsBr'],
                 'steps': cfg['phase2_steps']},
            ],
            'eval_after_all': [ops['A'], ops['B'], ops['C']], 'eval_seed': cfg['eval_seed_dev'],
            'model': cfg['model'], 'batch': cfg['batch'], 'lr': cfg['lr'],
            'wd': cfg['wd'], 'seed': p['init_r'], 'config': cfg['name'], 'exp_seed': s}


def relearn_spec(cfg, s, cond, base, terms, scale, split, norm_ref_terms=None,
                 noise_seed=None, max_steps=None, eval_ops=None):
    p = seed_params(s)
    ops = cfg['ops']
    r = cfg['relearn']
    ev_seed = cfg['eval_seed_dev'] if split == 'dev' else cfg['eval_seed_test']
    return {'run_id': f'{pre_of(cfg, s)}_re_{cond}', 'kind': 'relearn', 'condition': cond,
            'source': {'base': base, 'terms': terms, 'scale': scale,
                       'norm_ref_terms': norm_ref_terms, 'noise_seed': noise_seed},
            'op': ops['A'], 'data_seed': p['data_rel'], 'batch_seed': p['bs_rel'],
            'eval_split': split, 'eval_seed': ev_seed,
            'eval_n': r['eval_n'], 'eval_every': r['eval_every'],
            'max_steps': max_steps or r['max_steps'], 'target': r['target'],
            'batch': cfg['batch'], 'lr': cfg['lr'], 'wd': cfg['wd'],
            'warmup': cfg['warmup'], 'model': cfg['model'],
            'eval_ops': eval_ops or [ops['A'], ops['B']],
            'config': cfg['name'], 'seed': p['bs_rel'], 'exp_seed': s}


def cond_sources(cfg, s, K=1):
    """condition -> (terms, norm_ref_terms, noise_seed). Terms sum to the ghost."""
    pres = [pre_of(cfg, s, k) for k in range(K)]
    w = 1.0 / K
    H = [[f'{pre}_H', w] for pre in pres]
    N = [[f'{pre}_N', w] for pre in pres]
    P = [[f'{pre}_P', w] for pre in pres]
    Q = [[f'{pre}_Q', w] for pre in pres]
    g = H + [[r, -c] for r, c in N]
    gX = P + [[r, -c] for r, c in N]
    gnull = N + [[r, -c] for r, c in Q]
    # Every control is norm-matched, tensor by tensor, to g itself - not to its own
    # difference vector, which would be a no-op.
    return {
        'g': (g, g, None),
        'gX': (gX, g, None),
        'gnull': (gnull, g, None),
        'noise': ([], g, 1234 + s + 17 * K),
    }


def build(mode, cfg, seeds, lambdas, out):
    specs = []
    split = 'test'
    for s in seeds:
        R = f'{pre_of(cfg, s)}_R'
        if mode == 'screen':
            specs += donor_specs(cfg, s, which=('H', 'N'))
            for cond, base in [('H', f'{pre_of(cfg, s)}_H'), ('N', f'{pre_of(cfg, s)}_N')]:
                specs.append(relearn_spec(cfg, s, cond, base, [], 1.0, 'dev',
                                          eval_ops=[cfg['ops']['A'], cfg['ops']['B'], cfg['ops']['C']]))
            continue
        specs += donor_specs(cfg, s)
        specs.append(recipient_spec(cfg, s))
        if mode == 'pilot':
            for cond, base in [('R', R), ('H', f'{pre_of(cfg, s)}_H'), ('N', f'{pre_of(cfg, s)}_N')]:
                specs.append(relearn_spec(cfg, s, cond, base, [], 1.0, 'dev',
                                          eval_ops=[cfg['ops']['A'], cfg['ops']['B'], cfg['ops']['C']]))
            # pilot preview of the transplant at lambda=1 (pilot seeds are never reused)
            for cond in ['g', 'noise', 'gX', 'gnull']:
                terms, ref, nseed = cond_sources(cfg, s)[cond]
                specs.append(relearn_spec(cfg, s, cond, R, terms, 1.0, 'dev',
                                          norm_ref_terms=ref, noise_seed=nseed,
                                          eval_ops=[cfg['ops']['A'], cfg['ops']['B'], cfg['ops']['C']]))
        elif mode == 'dev':
            specs.append(relearn_spec(cfg, s, 'R', R, [], 1.0, 'dev'))
            for cond, (terms, ref, nseed) in cond_sources(cfg, s).items():
                for lam in lambdas:
                    specs.append(relearn_spec(cfg, s, f'{cond}_l{lam}', R, terms, lam, 'dev',
                                              norm_ref_terms=ref, noise_seed=nseed))
        elif mode == 'main':
            specs.append(relearn_spec(cfg, s, 'R', R, [], 1.0, split))
            specs.append(relearn_spec(cfg, s, 'H', f'{pre_of(cfg, s)}_H', [], 1.0, split))
            specs.append(relearn_spec(cfg, s, 'N', f'{pre_of(cfg, s)}_N', [], 1.0, split))
            for cond in ['g', 'noise', 'gX', 'gnull']:
                terms, ref, nseed = cond_sources(cfg, s)[cond]
                specs.append(relearn_spec(cfg, s, cond, R, terms, lambdas[cond], split,
                                          norm_ref_terms=ref, noise_seed=nseed))
        elif mode == 'k':
            for k in range(1, 5):
                specs += donor_specs(cfg, s, pair=k)
            for K in [3, 5]:
                for cond in ['g', 'gX', 'gnull']:
                    terms, ref, nseed = cond_sources(cfg, s, K=K)[cond]
                    specs.append(relearn_spec(cfg, s, f'{cond}_K{K}', R, terms, lambdas[cond],
                                              split, norm_ref_terms=ref, noise_seed=nseed))
    seen, uniq = set(), []
    for sp in specs:
        if sp['run_id'] in seen:
            continue
        seen.add(sp['run_id'])
        uniq.append(sp)
    with open(out, 'w') as f:
        for sp in uniq:
            f.write(json.dumps(sp) + '\n')
    print(f'{mode}: {len(uniq)} runs -> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/base.json')
    ap.add_argument('--mode', required=True, choices=['screen', 'pilot', 'dev', 'main', 'k'])
    ap.add_argument('--seeds', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lambda-file', default='results/lambda_selection.json')
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    cfg['name'] = os.path.basename(args.config).replace('.json', '')
    cfg['tag'] = cfg.get('tag', args.mode)
    seeds = [int(x) for x in args.seeds.split(',')]
    lambdas = cfg['lambdas']
    if args.mode in ('main', 'k'):
        sel = json.load(open(args.lambda_file))
        lambdas = {k: v['lambda'] for k, v in sel.items()}
    build(args.mode, cfg, seeds, lambdas, args.out)