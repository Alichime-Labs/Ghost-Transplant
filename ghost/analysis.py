"""Statistics, tables, and plots generated only from saved logs."""

import json
import os

import numpy as np


def load_json(path):
    with open(path) as f:
        return json.load(f)


def bootstrap_median_ratio(a, b, n_boot=10000, seed=0):
    """Paired bootstrap over seeds of median(a_s / b_s). Returns dict."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    r = a / b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(r), size=(n_boot, len(r)))
    med = np.median(r[idx], axis=1)
    return {'median_ratio': float(np.median(r)), 'ci_lo': float(np.percentile(med, 2.5)),
            'ci_hi': float(np.percentile(med, 97.5)), 'frac_better': float((r < 1).mean()),
            'ratios': r.tolist(), 'n': int(len(r))}


def bootstrap_mean_diff(a, b, n_boot=10000, seed=0):
    """Paired bootstrap of mean(a - b) (percentage points if inputs are pp)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return {'mean_diff': float(d.mean()), 'ci_lo': float(np.percentile(m, 2.5)),
            'ci_hi': float(np.percentile(m, 97.5)), 'frac_positive': float((d > 0).mean()),
            'diffs': d.tolist(), 'n': int(len(d))}


def select_lambda(rows, cond, lambdas, seeds):
    """Pick lambda with the best median steps over dev seeds (censor-aware)."""
    best = None
    table = []
    for lam in lambdas:
        steps, cens = [], 0
        for s in seeds:
            r = rows.get((s, f'{cond}_l{lam}'))
            if r is None:
                steps.append(np.nan)
                continue
            steps.append(r['steps_to_target'])
            cens += int(r['censored'])
        arr = np.array(steps, dtype=float)
        med = float(np.nanmedian(arr)) if not np.all(np.isnan(arr)) else float('nan')
        table.append({'cond': cond, 'lambda': lam, 'median_steps': med, 'censored': cens,
                      'steps': steps})
        key = (cens, med, lam)
        if best is None or key < best[0]:
            best = (key, lam)
    return best[1], table


def relearn_rows(run_root, specs):
    rows = {}
    missing = []
    for sp in specs:
        rd = os.path.join(run_root, sp['run_id'])
        p = os.path.join(rd, 'relearn_log.json')
        if not os.path.exists(p):
            missing.append(sp['run_id'])
            continue
        log = load_json(p)
        rows[sp['run_id']] = {'steps_to_target': log['steps_to_target'],
                              'censored': log['censored'], 'curve': log['curve'],
                              'step0': log['step0'], 'final': log['final'],
                              'condition': sp.get('condition'), 'spec': sp,
                              'max_steps': log['max_steps']}
    return rows, missing