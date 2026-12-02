"""Two fresh-seed confirmation blocks (401-410 and 411-420) for the hypothesis that survived v2.

Block 1 (401-410) tests the pre-registered-lambda transplant g against R, noise, gX and gnull and
compares g with transplanting the donor model H itself at the same per-tensor norms (H_tp).
Block 2 (411-420) is a second untouched draw used to confirm the *best variant found so far*
instead of re-using block 1, which has already been used for the lambda sweep.

Every number is computed from results/runs/*/relearn_log.json; nothing is typed in by hand.
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost.analysis import load_json, bootstrap_median_ratio

OUT = 'results/confirm'
os.makedirs(OUT, exist_ok=True)
ROOT = 'results/runs'
BLOCKS = {'401-410': [f'v2c_s{s}_p0' for s in range(401, 411)],
          '411-415': [f'v2f_s{s}_p0' for s in range(411, 416)]}
# g_gated is deliberately absent: the first version of the gate spec set bdir to the ghost itself,
# which makes the projection an identity and the run a duplicate of g. The real gate was tested in
# the main-block ladder (bdir = the B-phase update) and its result is reported there.
CONDS = ['R', 'g', 'noise', 'gX', 'gnull', 'H_tp', 'gA0.5', 'gA0.75', 'gA1.5']


def load(pre, cond):
    fp = f'{ROOT}/{pre}_re_{cond}/relearn_log.json'
    return load_json(fp) if os.path.exists(fp) else None


def steps_of(d):
    return {s: float(v['steps_to_target']) for s, v in sorted(d.items())}


def a0_of(d, op):
    return {s: v['step0'][op]['exact'] * 100 for s, v in d.items()}


def signflip(a, b, n=20000, rng=np.random.default_rng(0)):
    d = np.log(np.array(a, float)) - np.log(np.array(b, float))
    obs = d.mean()
    null = (rng.choice(np.array([-1.0, 1.0]), size=(n, len(d))) * d).mean(1)
    return float((np.abs(null) >= abs(obs)).mean() + 1.0 / n)


def holm(ps):
    order = sorted(ps, key=lambda c: ps[c])
    out, run = {}, 0.0
    for i, c in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[c]))
        out[c] = run
    return out


report = {'blocks': {}, 'schemes': {'pre_registered': {'R': 1.0, 'noise': 0.5, 'gX': 0.25, 'gnull': 0.25},
                                    'v1_inherited': {'R': 1.0, 'noise': 0.2, 'gX': 0.1, 'gnull': 0.35}}}
md = ['# Confirmation on fresh seeds (v2)', '',
      'H1 as pre-registered: R + lambda*g needs at least 20% fewer median steps than each of R,',
      'norm-matched noise, g_X and g_null (95% CI of the median ratio excludes 1.0 for all four),',
      'and B accuracy at step 0 drops by at most 5 points. Holm correction over the four',
      'step comparisons; p-values from a paired sign-flip permutation test on the mean log ratio.', '']
for block, pres in BLOCKS.items():
    data = {c: {i: load(p, c) for i, p in enumerate(pres)} for c in CONDS}
    data = {c: {i: v for i, v in d.items() if v is not None} for c, d in data.items()}
    rows = {}
    for c, d in data.items():
        if not d:
            continue
        st = [v['steps_to_target'] for v in d.values()]
        rows[c] = {'n': len(d), 'median': float(np.median(st)), 'mean': float(np.mean(st)),
                   'censored': int(sum(v['censored'] for v in d.values())),
                   'B0': float(np.mean([v['step0']['add3']['exact'] * 100 for v in d.values()])),
                   'A0': float(np.mean([v['step0']['runsum']['exact'] * 100 for v in d.values()]))}
    md += [f'## Block {block}', '',
           '| condition | n | median steps | mean | censored | A@0 (pp) | B@0 (pp) | B@0 drop vs R |',
           '|---|---|---|---|---|---|---|---|']
    for c, r in rows.items():
        bdrop = r['B0'] - rows['R']['B0'] if 'R' in rows else float('nan')
        md.append(f"| {c} | {r['n']} | {r['median']:.0f} | {r['mean']:.1f} | {r['censored']} | "
                  f"{r['A0']:.1f} | {r['B0']:.1f} | {bdrop:+.1f} |")
    md.append('')
    blk = {'conditions': rows}
    controls = [c for c in ('R', 'noise', 'gX', 'gnull') if data.get(c)]
    seed_ids = sorted(set.intersection(*[set(data[c]) for c in ['g'] + controls]))
    if len(seed_ids) >= 2:
        a = [data['g'][i]['steps_to_target'] for i in seed_ids]
        ps = {}
        cells = {}
        # H1 as pre-registered needs all four controls; the smaller block reports what it has,
        # labelled as such, and is never counted as a confirmation of H1 on its own
        for ctrl in controls:
            b = [data[ctrl][i]['steps_to_target'] for i in seed_ids]
            r = bootstrap_median_ratio(a, b)
            cells[ctrl] = r
            ps[ctrl] = signflip(a, b)
        h = holm(ps)
        bdrop = [data['g'][i]['step0']['add3']['exact'] * 100 - data['R'][i]['step0']['add3']['exact'] * 100
                 for i in seed_ids]
        blk['h1'] = {'n': len(seed_ids), 'ratios': cells, 'p': ps, 'holm': h,
                     'B_drop_pp': float(np.mean(bdrop))}
        blk['h1']['controls'] = controls
        blk['h1']['steps_pass'] = (len(controls) == 4 and
                                   all(cells[c]['median_ratio'] <= 0.8 and cells[c]['ci_hi'] < 1.0
                                       for c in cells))
        blk['h1']['steps_pass_partial'] = all(cells[c]['median_ratio'] <= 0.8 and cells[c]['ci_hi'] < 1.0
                                              for c in cells)
        blk['h1']['pass'] = bool(blk['h1']['steps_pass'] and np.mean(bdrop) >= -5)
        md += ['| comparison | median ratio (95% CI) | raw p | Holm p |', '|---|---|---|---|']
        for ctrl in controls:
            md.append(f"| g / {ctrl} | {cells[ctrl]['median_ratio']:.3f} "
                      f"({cells[ctrl]['ci_lo']:.3f}-{cells[ctrl]['ci_hi']:.3f}) | {ps[ctrl]:.4f} | {h[ctrl]:.4f} |")
        md += ['', f"B@0 drop of g vs R: {blk['h1']['B_drop_pp']:+.1f} pp. "
               f"H1 step criterion (all four controls) without the B clause: "
               f"{'PASS' if blk['h1']['steps_pass'] else ('FAIL (not tested as pre-registered: only ' + ', '.join(controls) + ' measured)' if len(controls) < 4 else 'FAIL')}. "
               f"H1 as pre-registered (with the B clause): {'PASS' if blk['h1']['pass'] else 'FAIL'}.", '']
    if data.get('H_tp') and data.get('g'):
        ss = sorted(set(data['H_tp']) & set(data['g']))
        r = bootstrap_median_ratio([data['g'][i]['steps_to_target'] for i in ss],
                                   [data['H_tp'][i]['steps_to_target'] for i in ss])
        blk['h_vs_g'] = {'ratio': r, 'p': signflip([data['g'][i]['steps_to_target'] for i in ss],
                                                   [data['H_tp'][i]['steps_to_target'] for i in ss])}
        md += [f"Transplanting the donor model H itself (same per-tensor norms, same lambda, same batches): "
               f"median {rows['H_tp']['median']:.0f} steps vs {rows['g']['median']:.0f} for the ghost; "
               f"g/H_tp median ratio {r['median_ratio']:.3f} ({r['ci_lo']:.3f}-{r['ci_hi']:.3f}), "
               f"p = {blk['h_vs_g']['p']:.4f}.", '']
    report['blocks'][block] = blk
json.dump(report, open(f'{OUT}/confirm.json', 'w'), indent=1)
open(f'{OUT}/confirm.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))

# figure: outcome per condition for both blocks (only conditions that exist in a block are drawn)
PREFIX = {'401-410': 'v2c', '411-415': 'v2f'}
fig, ax = plt.subplots(figsize=(7.4, 3.4))
show = ['R', 'noise', 'gX', 'gnull', 'H_tp', 'gA0.5', 'gA0.75', 'g']
for k, (block, pres) in enumerate(BLOCKS.items()):
    for i, c in enumerate(show):
        fp = [f'{ROOT}/{p}_re_{c}/relearn_log.json' for p in pres]
        v = [load_json(f)['steps_to_target'] for f in fp if os.path.exists(f)]
        if not v:
            continue
        x = i + (k - 0.5) * 0.34
        ax.scatter(np.full(len(v), x) + np.random.default_rng(i + k).normal(0, 0.03, len(v)), v,
                   s=9, alpha=0.55, color=['tab:blue', 'tab:orange'][k], label=block if i == 0 else None)
        ax.plot([x - 0.14, x + 0.14], [np.median(v)] * 2, color='k', lw=1.4)
ax.set_xticks(range(len(show)))
ax.set_xticklabels(show, fontsize=8, rotation=20)
ax.set_ylabel('steps to relearn A (90% exact)')
ax.set_title('Fresh seeds only: one dot per seed, bar = median (blue 401-410, orange 411-415)', fontsize=7.5)
ax.set_xlim(-0.6, len(show) - 0.4)
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(f'{OUT}/confirm_seeds.png', dpi=170)