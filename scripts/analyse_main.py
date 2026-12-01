"""Main analysis: tables, decision statistics, and plots from saved logs only."""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost.analysis import load_json, bootstrap_median_ratio, bootstrap_mean_diff

p = argparse.ArgumentParser()
p.add_argument('--manifest', default='manifests/main.jsonl')
p.add_argument('--root', default='results/runs')
p.add_argument('--out', default='results/analysis_main')
p.add_argument('--label', default='main')
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
os.makedirs(f'{args.out}/plots', exist_ok=True)
os.makedirs(f'{args.out}/tables', exist_ok=True)

specs = [json.loads(l) for l in open(args.manifest) if l.strip()]
re_specs = [s for s in specs if s['kind'] == 'relearn']
tr_specs = [s for s in specs if s['kind'] == 'train']

logs, missing = {}, []
for sp in re_specs:
    fp = os.path.join(args.root, sp['run_id'], 'relearn_log.json')
    if not os.path.exists(fp):
        missing.append(sp['run_id']); continue
    logs[(sp['exp_seed'], sp['condition'])] = load_json(fp)
tlogs = {}
for sp in tr_specs:
    fp = os.path.join(args.root, sp['run_id'], 'train_log.json')
    if os.path.exists(fp):
        tlogs[sp['run_id']] = load_json(fp)
if missing:
    print(f'WARNING {len(missing)} runs missing: {missing[:5]}')
OPS_A = re_specs[0]['op']
OPS_B = [o for o in re_specs[0]['eval_ops'] if o != OPS_A][0]
print('ops', OPS_A, OPS_B)
seeds = sorted({k[0] for k in logs})
conds = ['R', 'H', 'N', 'g', 'noise', 'gX', 'gnull']
print('seeds', seeds)
print('conditions present', sorted({k[1] for k in logs}))

def steps(c, s):
    return logs[(s, c)]['steps_to_target']
def cens(c, s):
    return int(logs[(s, c)]['censored'])
def a0(c, s, op):
    return logs[(s, c)]['step0'][op]['exact'] * 100
def afinal(c, s, op):
    return logs[(s, c)]['final'][op]['exact'] * 100

# ---------- tables ----------
rows = []
for s in seeds:
    for c in conds:
        if (s, c) not in logs:
            continue
        L = logs[(s, c)]
        rows.append({'seed': s, 'condition': c, 'steps': L['steps_to_target'],
                     'censored': L['censored'], 'max_steps': L['max_steps'],
                     'A_step0': L['step0'].get(OPS_A, {}).get('exact', np.nan) * 100,
                     'A_final': L['final'].get(OPS_A, {}).get('exact', np.nan) * 100,
                     'B_step0': L['step0'].get(OPS_B, {}).get('exact', np.nan) * 100,
                     'B_final': L['final'].get(OPS_B, {}).get('exact', np.nan) * 100})
import csv
with open(f'{args.out}/tables/relearn_runs.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

summary = []
hdr = '| cond | median steps | mean steps | reached | censored | A@0 (pp) | B@0 (pp) | A final (pp) | B final (pp) |'
lines = [hdr, '|---|---|---|---|---|---|---|---|---|']
for c in conds:
    cs = [s for s in seeds if (s, c) in logs]
    if not cs:
        continue
    st = np.array([steps(c, s) for s in cs], float)
    A0 = np.array([a0(c, s, OPS_A) for s in cs])
    B0 = np.array([a0(c, s, OPS_B) for s in cs])
    Af = np.array([afinal(c, s, OPS_A) for s in cs])
    Bf = np.array([afinal(c, s, OPS_B) for s in cs])
    ncen = sum(cens(c, s) for s in cs)
    lines.append(f'| {c} | {np.median(st):.0f} | {st.mean():.1f} | {len(cs)-ncen}/{len(cs)} | {ncen} | '
                 f'{A0.mean():.1f} | {B0.mean():.1f} | {Af.mean():.1f} | {Bf.mean():.1f} |')
    summary.append({'condition': c, 'median_steps': float(np.median(st)), 'mean_steps': float(st.mean()),
                    'reached': len(cs) - ncen, 'n': len(cs), 'censored': ncen,
                    'A_step0': float(A0.mean()), 'B_step0': float(B0.mean()),
                    'A_final': float(Af.mean()), 'B_final': float(Bf.mean()),
                    'steps_list': st.tolist()})
print('\n'.join(lines))
open(f'{args.out}/tables/summary.md', 'w').write('\n'.join(lines) + '\n')
json.dump(summary, open(f'{args.out}/tables/summary.json', 'w'), indent=1)

# ---------- decisions ----------
def ratio_stats(c_hi, c_lo):
    common = [s for s in seeds if (s, c_hi) in logs and (s, c_lo) in logs]
    if len(common) < 2:
        return {'median_ratio': None, 'ci_lo': None, 'ci_hi': None, 'frac_better': None,
                'censored_pairs': 0, 'seeds': common}
    a = [steps(c_hi, s) for s in common]
    b = [steps(c_lo, s) for s in common]
    r = bootstrap_median_ratio(a, b)
    r['censored_pairs'] = sum(cens(c_hi, s) + cens(c_lo, s) for s in common)
    r['seeds'] = common
    return r

dec = {'manifest': args.manifest, 'seeds': seeds, 'label': args.label}
# H0
h0 = ratio_stats('H', 'N')
gap = []
for s in seeds:
    if (s, 'H') not in logs or (s, 'N') not in logs:
        continue
    bh = logs[(s, 'H')]['spec']['source']['base']
    bn = logs[(s, 'N')]['spec']['source']['base']
    if bh in tlogs and bn in tlogs:
        gap.append(tlogs[bh]['final'][OPS_A]['exact'] * 100 - tlogs[bn]['final'][OPS_A]['exact'] * 100)
h0['A_gap_pp'] = float(np.mean(gap)) if gap else None
h0['A_gap_pp_per_seed'] = gap
h0['pass'] = bool(h0['median_ratio'] is not None and h0['median_ratio'] <= 0.8 and h0['ci_hi'] < 1.0
                  and (h0['A_gap_pp'] is None or h0['A_gap_pp'] <= 5))
dec['H0'] = h0
# H1
h1 = {}
for c in ['noise', 'gX', 'R', 'gnull']:
    h1[c] = ratio_stats('g', c)
bdrop = [a0('g', s, OPS_B) - a0('R', s, OPS_B) for s in seeds if (s, 'g') in logs and (s, 'R') in logs]
h1['B_drop_pp'] = float(np.mean(bdrop)) if bdrop else None
h1['pass'] = bool(all(h1[c]['median_ratio'] is not None for c in ['noise', 'gX', 'R', 'gnull'])
                  and h1['noise']['median_ratio'] <= 0.8 and h1['noise']['ci_hi'] < 1.0
                  and h1['gX']['median_ratio'] <= 0.8 and h1['gX']['ci_hi'] < 1.0
                  and h1['R']['median_ratio'] < 1.0 and h1['R']['ci_hi'] < 1.0
                  and h1['gnull']['median_ratio'] < 1.0 and h1['gnull']['ci_hi'] < 1.0
                  and (h1['B_drop_pp'] is None or h1['B_drop_pp'] >= -5))
dec['H1'] = h1
# H2
h2 = {}
for c in ['R', 'noise', 'gX', 'gnull']:
    common = [s for s in seeds if (s, 'g') in logs and (s, c) in logs]
    d = [a0('g', s, OPS_A) - a0(c, s, OPS_A) for s in common]
    st = bootstrap_mean_diff(d, [0.0] * len(d)) if len(d) >= 2 else {'ci_lo': None, 'ci_hi': None}
    st['mean_diff_pp'] = float(np.mean(d)) if d else None
    st['pass_component'] = bool(st['mean_diff_pp'] is not None and st['mean_diff_pp'] >= 10 and st['ci_lo'] > 0)
    h2[c] = st
h2['pass'] = all(h2[c]['pass_component'] for c in ['R', 'noise', 'gX', 'gnull'])
dec['H2'] = h2
dec['H3'] = {'evaluated': False, 'reason': 'evaluated only if H1 passes' if not h1['pass'] else 'pending'}
json.dump(dec, open(f'{args.out}/decisions.json', 'w'), indent=1)

print('\nH0:', {k: h0[k] for k in ['median_ratio', 'ci_lo', 'ci_hi', 'frac_better', 'A_gap_pp', 'pass']})
for c in ['noise', 'gX', 'R', 'gnull']:
    print(f"H1 vs {c}:", {k: h1[c][k] for k in ['median_ratio', 'ci_lo', 'ci_hi', 'frac_better']})
print('H1 B drop pp:', h1['B_drop_pp'], 'pass:', h1['pass'])
for c in ['R', 'noise', 'gX', 'gnull']:
    print('H2 vs', c, round(h2[c]['mean_diff_pp'], 1), (round(h2[c]['ci_lo'], 1), round(h2[c]['ci_hi'], 1)), h2[c]['pass_component'])
print('H2 pass:', h2['pass'])

# ---------- plots ----------
def curve(cond):
    cs = [s for s in seeds if (s, cond) in logs]
    if not cs:
        return None, None, None
    maxstep = max(logs[(s, cond)]['max_steps'] for s in cs)
    grid = np.arange(10, maxstep + 1, 10)
    mat = []
    for s in cs:
        d = {r['step']: r['exact'] * 100 for r in logs[(s, cond)]['curve']}
        mat.append([d.get(g, np.nan) for g in grid])
    mat = np.array(mat, float)
    return grid, np.nanmean(mat, 0), np.nanstd(mat, 0) / np.sqrt(len(cs))

plt.figure(figsize=(7, 4.2))
colors = {'R': 'gray', 'g': 'C3', 'noise': 'C0', 'gX': 'C2', 'gnull': 'C1'}
for c in ['R', 'g', 'noise', 'gX', 'gnull']:
    g, m, se = curve(c)
    if g is None:
        continue
    plt.plot(g, m, label=c, color=colors[c])
    plt.fill_between(g, m - se, m + se, color=colors[c], alpha=0.15)
plt.axhline(90, ls=':', c='k', lw=0.8)
plt.xlabel('relearning steps on A'); plt.ylabel('exact accuracy on A (%)')
plt.ylim(0, 100); plt.legend(); plt.tight_layout()
plt.savefig(f'{args.out}/plots/relearning_curves.png', dpi=150); plt.close()

plt.figure(figsize=(7, 4))
data = [np.array([steps(c, s) for s in seeds if (s, c) in logs], float) for c in conds if any((s, c) in logs for s in seeds)]
labels = [c for c in conds if any((s, c) in logs for s in seeds)]
plt.boxplot(data, tick_labels=labels, showfliers=False)
for i, d in enumerate(data):
    plt.scatter(np.full(len(d), i + 1) + np.random.default_rng(i).normal(0, 0.04, len(d)), d, s=12, c='k', alpha=0.6)
plt.ylabel('steps to 90% exact on A (400 = censored)'); plt.tight_layout()
plt.savefig(f'{args.out}/plots/steps_distribution.png', dpi=150); plt.close()

plt.figure(figsize=(6, 4))
vals, errs, labs = [], [], []
for c in ['R', 'noise', 'gX', 'gnull', 'g']:
    cs = [s for s in seeds if (s, c) in logs]
    if not cs:
        continue
    v = np.array([a0(c, s, OPS_A) for s in cs])
    vals.append(v.mean()); errs.append(1.96 * v.std(ddof=1) / np.sqrt(len(v))); labs.append(c)
plt.bar(labs, vals, yerr=errs, capsize=4)
plt.ylabel('exact accuracy on A at step 0 (%)'); plt.tight_layout()
plt.savefig(f'{args.out}/plots/step0_accuracy.png', dpi=150); plt.close()
print('wrote', args.out)