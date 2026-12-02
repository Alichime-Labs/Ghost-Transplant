"""Ladder results: every variant tried in v2, with matched controls and paired bootstrap.

Run ids are matched with a regular expression rather than a glob: CPython 3.13 compiles the
mid-pattern star in fnmatch/glob to an atomic group, so 'v2_s30*_re_*' silently skips the
three-digit seed 310 while matching seeds 301-309. That bug cost one debugging round; the
loader below enumerates the directory instead.
"""
import json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ghost.analysis import load_json

ROOT = 'results/runs'
OUT = 'results/ladder'
os.makedirs(OUT, exist_ok=True)


def load(pattern, cond_of):
    out = {}
    rx = re.compile(pattern)
    for rid in sorted(os.listdir(ROOT)):
        fp = os.path.join(ROOT, rid, 'relearn_log.json')
        if not rx.fullmatch(rid) or not os.path.exists(fp):
            continue
        seed = int(rid.split('_p')[0].rsplit('_s', 1)[1])
        out[(seed, cond_of(rid))] = load_json(fp)
    return out


def step(d, seed, cond):
    x = d.get((seed, cond))
    return None if x is None else float(x['steps_to_target'])


def acc0(d, seed, cond, op):
    x = d.get((seed, cond))
    return None if x is None else x['step0'][op]['exact'] * 100


def ratio_ci(a, b, rng, n=10000):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    boot = np.median(a[idx], 1) / np.median(b[idx], 1)
    return (float(np.median(a) / np.median(b)),
            float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))


rng = np.random.default_rng(0)
main = load(r'v2_s3\d\d_p0_re_(?!.*_m0\.25).*',
            lambda r: r.split('_re_')[1])
main = {k: v for k, v in main.items()
        if not re.search(r'_(m0\.25|proj2?|projall|bgate2?|bgateall|K3)$', k[1])}
matched = load(r'v2_s3\d\d_p0_re_.*_m0\.25',
               lambda r: r.split('_re_')[1].split('_m0.25')[0])
proj = load(r'v2_s3\d\d_p0_re_.*_proj\d?',
            lambda r: r.split('_re_')[1].rsplit('_proj', 1)[0].removesuffix('2').removesuffix('all'))
proj2 = load(r'v2_s3\d\d_p0_re_.*_proj2',
             lambda r: r.split('_re_')[1].rsplit('_proj2', 1)[0])
projall = load(r'v2_s3\d\d_p0_re_.*_projall',
               lambda r: r.split('_re_')[1].rsplit('_projall', 1)[0])
bgate = load(r'v2_s3\d\d_p0_re_.*_gated',
             lambda r: r.split('_re_')[1].rsplit('_gated', 1)[0])
bgateall = load(r'v2_s3\d\d_p0_re_.*_gatedall',
                lambda r: r.split('_re_')[1].rsplit('_gatedall', 1)[0])
lsel = load(r'v2_s3\d\d_p0_re_.*_lsel',
            lambda r: r.split('_re_')[1].rsplit('_lsel', 1)[0])
seeds = sorted({k[0] for k in main})
ladder_seeds = sorted({k[0] for k in lsel})
assert len(seeds) == 10 and len(ladder_seeds) == 10, (seeds, ladder_seeds)
# the ladder run ids are '<seed>-suffixed'; the confirmation block (v2c_, seeds 401-410) uses a
# different prefix and is analysed by analyse_confirm.py so it can never leak into this table.


def compare(name, d, cond, ctrl_map, label_R='R'):
    # baseline is R from the plain table; the control table is whichever table the variant
    # lives in, falling back to the plain table when that table has no entry for the control
    ss = [s for s in seeds
          if step(d, s, cond) is not None and step(main, s, 'R') is not None]
    if not ss:
        return None
    a = [step(d, s, cond) for s in ss]
    row = {'name': name, 'n': len(ss), 'median': float(np.median(a)), 'cells': {},
           'seeds': ss}
    for ctrl, cname in ctrl_map.items():
        if cname == cond:
            continue
        b = [step(d, s, cname) if step(d, s, cname) is not None else step(main, s, cname)
             for s in ss]
        if any(v is None for v in b):
            continue
        b = [500.0 if v is None else v for v in b]
        row['cells'][ctrl] = ratio_ci(a, b, rng)
    a0 = [acc0(d, s, cond, 'runsum') for s in ss]
    b0 = [acc0(main, s, 'R', 'add3') for s in ss]
    row['A0'] = float(np.mean([v for v in a0 if v is not None]))
    row['Bdrop'] = float(np.mean([(x or 0) - (y or 0) for x, y in zip(
        [acc0(d, s, cond, 'add3') for s in ss], b0)]))
    return row


std_ctrl = {'R': 'R', 'noise': 'noise', 'gX': 'gX', 'gnull': 'gnull'}
variants = []
for name, d, cond, ctrl in [
    ('g at the preregistered lambda', lsel, 'g', std_ctrl),
    ('noise at the preregistered lambda', lsel, 'noise', std_ctrl),
    ('gX at the preregistered lambda', lsel, 'gX', std_ctrl),
    ('gnull at the preregistered lambda', lsel, 'gnull', std_ctrl),
    ('g at the v1-inherited lambda 0.1', main, 'g', std_ctrl),
    ('noise at the v1-inherited lambda 0.2', main, 'noise', std_ctrl),
    ('gX at the v1-inherited lambda 0.1', main, 'gX', std_ctrl),
    ('gnull at the v1-inherited lambda 0.35', main, 'gnull', std_ctrl),
    ('R (no transplant)', main, 'R', std_ctrl),
    ('g at matched lambda 0.25', matched, 'g', {k: v for k, v in std_ctrl.items() if k != 'g'}),
    ('noise at matched lambda 0.25', matched, 'noise', {k: v for k, v in std_ctrl.items() if k != 'noise'}),
    ('gX at matched lambda 0.25', matched, 'gX', {k: v for k, v in std_ctrl.items() if k != 'gX'}),
    ('gnull at matched lambda 0.25', matched, 'gnull', {k: v for k, v in std_ctrl.items() if k != 'gnull'}),
    ('g proj (remove gnull direction)', proj, 'g', std_ctrl),
    ('noise proj', proj, 'noise', std_ctrl),
    ('gX proj', proj, 'gX', std_ctrl),
    ('g proj (remove gnull+gX)', proj2, 'g', std_ctrl),
    ('noise proj (gnull+gX)', proj2, 'noise', std_ctrl),
    ('g proj (gnull+gX+g)', projall, 'g', std_ctrl),
    ('noise proj (gnull+gX+g)', projall, 'noise', std_ctrl),
    ('g gated on B direction', bgate, 'g', std_ctrl),
    ('noise gated on B direction', bgate, 'noise', std_ctrl),
    ('gX gated on B direction', bgate, 'gX', std_ctrl),
    ('gnull gated on B direction', bgate, 'gnull', std_ctrl),
    ('g gated on its own B direction', bgateall, 'g', std_ctrl),
    ('noise gated on g direction', bgateall, 'noise', std_ctrl),
    ('gX gated on its own direction', bgateall, 'gX', std_ctrl),
    ('gnull gated on its own direction', bgateall, 'gnull', std_ctrl),
]:
    r = compare(name, d, cond, ctrl)
    if r is not None:
        variants.append(r)

lines = ['# Ladder results (v2, seeds 301-310)', '',
         'Each row compares the variant with the controls on the same seeds (paired bootstrap,',
         '10,000 resamples over seeds). Median ratio < 1 means the variant needs fewer steps to',
         'relearn A. Censored runs count as 500 steps. A@0 is running-sum accuracy right after the',
         'transplant; B@0 drop is the add-3 accuracy lost at that moment.', '',
         '| variant | median steps | n | A@0 (pp) | B@0 drop (pp) | vs R | vs noise | vs gX | vs gnull |',
         '|---|---|---|---|---|---|---|---|---|']
for r in variants:
    c = r['cells']
    fmt = lambda k: (f"{c[k][0]:.2f} ({c[k][1]:.2f}-{c[k][2]:.2f})" if k in c else '-')
    lines.append(f"| {r['name']} | {r['median']:.0f} | {r['n']} | {r['A0']:.1f} | "
                 f"{r['Bdrop']:+.1f} | {fmt('R')} | {fmt('noise')} | {fmt('gX')} | {fmt('gnull')} |")
open(f'{OUT}/ladder.md', 'w').write('\n'.join(lines) + '\n')
json.dump(variants, open(f'{OUT}/ladder.json', 'w'), indent=1)
print('\n'.join(lines))