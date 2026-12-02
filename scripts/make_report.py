"""Generate RESULTS.md from saved analysis outputs (no hand-edited numbers)."""
import json, os, sys

AN = sys.argv[1] if len(sys.argv) > 1 else 'results/analysis_main'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'RESULTS.md'
dec = json.load(open(f'{AN}/decisions.json'))
summ = json.load(open(f'{AN}/tables/summary.json'))
audit_p = 'results/audit.json'
audit = json.load(open(audit_p)) if os.path.exists(audit_p) else None
lam_p = 'results/lambda_selection.json'
lam = json.load(open(lam_p)) if os.path.exists(lam_p) else None

L = []
def w(s=''):
    L.append(s)

w('# Results — Ghost Transplant')
w()
w(f"Manifest: `{dec['manifest']}`; {len(dec['seeds'])} seeds: {dec['seeds']}.")
w('Every number below is written by `scripts/make_report.py` from `results/runs/*/` logs')
w('and `decisions.json`; nothing is hand-edited.')
w()
w('## Relearning summary')
w()
w('| condition | median steps to 90% | mean | reached | censored | A acc @0 | B acc @0 | A final | B final |')
w('|---|---|---|---|---|---|---|---|---|')
for s in summ:
    w(f"| {s['condition']} | {s['median_steps']:.0f} | {s['mean_steps']:.1f} | {s['reached']}/{s['n']} | "
      f"{s['censored']} | {s['A_step0']:.1f} | {s['B_step0']:.1f} | {s['A_final']:.1f} | {s['B_final']:.1f} |")
w()
w('![relearning curves](results/analysis_main/plots/relearning_curves.png)')
w()
w('![step distribution](results/analysis_main/plots/steps_distribution.png)')
w()
w('![step-0 accuracy](results/analysis_main/plots/step0_accuracy.png)')
w()
w('## Decisions (pre-registered rules)')
w()
h0 = dec['H0']
w('### H0 — does H relearn A faster than N?')
w()
w(f"Median paired ratio H/N = **{h0['median_ratio']:.2f}** (95% CI {h0['ci_lo']:.2f}-{h0['ci_hi']:.2f}), "
  f"fraction of seeds where H is faster = {h0['frac_better']:.2f}, mean A-accuracy gap after B = "
  f"{h0['A_gap_pp']:.2f} pp.")
w()
w(f"**H0 {'PASSES' if h0['pass'] else 'FAILS'}** (rule: ratio <= 0.80, CI upper < 1.0, gap <= 5 pp).")
w()
h1 = dec['H1']
w('### H1 — does R+lambda*g relearn A faster than every control?')
w()
w('| comparison | median ratio (g / control) | 95% CI | fraction of seeds |')
w('|---|---|---|---|')
for c in ['noise', 'gX', 'R', 'gnull']:
    v = h1[c]
    w(f"| g vs {c} | {v['median_ratio']:.2f} | {v['ci_lo']:.2f}-{v['ci_hi']:.2f} | {v['frac_better']:.2f} |")
w()
w(f"B accuracy of g at step 0 minus R: **{h1['B_drop_pp']:+.2f} pp** (rule: >= -5 pp).")
w()
w(f"**H1 {'PASSES' if h1['pass'] else 'FAILS'}** (rules: g/noise <= 0.80 and g/gX <= 0.80 with CI upper < 1.0;"
  ' g/R < 1.0 and g/gnull < 1.0 with CI upper < 1.0; B drop >= -5 pp).')
w()
h2 = dec['H2']
w('### H2 — does g raise step-0 A accuracy by at least 10 pp?')
w()
w('| comparison | mean difference (pp) | 95% CI |')
w('|---|---|---|')
for c in ['R', 'noise', 'gX', 'gnull']:
    v = h2[c]
    w(f"| g - {c} | {v['mean_diff_pp']:+.2f} | {v['ci_lo']:+.2f} to {v['ci_hi']:+.2f} |")
w()
w(f"**H2 {'PASSES' if h2['pass'] else 'FAILS'}** (rule: >= 10 pp vs every control and CI lower bound > 0).")
w()
h3 = dec['H3']
w('### H3 — survives a more distant recipient (D then B)?')
w()
w(f"Evaluated: {h3['evaluated']}. {h3.get('reason', '')}")
w()
if lam:
    w('## Lambda selection on development seeds (equal budget per condition)')
    w()
    w('| condition | selected lambda |')
    w('|---|---|')
    for k, v in lam.items():
        w(f"| {k} | {v['lambda']} |")
    w()
    if os.path.exists('results/tables/lambda_sweep.md'):
        w(open('results/tables/lambda_sweep.md').read())
    w()
if audit:
    w('## Audit')
    w()
    w('| check | result | detail |')
    w('|---|---|---|')
    for k, v in audit.items():
        d = json.dumps(v['detail'])[:220].replace('|', '/')
        w(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} | `{d}` |")
    w()

if os.path.exists('results/tables/exploration.md'):
    w('## Exploratory variants (not pre-registered, no decision weight)')
    w()
    txt = open('results/tables/exploration.md').read().split('\n')
    w('\n'.join(txt[2:]).strip())
    w()
if os.path.exists('results/tables/k_variant.md'):
    w('## Donor-averaged ghosts (K variant, declared before the test)')
    w()
    w('\n'.join(open('results/tables/k_variant.md').read().split('\n')[2:]).strip())
    w()
open(OUT, 'w').write('\n'.join(L) + '\n')

open(OUT, 'w').write('\n'.join(L) + '\n')
print('wrote', OUT, len(L), 'lines')
