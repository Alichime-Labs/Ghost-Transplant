# Results — Ghost Transplant

Manifest: `manifests/main.jsonl`; 10 seeds: [101, 102, 103, 104, 105, 106, 107, 108, 109, 110].
Every number below is written by `scripts/make_report.py` from `results/runs/*/` logs
and `decisions.json`; nothing is hand-edited.

## Relearning summary

| condition | median steps to 90% | mean | reached | censored | A acc @0 | B acc @0 | A final | B final |
|---|---|---|---|---|---|---|---|---|
| R | 268 | 284.0 | 10/10 | 0 | 0.0 | 100.0 | 93.0 | 0.0 |
| H | 138 | 141.0 | 10/10 | 0 | 0.0 | 100.0 | 95.1 | 0.0 |
| N | 308 | 323.0 | 10/10 | 0 | 0.0 | 100.0 | 91.7 | 0.0 |
| g | 282 | 282.5 | 10/10 | 0 | 0.0 | 100.0 | 91.8 | 0.0 |
| noise | 280 | 284.0 | 10/10 | 0 | 0.0 | 100.0 | 91.6 | 0.0 |
| gX | 310 | 311.0 | 10/10 | 0 | 0.0 | 100.0 | 92.1 | 0.0 |
| gnull | 258 | 259.0 | 10/10 | 0 | 0.0 | 100.0 | 92.3 | 0.0 |

![relearning curves](results/analysis_main/plots/relearning_curves.png)

![step distribution](results/analysis_main/plots/steps_distribution.png)

![step-0 accuracy](results/analysis_main/plots/step0_accuracy.png)

## Decisions (pre-registered rules)

### H0 — does H relearn A faster than N?

Median paired ratio H/N = **0.44** (95% CI 0.35-0.54), fraction of seeds where H is faster = 1.00, mean A-accuracy gap after B = 0.00 pp.

**H0 PASSES** (rule: ratio <= 0.80, CI upper < 1.0, gap <= 5 pp).

### H1 — does R+lambda*g relearn A faster than every control?

| comparison | median ratio (g / control) | 95% CI | fraction of seeds |
|---|---|---|---|
| g vs noise | 1.10 | 0.82-1.29 | 0.40 |
| g vs gX | 0.93 | 0.81-0.99 | 0.80 |
| g vs R | 1.01 | 0.85-1.10 | 0.40 |
| g vs gnull | 1.17 | 0.85-1.47 | 0.40 |

B accuracy of g at step 0 minus R: **+0.00 pp** (rule: >= -5 pp).

**H1 FAILS** (rules: g/noise <= 0.80 and g/gX <= 0.80 with CI upper < 1.0; g/R < 1.0 and g/gnull < 1.0 with CI upper < 1.0; B drop >= -5 pp).

### H2 — does g raise step-0 A accuracy by at least 10 pp?

| comparison | mean difference (pp) | 95% CI |
|---|---|---|
| g - R | +0.00 | +0.00 to +0.00 |
| g - noise | +0.00 | +0.00 to +0.00 |
| g - gX | +0.00 | +0.00 to +0.00 |
| g - gnull | +0.00 | +0.00 to +0.00 |

**H2 FAILS** (rule: >= 10 pp vs every control and CI lower bound > 0).

### H3 — survives a more distant recipient (D then B)?

Evaluated: False. evaluated only if H1 passes

## Lambda selection on development seeds (equal budget per condition)

| condition | selected lambda |
|---|---|
| g | 0.1 |
| noise | 0.2 |
| gX | 0.1 |
| gnull | 0.35 |

| condition | lambda | median steps | censored | mean B drop (pp) | B ok | per-seed steps |
|---|---|---|---|---|---|---|
| g | 0.05 | 315 | 0 | +0.0 | yes | [315, 335, 275] |
| g | 0.1 | 260 | 0 | +0.0 | yes | [250, 260, 485] | <-- selected
| g | 0.2 | 285 | 0 | +0.0 | yes | [235, 285, 335] |
| g | 0.35 | 330 | 0 | +0.0 | yes | [290, 335, 330] |
| g | 0.7 | 140 | 0 | -14.2 | no | [210, 125, 140] |
| noise | 0.05 | 285 | 0 | +0.0 | yes | [325, 285, 280] |
| noise | 0.1 | 280 | 0 | +0.0 | yes | [265, 280, 435] |
| noise | 0.2 | 270 | 0 | +0.0 | yes | [270, 245, 330] | <-- selected
| noise | 0.35 | 305 | 0 | -1.0 | yes | [240, 305, 335] |
| noise | 0.7 | 230 | 0 | -73.2 | no | [210, 230, 250] |
| gX | 0.05 | 315 | 0 | +0.0 | yes | [315, 280, 315] |
| gX | 0.1 | 280 | 0 | +0.0 | yes | [280, 270, 300] | <-- selected
| gX | 0.2 | 305 | 0 | +0.0 | yes | [305, 215, 325] |
| gX | 0.35 | 375 | 0 | +0.0 | yes | [255, 375, 380] |
| gX | 0.7 | 185 | 0 | -19.9 | no | [170, 205, 185] |
| gnull | 0.05 | 325 | 0 | +0.0 | yes | [380, 260, 325] |
| gnull | 0.1 | 315 | 0 | +0.0 | yes | [315, 260, 395] |
| gnull | 0.2 | 285 | 0 | +0.0 | yes | [285, 275, 325] |
| gnull | 0.35 | 210 | 0 | +0.0 | yes | [210, 210, 225] | <-- selected
| gnull | 0.7 | 195 | 0 | -19.4 | no | [225, 165, 195] |


## Audit

| check | result | detail |
|---|---|---|
| input_isolation | PASS | `{"train_seeds": 80, "eval_seeds": [4343], "overlapping_pairs": [], "n_bad": 0, "holdout_size": 50000}` |
| identical_relearn_batches | PASS | `{"violations": []}` |
| step_counts_and_seeds | PASS | `{"violations": []}` |
| relearn_base_weights_exact | PASS | `{"mismatched": [], "n": 0}` |
| control_norms_match | PASS | `{"max_rel_mismatch": 1.7956761196390536e-06, "per_seed": {"101": {"g": 1.7660650771969777e-07, "gX": 1.0334384512455597e-06, "gnull": 4.0531366210916313e-07, "noise": 7.295645917964936e-07}, "102": {"g": 7.54262095105229` |
| weight_scale_reported | PASS | `{"mean_ratio_to_R": 0.968333742196165, "per_seed": {"101": {"norm_R": 32.82697296142578, "norm_H": 32.530357360839844, "norm_transplant": 31.77461051940918, "ratio_to_R": 0.9679421418705524}, "102": {"norm_R": 32.5788192` |
| seed_independence | PASS | `{"violations": []}` |
| censoring_recorded | PASS | `{"R": [0, 10], "H": [0, 10], "N": [0, 10], "g": [0, 10], "noise": [0, 10], "gX": [0, 10], "gnull": [0, 10]}` |
| h1_censoring_sensitivity | PASS | `{"noise": {"n_pairs": 10, "dropped_both_censored": 0, "median_ratio": 1.1038538538538538, "bootstrap": {"median_ratio": 1.1038538538538538, "ci_lo": 0.8169014084507042, "ci_hi": 1.2916666666666667, "frac_better": 0.4, "r` |

## Exploratory variants (not pre-registered, no decision weight)

Seeds: [101, 102]. Lambda fixed at the value selected for g on dev seeds (0.1).

| variant | median steps | per-seed | B@0 (mean) | A@0 (mean) | A final (mean) |
|---|---|---|---|---|---|
| l0_attn | 238 | [270, 205] | 100.0 | 0.0 | 90.7 |
| l0_mlp | 265 | [315, 215] | 100.0 | 0.0 | 90.9 |
| l1_mlp | 268 | [320, 215] | 100.0 | 0.0 | 94.1 |
| l1_attn | 278 | [330, 225] | 100.0 | 0.0 | 91.0 |
| top10 | 278 | [305, 250] | 100.0 | 0.0 | 94.4 |
| top25 | 290 | [295, 285] | 100.0 | 0.0 | 93.5 |
| orth | 325 | [420, 230] | 100.0 | 0.0 | 91.6 |
| ref R (same seeds) | 265 | [310, 220] | | | |
| ref g (same seeds) | 272 | [310, 235] | | | |
| ref gX (same seeds) | 318 | [320, 315] | | | |
| ref gnull (same seeds) | 272 | [240, 305] | | | |
| ref noise (same seeds) | 265 | [240, 290] | | | |

## Donor-averaged ghosts (K variant, declared before the test)

g_K averages the ghost over K donor pairs, with the same lambda and recipient as the main
run. The K=1 column is the main-run result on the same seeds, for reference.

| seed | ghost | K | steps | B@0 | K=1 steps |
|---|---|---|---|---|---|
| 101 | g | 3 | 300 | 100.0 | 310 |
| 101 | g | 5 | 310 | 100.0 | 310 |
| 101 | gX | 3 | 385 | 100.0 | 320 |
| 101 | gX | 5 | 285 | 100.0 | 320 |
| 101 | gnull | 3 | 265 | 100.0 | 240 |
| 101 | gnull | 5 | 265 | 100.0 | 240 |
| 102 | g | 3 | 230 | 100.0 | 235 |
| 102 | g | 5 | 205 | 100.0 | 235 |
| 102 | gX | 3 | 220 | 100.0 | 315 |
| 102 | gX | 5 | 230 | 100.0 | 315 |
| 102 | gnull | 3 | 230 | 100.0 | 305 |
| 102 | gnull | 5 | 210 | 100.0 | 305 |
| 103 | g | 3 | 205 | 100.0 | 250 |
| 103 | g | 5 | 220 | 100.0 | 250 |
| 103 | gX | 3 | 245 | 100.0 | 310 |
| 103 | gX | 5 | 360 | 100.0 | 310 |
| 103 | gnull | 3 | 200 | 100.0 | 270 |
| 103 | gnull | 5 | 190 | 100.0 | 270 |

| ghost | K | median steps | median K=1 steps | ratio |
|---|---|---|---|---|
| g | 3 | 230 | 250 | 0.92 |
| g | 5 | 220 | 250 | 0.88 |
| gX | 3 | 245 | 315 | 0.78 |
| gX | 5 | 285 | 315 | 0.90 |
| gnull | 3 | 230 | 270 | 0.85 |
| gnull | 5 | 210 | 270 | 0.78 |

