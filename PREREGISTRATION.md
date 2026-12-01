# PREREGISTRATION — Ghost Transplant

Written 2026-12-01, before any test-seed run. Committed to
https://github.com/Alichime-Labs/Ghost-Transplant (commit recorded below).
Any deviation is logged in RESEARCH_LOG.md before the affected run, with a reason.

## 1. Question

Can the weight trace of a *forgotten* skill be moved into a model that never learned it?
Donor pair H (learns A then B) and N (learns C then B), branched from the same random W0;
ghost g = H - N. Recipient R (C then B, different data and batch-order seeds) is not the
donor's own N. Transplant R' = R + lambda*g.

Hypotheses: H0 (precondition: H relearns A faster than N), H1 (R+lambda*g relearns A faster
than R and every control), H2 (R+lambda*g scores above R on A before further training),
H3 (H1 survives a more distant recipient trained D then B).

## 2. Tasks and data (frozen)

| symbol | task | operation on 6 digits |
|---|---|---|
| A | rev | reverse the sequence |
| B | swap | swap adjacent pairs (1,2)(3,4)(5,6) |
| C | sort | ascending sort |
| D | add7 | add 7 mod 10 |
| X | runsum | running sum mod 10 |

Task choice was made in the pilot phase: four (A,B,C) combinations were screened on pilot
seed 0 for learnability, complete forgetting of A and H0 signal. The screening used the data
split described below *before* a defect in it was found and fixed (see RESEARCH_LOG.md);
under the fix, the 3-seed pilot re-verifies the chosen combination before this document is
committed. Screening results are kept in `results/tables/screen_oldsplit.csv`.

Format: `[cmd] d1..d6 [SEP] o1..o6 [EOS]`, causal next-token model, loss on the 7 output
positions. Vocabulary 19 = 10 digits + 7 commands + SEP + EOS. Exact-sequence accuracy =
all 7 greedy tokens correct. Chance exact accuracy is ~1e-7.

Disjoint inputs: a **global** 5% holdout of the 10^6 digit strings (exactly 50,000, selected
by `(i * 2654435761) % 100 < 5`) is never used for training by any seed. Each training pool is
a per-seed permutation of the remaining 950,000 strings, first 60,000 used per phase; dev and
test pools (2,000 each) are drawn from the global holdout with an independent ordering seed.
This is stronger than per-seed splitting: no evaluation input is ever trained on, for any pair
of training and evaluation seeds. Unit test `test_splits_disjoint` checks this across seeds.

Evaluation pools: dev evaluation uses ordering seed 4242 (dev pool), test evaluation uses
4343 (test pool). Curves use 256 examples per evaluation; step-0 and final accuracies use 512.
The H0 forgetting check on the donors is evaluated on the dev pool (512 examples); relearning
and every decision statistic use the test pool.

## 3. Model and training (frozen)

2 causal transformer layers, d=128, 4 heads, 4x MLP, untied output head, learned positions:
403,584 parameters. AdamW lr=1e-3, weight decay 0.01, betas (0.9,0.95), warmup 40 steps,
grad clip 1.0, batch 64, no dropout. Each training phase starts with a **fresh optimizer**
(no Adam state carried across phases or into relearning).

W0 is random (recorded, not pretrained). Phase 1 = 600 steps, phase 2 (B) = 600 steps for
every model. Donors per seed:

- H: A then B; N: C then B (H and N use the same phase-1 data seed, the same B data seed,
  and the same batch-order seed in each phase; they differ in the phase-1 op and init seed).
- P: X then B (same data/batch seeds as H/N) -> control g_X = P - N.
- Q: C then B with different data seeds, different batch-order seeds and init -> g_null = N - Q.
- R: C then B with different data seeds, different batch-order seeds and init (the recipient).

Seeds for seed index s (exactly `seed_params` in `scripts/build_manifest.py`): init seeds
1001+s, 1002+s, 1003+s, 1004+s, 1005+s for H,N,P,Q,R; phase-1 data 1100+s (H,N,P) and
1700+s (P's X phase); B data 1200+s; recipient data 1300+s / 1400+s; Q data 1500+s /
1600+s; batch-order seeds 1900+s (phase 1), 2000+s (B), 2100+s / 2200+s (recipient),
2300+s / 2400+s (Q); relearning data 2600+s and batch order 2700+s. Data seeds select the
permutation of the 10^6 inputs; the train/dev/test slices are disjoint for every seed.

## 4. Conditions (all from the same R per seed)

1. R unchanged.
2. R + lambda*g.
3. R + lambda*noise, Gaussian per tensor, norm-matched to g tensor by tensor.
4. R + lambda*g_X, g_X = (X then B) - (C then B), = P - N, norm-matched to g per tensor.
5. R + lambda*g_null, g_null = N - Q, two C-then-B models with different seeds, norm-matched.
6. H and N themselves (H0 reference).

lambda in {0.25, 0.5, 1, 2, 4}, selected **on development seeds 21, 22, 23** separately for
each of conditions 2-5, with an identical budget (3 seeds x 5 lambdas per condition).
Selection rule, fixed in advance: minimize (#censored runs, median steps to 90%), then the
smaller lambda. No test-seed information enters lambda selection.

Relearning: base weights + lambda*u, then train on A with a fresh optimizer and identical
batch streams for every condition (same data seed 11000+s and batch seed 1500+s), maximum
500 steps, evaluation every 5 steps on 256 held-out examples, target 90% exact accuracy.
Runs that never reach 90% are censored at 500, not dropped.

## 5. Primary and secondary measurements

Primary: steps to reach 90% exact accuracy on A.
Secondary: exact accuracy on A at step 0; exact accuracy on B at step 0 and after relearning;
full relearning curves; token accuracy and loss at every evaluation.

## 6. Decision rules (frozen; never changed after seeing test results)

Test seeds 101-110 (10 independent seeds, each with its own donors and recipient).
Paired bootstrap over seeds: 10,000 resamples, numpy default_rng(0), 95% percentile interval.
Censored runs enter as 500 steps and are reported. Sensitivity analysis excludes seeds where
both sides of a comparison were censored.

H0 passes if median_s(steps_H(s)/steps_N(s)) <= 0.8 AND the bootstrap 95% interval upper
bound < 1.0 AND the mean gap (H exact A after B) - (N exact A after B) <= 5 percentage points
(i.e. A is actually forgotten).

H1 passes if all of: median ratio of steps(g)/steps(noise) <= 0.8 with CI upper < 1.0;
median ratio steps(g)/steps(g_X) <= 0.8 with CI upper < 1.0; median ratio steps(g)/steps(R) < 1.0
with CI upper < 1.0; median ratio steps(g)/steps(g_null) < 1.0 with CI upper < 1.0; and mean B
exact accuracy at step 0 of g minus that of R >= -5 percentage points.
(The stricter requirement CI upper < 0.8 for the noise and g_X comparisons is reported as a
secondary, descriptive statistic, not as the decision rule.)

H2 passes if, for every control in {R, noise, g_X, g_null}, the mean difference in step-0 exact
accuracy on A (g minus control) is >= 10 percentage points AND the bootstrap 95% interval lower
bound > 0.

H3 is evaluated only if H1 passes: repeat H1 with recipients trained D then B (10 test seeds),
same donors, same rules.

## 7. Declared variant

g averaged over K donor pairs, K in {3,5}, with the same averaging applied to g_X and g_null.
Run on test seeds 101-105 only (compute-bound, declared in advance). Because the development
sweep does not cover averaged ghosts, the averaged ghosts reuse the lambda selected for the
corresponding K=1 condition. This is a declared budget shortcut, fixed before any test run.

## 8. Analysis and reporting

All tables and figures are produced by `scripts/analyse_main.py` and `scripts/make_report.py`
from the saved JSON logs in `results/runs/*/`; no number is hand-edited. Negative and null
results are reported with the same detail. Statistics are computed for H0, H1, H2, H3 as above;
additional exploratory analyses are labelled exploratory and cannot change these verdicts.

## 9. Power and projected compute (measured before the test run)

One 1200-step donor trains in 107 s; one 500-step, 5-step-resolution relearning run takes
~30-35 s on 2 concurrent workers (i5-6200U, CPU only). Projected main experiment: 50 donor
models + 70 relearning runs ~= 65 min on 2 workers; dev sweep ~25 min; pilot ~20 min.

## 10. Stopping rule

Stop when the main experiment and the audit are complete and the exploration queue is
exhausted or the session time budget is spent; the applicable condition is stated in the
final report.