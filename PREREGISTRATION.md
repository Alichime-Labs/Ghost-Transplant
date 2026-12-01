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
| A | runsum | running sum mod 10 |
| B | add3 | add 3 mod 10 to every digit |
| C | sort | ascending sort |
| D | shift | rotate the sequence left by one position |
| X | add7 | add 7 mod 10 to every digit |

Task choice was made in the pilot phase, on pilot seed 0, with the fixed split. Candidates were
screened for: every model learning its phase-1 task, H and N learning B *equally well*, A
forgotten by both, and an H0 signal. Two rounds were rejected:

- B=swap gave phase-1-dependent B competence (H, rev then swap: 84.8% vs N 100%; with A=sort the
  asymmetry reversed, 100% vs 88.1%), so H0 would be confounded by unequal B learning.
- A=sort / C=rev was rejected because a fixed-position phase-1 task (rev) leaves a copy-bias
  trap: add3 then stalls at a training loss of 0.33 and 1.4% exact accuracy for one recipient
  seed, while after sort or runsum add3 is learned to 100.0% (6/6 observed donor pairs).

The chosen combination gives 100.0% on B for every phase-1 history, a fully learned A (runsum
100.0% in phase 1), complete forgetting (0.0% after B), and H0 = 100 vs 295 steps on pilot seed 0
(pilot at lambda=1: g 130, gX 195, gnull 240, noise 340, R 285). Screening tables:
`results/tables/screen_oldsplit.csv` (first, invalid split), `results/tables/screen2.json`,
and the 3-seed pilot in `results/analysis_pilot`.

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

Seeds for seed index s (exactly `seed_params` in `scripts/build_manifest.py`; data seeds
select permutations of the 950,000 non-holdout strings): init seeds
1001+s, 1002+s, 1003+s, 1004+s, 1005+s for H,N,P,Q,R; phase-1 data 1100+s (H,N,P) and
1700+s (P's X phase); B data 1200+s; recipient data 1300+s / 1400+s; Q data 1500+s /
1600+s; batch-order seeds 1900+s (phase 1), 2000+s (B), 2100+s / 2200+s (recipient),
2300+s / 2400+s (Q); relearning data 2600+s and batch order 2700+s. No holder of a data
seed can reach a dev or test input: the evaluation pools live in the global 5% holdout.

## 4. Conditions (all from the same R per seed)

1. R unchanged.
2. R + lambda*g.
3. R + lambda*noise, Gaussian per tensor, norm-matched to g tensor by tensor.
4. R + lambda*g_X, g_X = (X then B) - (C then B), = P - N, norm-matched to g per tensor.
5. R + lambda*g_null, g_null = N - Q, two C-then-B models with different seeds, norm-matched.
6. H and N themselves (H0 reference).

lambda in {0.05, 0.1, 0.2, 0.35, 0.7}, selected **on development seeds 21, 22, 23** separately
for each of conditions 2-5, with an identical budget (3 seeds x 5 lambdas per condition).
Selection rule, fixed in advance: among lambdas whose B step-0 accuracy is within 5 percentage
points of the untransplanted recipient R (the same guard H1 uses, so the B solution must
survive), minimize (#censored runs, median steps to 90%), then the smaller lambda; if no lambda
qualifies, take the lambda with the smallest B drop and report that H1 fails the B guard.
No test-seed information enters lambda selection.

The grid was chosen from pilot-seed-0 measurements of B accuracy as a function of lambda, made
before any development run: B stays at 100% for lambda <= 0.15 and is destroyed at lambda >= 0.5
(g: 93.8% at 0.25, 80.9% at 0.35, 51.6% at 0.5, 0.4% at 1.0). The grid therefore spans the
B-preserving regime and its breakdown. The earlier pilot at lambda = 1 (g 175 steps, noise 140,
R 295, both transplants at 0% B) is reported as pilot evidence, not as a test result.

Relearning: base weights + lambda*u, then train on A with a fresh optimizer and identical
batch streams for every condition (same data seed 2600+s and batch seed 2700+s), maximum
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
Run on test seeds 101-103 only (compute-bound, declared in advance; three seeds, not ten).
Because the development
sweep does not cover averaged ghosts, the averaged ghosts reuse the lambda selected for the
corresponding K=1 condition. This is a declared budget shortcut, fixed before any test run.

## 8. Analysis and reporting

All tables and figures are produced by `scripts/analyse_main.py` and `scripts/make_report.py`
from the saved JSON logs in `results/runs/*/`; no number is hand-edited. Negative and null
results are reported with the same detail. Statistics are computed for H0, H1, H2, H3 as above;
additional exploratory analyses are labelled exploratory and cannot change these verdicts.

## 9. Power and projected compute (measured before the test run)

Measured on 4 concurrent single-thread workers (i5-6200U, CPU only, 2 physical cores):
one 1200-step donor takes ~180 s, one relearning run ~105 s, aggregate throughput ~20
training steps/s. Projected main experiment: 50 donors + 70 relearnings ~= 70 min; dev sweep
(78 runs) ~= 40 min; 3-seed pilot ~= 20 min; K variant (24 runs) ~= 18 min.

## 10. Stopping rule

Stop when the main experiment and the audit are complete and the exploration queue is
exhausted or the session time budget is spent; the applicable condition is stated in the
final report.