# Pre-registration — Ghost Transplant v2 (shared W0)

**Frozen before any test-seed run.** v1 (tag `v1-final`) is complete and unchanged. This file
registers the v2 design, the hypotheses and the decision rules before seeds 301-310 are run.

## Design change from v1

v1 gave every model its own random initialisation. Networks from different initialisations share
no weight coordinates, so `H - N` was dominated by the initialisation difference and the
recipient lived in a different basin. v2 has one recorded checkpoint **W0** per seed
(`kind: w0`, random init at a recorded seed, weight hash in `w0.json`), and every model in the
seed branches from it:

| model | history | data |
|---|---|---|
| H | A then B | phase-1 seed and batch order p1 |
| N | C then B | same p1, same B stream as H |
| P | X then B | same p1, same B stream as H |
| Q | C then B | independent data and order |
| R | C then B | independent data and order (never N) |

A = running sum, B = add 3, C = sort, X = add 7, D = shift. Model and training are unchanged
from v1 (2-layer transformer, 403,584 parameters, 600 + 600 steps, AdamW 1e-3, batch 64, fresh
optimizer per phase).

## Positive control (already run, seeds 201-202, before this pre-registration)

H0 = W0 + A only, N0 = W0 + C only, R0 = W0 + C (different data). Transplant `H0 - N0` into R0:
at lambda=1.0, A accuracy at step 0 was 83.8% and 69.3% (R0: 0.0%), and relearning took 5 steps
against 260 and 500+ for R0; a norm-matched noise control at the same lambda left A@0 at 0.0%
and took 150-280 steps. At lambda=0.5 the transplant gave 0.0% A@0 and 40-45 steps, at 1.5 it
overshot (2-7% A@0). The pipeline can therefore show a transplant when the skill is present.

## Forgetting dose (already run, seeds 201-202, before this pre-registration)

H_d = A then B for d steps; N_d = C then B for d steps; transplant at lambda=1.0 (norm-matched
noise control). This is the destructive regime and is reported as a regime curve, not as a test:
at lambda=1.0 the transplant and the noise control both damage B (B@0 4-8% for the ghost,
37% for noise), so every speedup there is confounded by B destruction. The B-preserving curve at
lambda=0.1 is reported alongside.

## Hypotheses (identical thresholds to v1)

- **H0 (precondition).** H relearns A in at least 20% fewer median steps than N; paired
  bootstrap 95% CI of the median ratio excludes 1.0; the A-accuracy gap after B <= 5 pp.
- **H1 (transplant).** R + lambda*g needs at least 20% fewer median steps than **each** of
  R, noise, g_X and g_null; the paired bootstrap 95% CI of the median ratio excludes 1.0 for
  each; B accuracy at step 0 drops by no more than 5 pp relative to R.
- **H2 (step-0 skill).** R + lambda*g beats every control by at least 10 pp of A accuracy at
  step 0, with the CI of the mean difference excluding zero.
- **H3 (distant recipient).** Only if H1 passes: the effect holds for a recipient that learned
  D then B instead of C then B.
- **H4 (dose).** The transplant benefit falls as the forgetting dose rises. Evaluated on the
  dose curve (seeds 201-202, exploratory) and, if H1 passes, confirmed on fresh seeds.

## Conditions

R, R+lambda*g (g = H - N), R+lambda*noise (Gaussian, per-tensor norm match), R+lambda*g_X
(g_X = P - N, norm-matched to g), R+lambda*g_null (g_null = N - Q, norm-matched to g), H, N.
Every control is norm-matched per tensor to g and verified on the saved `weights_init.pt`
(relative error < 1e-4). Negative terms have their per-tensor norms rescaled to g before adding.

## Lambda selection

Development seeds **211, 212, 213** (never used in v1 or in the test block). Grid
{0.25, 0.5, 1.0, 1.5} for all four perturbation conditions, equal budget. Selection rule:
among lambdas whose B step-0 accuracy is within 5 pp of R, pick the one with the fewest censored
runs, then the fewest median relearning steps, then the smallest lambda. The selected values are
written to `results/lambda_selection_v2.json` before any test run.

## Test seeds and decisions

Selected on the dev seeds (before any test run): **g 1.0, noise 0.5, g_X 0.25, g_null 0.25**
(dev medians 155 / 210 / 295 / 275 steps; every selected lambda has a B step-0 drop of 0.0 pp,
while at lambda=1.0 noise drops B by 63 pp, g_X by 97.8 pp and g_null by 99.9 pp).

Because the per-condition selection gives the ghost a larger lambda than its controls, the
matched-lambda comparison at lambda=0.25 (all four perturbations, same seeds) is declared here as
a sensitivity analysis and will be reported next to the selected-lambda result. Neither replaces
the other: H1 is decided on the selected-lambda rule above.

Ten fresh seeds **301-310**, each with its own W0, donors and recipient. Statistics: paired
bootstrap over the ten seeds (10,000 resamples) of the median ratio and the mean difference,
computed by `scripts/analyse_main.py`; decision rules evaluated by the same script. Censored
runs count as 500 steps and are reported.

## Comparison arm

The same manifest is re-run with independent initialisations (v1 behaviour, no W0), ten seeds,
to measure what sharing W0 buys. This arm is descriptive; it is not used to decide H1.

## Ladder (only if H1 fails)

Any method tried after the plain result is **exploratory**. A method is frozen (code, lambda,
mask) and confirmed on a fresh block of ten seeds (401-410) against controls that have been
cleaned, averaged and sparsified exactly like the ghost, with a stated multiple-comparison
correction (Holm over the number of variants tried for the winner).

## What was not changed

Task set, model, step counts, optimiser, evaluation protocol, bootstrap procedure and thresholds
are unchanged from v1. No threshold, metric or task will be changed after seeing test results.
