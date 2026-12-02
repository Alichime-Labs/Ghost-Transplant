# Ghost Transplant

Can the weight trace of a forgotten skill be moved into a model that never learned it?

This repository contains the full experiment, the frozen pre-registration, every run log, and
the analysis that decides the question. The short answer from the pre-registered test: **the
forgetting precondition holds strongly, but the transplanted ghost does not make a
never-taught recipient relearn the forgotten skill faster than norm-matched controls.** A
correct *no* was one of the two successful outcomes; the rules were fixed before any test-seed
run and were not changed afterwards.

## Result (10 test seeds, pre-registered rules)

| condition | median steps to 90% on A | mean | B acc at step 0 |
|---|---|---|---|
| R (recipient, no transplant) | 268 | 284.0 | 100.0 |
| R + g (transplant) | 282 | 282.5 | 100.0 |
| R + noise (norm-matched Gaussian) | 280 | 284.0 | 100.0 |
| R + g_X (ghost of a different skill) | 310 | 311.0 | 100.0 |
| R + g_null (ghost between two C-then-B models) | 258 | 259.0 | 100.0 |
| H (donor that learned A then B) | 138 | 141.0 | 100.0 |
| N (donor that learned C then B) | 308 | 323.0 | 100.0 |

- **H0 (precondition) PASSES.** H relearns A in 138 steps vs 308 for N, median paired ratio
  **0.44** (95% CI 0.35-0.54), all 10 seeds in the same direction, no difference in B accuracy.
- **H1 (transplant) FAILS.** g/noise **1.10** (0.82-1.29), g/g_X **0.93** (0.81-0.99, above the
  frozen 0.80 threshold), g/R **1.01** (0.85-1.10), g/g_null **1.17** (0.85-1.47). The
  transplant does not beat every control; two controls are at least as good.
- **H2 (step-0 accuracy) FAILS.** Adding g leaves step-0 accuracy on A at exactly 0.0% for every
  seed: the ghost does not contain a usable skill by itself.
- **H3 (distant recipient) not evaluated**, as pre-registered (only if H1 passes).
- **K variant (declared robustness check).** Averaging the ghost over 3 or 5 donor pairs speeds
  every condition up equally (g 230/220 steps against 250 at K=1, median of seeds 101-103) and
  still leaves the null ghost fastest at K=5 (210 against 220).

Details, tables, plots and the lambda sweep: [RESULTS.md](RESULTS.md). The pre-registration is
[PREREGISTRATION.md](PREREGISTRATION.md); the running record, including failures and corrections,
is [RESEARCH_LOG.md](RESEARCH_LOG.md).

## Setup

CPU only; tested on 4 worker processes, 1 thread each (PyTorch 2.8.0+cpu, Python 3.13).

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt      # torch, numpy, matplotlib, pytest
pytest -q tests                      # 15 tests: task generators, splits, model, transplant math
```

## Reproduction

```bash
# 1. build a manifest (donors, recipient, transplant and controls)
.venv/bin/python scripts/build_manifest.py --config configs/main.json --mode main \
    --seeds 101,102,103,104,105,106,107,108,109,110 --out manifests/main.jsonl
# 2. run it (4 shards, detached; logs in results/main_w*.log, ledger results/ledger.jsonl)
bash scripts/launch.sh manifests/main.jsonl 4 main
# 3. analysis, audit, tables and plots
.venv/bin/python scripts/analyse_main.py --manifest manifests/main.jsonl --out results/analysis_main
.venv/bin/python scripts/audit.py manifests/main.jsonl results/audit.json
.venv/bin/python scripts/make_report.py       # writes RESULTS.md from the logs
```

Lambda was selected on development seeds (21-23) with an equal budget per condition under a
B-preservation guard: `scripts/select_lambda.py` -> `results/lambda_selection.json`. The main
run uses those values and nothing else.

## Design in one paragraph

All models start from independent random initialisations. H learns A (running sum) then
B (add 3) until A is forgotten; N learns C (sort) then B with the same phase-1 data, the same
B data and the same batch order. The ghost is g = H - N. The recipient R learns C then B from
different data, different batch order and a different initialisation (R is never N). We add
lambda*g to R and measure how many steps it takes to relearn A (identical batches across
conditions, 90% exact-sequence accuracy target, 500-step cap, censored runs kept). Controls are
norm-matched to g tensor by tensor: Gaussian noise, g_X = P - N (P learned X = add 7), and
g_null = N - Q (Q learned C then B with independent seeds).

## What the audit verifies (`results/audit.json`)

- no evaluation input was ever trained on (global 5% holdout, checked across all 80 training
  seeds and the test pool);
- every relearning run starts from exactly the intended base weights, except the deliberate
  transplant;
- all conditions see identical relearning batches and identical step budgets;
- each condition's displacement matches g's per-tensor norms to 1e-6;
- no seed appears in two conditions (independence);
- censoring is recorded and does not drive the H1 verdict;
- one headline run (`m_s101_p0_re_g`) was re-run from a clean `git clone` on a fresh results
  directory and reproduced bit-for-bit (same 310 steps, identical learning curve, identical
  final weights hash).

## Limitations

One architecture (403,584 parameters), one synthetic task family, ten seeds, one lambda per
condition. The ghost is a full weight difference, so it also contains optimisation noise and any
other difference between H and N, not an isolated skill direction. Prior-work search was limited;
we do not claim novelty beyond not finding this exact experiment. See the paper draft for the
full discussion.

## Layout

```
ghost/            tasks, model, training, transplant, analysis
scripts/          manifest builder, runner, lambda selection, analysis, audit, reports
configs/          task and training configuration (configs/main.json is the frozen one)
manifests/        run manifests (main.jsonl is the test-seed run)
tests/            unit tests
results/          logs, tables, plots, audit, lambda selection (results/runs/ is not committed)
```