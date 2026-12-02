# Ghost Transplant

Can the weight trace of a forgotten skill be moved into a model that never learned it?

Two experiments live here. **v1** gave every model its own random initialisation and found a clean
negative. **v2** fixes that flaw — one checkpoint W0 per seed, every model branches from it — and
finds something that v1 could not see: the ghost of a forgotten skill is a large, reproducible
relearning accelerator, but it is **not** a transportable skill. It works by pulling the recipient
back into the optimisation basin the donor came from, and it buys that speed by damaging the skill
the recipient already had. The pre-registered hypothesis H1 therefore **fails** — not on the
effect, which is large and replicates on fresh seeds, but on the guard that forbids paying for
speed with the skill the recipient already had.

That negative is the result. The numbers below are produced by the scripts in `scripts/` from the
run logs in `results/`; none are typed in by hand.

## Verdict

| | hypothesis | v1 | v2 |
|---|---|---|---|
| H0 | a model that learned A relearns it faster than one that did not | **PASS** (0.44, 0.35-0.54) | **PASS** (0.42, 0.35-0.60) |
| H1 | R + lambda*g needs >=20% fewer steps than R and every control, without losing B | **FAIL** | **FAIL** on the B clause (steps alone pass: 0.47 vs R, Holm p < 0.01, 10 fresh seeds) |
| H2 | the transplant supplies usable A skill at step 0 | **FAIL** (0.0% everywhere) | **FAIL** (0.0% everywhere, 40 seeds) |
| H3 | H1 holds for a distant recipient (D then B) | not evaluated | not evaluated (H1 failed) |
| H4 | the benefit falls as the forgetting dose rises | — | **partly**: speed stays flat, damage falls with dose |

## v2: what changed and what it found

v1's confound was that H, N and R started from different random weights, so g = H - N contained
"which basin you were initialised in" as well as "what happened while learning A". In v2 every
model for a seed is branched from a single W0 (same init, same phase-1 data order, same B stream
for H and for every recipient). That single change turns the ghost from noise (v1: g/R = 1.01)
into the strongest thing in the experiment (v2: g/R = 0.42).

**Main run, 10 test seeds 301-310, lambda chosen on dev seeds before the test run.**

| condition | median steps to 90% on A | mean | censored | A@0 (pp) | B@0 (pp) |
|---|---|---|---|---|---|
| R (recipient, no transplant) | 282 | 304.0 | 0 | 0.0 | 100.0 |
| H (donor that learned A then B) | 132 | 130.5 | 0 | 0.0 | 100.0 |
| N (donor that learned C then B) | 282 | 290.0 | 0 | 0.0 | 100.0 |
| **R + g (the ghost)** | **120** | **122.0** | 0 | 0.0 | **68.8** |
| R + noise (norm-matched) | 290 | 329.0 | 2 | 0.0 | 99.9 |
| R + g_X (ghost of a different skill) | 260 | 269.0 | 0 | 0.0 | 99.9 |
| R + g_null (ghost between two C-then-B models) | 370 | 369.5 | 1 | 0.0 | 100.0 |

H0 passes: H relearns A in 132 steps against 282 for N, median paired ratio **0.42**
(95% CI 0.35-0.60) — the forgetting is real and it is not just "H saw the task once".

H1 fails, twice over:

- **the step criterion passes** — g needs 120 steps against 282 for R (ratio 0.42, 0.33-0.50),
  and beats every norm-matched control by more than the pre-registered 20%;
- **the B guard fails** — the transplant costs 31 points of add-3 accuracy at step 0. A transplant
  that damages the skill the recipient already knows is not a clean transplant, and the
  pre-registration said so before the test seeds were touched.

**Confirmation on ten untouched seeds (401-410), same pre-registered lambdas.**

| condition | median steps | A@0 (pp) | B@0 (pp) | g/condition (95% CI) | Holm p |
|---|---|---|---|---|---|
| g | 132 | 0.0 | 52.2 | — | — |
| R | 298 | 0.0 | 100.0 | 0.466 (0.375-0.586) | 0.0078 |
| noise | 260 | 0.0 | 100.0 | 0.499 (0.453-0.577) | 0.0078 |
| g_X | 250 | 0.0 | 100.0 | 0.546 (0.429-0.670) | 0.0078 |
| g_null | 268 | 0.0 | 99.5 | 0.527 (0.417-0.636) | 0.0078 |
| H transplanted at the same norm | 225 | 0.0 | 88.0 | 0.622 (0.572-0.801) | 0.0069 |

The effect reproduces on fresh seeds and survives Holm correction over four comparisons. The B
damage reproduces too (-47.8 points). A second, smaller block (411-415) re-tests the same
comparison after the lambda sweep and is reported even though five seeds cannot confirm anything
on their own: g 140, R 255, noise 335, B@0 -21.5 -> same direction, still failing the B clause.

**Lambda is the whole trade-off, and it is smooth.**

| lambda | median steps | vs R | B@0 (pp) | reading |
|---|---|---|---|---|
| 0.5 | 180 | 0.56 | 90.4 | 10% of the kept skill damaged, still 1.6x faster |
| 0.75 | 122 | 0.42 | 64.3 | the pre-registered speed, 36% damaged |
| 1.0 | 132 | 0.47 | 52.2 | speed saturates, damage deepens |
| 1.5 | 208 | 0.71 | 14.7 | over-push: slower *and* destructive |

There is no lambda that gives the full speed-up and keeps B. That is the honest summary of the
transplant: **speed and collateral damage are one dial, not two.**

**Is it the skill, or just the starting point?** Transplanting the donor model H itself into R at
the same per-tensor norms, the same lambda and the same batches gives 225 steps — worse than the
ghost's 132. So g is *not* merely "start nearer to H"; it is a better direction than the whole
donor delta. But transplanting a norm-matched Gaussian of the same size does almost nothing
(260), and g_X (a ghost of a different skill) does little (250), so whatever g carries is specific
to the pair (H, N) that produced it.

**The ladder (exploratory, declared in advance, every variant counted).**

![ladder](results/figures/ladder_forest.png)

| move | what was tried | result |
|---|---|---|
| cleaning | project the ghost away from the B update direction | 120 steps, B still damaged (-31 pp) |
| cleaning | gate the ghost onto the B direction | 120, same damage — the gate is a no-op at lambda 1 |
| cleaning | K-average over donor pairs (K=3, 5) | speeds every condition up equally, no specificity |
| cleaning | top-k sparsification (5/10/25%), TIES | no improvement over the dense ghost |
| extraction | lambda > 1 with a B guard, recipient layer-norm rescale | 1.5 is strictly worse (208 steps, 15% B) |
| extraction | intermediate ghosts, gradient preconditioning | no better than the final ghost |
| regime | forgetting dose 0-600 B steps | speed flat at lambda 1, B damage rises with dose |

The B-gated control is the cleanest negative in the ladder: gating on the B direction makes a
**norm-matched noise vector** fast too (290 -> 185 steps). The gate helps any vector of that
shape, so the speed-up cannot be attributed to what the ghost knows.

**Geometry.** `||g||` (median 19.2) is larger than either donor's distance from W0 (16.9, 15.9),
because the two donors moved in partly opposite directions; cos(g, B update) = **-0.57** and
cos(g_X, B update) = **-0.79**. The ghost points *against* the update that taught B, which is
exactly why it both accelerates A and undoes B.

![geometry](results/figures/geometry.png)

**Forgetting dose.** With lambda = 1 the ghost is fast at every dose (40-190 steps) but destroys
more of B the more the donor had forgotten (B@0 falls from 2 to 48 points of damage as the dose
goes 0 -> 600). At lambda = 0.1 the transplant is harmless and useless (260-340 steps, B intact).
The boundary where the ghost stops being transplantable is therefore not a dose threshold on
speed; it is the dose at which the ghost has enough of the B-undoing component to hurt.

![dose](results/figures/dose_curve.png)

**Fresh-seed arm sweep and the donor comparator.**

![confirm](results/confirm/confirm_seeds.png)

## v1: the earlier, independent-init experiment

| condition | median steps | mean | B acc at step 0 |
|---|---|---|---|
| R | 268 | 284.0 | 100.0 |
| R + g | 282 | 282.5 | 100.0 |
| R + noise | 280 | 284.0 | 100.0 |
| R + g_X | 310 | 311.0 | 100.0 |
| R + g_null | 258 | 259.0 | 100.0 |
| H | 138 | 141.0 | 100.0 |
| N | 308 | 323.0 | 100.0 |

H0 passed (0.44, 0.35-0.54); H1 failed (g/R 1.01, g/noise 1.10, g/g_X 0.93, g/g_null 1.17);
H2 failed (A@0 = 0.0% in every condition). Details in `RESULTS.md`.

## Reproduction

CPU only, 4 worker processes, one thread each (PyTorch 2.8.0+cpu, Python 3.13, ~14 CPU-hours for
v1's 379 runs and ~20 for v2's 500+).

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest -q tests

# v2, main experiment (shared W0 per seed, pre-registered lambdas)
.venv/bin/python scripts/build_manifest.py --config configs/v2.json --mode main \
    --lambda-file results/lambda_selection_v2.json \
    --seeds 301,302,303,304,305,306,307,308,309,310 --out manifests/v2main.jsonl
bash scripts/launch.sh manifests/v2main.jsonl 4 main
.venv/bin/python scripts/analyse_main.py --manifest manifests/v2main.jsonl \
    --out results/analysis_v2_prereg

# confirmation on untouched seeds 401-410
.venv/bin/python scripts/build_manifest.py --config configs/v2.json --mode main \
    --tag v2c --lambda-file results/lambda_selection_v2.json \
    --seeds 401,402,403,404,405,406,407,408,409,410 --out manifests/v2confirm.jsonl
bash scripts/launch.sh manifests/v2confirm.jsonl 4 confirm
.venv/bin/python scripts/analyse_confirm.py

# ladder, dose, geometry, figures
.venv/bin/python scripts/analyse_ladder.py && .venv/bin/python scripts/analyse_dose.py
.venv/bin/python scripts/analyse_geometry.py && .venv/bin/python scripts/make_figures.py

# audit
.venv/bin/python scripts/audit.py manifests/v2main_prereg.jsonl results/audit_v2.json
.venv/bin/python scripts/audit_v2_extra.py manifests/v2main_prereg.jsonl results/audit_v2_extra.json
bash scripts/audit_clean.sh   # fresh clone, re-runs a headline result, compares weights hashes
```

The two lambda files are deliberate: `results/lambda_selection.json` was selected on dev seeds for
v1 and `results/lambda_selection_v2.json` for v2. An earlier v2 manifest was built with the v1
file by mistake; both arms were run and both are reported (`results/ladder/ladder.md` has the
v1-lambda rows). The pre-registered arm is the headline, and it is the one the confirmation block
re-tests.

## Audit

`results/audit_v2.json`, `results/audit_v2_extra.json`, `results/audit_clean.json`:

- no evaluation string was ever trained on (global 5% holdout, checked over all training seeds);
- every relearning run starts from exactly its intended base weights (bit-for-bit) unless the
  transplant changed them;
- the transplant is exactly `base + lambda * terms`, tensor by tensor, with per-tensor norms
  equal to lambda * ||g|| to 1e-5 (this is what makes the controls comparable);
- all conditions see identical relearning batches, identical step counts and independent seeds;
- censoring is recorded and does not change the H1 direction;
- two headline runs were re-run from a fresh clone into an empty results directory and reproduced
  bit-for-bit: identical steps, identical curve, identical SHA-256 of every weight tensor
  (`results/audit_clean.json`).

That bit-exactness is conditional and the conditions are part of the result. A re-run with a
different torch build (2.15.0+cpu instead of 2.8.0+cpu) or with four intra-op threads instead of
one moved a 270-step relearn to 355 steps. torch reductions sum in thread order, so the thread
count is part of the environment; the audit script pins it to one. The negative runs are recorded
alongside the positive one in `results/audit_clean.json` and in `RESEARCH_LOG.md`.

Two audits are deliberately failing-and-fixed rather than silently passing: the v1 audit script
hard-coded `results/runs` (so a clean-clone run would have audited the original files) and the
confirmation manifest was first built without W0 specs (so the runner deadlocked). Both are in
`RESEARCH_LOG.md` with the exact commands.

## Limitations

One architecture (403,584 params), one synthetic task family, one learned order of phases, lambda
chosen on dev seeds per condition. The "ghost" is a full weight difference, so it carries
optimisation noise and the donor's basin as well as any skill-specific direction; the H_tp
comparator bounds that but does not decompose it. The dose scan uses two seeds per dose. The
second confirmation block has five seeds and therefore cannot confirm anything by itself — it is
reported because it was run, not because it settles a question.

## Layout

```
ghost/       tasks, model, training, transplant, analysis
scripts/     manifest builders, runner, analysis, audit, figures
configs/     task and training configuration (v2.json is the frozen one)
manifests/   run manifests (v2main.jsonl, v2confirm.jsonl are the headline runs)
tests/       unit tests
results/     logs, tables, plots, audits (results/runs/ is gitignored)
paper/       the paper (built locally, not committed)
```

## Prior work

We looked for this exact experiment and did not find it; that is not a novelty claim. The closest
work is Ilharco et al. 2022 on task arithmetic (forgetting is a direction that can be added or
removed), Frankle et al. 2020 on linear mode connectivity (shared init makes weight differences
meaningful — which is precisely the v2 fix), and Ainsworth et al. 2022 on linear mode
connectivity across hyperparameters. The v2 finding that the ghost's effect is largely a basin
pull, and that its speed and its damage are one dial, is consistent with that literature rather
than contradicting it.