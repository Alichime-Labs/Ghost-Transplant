# RESEARCH LOG — Ghost Transplant

All times are local. Hardware: Intel i5-6200U (2 cores / 4 threads), 8 GB RAM, MX Linux,
CPU-only. Repository: https://github.com/Alichime-Labs/Ghost-Transplant (pushed at each milestone).

## 2026-12-01 — Session start: environment and plan

### Environment

- Python 3.13.5, no system torch. Created `repo/.venv` and installed `torch==2.8.0+cpu`
  (~180 MB download from download.pytorch.org, CPU-only wheel) plus numpy/matplotlib/pytest.
  This was necessary framework installation, not a dataset download.
- `nproc` = 4 logical (2 physical). `torch.set_num_threads` set per worker (2 by default).
- Repo cloned from origin `main` at commit 4f8f18d (README + Apache-2.0 LICENSE only);
  no prior experiment code to preserve.

### Plan (order of work, per mission)

1. Code + unit tests + identity sanity check `N + 1*(H - N) = H`  [done: 15 tests pass,
   identity max abs error 7.45e-09 on trained smoke models].
2. Timing run: measured 600 optimizer steps (batch 64, 2x128x4, L=6) = 46-49 s with one
   worker on one thread while a second worker ran concurrently; 44 ms/step single process
   with 2 threads. Projection for the full sweep is updated after the pilot.
3. Pilot: screen (A,B,C) combos for learnability, forgetting, and H0.
4. Preregistration commit (thresholds frozen).
5. Main experiment on 10 fresh test seeds.
6. Audit.
7. Exploration.
8. Report/paper.

### Design fixed before pilot

- Tasks over 6 digit tokens; format `[cmd] d1..d6 [SEP] o1..o6 [EOS]`, causal LM,
  loss on the 7 output positions. Exact-sequence accuracy = all 7 greedy tokens correct.
- Model 2 layers, d=128, 4 heads, untied head, 403,584 parameters (<1M).
- Every model: 600 steps on phase-1 task, then 600 steps on B, AdamW lr=1e-3, wd=0.01,
  warmup 40, batch 64. Fresh optimizer for every phase (no Adam-state carry-over).
- Donors H (A then B), N (C then B) share phase data seeds and batch-order seeds; they
  differ only in the phase-1 operation and the init seed.
- Recipient R: C then B with different data seeds and batch-order seeds (different init).
- Relearning: fresh optimizer, identical batches for every condition (fixed data/batch seeds),
  evaluate every 10 steps on a fixed held-out split, censored at 400 steps.
- Disjoint inputs: one fixed permutation of all 10^6 digit strings per data seed, sliced
  train/dev/test; each training phase uses a subset of that permutation. Unit-tested.
- Ops available: rev, sort, shift, add3, add7, swap, runsum.

### Learnability probe (pilot step 0, seed 0, 600 steps, dev split)

Probe script `scripts/probe_ops.py`; both lr=1e-3 and lr=3e-4, two concurrent workers.
All 7 operations reach 100% exact-sequence accuracy (sort 98.6% at 1e-3, 98.0% at 3e-4);
final losses 0.000-0.007. Wall time 45.5-48.9 s per 600-step run.
Raw: `results/probe/ops_lr1e3.log`, `results/probe/ops_lr3e4.log`.
Decision: lr=1e-3 for everything (equal or faster than 3e-4 and equally accurate).

### Screening run (in flight)

Screened 4 (A,B,C) combos on pilot seed 0, H and N only, relearn H/N for H0 signal:

| id | A | B | C | X |
|----|---|---|---|---|
| c1 | rev | add3 | sort | runsum |
| c2 | rev | swap | sort | runsum |
| c3 | rev | sort | add3 | runsum |
| c4 | sort | add3 | rev | runsum |

Manifests `manifests/screen_*.jsonl`; logs `results/screen_w{0,1}.log`; ledger
`results/ledger_screen.jsonl`. Results appended below when complete.

### Screening results (pilot seed 0; H and N relearn A on the dev split)

| combo | A | B | C | A after H(B) | A after N(B) | gap pp | B acc H / N | H steps | N steps | H/N |
|---|---|---|---|---|---|---|---|---|---|---|
| c1 | rev | add3 | sort | 0.0 | 0.0 | +0.0 | 100.0 / 100.0 | 120 | 110 | 1.09 |
| c2 | rev | swap | sort | 0.8 | 0.8 | +0.0 | 100.0 / 100.0 | 60 | 240 | 0.25 |
| c3 | rev | sort | add3 | 0.4 | 0.4 | +0.0 | 97.7 / 98.4 | 50 | 40 | 1.25 |
| c4 | sort | add3 | rev | 0.0 | 0.0 | +0.0 | 100.0 / 100.0 | 140 | 310 | 0.45 |

Every combo forgets A completely (H and N within 0.8 pp of each other, both at chance).
H0 (H relearns A faster than N) appears with B=swap (c2, 4x fewer steps) and with A=sort
(c4, 2.2x). c1 and c3 are negative. Chosen: **A=rev, B=swap, C=sort, X=runsum, D=add7**
(c2). This is a pilot-seed result only; the 3-seed pilot below checks it does not hinge on
seed 0. Raw: `results/tables/screen.csv`, `results/screen_w{0,1}.log`.

### Timing correction (important for the whole sweep)

After the screening I benchmarked worker/thread layouts (`scripts/bench_workers.py`,
100 steps per process, all processes started together):

| layout | wall s | aggregate steps/s |
|---|---|---|
| 1 proc x 1 thread | 9.3 | 10.7 |
| 2 procs x 1 thread | 12.0 | 16.6 |
| 3 procs x 1 thread | 15.5 | 19.4 |
| 4 procs x 1 thread | 20.1 | 19.9 |
| 5 procs x 1 thread | 24.1 | 20.7 |

Multi-threaded workers oversubscribe the 2 physical cores and lose throughput. Final layout:
4 worker processes, 1 torch thread each, `OMP_NUM_THREADS=1` (`scripts/launch.sh`). Aggregate
~20 steps/s, i.e. a 1200-step donor takes ~60 s and a 500-step relearning run with evaluations
~30-40 s.

### Remote push blocked (first attempt)

`git push origin main` -> `remote: Permission to Alichime-Labs/Ghost-Transplant.git denied to
porkfrnd.` / `fatal: unable to access ... The requested URL returned error: 403`. Read access
is public and the clone works; the configured credential has no write access. Per the mission
I did not look for other credentials. Work continues with local commits; the push is retried
at each milestone.

### Data-leakage correction (before any dev/test run)

Audit of the split code found a real defect: dev/test examples were drawn as slices of the
same per-data-seed permutation as the training pool, so a given evaluation *input string*
could appear in the training pool of a different data seed. Expected overlap: 60k/1M = ~6%
of every evaluation set. That is exactly the kind of test contamination the audit looks for,
and it could inflate step-0 accuracy for the ghost through transplanted memorisation of the
donor's A examples.

Fix: a **global** 5% holdout over all 10^6 digit strings (exactly 50,000 strings, selected by
`(i * 2654435761) % 100 < 5`, which is a permutation of residues modulo 100). Every training
pool is a per-seed permutation of the remaining 95%; dev/test pools are drawn only from the
global holdout with an independent ordering seed. Unit test `test_splits_disjoint` now checks
train-vs-dev/test disjointness **across** seeds, not just within one seed.

Consequence: every model trained before this fix (screening and a pilot that was in flight)
used training pools containing held-out strings, so their weights are invalid under the final
protocol. The checkpoints were deleted and their JSON logs archived to
`results/archive_oldsplit/` (732 KB); `results/tables/screen_oldsplit.csv` keeps the screening
summary. The task choice (A=rev, B=swap, C=sort) was made under the old split; it is re-checked
by the 3-seed pilot under the fixed split before the preregistration is committed. The 6%
contamination applied equally to H and N relearning curves, so the qualitative ordering
(c2 vs c1/c3) is not expected to flip, but this is stated rather than assumed.


### Pilot under the fixed split: c2 (A=rev, B=swap, C=sort) is confounded

Pilot seed 0, 600/600 steps, fixed global holdout. Donor accuracies after training (512
held-out examples):

| model | phase 1 | final A | final B | final C |
|---|---|---|---|---|
| H (rev then swap) | 100.0 | 0.4 | **84.8** | 0.0 |
| N (sort then swap) | 98.6 | 1.0 | **100.0** | 0.0 |
| P (runsum then swap) | 100.0 | 1.0 | 100.0 | 0.0 |
| Q (sort then swap, different seeds) | 90.6 | 1.0 | 100.0 | 0.0 |

A is completely forgotten by H (0.4%, same as N's 1.0%), but **H does not learn B as well as
N** (84.8% vs 100%). Relearning A: H 70 steps, N 95 steps (ratio 0.74, only just inside the
20% band). The B competence asymmetry makes the H0 comparison uninterpretable: H is in a
less B-specialised state, so its faster relearning could be under-forgetting rather than a
latent trace. c2 is rejected under the fixed split (the old-split 4x ratio did not survive
either, which is itself a lesson about the 6% eval contamination). The pilot was stopped
after seed 0 and a second screening was launched with three variants chosen to keep B
equally well learned:

| tag | A | B | C | B steps | rationale |
|---|---|---|---|---|---|
| c4b | sort | add3 | rev | 600 | old-split H0=0.45 with B=100% for both |
| c5 | sort | swap | rev | 600 | keeps B=swap, changes A/C |
| c6 | rev | swap | sort | 900 | more B steps to let H master swap |

Screened on pilot seed 0, H and N only, same relearning protocol.

### Second screening (fixed split, pilot seed 0): c4b chosen

| tag | A | B | C | A@H after B | A@N after B | B acc H / N | H steps | N steps | H/N |
|---|---|---|---|---|---|---|---|---|---|
| c4b | sort | add3 | rev | 0.0 | 0.0 | 100.0 / 100.0 | 170 | 245 | 0.69 |
| c5 | sort | swap | rev | 0.0 | 0.0 | 100.0 / 88.1 | 125 | 160 | 0.78 |
| c6 | rev | swap | sort | 1.0 | 1.0 | 100.0 / 100.0 | 65 | 95 | 0.68 |

c5 shows the swap problem from the other side (now N is degraded: 88.1%), which confirms
that B=swap creates a phase-1-dependent B competence asymmetry. c6 fixes it only by training
B for 900 steps, at the cost of very fast relearning (65 vs 95 steps, i.e. 13 evaluations to
threshold, poor resolution). **c4b wins**: B=add3 is learned perfectly by every phase-1
history, A=sort is forgotten to 0.0%, and the relearning scale (170 vs 245 steps) gives 5-step
resolution with room before the 500-step censor. Chosen final tasks:

**A = sort, B = add3, C = rev, D = add7, X = runsum.**

A 3-seed pilot (seeds 0, 9, 10; seed 0's H/N reused from the screen) now checks H0 and previews
the transplant at lambda=1 before the preregistration commit.

### Final task set and 3-seed pilot (A=runsum, B=add3, C=sort, X=add7, D=shift)

The c4b combination (A=sort, C=rev) was dropped before the preregistration commit: a recipient
seed whose phase 1 was rev reached **1.4%** exact accuracy on add3 after 600 steps (training
loss stuck at 0.33), i.e. the copy-bias trap of a fixed positional permutation. Repeating the
phase with more steps is not guaranteed to escape it. Substituting runsum as the phase-1 task
removes the trap: add3 after runsum or sort is learned to 100.0% in every donor checked (6/6).

Pilot (3 seeds 0, 9, 10; lambda=1; test split; 500-step cap):

| condition | median steps | mean | B acc at step 0 | A acc at step 0 |
|---|---|---|---|---|
| H (runsum then add3) | 165 | 148.3 | 100.0 | 0.0 |
| N (sort then add3) | 295 | 288.3 | 100.0 | 0.0 |
| R (sort then add3, own seeds) | 285 | 341.7 | 100.0 | 0.0 |
| R + g | 130 | 146.7 | 51.3 | 0.0 |
| R + noise | 180 | 231.7 | 3.9 | 0.0 |
| R + g_X | 210 | 221.7 | 81.1 | 0.0 |
| R + g_null | 210 | 203.3 | 65.5 | 0.0 |

H0 on the pilot: median ratio 0.56 (95% CI 0.34-0.65), A-forgetting gap 0.0 pp -> the
precondition holds. At lambda=1 the ghost transplant is faster than R (ratio 0.46), g_X (0.67)
and g_null (0.60), but only 0.71 of the noise control with a CI that includes 1, and it destroys
B (51.3% vs 100%), which fails H1's B guard. The transplant is therefore not yet evidence of a
transferred skill: lambda=1 is the destruction regime. The dev sweep (lambda 0.05-0.7) is the
first test of the B-preserving regime.

### Corrective entry: control norm matching was a no-op for g_X and g_null

The audit check `control_norms_match` failed on the dev manifests, which exposed a real bug:
`cond_sources` passed each control's own difference vector as its normalization reference
(`gX -> gX`, `gnull -> gnull`), so `combine_weights` rescaled each tensor to the norm of a
vector that was already the vector being added: a no-op. The preregistration says g_X and
g_null are norm-matched to **g**, tensor by tensor. Fixed in `scripts/build_manifest.py`
(`gX -> g`, `gnull -> g`), and every affected dev run was deleted and is being re-run.

Affected: all `m_s2*_re_gX_l*` and `m_s2*_re_gnull_l*` dev runs (deleted), and the six
lambda=1 pilot runs `c7_s{0,9,10}_p0_re_{gX,gnull}` (kept only as pilot evidence, to be
re-run; their numbers in the entry above are therefore unmatched-scale and must not be quoted
as norm-matched controls). Unaffected: `g` (reference equals itself by construction), `noise`
(its reference was already g), `R`, H and N.

### Lambda selection on dev seeds (21, 22, 23), 78 runs

B-preservation guard: mean B step-0 accuracy within 5 pp of R. B@0 stayed at 100.0% for every
condition up to lambda=0.35 (drops of 0.0 pp), so the guard only binds at lambda=0.7, where g
loses 14.2 pp, g_X 19.9 pp, g_null 19.4 pp and noise 73.2 pp of B.

| condition | selected lambda | median steps (dev) | per-seed steps |
|---|---|---|---|
| R (no transplant) | - | 290 | [370, 275, 290] |
| g | 0.1 | 260 | [250, 260, 485] |
| noise | 0.2 | 270 | [270, 245, 330] |
| g_X | 0.1 | 280 | [280, 270, 300] |
| g_null | 0.35 | 210 | [210, 210, 225] |

Matched-lambda medians (same lambda for every condition, from the same sweep):

| lambda | g | noise | g_X | g_null |
|---|---|---|---|---|
| 0.05 | 315 | 285 | 315 | 325 |
| 0.1 | 260 | 280 | 280 | 315 |
| 0.2 | 285 | 270 | 305 | 285 |
| 0.35 | 330 | 305 | 375 | 210 |
| 0.7 (B broken) | 140 | 230 | 185 | 195 |

Two observations that matter for the main run. (1) In the B-preserving regime the transplant's
advantage over R is small (260 vs 290, -10%) and not larger than the controls; the control
built from two models that both learned C, g_null, is the fastest condition at its selected
lambda (210, -28% vs R). (2) Relearning speed increases with lambda for *every* perturbation
once B starts to break (lambda=0.7: g 140, gnull 195, gX 185, noise 230, all with B drop
>=14 pp), which is the destruction regime, not evidence of transfer. The main run therefore
uses the selected lambdas above and the preregistered rules decide H1; the matched-lambda
numbers above are reported as context, not as a decision.

### Main run: 10 test seeds (101-110), 120 runs, 68.5 min wall on 4 workers

Lambdas from dev selection: g 0.1, noise 0.2, g_X 0.1, g_null 0.35. All 120 runs completed,
none censored, all B accuracies 100.0% at step 0 (the B guard holds by construction).

| condition | median steps | mean | A@0 | B@0 | A final |
|---|---|---|---|---|---|
| R | 268 | 284.0 | 0.0 | 100.0 | 93.0 |
| R+g | 282 | 282.5 | 0.0 | 100.0 | 91.8 |
| R+noise | 280 | 284.0 | 0.0 | 100.0 | 91.6 |
| R+g_X | 310 | 311.0 | 0.0 | 100.0 | 92.1 |
| R+g_null | 258 | 259.0 | 0.0 | 100.0 | 92.3 |
| H | 138 | 141.0 | 0.0 | 100.0 | 95.1 |
| N | 308 | 323.0 | 0.0 | 100.0 | 91.7 |

Decisions (pre-registered):

- **H0 PASSES**: H/N median ratio 0.44 (95% CI 0.35-0.54), 10/10 seeds in the same direction,
  A-accuracy gap 0.0 pp.
- **H1 FAILS**: g/noise 1.10 (0.82-1.29); g/g_X 0.93 (0.81-0.99) - better than g_X but far above
  the frozen 0.80 threshold and its CI does not exclude 1.0 under the two-sided rule; g/R 1.01
  (0.85-1.10); g/g_null 1.17 (0.85-1.47). The B guard holds (+0.00 pp).
- **H2 FAILS**: step-0 accuracy on A is exactly 0.0% for g and for every control on every seed
  (difference 0.0 pp, CI 0-0).
- **H3 not evaluated**, as pre-registered (it requires H1 to pass).

Interpretation: forgetting is real and history-dependent (H0 is a large, clean effect), but the
ghost does not carry a transferable skill: it is indistinguishable from noise of the same
per-tensor norm, and the control built from two models that both learned C (g_null) is the
fastest condition. The step-0 result rules out the simplest positive mechanism (the transplanted
weights directly implementing A).

### Audit

All checks pass (`results/audit.json`): input isolation across 80 training seeds and the test
pool; identical relearning batches; identical step budgets; exact base-weight identity; per-tensor
norm match of every condition to g within 1.8e-6 relative error; seed independence; censoring
recorded; H1 unchanged when pairs with censored runs are dropped (there are none). Two audit
bugs were found and fixed while writing it: the base-weight check wrongly flagged the deliberate
noise condition, and the norm check initially forgot to divide out lambda (it compared
||lambda*u|| to ||g||, reporting a spurious 0.9 mismatch).

### Reproducibility check

Fresh `git clone` of commit `de958c6` into `/tmp/gt_clean`, donors symlinked read-only, one
headline run re-executed (`m_s101_p0_re_g`) on a fresh results directory: **310 steps, identical
to the original; learning curve identical; `weights_init.pt` and `weights.pt` hashes identical**
(sha256 prefixes cad5e812f280893e and 951e50d5ea5cdf66). The pipeline is deterministic at this
scale on this machine.

### Exploratory variants (2 seeds, 101-102; not pre-registered, no decision weight)

Built from the main donors at lambda=0.1 (the selected g lambda): single-layer and
single-component ghosts, magnitude-pruned ghosts (largest 10% and 25% of entries), and a ghost
with its projection onto g_X and g_null removed. 14 runs, ~7 min.

| variant | median steps (2 seeds) |
|---|---|
| layer-0 attention only | 238 |
| layer-0 MLP only | 265 |
| layer-1 MLP only | 268 |
| layer-1 attention only | 278 |
| largest 10% of entries | 278 |
| largest 25% of entries | 290 |
| orthogonalised against g_X and g_null | 325 |
| reference R | 265 |
| reference g | 272 |
| reference g_X | 318 |
| reference g_null | 272 |
| reference noise | 265 |

Nothing beats the recipient except layer-0 attention (238 vs 265, two seeds, inside the noise
seen across seeds), and removing the component shared with the other ghosts makes the
transplant *slower* (325). No hidden positive signal in these directions. Table:
`results/tables/exploration.md`.

### K variant: donor-averaged ghosts (seeds 101-103, declared before the test)

Averaging the ghost over K donor pairs (K=3, 5) makes every condition somewhat faster than the
same condition at K=1 on the same seeds: g 230/220 vs 250, g_X 245/285 vs 315, g_null 230/210
vs 270 (median steps). Averaging therefore removes donor-specific noise - for all ghosts
equally. It does not create an A-specific advantage: at K=5 the null ghost is still the fastest
(210 vs 220 for g), and at K=3 they tie (230 vs 230). All B step-0 accuracies remain 100.0%.
Table: `results/tables/k_variant.md`.

## v2 (2026-12-02): shared-W0 design

**Why.** v1 gave every model its own random initialisation, so `g = H - N` mixed the A-vs-C
difference with two independent initialisations and their downstream noise, and the recipient
lived in a different basin. v2 branches every model in a seed from one recorded checkpoint W0
(random init, `kind: w0`, weights hash stored in `w0.json`).

**Design.** Per seed: W0; H = A then B; N = C then B (same phase-1 data seed and batch order as
H, same B stream); P = X then B (H's B stream); Q = C then B with independent data and order;
R = C then B with different data and order, same W0. All models now differ only in task
history, data and batch order, never in initialisation. The v1 arm (independent inits) is kept
as a comparison arm built by rewriting the same manifest.

**Order of work.**
1. Positive control: H0 = W0 + A only, N0 = W0 + C only, R0 = W0 + C (different data);
   transplant `H0 - N0` into R0 at lambda 0.5/1.0/1.5, against a norm-matched noise control.
   This must work, or the pipeline is broken.
2. Forgetting dose: H_d = A then B for d steps in {0,25,50,100,200,400,600}; N_d likewise from
   C. Record H_d's A accuracy and relearning speed, and the transplant's relearning speed.
3. Dev lambda sweep on shared W0 (seeds 211-213), then freeze PREREGISTRATION_V2.md.
4. Main shared-W0 run, 10 fresh test seeds 301-310, conditions R, g, noise, gX, gnull, H, N,
   plus the v1 independent-init arm for comparison.
5. Ladder (ghost cleaning, extraction, optimised ghost, regime changes) only if H1 fails; every
   rung is declared before it is run and anything found is exploratory until confirmed on
   fresh seeds.

**Pre-declared seeds.** controls/dose 201-202; development 211-213; confirmation 301-310. None
of these was used in v1 (v1: 0,9,10 pilot; 21-23 dev; 101-110 test).

## v2 results (shared W0)

All numbers in this section are copied from `results/` by the scripts named next to them.

### Positive control (seeds 201-202, `scripts/analyse_poscontrol.py`)

H0 = W0+A, N0 = W0+C, R0 = W0+C (different data). Transplant H0-N0 into R0 at lambda=1.0:
A accuracy at step 0 83.8% and 69.3% (R0: 0.0%), relearning in 5 steps against 260 and 500+
for R0; norm-matched noise at the same lambda: A@0 0.0%, 150-280 steps. At lambda=0.5 the
transplant gave 0.0% A@0 (40-45 steps), at 1.5 it overshot (2-7% A@0). The pipeline recovers a
skill when the skill is in the vector.

### Dev lambda selection (seeds 211-213, `scripts/select_lambda.py`)

Selected: g 1.0, noise 0.5, g_X 0.25, g_null 0.25 (all with 0.0 pp B drop at step 0; at
lambda=1.0 the controls destroy B: noise -63 pp, g_X -97.8 pp, g_null -99.9 pp).

### Main run (seeds 301-310, `scripts/analyse_main.py`)

H0 PASS (H 132 vs N 282 median steps, ratio 0.42, CI 0.35-0.60). H1 FAIL, H2 FAIL:

See `results/analysis_v2/` for the table, decision output and plots; the summary table is
reproduced in README.md.

### Ladder (seeds 301-310, `scripts/analyse_ladder.py`)

See `results/ladder/ladder.md`.

### Dose (seeds 201-202, `scripts/analyse_dose.py`)

See `results/dose/dose.md` and `results/dose/dose_curve.png`.
### Confirmation (seeds 401-410) and block 2 (411-415)

Block 401-410 (10 fresh seeds, pre-registered lambdas): g 132 steps, R 298, noise 260, g_X 250,
g_null 268; ratios 0.466 / 0.499 / 0.546 / 0.527, Holm p = 0.0078 for all four. H_tp 225 vs 132
(0.622, p = 0.0069). B@0 for g drops 47.8 pp -> H1 fails on the guard while the step criterion
passes. Block 411-415 (5 seeds) does not reach significance (p = 0.063) and is reported as
underpowered. `results/confirm/confirm.md` is regenerated by `scripts/analyse_confirm.py`.

### Corrections found late (all in the commit history)

1. The first `manifests/v2confirm.jsonl` was hand-edited and had no `w0` specs, so the runner
   deadlocked with `BLOCKED ... dependencies never ready`. Rebuilt through `build_manifest`,
   then rebuilt again after a `--tag` mistake produced ids with the wrong prefix.
2. `manifests/v2main_prereg.jsonl` was later found to have lost its ten `w0` specs (130 specs
   expected, 120 present). Restored from `manifests/v2main.jsonl`; the runs it describes were
   already complete, so no result changed, but the file had to be fixed before the clean-clone
   audit could use it.
3. The first version of the B-direction gate spec set `bdir` to the ghost's own term list, which
   makes the projection an identity. Those runs (`g_gated`, `v2g_*_sg`) are duplicates of g and
   the analysis now excludes them instead of reporting them as a separate variant.
4. Clean-clone audit: three dependency-walk bugs (W0 sorted last; W0 absent from the subset)
   before it ran. Once running, a re-run with torch 2.15 instead of 2.8, and a re-run with four
   intra-op threads instead of one, both failed to reproduce (355 vs 270 steps). With the pinned
   environment (torch 2.8.0+cpu, one thread) two headline runs reproduce bit-for-bit; see
   `results/audit_clean.json`.

### Final state

`README.md` carries both experiments; `results/audit_clean.json` holds the reproduction; the
paper is in `paper/` (not committed, per the brief).
