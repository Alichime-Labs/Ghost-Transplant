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
