# Ghost-Transplant

Can the weight trace of a *forgotten* skill be moved into a model that never learned it?

This repository is a complete, reproducible, CPU-only experiment on that question: task
generators, a small transformer, donor/recipient training, ghost extraction, norm-matched
controls, pre-registered decision rules, raw logs, tables and figures.

## Question

Two models branch from the same random checkpoint W0:

- **H (haunted)** learns skill A, then skill B until A is forgotten (A accuracy at chance, like N).
- **N (innocent)** learns skill C, then skill B. Same architecture, step counts, optimizer and
  batch-order seeds as H; only the phase-1 task differs.

The ghost is `g = H - N`. A separate recipient `R` (C then B, different data and batch-order
seeds) receives `R' = R + lambda*g`. We ask whether R' relearns A faster than R and than
norm-matched controls: Gaussian noise, a different skill's ghost `g_X = P - N`, and a null
ghost `g_null = N - Q` (two C-then-B models with different seeds).

## Setup

CPU-only (tested on an Intel i5-6200U, 8 GB RAM, MX Linux, Python 3.13).

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
.venv/bin/pip install numpy matplotlib pytest
.venv/bin/python -m pytest -q tests          # 15 unit tests
```

## How to reproduce

```bash
# 1. learnability probes (all 7 operations)
.venv/bin/python scripts/probe_ops.py --lr 1e-3 --out results/probe/ops_lr1e3.json

# 2. pilot / screening (pilot seeds are never reused for reported results)
.venv/bin/python scripts/build_manifest.py --config configs/pilot2.json --mode pilot --seeds 0,9,10 --out manifests/pilot.jsonl
.venv/bin/python scripts/run_manifest.py --manifest manifests/pilot.jsonl --shard 0 --nshards 2
.venv/bin/python scripts/run_manifest.py --manifest manifests/pilot.jsonl --shard 1 --nshards 2

# 3. development lambda sweep, then selection
.venv/bin/python scripts/build_manifest.py --config configs/main.json --mode dev --seeds 21,22,23 --out manifests/dev.jsonl
#    (run as above, then)
.venv/bin/python scripts/select_lambda.py manifests/dev.jsonl

# 4. main experiment (10 fresh test seeds)
.venv/bin/python scripts/build_manifest.py --config configs/main.json --mode main --seeds 101,102,103,104,105,106,107,108,109,110 --out manifests/main.jsonl
.venv/bin/python scripts/run_manifest.py --manifest manifests/main.jsonl --shard 0 --nshards 2
.venv/bin/python scripts/run_manifest.py --manifest manifests/main.jsonl --shard 1 --nshards 2

# 5. analysis (all numbers below come from this step)
.venv/bin/python scripts/analyse_main.py --manifest manifests/main.jsonl
```

Runs checkpoint every 100 steps and resume after interruption; `results/ledger.jsonl` records
every run attempt. Checkpoints are not committed (`.gitignore`); all logs are.

## Results

See `RESULTS.md` (generated from the logs) and `paper/GHOSTS_IN_THE_WEIGHTS.md`.

## Layout

```
ghost/            tasks, model, training, transplant, analysis
scripts/          probes, manifest builder, runner, lambda selection, analysis, figures
configs/          frozen experiment configs
manifests/        run manifests (one JSON per run)
tests/            unit tests (data disjointness, causality, identity, resume, norm matching)
results/          logs, tables, figures, ledger (checkpoints excluded)
PREREGISTRATION.md, RESEARCH_LOG.md, QUEUE.md
```

## Limitations

Tiny models (0.4M parameters), synthetic digit tasks, single architecture family, short
training. Conclusions do not automatically transfer to large language models or realistic
skills. Novelty relative to prior work is stated in the paper; it was checked only against
the literature accessible during the session.