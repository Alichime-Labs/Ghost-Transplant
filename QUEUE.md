# QUEUE — Ghost Transplant

Updated as work completes. Every item is an experiment or a blocking engineering task.

## Now
- [x] Environment + venv + CPU torch
- [x] Code: tasks/model/train/transplant + 15 unit tests + identity check
- [x] Learnability probe of all 7 ops (seed 0)
- [x] Screen (A,B,C) combos on pilot seed 0 for forgetting + H0 signal (two rounds, fixed split)
- [x] Pick A=sort, B=add3, C=rev; freeze step counts; write PREREGISTRATION.md
- [x] 3-seed pilot at lambda=1: destruction regime documented (g 175, noise 140, R 295, B=0%)
- [ ] Dev lambda sweep (3 dev seeds x 5 lambdas x 4 conditions + baselines)
- [ ] lambda selection -> results/lambda_selection.json

## Main
- [ ] Main run: 10 test seeds x {donors H,N,P,Q,R + relearn R,g,noise,gX,gnull,H,N}
- [ ] Analysis: tables + H0/H1/H2 decisions, censoring audit
- [ ] Audit script: leakage, batches, norms, seeds, censoring, base-weight identity
- [ ] Clean-checkout re-run of one headline result

## Secondary (declared in prereg)
- [ ] K=3,5 donor-pair averaging on test seeds 101-103 (g, gX, gnull)

## Exploration (only after main is recorded; all labelled exploratory)
- [ ] per-layer ghosts
- [ ] attention-only / MLP-only ghosts
- [ ] top-magnitude-only ghosts
- [ ] removing the gX/gnull-shared component
- [ ] B duration sweep (300/900) and model width sweep
- [ ] more distant recipient (D then B)
- [ ] H1 sensitivity to lambda on test seeds (report only, not for decisions)