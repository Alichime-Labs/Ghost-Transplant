# QUEUE — Ghost Transplant

Updated as work completes. Every item is an experiment or a blocking engineering task.

## Now
- [x] Environment + venv + CPU torch
- [x] Code: tasks/model/train/transplant + 15 unit tests + identity check
- [x] Learnability probe of all 7 ops (seed 0)
- [ ] Screen 4 (A,B,C) combos on pilot seed 0 for forgetting + H0 signal
- [ ] Pick A,B,C,D,X; freeze step counts; write PREREGISTRATION.md and push

## Main
- [ ] Dev λ sweep (3 dev seeds x 5 λ x 4 conditions + baselines)
- [ ] λ selection script -> results/lambda_selection.json
- [ ] Main run: 10 test seeds x {donors H,N,P,Q,R + relearn R,g,noise,gX,gnull,H,N}
- [ ] Analysis: tables + H0/H1/H2 decisions, censoring audit
- [ ] Audit: clean-checkout re-run, batch/optimizer/norm checks, seed dependence

## Secondary (declared in prereg)
- [ ] K=3,5 donor-pair averaging on 6 test seeds (g, gX, gnull)

## Exploration (only after main is recorded; all labelled exploratory)
- [ ] per-layer ghosts
- [ ] attention-only / MLP-only ghosts
- [ ] top-magnitude-only ghosts
- [ ] removing the gX/gnull-shared component
- [ ] B duration sweep (300/900) and model width sweep
- [ ] more distant recipient (D then B)
- [ ] H1 sensitivity to λ on test seeds (report only, not for decisions)