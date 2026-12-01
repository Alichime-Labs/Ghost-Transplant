# Queue

Status: **main experiment complete; verdict frozen by the pre-registered rules.**

## Done
- [x] Environment, repo, tests (15 passing), smoke run, timing on 4 workers.
- [x] Data fix: global 5% input holdout; all splits provably disjoint across seeds.
- [x] Task screening (two rounds), copy-bias trap found, final tasks A=runsum B=add3 C=sort X=add7 D=shift.
- [x] Pre-registration frozen and committed before any test-seed run (3523959).
- [x] Pilot (3 seeds, lambda=1) - destruction-regime evidence only.
- [x] Dev lambda sweep, 3 seeds x 5 lambdas x 4 conditions + R = 78 runs; B-guard selection.
- [x] Main run: 10 test seeds, 120 runs, 68.5 min wall, no censoring.
- [x] Analysis, decisions.json, audit.json (all checks pass), clean-checkout bit-identical re-run.
- [x] RESULTS.md generated from logs; README with results; paper draft.
- [x] Exploration (2 seeds): layer-restricted, magnitude-pruned, orthogonalised ghosts.

## Running
- [ ] K variant (ghosts averaged over 3 and 5 donor pairs, seeds 101-103), 81 runs.

## After K
- [ ] Add K table to RESULTS.md, one paragraph to the paper, commit.
- [ ] Final push attempt (currently 403 for user `porkfrnd`), report exact error.
- [ ] Final summary: verdicts, strongest evidence, weakest point, next experiment.

## Known deviations
- c4b task set (A=sort, C=rev) abandoned before preregistration: add3 stalled at 1.4% for one
  recipient seed after a rev phase 1. Final tasks use runsum/sort, where add3 is learned 6/6.
- Pilot gX/gnull at lambda=1 were run before the norm-matching bug was fixed; they are labelled
  unmatched in RESEARCH_LOG.md and are not used for any decision.
- H3 not evaluated (H1 failed, as pre-registered).