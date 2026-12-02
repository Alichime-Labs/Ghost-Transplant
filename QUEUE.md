# Queue

Status: **complete.** The pre-registered run is finished, analysed, audited and reported.

## Done
- [x] Environment, repo, tests (15 passing, run twice), smoke run, timing on 4 workers.
- [x] Data fix: global 5% input holdout; all splits provably disjoint across seeds.
- [x] Task screening (two rounds), copy-bias trap found, final tasks A=runsum B=add3 C=sort X=add7 D=shift.
- [x] Pre-registration frozen and committed before any test-seed run (3523959).
- [x] Pilot (3 seeds, lambda=1) - destruction-regime evidence only.
- [x] Dev lambda sweep, 78 runs; B-guard selection (g 0.1, noise 0.2, gX 0.1, gnull 0.35).
- [x] Main run: 10 test seeds, 120 runs, 68.5 min wall, no censoring.
- [x] Analysis, decisions.json, audit (all checks pass), clean-checkout bit-identical re-run.
- [x] RESULTS.md from logs; README with results; paper draft in paper/ (not committed).
- [x] Exploration (2 seeds, 14 runs): layer-restricted, magnitude-pruned, orthogonalised ghosts.
- [x] K variant (18 runs, seeds 101-103): averaging helps all ghosts equally; no A-specific gain.

## Deviations
- c4b task set abandoned before preregistration: add3 stalled at 1.4% after a rev phase 1.
- Pilot gX/gnull at lambda=1 were run before the norm-matching fix; labelled unmatched, never used.
- H3 not evaluated (H1 failed, as pre-registered).
- Control norm-matching bug found by the audit and fixed; affected dev runs deleted and re-run.

## Blocked
- Push: `Permission to Alichime-Labs/Ghost-Transplant.git denied to porkfrnd` (HTTP 403).
  All work is committed locally (head 6ce181f+). The owner must grant push access or add a
  deploy key; then `git push origin main` from the repository root.