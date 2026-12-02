#!/usr/bin/env bash
# Clean-clone audit: clone the repository at HEAD, install the CPU wheel in a throwaway venv,
# re-run one headline result into an empty results directory and compare it with the committed
# run. Nothing is written into the repository being audited.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${1:-/tmp/gt_clean}"
MANIFEST="${2:-manifests/v2main_prereg.jsonl}"
IDS="${3:-v2_s301_p0_re_g_lsel v2_s301_p0_re_R}"
rm -rf "$WORK"
git clone -q "$REPO" "$WORK"
cd "$WORK"
python3 -m venv .venv
.venv/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install -q numpy
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python scripts/audit_clean_clone.py \
  --manifest "$MANIFEST" --ids $IDS --workdir "$WORK/w" --reference "$REPO/results/runs" \
  --out "$WORK/w/audit_clean.json"