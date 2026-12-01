#!/bin/bash
# usage: scripts/launch.sh MANIFEST NSHARDS TAG
set -u
MAN=$1; NS=${2:-4}; TAG=$3
mkdir -p results
for i in $(seq 0 $((NS-1))); do
  ( OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/run_manifest.py \
      --manifest "$MAN" --shard "$i" --nshards "$NS" --threads 1 \
      --ledger results/ledger.jsonl > "results/${TAG}_w${i}.log" 2>&1 & )
done
echo "launched $NS workers for $MAN"