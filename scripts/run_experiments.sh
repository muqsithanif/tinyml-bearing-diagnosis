#!/bin/bash
# All configurations of the study. Feature models first (fast), CNNs after.
# The leaky random split is run at 16 kHz only: it is there to measure the leakage effect.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
export TF_CPP_MIN_LOG_LEVEL=3
run() { echo "=== $*"; $PY scripts/train.py "$@" || echo "FAILED: $*"; }
for fs in 16000 4000 64000; do
  for p in lessmeier extended; do run --protocol $p --model feature_mlp --fs $fs; done
done
run --protocol random --model feature_mlp --fs 16000
for fs in 16000 4000; do
  for p in lessmeier extended; do run --protocol $p --model raw_cnn --fs $fs; done
done
run --protocol random --model raw_cnn --fs 16000
for p in lessmeier extended; do run --protocol $p --model raw_cnn --fs 64000; done
echo ALL_DONE
