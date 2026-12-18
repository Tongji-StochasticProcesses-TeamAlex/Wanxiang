#!/usr/bin/env bash
set -euo pipefail

coursework=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
upstream="$coursework/../packages/energy-expert"
python_bin=${PYTHON:-python}
export MPLBACKEND=Agg
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export VECLIB_MAXIMUM_THREADS=${VECLIB_MAXIMUM_THREADS:-1}

if [[ ! -f "$coursework/student/train.csv" ]]; then
  printf '%s\n' 'Place the course-issued train.csv in coursework/student before running.' >&2
  exit 2
fi
mkdir -p "$coursework/results"
(
  cd "$upstream"
  PYTHONPATH="$upstream${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" examples/pvod_models_pipeline.py \
    dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge --h 96 --step 96 \
    --season-length 96 --num-samples 3 --top-k 2 --plot --plot-windows 1 \
    --plot-seed 42 --output "$coursework/results/q1"
) | tee "$coursework/results/q1.log"
"$python_bin" "$coursework/pvod/analyze.py" q1
"$python_bin" "$coursework/pvod/analyze.py" q2
(
  cd "$coursework/student"
  "$python_bin" evaluate.py dev --initial
  "$python_bin" evaluate.py dev
  "$python_bin" evaluate.py extended
  "$python_bin" evaluate_analog.py
  "$python_bin" evaluate_structure.py
  "$python_bin" evaluate_tuning.py
  "$python_bin" evaluate_tuning.py --december-check
  "$python_bin" evaluate.py official
  "$python_bin" run.py
)
