#!/bin/bash
# usage: run_one.sh <series> <size> <level> <threads> [max_memory_MB]
set -euo pipefail
cd /home/ruigengji/FP32_Hessian
export OMP_NUM_THREADS=$4 MKL_NUM_THREADS=$4 OPENBLAS_NUM_THREADS=$4
exec /home/ruigengji/miniforge3/envs/pyscf-env/bin/python -W ignore scripts/gen_ref.py "$1" "$2" "$3" --max-memory "${5:-16000}"
