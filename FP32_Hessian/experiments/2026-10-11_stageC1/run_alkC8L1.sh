#!/bin/bash
set -euo pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate pyscf-env
export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24
export TMPDIR=/home/ruigengji/FP32_Hessian/experiments/2026-10-11_stageC1/alkC8L1/tmp
mkdir -p "$TMPDIR"
cd /home/ruigengji/FP32_Hessian
python -u scripts/c1_real.py alkane 8 L1 experiments/2026-10-11_stageC1/alkC8L1 --conv 1e-8,1e-10 --grids 3,5 --o1deltas 0.001 --o1ds --fd2 --nwork 24 --max-memory 20000 2>&1 | grep --line-buffered -v "Detect OpenMP"
