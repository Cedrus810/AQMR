#!/bin/bash
set -euo pipefail
export MAMBA_EXE=$HOME/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=$HOME/miniforge3
source $HOME/miniforge3/etc/profile.d/mamba.sh
mamba activate pyscf-env
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
python -u $HOME/FP32_Hessian/experiments/2026-10-11_stageC1/smoke/grad_timing.py 2>&1 | grep --line-buffered -v "Detect OpenMP"
