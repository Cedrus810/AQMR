#!/bin/bash
set -euo pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate pyscf-env
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd /home/ruigengji/FP32_Hessian
python -u scripts/c1_real.py alkane 8 L0 experiments/2026-10-11_stageC1/alkC8L0 --stages o1nh --o1ds --fd2 --o1deltas 0.001,0.0005 --dmaxs 1.0 --nwork 24 2>&1 | grep --line-buffered -v "Detect OpenMP"
