#!/bin/bash
set -uo pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate pyscf-env
export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24
cd /home/ruigengji/FP32_Hessian
timeout 420 python -u scripts/c1_real.py alkane 8 L1 experiments/2026-10-25_stageC1_cg/smoke/wd --stages o1nh --o1conv 1e-12 --o1conv-grad 1e-8 --o1deltas 0.001 --nwork 24 --max-memory 20000 2>&1 | grep --line-buffered -v "Detect OpenMP"
echo "exit ${PIPESTATUS[0]} $(date '+%F %T')"
