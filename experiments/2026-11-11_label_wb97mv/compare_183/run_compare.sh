#!/usr/bin/env bash
# Same machine (183: 40 cores + 2080 Ti), same frame, one method at a time: wall time + Hessian vs gold.
set -uo pipefail
cd /home/ruigengji/AQMR
C=experiments/2026-11-11_label_wb97mv/compare_183
E=experiments/2026-11-11_fp32hess_charged_f0
PY=/home/korakuen/micromamba/envs/pyscf-env/bin/python
ORCA=/home/korakuen/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2
export PYTHONPYCACHEPREFIX=/tmp/pycache_pyscf_wb97mv
t=$(date +%s); $PY -u -B $E/orca_anfreq.py --job NumFreq --frames w1_config:oxocarb_cat_opt_03 --orca $ORCA --ranks 40 --scratch /tmp/kasuga_cmp_orca --out $C/orca_numfreq > $C/orca_numfreq.log 2>&1 < /dev/null; echo "[orca_numfreq] rc=$? wall $(( $(date +%s) - t ))s"
t=$(date +%s); OMP_NUM_THREADS=40 OPENBLAS_NUM_THREADS=1 $PY -u -B $E/analytic_hessian.py --engine pyscf --grids -1 --nlcgrids -1 --frame w1_config:oxocarb_cat_opt_03 --out $C/pyscf_analytic > $C/pyscf_analytic.log 2>&1 < /dev/null; echo "[pyscf_analytic] rc=$? wall $(( $(date +%s) - t ))s"
t=$(date +%s); PYTHONPATH=src OMP_NUM_THREADS=40 OPENBLAS_NUM_THREADS=1 $PY -u -m aqmr.runner --spec data/runspecs/label_oxocarb_wb97mv.toml --out-root $C/aqmr_wb97mv > $C/aqmr_wb97mv.log 2>&1 < /dev/null; echo "[aqmr_wb97mv] rc=$? wall $(( $(date +%s) - t ))s"
echo "[done] $(date '+%F %T')"
