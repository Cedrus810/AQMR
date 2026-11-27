#!/usr/bin/env bash
set -uo pipefail
cd /home/ruigengji/AQMR
D=experiments/2026-11-15_gate1_onepass
PY=/home/korakuen/micromamba/envs/pyscf-env/bin/python
export PYTHONPYCACHEPREFIX=/tmp/pycache_pyscf_wb97mv OPENBLAS_NUM_THREADS=1
for i in 2 3; do
  o=$D/gate2/A2g_P4_r$i
  [ -f $o/result.json ] && { echo "[skip] r$i"; continue; }
  mkdir -p $o; t=$(date +%s)
  $PY -u -B $D/gate2.py --variant A2g --workers 4 --cores 40 --out $o > $o/run.log 2>&1 < /dev/null
  echo "[A2g_P4_r$i] rc=$? wall $(( $(date +%s) - t ))s"
done
$PY -B $D/gate2_compare.py 2>&1 | grep -v Warn
echo "[done] $(date '+%F %T')"
