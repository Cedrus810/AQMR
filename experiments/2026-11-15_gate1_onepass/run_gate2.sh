#!/usr/bin/env bash
# Gate 2 chain on 183, one job at a time.  Resumable: a step whose result.json exists is skipped.
set -uo pipefail
cd /home/ruigengji/AQMR
D=experiments/2026-11-15_gate1_onepass
PY=/home/korakuen/micromamba/envs/pyscf-env/bin/python
export PYTHONPYCACHEPREFIX=/tmp/pycache_pyscf_wb97mv OPENBLAS_NUM_THREADS=1
step() {  # step <name> <variant> <workers>
  o=$D/gate2/$1
  [ -f $o/result.json ] && { echo "[skip] $1"; return 0; }
  mkdir -p $o
  t=$(date +%s)
  $PY -u -B $D/gate2.py --variant $2 --workers $3 --cores 40 --out $o > $o/run.log 2>&1 < /dev/null
  echo "[$1] rc=$? wall $(( $(date +%s) - t ))s $(grep -o '"wall_total_s": [0-9.]*' $o/result.json 2>/dev/null)"
}
step A2g_P1 A2g 1
step Strict_P4 Strict 4
step A2g_P2 A2g 2
step A2g_P4 A2g 4
echo "[done] $(date '+%F %T')"
