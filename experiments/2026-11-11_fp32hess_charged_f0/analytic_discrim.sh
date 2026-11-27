#!/usr/bin/env bash
# Error-source check on the worst panel frames (+1 control): one setting changed at a time vs the panel
# baseline (gpu4pyscf DF, grids 3, nlcgrids 1).  Resumable: a variant/frame with a result json is skipped.
set -uo pipefail
cd /home/ruigengji/AQMR
D=experiments/2026-11-11_fp32hess_charged_f0
PY=/home/ruigengji/miniforge3/envs/pyscf-env/bin/python
FRAMES="w1_config:methyl_an_opt_01 w1_config:enolate_an_opt_01 w1_config:cyanomethyl_an_opt_01 w1_config:allyl_cat_opt_01 w1_config:acetaldehyde_opt_01 w1_config:methylamine_opt_01"
declare -A V=( [nlc3]="--df --nlcgrids 3" [grids4]="--df --grids 4" [nodf]="" )
for v in nlc3 grids4 nodf; do
  for f in $FRAMES; do
    o=$D/analytic/discrim/$v/${f/:/__}
    ls $o/result_*.json >/dev/null 2>&1 && { echo "[skip] $v $f"; continue; }
    mkdir -p $o
    t0=$(date +%s)
    $PY -u -B $D/analytic_hessian.py --engine gpu4pyscf ${V[$v]} --frame $f --out $o > $o/run.log 2>&1 < /dev/null
    echo "[$v] $f rc=$? $(( $(date +%s) - t0 ))s $(grep RESULT $o/run.log | sed 's/.*RESULT//')"
  done
done
echo "[done] $(date '+%F %T')"
