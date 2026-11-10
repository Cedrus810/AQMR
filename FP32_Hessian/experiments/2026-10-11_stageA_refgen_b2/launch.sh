#!/bin/bash
# usage (run ON the compute node): launch.sh "<threads> <script> <args...>" ...
#   e.g. launch.sh "16 gen_ref.py alkane 16 L1" "16 gen_ref_xtb.py diamondoid 6.75"
set -euo pipefail
cd "$(dirname "$0")"
PY=/home/ruigengji/miniforge3/envs/pyscf-env/bin/python
for job in "$@"; do
  read -r th script args <<< "$job"
  tag="${script%.py}_$(echo "$args" | tr ' ' '_')"
  OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th OMP_STACKSIZE=1G \
    setsid nohup "$PY" -W ignore ../../scripts/$script $args > "$tag.log" 2>&1 < /dev/null &
  echo "$! $(hostname) $tag" >> "pids_$(hostname).txt"
done
