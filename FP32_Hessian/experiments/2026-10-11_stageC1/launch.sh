#!/bin/bash
# usage: bash launch.sh run_X.sh   -> starts detached, appends "PID script time" to pids_<host>.txt
set -euo pipefail
cd /home/ruigengji/FP32_Hessian/experiments/2026-10-11_stageC1
s=$1; log=${s#run_}; log=${log%.sh}.log
setsid nohup bash "$s" > "$log" 2>&1 < /dev/null &
echo "$! $s $(date '+%F %T')" >> pids_$(hostname).txt
echo "started $! -> $log"
