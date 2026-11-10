#!/bin/bash
# usage: launch.sh "series size level" ...   (run ON the compute node; 10 threads each)
set -euo pipefail
cd "$(dirname "$0")"
for job in "$@"; do
  read -r s z l <<< "$job"
  tag="${s}_${z}_${l}"
  setsid nohup ./run_one.sh "$s" "$z" "$l" 10 > "$tag.log" 2>&1 < /dev/null &
  echo "$! $tag" >> pids.txt
done
