#!/bin/bash
# job.sh's log, done file and stop around a script that is no stage of run.py.
job=$1 deadline=$2
shift 2
dir=/vol/pod/jobs/$job
mkdir -p "$dir"
exec > >(tee -a "$dir/job.log") 2>&1
echo "== $job on vllm: $(date -u +%FT%TZ), deadline $(date -u -d "@$deadline" +%FT%TZ)"
# A restarted container must not run a finished job again.
if [ ! -e "$dir/done" ]; then
  (
    set -e
    cp -r /vol/pod/root/. /root/
    if [ -e /vol/pod/env ]; then set -a; . /vol/pod/env; set +a; fi
    export PYTHONPATH=/root/pod:/root
    cd /root
    timeout $((deadline - $(date +%s))) python3 "$@"
  )
  echo "$? $(date -u +%FT%TZ)" > "$dir/done"
fi
echo "== done: $(cat "$dir/done")"
python3 /vol/pod/root/pod/stop.py
