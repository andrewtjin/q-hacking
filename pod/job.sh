#!/bin/bash
# One stage on a rented pod: finish the image as the Modal build did, run the stage, stop the pod.
job=$1 kind=$2 deadline=$3
shift 3
dir=/vol/pod/jobs/$job
mkdir -p "$dir"
exec > >(tee -a "$dir/job.log") 2>&1
echo "== $job on $kind: $(date -u +%FT%TZ), deadline $(date -u -d "@$deadline" +%FT%TZ)"
# HOLD is whole seconds: any other value would end the wait at once, so nothing is run under one.
case "${HOLD:-0}" in *[!0-9]*) echo "== HOLD is not whole seconds: $HOLD"; exec python3 /vol/pod/root/pod/stop.py ;; esac
# A restarted container must not run a finished stage again.
if [ ! -e "$dir/done" ]; then
  (
    set -e
    cp -r /vol/pod/root/. /root/
    if [ -e /vol/pod/env ]; then set -a; . /vol/pod/env; set +a; fi
    if [ "$kind" != vllm ]; then
      export PYTHONPATH=/workspace CUDA_DEVICE_MAX_CONNECTIONS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      export HF_HOME=/tmp/halo/hf HF_DATASETS_CACHE=/tmp/halo/hf/datasets TMPDIR=/tmp HALO_DATA_ROOT=/tmp/halo
      pip install -q --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'
    else
      ln -sf /usr/bin/python3 /usr/local/bin/python
    fi
    if [ "$kind" = rl ] && [ ! -e /opt/vllm_patches ]; then
      python3 -m venv --without-pip /opt/vllm
      mkdir -p /tmp/graft
      tar -xf /vol/pod/vllm-graft.tar -C /tmp/graft
      rmdir /opt/vllm/lib/python3.12/site-packages
      mv /tmp/graft/usr/local/lib/python3.12/dist-packages /opt/vllm/lib/python3.12/site-packages
      mv /tmp/graft/opt/nccl_compat /opt/nccl_compat
      mv /tmp/graft/opt/vllm_patches /opt/vllm_patches
      pip install -q openai
    fi
    cd /root
    timeout $((deadline - $(date +%s))) python3 /root/pod/run.py "$@" --deadline "$deadline"
  )
  echo "$? $(date -u +%FT%TZ)" > "$dir/done"
fi
echo "== done: $(cat "$dir/done")"
# A pod with no volume keeps nothing once stopped: HOLD seconds to copy the results off first.
for _ in $(seq "${HOLD:-0}"); do [ -e "$dir/pulled" ] && break; sleep 1; done
python3 /vol/pod/root/pod/stop.py
