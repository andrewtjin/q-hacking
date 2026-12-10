#!/bin/bash
# On a staging pod: the vLLM files job.sh's rl kind lays into Halo's trainer image, kept on /vol.
set -exo pipefail
[ -f /vol/pod/vllm-graft.tar ] && exit 0
# The build of vllm-0.32.0-1.3.0 that a4-s6 trained against; the tag could come to name another.
image=public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db
mkdir -p /vol/pod /root/vllmimg
curl -sL https://github.com/google/go-containerregistry/releases/download/v0.20.2/go-containerregistry_Linux_x86_64.tar.gz | tar -xz -C /usr/local/bin crane
crane export "$image" - | tar -x -C /root/vllmimg usr/local/lib/python3.12/dist-packages opt/vllm_patches opt/nccl_compat
tar -cf /vol/pod/vllm-graft.tar.part -C /root/vllmimg . && mv /vol/pod/vllm-graft.tar.part /vol/pod/vllm-graft.tar
ls -la /vol/pod/vllm-graft.tar
