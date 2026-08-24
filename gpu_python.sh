#!/usr/bin/env bash
# gpu_python.sh - run a sim script on the Orin's GPU.
#
#   ./gpu_python.sh expert_gate.py --num_envs 64 --episodes 64
#   ./gpu_python.sh play_v2.py --checkpoint checkpoints/2026-08-24_10-37-12/model_3000.pt --level 3
#
# Uses /mnt/ssd/tank_venv_gpu, NOT the deployment venv. The deployment venv
# carries the generic pip torch (+cpu) and the robot drives on it; this one
# carries NVIDIA's JetPack 6 / CUDA 12.6 torch 2.11.0 from
# https://pypi.jetson-ai-lab.io/jp6/cu126. See CLAUDE.md 15.10 for the three
# traps hit installing it.
#
# WHY THE LD_LIBRARY_PATH: the JetPack torch wheel links libcudss.so.0 without
# declaring it. The pip cuDSS package provides it, but its RPATH also drags in
# pip's cuBLAS 12.9, which cannot initialise on the 12.6 driver
# (CUBLAS_STATUS_ALLOC_FAILED at cublasCreate). So pip's cuBLAS is removed
# from the venv and ONLY libcudss is exposed, via a directory holding a single
# symlink, so every other CUDA library resolves to the system's 12.6 copy.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV=/mnt/ssd/tank_venv_gpu
[ -x "$VENV/bin/python" ] || { echo "no GPU venv at $VENV (CLAUDE.md 15.10)" >&2; exit 1; }
[ -e "$VENV/cudss_only/libcudss.so.0" ] || { echo "missing $VENV/cudss_only/libcudss.so.0 (CLAUDE.md 15.10)" >&2; exit 1; }
export LD_LIBRARY_PATH="$VENV/cudss_only${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$HERE"
exec "$VENV/bin/python" "$@"
