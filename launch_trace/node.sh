#!/usr/bin/env bash
set -euo pipefail
: "${EXPECTED_SHA:?set the verified TRACE GitHub main SHA}"
: "${ARTIFACTS:?set a new run directory for this exact build}"
[[ "$(git rev-parse HEAD)" = "$EXPECTED_SHA" ]]
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
source /home/zhangchen/2026-11-26/research-platform/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
export SRSA_INDEX_CACHE=/data1/zhangchen/2026-12-04/reader-cache
export CORPUS=/data1/zhangchen/2026-12-04/release-2016k-data-generator
export GRU_PRECISION="${GRU_PRECISION:-fp32}"
mkdir -p "$ARTIFACTS"
exec 9>"$ARTIFACTS/launch.lock"
flock -n 9 || { echo "Another qualification or train invocation owns this run"; exit 1; }
world=(python3 -m torch.distributed.run --standalone --nproc-per-node=6 -m)
arch=(--architecture-id srsa-acer-gru-w256-v1 --gru-precision "$GRU_PRECISION")
case "${1:-}" in
  qualify)
    python3 -m pytest -q tests/test_acer_slot.py tests/test_trace*.py
    python3 -m shifted_attention.acer_qualification --normalization-mode slot_channel_time --device cuda --output "$ARTIFACTS/kernel-gpu.json"
    "${world[@]}" shifted_attention.acer_head_admission "${arch[@]}" --output "$ARTIFACTS/heads"
    "${world[@]}" shifted_attention.acer_ddp_qualification "${arch[@]}" --output "$ARTIFACTS/ddp.json"
    "${world[@]}" launch_trace.geometry --dataset "$CORPUS" --policy "$ARTIFACTS/geometry.json" --gru-precision "$GRU_PRECISION"
    python3 -m launch_trace.production probe --sha "$EXPECTED_SHA" --policy "$ARTIFACTS/geometry.json" --dataset "$CORPUS" --output "$ARTIFACTS/probe"
    "${world[@]}" launch_trace.validation_timing --dataset "$CORPUS" --policy "$ARTIFACTS/geometry.json" --output "$ARTIFACTS/validation-timing.json" ;;
  train|resume)
    python3 -m launch_trace.production "$1" --sha "$EXPECTED_SHA" --policy "$ARTIFACTS/geometry.json" --dataset "$CORPUS" --output "$ARTIFACTS/checkpoints/seed-17" --receipt "$ARTIFACTS/probe/throughput.json" ;;
  *) echo 'Use qualify, then train (or resume)' >&2; exit 2 ;;
esac
