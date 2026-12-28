#!/usr/bin/env bash
# Bare-metal A100 80GB host tuning for reproducible, low-jitter vLLM benchmarks.
set -euo pipefail

echo "==> [1/5] Enabling persistence mode..."
nvidia-smi -pm 1

echo "==> [2/5] Checking SKU (SXM4 400W vs PCIe 250-300W) and locking clocks..."
GPU_INFO=$(nvidia-smi --query-gpu=name,power.limit,clocks.max.sm,clocks.max.memory --format=csv,noheader,nounits | head -n1)
echo "Detected: $GPU_INFO"
if echo "$GPU_INFO" | grep -qi "SXM4"; then
  echo "Locking SXM4 clocks to 1410 MHz SM / 1593 MHz HBM2e..."
  nvidia-smi -lgc 1410,1410 || echo "Clock lock not permitted; continuing."
  nvidia-smi -lmc 1593,1593 || echo "Memory clock lock not permitted; continuing."
else
  echo "PCIe A100 detected; verify thermal headroom & power cap before comparing to SXM4 400W."
  nvidia-smi -lgc 1410,1410 || echo "Clock lock skipped."
fi

echo "==> [3/5] Printing NUMA / PCIe topology (pin CPU workers to local NUMA node for Qwen4 Engram UVA)..."
nvidia-smi topo -m

echo "==> [4/5] Checking pinned host memory limit (ulimit -l)..."
MEMLOCK=$(ulimit -l)
echo "ulimit -l = $MEMLOCK (recommended: unlimited for Qwen4 --engram-config cpu_offload)"

echo "==> [5/5] Ensuring NVMe cache directory..."
NVME_CACHE="${NVME_CACHE:-/mnt/nvme/hf_cache}"
mkdir -p "$NVME_CACHE"
echo "NVMe HF cache ready at: $NVME_CACHE"
