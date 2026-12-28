#!/usr/bin/env bash
# Fast ~60-90s Colab provisioning script for A100 (sm_80) vLLM Arena.
# Preserves Colab's system CUDA/PyTorch ABI where possible and enables hf_xet.
set -euo pipefail

T0=$(date +%s)
echo "==> [1/5] Checking host toolchain (gcc for Triton, git, python)..."
command -v gcc >/dev/null 2>&1 || {
  echo "gcc missing; installing build-essential..."
  apt-get update -qq && apt-get install -y -qq build-essential >/dev/null
}

echo "==> [2/5] Installing uv (if absent)..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> [3/5] Installing a100-vllm-arena package + vLLM[runai] nightly..."
# Use --system in Colab ephemeral container so Jupyter kernel immediately sees packages.
# Keep torch aligned with Colab CUDA runtime unless vllm requires a newer wheel.
uv pip install --system --no-cache -e ".[dev]"
uv pip install --system --no-cache --pre \
  --extra-index-url https://wheels.vllm.ai/nightly \
  "vllm[runai]" "huggingface-hub>=1.0" "hf-xet"

echo "==> [4/5] Fetching computator1200 SM80 patch plugin for Mistral 5 Nano (code only, zero weights)..."
PLUGIN_DIR=".third_party/nemochonk_a100_vllm"
mkdir -p .third_party
if [ ! -d "$PLUGIN_DIR/.git" ]; then
  git clone --depth 1 https://huggingface.co/computator1200/NemoChonk-Nano-95B-A7B-A100-vLLM "$PLUGIN_DIR"
else
  git -C "$PLUGIN_DIR" pull --ff-only || true
fi

echo "==> [5/5] Configuring modern Xet high-performance transfers (replacing deprecated hf_transfer)..."
unset HF_HUB_ENABLE_HF_TRANSFER || true
export HF_XET_HIGH_PERFORMANCE=1

T1=$(date +%s)
echo "==> Setup complete in $((T1 - T0))s."
echo "    Remember to set: export HF_XET_HIGH_PERFORMANCE=1 (and unset HF_HUB_ENABLE_HF_TRANSFER)"
