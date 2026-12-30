#!/usr/bin/env bash
# Fast Colab provisioning script for A100 (sm_80) / G4 Blackwell (sm_120) vLLM Arena.
# Flags:
#   --with-llamacpp   Install BOTH vLLM[runai] and CUDA llama-server (used by 01_arena on 40GB fallback)
#   --llamacpp-only   Skip vLLM[runai] and install ONLY CUDA llama-server + hf_xet (used by 02_live_host on 40GB)
set -euo pipefail

WITH_LLAMACPP=0
LLAMACPP_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --with-llamacpp)
      WITH_LLAMACPP=1
      ;;
    --llamacpp-only)
      WITH_LLAMACPP=1
      LLAMACPP_ONLY=1
      ;;
    *)
      echo "Unknown flag: $arg" >&2
      exit 2
      ;;
  esac
done

T0=$(date +%s)
echo "==> [1/5] Checking host toolchain (gcc for Triton/CUDA, git, python)..."
command -v gcc >/dev/null 2>&1 || {
  echo "gcc missing; installing build-essential..."
  apt-get update -qq && apt-get install -y -qq build-essential >/dev/null
}

echo "==> [2/5] Installing uv (if absent)..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ "$LLAMACPP_ONLY" -eq 1 ]; then
  echo "==> [3/5] Installing lightweight a100-vllm-arena + hf-xet (--llamacpp-only; skipping vLLM)..."
  uv pip install --system --no-cache -e ".[dev]" "huggingface-hub>=1.0" "hf-xet"
else
  echo "==> [3/5] Installing a100-vllm-arena package + vLLM[runai] nightly..."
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
fi

if [ "$WITH_LLAMACPP" -eq 1 ]; then
  echo "==> [4b] Building llama-server (CUDA sm_80, LLAMA_CURL=ON) for A100 40GB --moe-cache-fit fallback..."
  if ! command -v llama-server >/dev/null 2>&1; then
    if ! command -v cmake >/dev/null 2>&1 || [ ! -f /usr/include/curl/curl.h ]; then
      apt-get update -qq && apt-get install -y -qq cmake libcurl4-openssl-dev >/dev/null
    fi
    LLAMA_DIR=".third_party/llama.cpp"
    if [ ! -d "$LLAMA_DIR/.git" ]; then
      git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
    fi
    cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=80 \
      -DLLAMA_CURL=ON \
      -DCMAKE_BUILD_TYPE=Release
    cmake --build "$LLAMA_DIR/build" --config Release --target llama-server -j"$(nproc)"
    ln -sf "$(pwd)/$LLAMA_DIR/build/bin/llama-server" /usr/local/bin/llama-server
  fi
  echo "    llama-server ready at: $(command -v llama-server)"
fi

echo "==> [5/5] Configuring modern Xet high-performance transfers (replacing deprecated hf_transfer)..."
unset HF_HUB_ENABLE_HF_TRANSFER || true
export HF_XET_HIGH_PERFORMANCE=1

T1=$(date +%s)
echo "==> Setup complete in $((T1 - T0))s."
echo "    Remember to set: export HF_XET_HIGH_PERFORMANCE=1 (and unset HF_HUB_ENABLE_HF_TRANSFER)"
