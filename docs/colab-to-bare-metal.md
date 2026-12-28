# Migrating from Google Colab A100 to Bare-Metal A100

While CUDA kernels execute natively on `/dev/nvidia0` in both environments, **Colab (`a2-ultragpu-1g` guest VM) is NOT equivalent to bare metal outside the GPU die**. Expect differences in cold starts, JIT compile times, host-memory lookups, and sustained prefill power.

---

## 1. The Four Virtualization Gaps

| Subsystem | Google Colab (`a2-ultragpu-1g` VM) | Bare-Metal A100 80GB Server | Impact on Benchmarks |
| :--- | :--- | :--- | :--- |
| **Host CPU & RAM** | 12 virtualized Cascade Lake vCPUs, DDR4 | Dedicated EPYC / Xeon, DDR5, NUMA pinning | Bare metal compiles Triton/CUDA graphs 2–3× faster and lowers PCIe UVA latency for Qwen4's `--engram-config cpu_offload` |
| **Storage Hierarchy** | ~200 GB virtual overlay FS (no local NVMe) | NVMe RAID0 (7–14 GB/s) + `runai_streamer` / `instanttensor` | Cold model reloads drop from ~120s over HTTP to **5–10s** from local NVMe |
| **Board SKU & Power Cap** | Typically `A100-SXM4-80GB` (**400 W**, 2,039 GB/s) | Many rentals are `A100-PCIe-80GB` (**250–300 W**, 1,935 GB/s) | PCIe cards power-throttle earlier during heavy 16K prefill (`TTFT`). Always compare `power_limit_w` in `provenance_manifest.json` |
| **Runtime Control** | No Docker, no clock locking, default `/dev/shm` | Docker Compose, `ipc: host`, `ulimit -l unlimited`, `nvidia-smi -lgc` | Bare metal eliminates run-to-run clock jitter and supports large pinned UVA allocations |

---

## 2. Step-by-Step Bare-Metal Deployment

1. **Tune the host** (enables persistence mode, locks clocks on SXM4, prints NUMA topology, prepares `/mnt/nvme/hf_cache`):
   ```bash
   sudo ./deploy/bare-metal/tune_bare_metal_a100.sh
   ```
2. **Ensure unlimited memlock** for Qwen4 host-RAM Engram pinning (`ulimit -l unlimited`, set inside `docker-compose.yml`).
3. **Launch via Docker Compose** (with `HF_XET_HIGH_PERFORMANCE=1` and NVMe cache mount):
   ```bash
   export HF_TOKEN=hf_...
   docker compose -f deploy/bare-metal/docker-compose.yml --profile qwen38 up -d
   docker compose -f deploy/bare-metal/docker-compose.yml --profile qwen4 up -d
   docker compose -f deploy/bare-metal/docker-compose.yml --profile mistral5 up -d
   ```
4. **Run the exact same benchmark suite** with `--bare-metal`:
   ```bash
   a100-bench --bare-metal --output-dir results/runs/bare_metal_sxm4
   a100-report results/runs/bare_metal_sxm4
   ```

---

## 3. Bare-Metal Upgrade Path for Mistral 5 Nano

On Colab (ephemeral disk), the default path uses **`computator1200/NemoChonk-Nano-95B-A7B-A100-vLLM`** (`hf_stream` HTTP-to-VRAM) because it requires zero disk cache.

On bare metal with local NVMe, passing `--bare-metal` automatically switches Mistral 5 Nano (`configs/models/a100_80gb/mistral5_nano.yaml`) to **`xfalcox/NemoChonk-Nano-95B-A7B-Preview-Ampere-Mixed`** loaded via `runai_streamer` (`{"concurrency": 16}`):
- Keeps the 59,392 `MXFP4` routed experts intact using Humming SM80 `MXFP4×INT8` kernels.
- Quantizes dense/vision layers with SmoothQuant + Block-128 Hadamard `W8A8 INT8`.
- Pairs cleanly with **`ToyBox456/vllm-ml5-fitq`** SM80 patches for multi-token MTP decode and Clamped-ReLU² kernels.
