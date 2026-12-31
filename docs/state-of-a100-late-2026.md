# State of the Native NVIDIA A100 (`sm_80`) in Late 2026

Why late-2026 frontier models ship Hopper/Blackwell defaults — and the exact systems techniques that keep the A100 80GB competitive for evals, batch scoring, and research arenas.

---

## 1. The Compute-Capability Gap (`sm_80` vs. `sm_89` / `sm_90` / `sm_100`)

| Feature | A100 (`sm_80`, Ampere) | L4 / RTX 4090 (`sm_89`, Ada) | H100 / H200 (`sm_90`, Hopper) | B200 (`sm_100`, Blackwell) |
| :--- | :---: | :---: | :---: | :---: |
| BF16 Tensor Cores | Yes (312 TFLOPS) | Yes | Yes (989 TFLOPS) | Yes |
| Native FP8 Tensor Cores (`W8A8-FP8`) | **No** | Yes | Yes | Yes |
| Native FP4 / NVFP4 / MXFP4 Tensor Cores | **No** | No | Emulated | Yes |
| HBM2e / HBM3(e) Bandwidth | **2,039 GB/s (SXM4)** | 300–1,008 GB/s | 3,350–4,800 GB/s | 8,000 GB/s |
| Common Failure Mode on 2026 Model Cards | Stock `FP8` / `--kv-cache-dtype nvfp4` reject or fail JIT | VRAM ceiling (24 GB) | Reference target | Reference target |

---

## 2. Five Techniques That Unlock A100 80GB

### A. Weight-Only Marlin Kernels (`W4A16` / SM80 `MXFP4`)
Low-batch decoding reads gigabytes of weights for every generated token while barely touching the GPU's matrix units. By keeping weights stored in 4-bit (`MXFP4` routed experts or `W4A16` dense) and dequantizing inside registers directly into A100's `BF16` Tensor Cores via **Marlin** kernels:
- HBM2e memory traffic drops **4×** relative to `BF16` (almost 4× faster theoretical single-stream decode ceiling).
- Compute runs natively on `sm_80` `BF16` Tensor Cores with no hardware FP4 requirement.

### B. `PIECEWISE` CUDA Graphs for Hybrid Sparse MQA (`Mistral 5 Nano`)
Full CUDA graphs (`FULL`) capture fixed tensor shapes and static kernel dispatch. On Mistral 5 Nano's SM80 patched sparse MQA indexer (`computator1200/NemoChonk-Nano-95B-A7B-A100-vLLM`), capturing the entire decode step inside a monolithic graph can cache stale sequence lengths across variable-context requests.
Setting:
```bash
--compilation-config '{"cudagraph_mode":"PIECEWISE"}'
```
keeps hot linear/MoE subgraphs captured while letting dynamic sparse-attention indexing execute eagerly and accurately.

### C. Built-in Multi-Token Prediction (`MTP`, `num_speculative_tokens: 3`)
All three triad models (`Mistral 5 Nano`, `Qwen3.8-27B`, `Qwen4-35B-A3B`) ship trained MTP draft heads inside the checkpoint. During decode:
- Without MTP: A100 reads 6.7B–27B active weights from HBM to emit **1 token** (Tensor Cores >90% idle).
- With `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`: the model drafts 3 tokens and verifies all 4 positions in a **single weight read**, multiplying decode throughput while preserving exact target distribution sampling.

Our benchmark harness runs an automated **`MTP=3` vs. `MTP=off` ablation** so the speedup is measured directly rather than assumed.

### D. Host-RAM Conditional Memory Offload (`--engram-config '{"cpu_offload":true}'`)
`Qwen4-35B-A3B` separates its **35B MoE trunk (3B active)** from a **20B static PLE N-gram table ("Engram")**. Each token looks up only a tiny slice of N-gram rows (O(1) bytes).
- Storing the 20B table in GPU HBM wastes ~20–40 GB that could otherwise hold KV cache and larger concurrent batches.
- Setting `--engram-config '{"cpu_offload":true,"dp_shared_memory":false}'` pins the table in host RAM and reads rows on demand over PCIe Unified Virtual Addressing (UVA).

### E. Modern Weight Transport: `hf_xet` + `hf_stream` / `runai_streamer`
- **`HF_HUB_ENABLE_HF_TRANSFER=1` is deprecated and removed** in `huggingface_hub` v1.0+. It has been replaced by **`hf_xet`** (Rust Content-Addressable Storage with content-defined chunking, bundled by default; enable aggressive concurrency via `HF_XET_HIGH_PERFORMANCE=1`).
- **Why not Google Drive FUSE?** Colab's `/content/drive` typically sustains ~40–90 MB/s on sequential reads (12–26 min to load a 63.1 GB model). Streaming directly over GCP network ingress into RAM/VRAM via **`hf_stream`** (for Mistral 5 Nano) or **`runai_streamer`** (for Qwen3.8-27B and Qwen4-35B-A3B) cuts cold starts to ~90–140 seconds and avoids Colab's ~200 GB ephemeral disk ceiling.
