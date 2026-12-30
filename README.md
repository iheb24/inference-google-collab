# Late-2026 A100 (`sm_80`) vLLM Arena & Bare-Metal Migration Toolkit

[![Open 00 CPU Preflight in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iheb24/vllm-google-collab/blob/main/notebooks/00_cpu_preflight.ipynb) **00 CPU Preflight (0 CCU)**
&nbsp;&nbsp;
[![Open 01 A100 80GB vLLM Arena in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iheb24/vllm-google-collab/blob/main/notebooks/01_a100_vllm_arena.ipynb) **01 Benchmark Arena**
&nbsp;&nbsp;
[![Open 02 Mistral 5 Nano Live Host in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iheb24/vllm-google-collab/blob/main/notebooks/02_mistral5_nano_live_host.ipynb) **02 Mistral 5 Nano Live Host (Temp API Key)**

Showcase and reproducible benchmark harness for running **late-2026 frontier open-weight models** on a single **NVIDIA A100 80GB (`sm_80`)** — starting from a ~2-hour Google Colab Pro run (`~15–18 CCUs`) and migrating cleanly to bare-metal A100 servers.

> Most late-2026 model cards (`Mistral 5`, `Qwen 4`) ship recipes assuming **Hopper (`sm_90`)** or **Blackwell (`sm_100`)** native `FP8`/`NVFP4` Tensor Cores. This repo shows *why* stock recipes break on Ampere (`sm_80`), how to run an **apples-to-apples All-vLLM Triad** inside 80 GB VRAM, and how to prove every number is credible.

---

## 1. The All-vLLM Triad (A100 80GB)

| Model | Architecture | Serving Path (Colab Default) | Weight Footprint | Why It's in the Arena |
| :--- | :--- | :--- | :--- | :--- |
| **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B-Preview`) | 95.2B MoE (**6.7B active**), hybrid sparse + linear attention, built-in MTP | SM80-patched vLLM (`computator1200`) + zero-disk `hf_stream` + `PIECEWISE` CUDA graphs | ~63.1 GB streamed straight HTTP → VRAM | Tests Frontier Sparse MoE on A100 with zero ephemeral disk write |
| **Qwen3.8-27B** (`Qwen/Qwen3.8-27B`) | 27B dense, Gated DeltaNet + full attention, built-in MTP | 100% stock vLLM + `runai_streamer` (`BF16`) | ~55.0 GB HBM | Zero-patch, unquantized dense control baseline |
| **Qwen4-35B-A3B** (`IteraCompute/Swift-Qwen4-35B-A3B-MXFP4`) | 35B MoE (**3B active**) + 20B PLE N-gram Engram + 2B MTP | Stock vLLM + `runai_streamer` + `--kv-cache-dtype fp8` + `--engram-config '{"cpu_offload":true}'` | ~34 GB VRAM + ~22 GB pinned host RAM | Shows how conditional memory offloading beats the 80 GB VRAM ceiling |

* **3-Tier Auto-Detection (`a100-guard`):**
  - **A100 80GB (`sm_80`):** Runs `configs/models/a100_80gb/` (All-vLLM Ampere Triad).
  - **G4 96GB (`RTX PRO 6000 Blackwell, sm_120`):** Runs `configs/models/g4_blackwell_96gb/` (All-vLLM stock Blackwell Triad; `Qwen4-35B-A3B-FP8` with `--moe-backend marlin` to avoid `sm_120` TMA grouped-GEMM bugs, optional `NVFP4` comment toggle).
  - **A100 40GB (explicit `APPROVE-40GB` gate):** Aborts & unassigns by default (`exit 42`). If explicitly approved via `--approve-40gb-fallback` or typing `APPROVE-40GB`, switches to `configs/models/fallback_40gb/` (`Mistral 5 Nano` via `llama-server --moe-cache-fit` on `UD-Q4_K_XL`, no MTP, 1200s load timeout + `vLLM` for `Qwen3.8-27B W4A16` & `Qwen4-35B-A3B`), auto-builds CUDA `llama-server` via `--with-llamacpp`, and stamps `FALLBACK_A100_40GB_USER_APPROVED` into provenance.
* **Bare-Metal Mistral 5 Nano Path:** Passing `--bare-metal` switches Mistral 5 Nano from `computator1200` `hf_stream` to `xfalcox/NemoChonk-Nano-95B-A7B-Preview-Ampere-Mixed` + `runai_streamer` (intended for local NVMe + `ToyBox456/vllm-ml5-fitq` SM80 patches). See [colab-to-bare-metal.md](docs/colab-to-bare-metal.md).

---

## 2. Roofline Intuition (Why Every Flag Matters on `sm_80`)

At low batch size, autoregressive LLM decoding is **HBM2e bandwidth-bound**, not FLOP-bound:

$$\text{Theoretical Decode Ceiling} \approx \frac{2039\text{ GB/s (A100-SXM4 HBM2e)}}{\text{Active Weight Bytes Read per Step}}$$

- **Weight-only Marlin (`MXFP4`/`W4A16`)** shrinks weight traffic 4× while dequantizing in registers into `BF16` Tensor Cores (`312 TFLOPS`).
- **Native MTP (`num_speculative_tokens: 3`)** verifies 3 draft tokens in a *single* weight read, unlocking idle Tensor Cores. This repo runs an automated **`MTP=3` vs. `MTP=off` ablation** for every model.
- **Host-RAM Engram Offload (`--engram-config '{"cpu_offload":true}'`)** pins Qwen4's static 20B N-gram lookup table in host RAM via PCIe UVA instead of wasting ~20–40 GB of HBM.
- **No `nvfp4` KV cache on SM80:** Config validation in `src/a100_arena/config.py` explicitly rejects `--kv-cache-dtype nvfp4`.
- **`hf_xet` replaces `hf_transfer`:** `HF_HUB_ENABLE_HF_TRANSFER=1` was deprecated/removed in `huggingface_hub` v1.0+. This repo scrubs it and sets `HF_XET_HIGH_PERFORMANCE=1` alongside `hf_stream` / `runai_streamer`.

Deep dive: [docs/state-of-a100-late-2026.md](docs/state-of-a100-late-2026.md).

---

## 3. Colab Budget & 2h 15m (~17 CCU) Runbook

| Step | Runtime | Est. Time | Est. CCU | What Happens |
| :--- | :--- | ---: | ---: | :--- |
| `00_cpu_preflight.ipynb` | Free CPU | ~3 min | **0** | Verifies `HF_TOKEN`, gated repos, mounts Drive (`<100 MB` outputs only), runs `--dry-run` |
| Guard + `setup_colab_fast.sh` | A100 + High-RAM | ~3 min | ~0.4 | Asserts A100 80GB (`a100-guard`), installs `vllm[runai]` nightly via `uv`, clones SM80 patch |
| Round 1 — Mistral 5 Nano | A100 80GB | ~42 min | ~5.3 | `hf_stream` load → warmup → concurrency & 16K sweep → MTP ablation → 20-prompt sanity |
| Round 2 — Qwen3.8-27B BF16 | A100 80GB | ~42 min | ~5.3 | `runai_streamer` load → identical sweep → MTP ablation → 20-prompt sanity |
| Round 3 — Qwen4-35B-A3B | A100 80GB | ~42 min | ~5.3 | `runai_streamer` + Engram CPU offload → identical sweep → MTP ablation → 20-prompt sanity |
| Report + `runtime.unassign()` | A100 80GB | ~1 min | ~0.1 | Verifies SHA-256 manifest, renders PNG charts + Markdown, flushes Drive, kills VM |

### Choosing Which Colab Notebook to Run

- **`notebooks/00_cpu_preflight.ipynb` (0 CCU):** Run `!python3 scripts/validate_all_cpu.py`, check `HF_TOKEN`, and verify repo access on a free CPU runtime.
- **`notebooks/01_a100_vllm_arena.ipynb` (Benchmark Suite):** Automated 3-model Triad sweep (`fast_validation_profile.yaml` default, or `arena_profile.yaml` full run), MTP ablation, 20-prompt quality check, SHA-256 provenance manifest, PNG charts, and automatic `runtime.unassign()`.
- **`notebooks/02_mistral5_nano_live_host.ipynb` (Single-Model Live Hosting):** Hosts **only Mistral 5 Nano (95B / 6.7B active)** behind a freshly generated temporary bearer API key (`sk-mistral5-...`) + instant wildcard-DNS **Pinggy SSH HTTPS tunnel** (`free.pinggy.io` over TCP `443`, zero DNS lag, works with `a100-chat`, clean `curl | jq`, and Python `httpx`/`openai`). Uses `--llamacpp-only` on 40 GB fallback (skipping unused `vLLM`), idempotent Cell 3 tunnel refresh, auth check (`401`/`403` unauth vs `200` bearer), 60-minute TTL watchdog, and one-click `runtime.unassign()`.

### Running While Repo Is Private vs. Public

1. **Open the notebook in Colab:** Use `File → Open notebook → GitHub`, tick **Include private repos**, and authorize your GitHub account once. (The direct Colab badge links work after the repo is made public or once browser GitHub OAuth is authorized.)
2. **Allow the Colab VM to `git clone`:** Add a fine-grained GitHub PAT (scoped to `vllm-google-collab` only, `Contents: Read-only`) in **Colab Secrets** (key icon on the left sidebar) named `GITHUB_TOKEN`. Both notebooks pass it via an in-memory HTTP header so it is never written to `.git/config` or printed in tracebacks.
3. **Publish when validated:**
   ```bash
   gh repo edit iheb24/vllm-google-collab --visibility public --accept-visibility-change-consequences
   ```
   No notebook changes are needed—once public, the notebooks automatically fall back to plain `git clone` when `GITHUB_TOKEN` is unset.

---

## 4. Colab A100 80GB Availability & Support Reality Check

> **Should you contact Google Colab Support to reserve an A100 80GB?**
> **No.** Consumer Colab plans (**Pro** / **Pro+**) allocate GPUs from a shared spot-like pool — Google Colab Support does **not** manually reserve specific GPU SKUs or guarantee capacity for individual Pro accounts.

Practical options when you need guaranteed A100 80GB availability:
1. **Colab Pro `High-RAM` toggle (separate from personal GCP quotas):** Colab Pro/AI Pro draws from Google's shared Colab pool—completely independent of personal GCP accounts, which are commonly hard-capped at a single 24 GB L4 GPU globally. Always select **A100 + High-RAM** (`machine_shape: "hm"`, which maps to `a2-ultragpu-1g` 80 GB VRAM, ~167 GiB RAM). Let `a100-guard` abort immediately if Colab falls back to 40 GB (`a2-highgpu-1g`) and retry off-peak, or explicitly type `APPROVE-40GB` to run the 40 GB fallback configs.
2. **Zero-Quota Dedicated / Bare-Metal A100 80GB Clouds (100% pure `vLLM`):** When Colab's A100 80GB pool is busy, spin up an on-demand A100 80GB with zero quota negotiation on specialist GPU clouds (RunPod, Lambda, Vast.ai, Verda/DataCrunch, or Crusoe) and run the exact same raw `vLLM` stack via `deploy/bare-metal/docker-compose.yml` or `a100-bench --bare-metal`.
3. **24 GB L4 Pipeline Smoke-Test (Tip):** If you already have a single 24 GB L4 VM (or Colab L4), you can dry-test any custom `<14B` `vLLM` model YAML against `a100-serve`, `sse_bench`, and `sanity_eval` before spending A100 80GB compute units.

---

## 5. Quickstart (Local Validation & CLI)

```bash
uv venv
uv pip install -e ".[dev]"
.venv/bin/python3 scripts/validate_all_cpu.py   # End-to-end offline CPU check (0 GPU / 0 CCU)
.venv/bin/pytest -v

# Fast CCU-saving validation profile (~35-45 min across all 3 models + disk purge)
# Default in 01_a100_vllm_arena.ipynb: configs/benchmarks/fast_validation_profile.yaml
# Full production sweep:               configs/benchmarks/arena_profile.yaml

# Dry-run launch commands (no GPU required)
.venv/bin/a100-serve --config configs/models/a100_80gb/mistral5_nano.yaml --mtp on --dry-run
.venv/bin/a100-serve --config configs/models/g4_blackwell_96gb/qwen4_35b_a3b.yaml --mtp on --dry-run
.venv/bin/a100-serve --config configs/models/fallback_40gb/mistral5_nano_llamacpp_40gb.yaml --mtp off --dry-run

# Simulate the 3-tier guard (80GB, G4 96GB, 40GB reject/approve)
.venv/bin/a100-guard --simulate-smi "NVIDIA RTX PRO 6000 Blackwell Server Edition,GPU-g4,97887,600.0,580.82,98.00,P0,2617,14001"
.venv/bin/a100-guard --simulate-smi "NVIDIA A100-SXM4-40GB,GPU-000,40960,400.0,550.90,92.00.25.00.01,P0,1410,1215"
```

---

## 6. Documentation Map

- [docs/state-of-a100-late-2026.md](docs/state-of-a100-late-2026.md) — SM80 hardware reality, Marlin kernels, `PIECEWISE` graphs, MTP, Engram UVA, `hf_xet`
- [docs/colab-to-bare-metal.md](docs/colab-to-bare-metal.md) — 4 virtualization differences, SXM4 vs PCIe, Docker Compose, NVMe + NUMA tuning
- [docs/benchmark-credibility.md](docs/benchmark-credibility.md) — Provenance manifest, telemetry throttling checks, cache-busting, 20-prompt quality gate
