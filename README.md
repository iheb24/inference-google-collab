# A100 & G4 vLLM Arena — Colab-to-Bare-Metal Toolkit

[![CI](https://github.com/iheb24/inference-google-collab/actions/workflows/ci.yml/badge.svg)](https://github.com/iheb24/inference-google-collab/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Reproducible benchmark harness and live-hosting toolkit for late-2026 frontier open-weight models — **Mistral 5 Nano**, **Qwen3.8-27B**, and **Qwen4-35B-A3B** — on Google Colab (A100 80GB, G4 96GB Blackwell, or explicitly approved A100 40GB fallback) and bare-metal servers.

## Colab Notebooks

| Notebook | Purpose | Target Runtime | Launch |
| :--- | :--- | :--- | :--- |
| **00 CPU Preflight** | Validate `HF_TOKEN`, repo access, and dry-run configs (0 CCU) | Free CPU | [![Open 00 CPU Preflight in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iheb24/inference-google-collab/blob/main/notebooks/00_cpu_preflight.ipynb) |
| **01 A100 & G4 Arena** | Benchmark all 3 models (MTP ablation, SLO goodput, quality gate) | A100 80GB / G4 96GB | [![Open 01 A100 & G4 vLLM Arena in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iheb24/inference-google-collab/blob/main/notebooks/01_a100_g4_vllm_arena.ipynb) |
| **02 Mistral 5 Nano Live Host** | Serve a private temporary HTTPS endpoint and chat via `a100-chat` | A100 40/80GB / G4 96GB | [![Open 02 Mistral 5 Nano Live Host in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iheb24/inference-google-collab/blob/main/notebooks/02_mistral5_nano_live_host.ipynb) |

## Validation Status (Dec 2026)

| Hardware Tier | Stack | Status |
| :--- | :--- | :--- |
| **A100 40GB Fallback** | `llama-server --moe-cache-fit` (UD-Q4_K_XL) + Pinggy SSH tunnel | **Validated live** (~70–80 tok/s via `a100-chat` & `curl \| jq`) |
| **A100 80GB (sm_80)** | All-vLLM Ampere Triad (`hf_stream` / `runai_streamer`) | Offline validated (`a100-validate-cpu`) — ready for live run |
| **G4 96GB (sm_120)** | All-vLLM Blackwell Triad (`stock_vllm` + Marlin MoE) | Offline validated (`a100-validate-cpu`) — ready for live run |

---

## 1. Local Setup (Laptop / CI — 0 GPU Required)

```bash
git clone https://github.com/iheb24/inference-google-collab.git
cd inference-google-collab
uv sync --extra dev

# Install local pre-commit hooks (ruff check, ruff format, shellcheck, 7-stage offline suite)
uv run pre-commit install

# Run lint, format, all 7 offline validation stages, and unit tests
uv run ruff check .
uv run ruff format --check .
uv run a100-validate-cpu
uv run pytest -v
```

---

## 2. Workflow A — Host Mistral 5 Nano on Colab & Chat with `a100-chat`

Use [notebooks/02_mistral5_nano_live_host.ipynb](notebooks/02_mistral5_nano_live_host.ipynb) to spin up a private temporary HTTPS endpoint for **Mistral 5 Nano (95B / 6.7B active)** and talk to it from your laptop.

### Step 1: Add Colab Secrets (🔑 icon in Colab left sidebar)
- `GITHUB_TOKEN`: Optional — only needed if you fork this repository privately (fine-grained PAT with `Contents: Read-only`).
- `HF_TOKEN`: Optional for public repos, recommended to avoid Hugging Face rate limits.
- `TEMP_VLLM_API_KEY`: Optional custom bearer key (if unset, Cell 3 generates a random unambiguous `sk-mistral5-...` key with no `0`/`O`/`1`/`I`/`l`).

### Step 2: Open & Run in Colab
1. Open [notebooks/02_mistral5_nano_live_host.ipynb](notebooks/02_mistral5_nano_live_host.ipynb) (`File → Open notebook → GitHub`, check **Include private repos** while private).
2. Select **`Runtime → Change runtime type`**:
   - **G4 GPU** (`RTX PRO 6000 Blackwell`, 96 GB — runs stock `vLLM`) **or**
   - **A100 GPU + High-RAM** (`80 GB` — runs SM80-patched `vLLM`; if downgraded to `40 GB`, type `APPROVE-40GB` in Cell 1 to approve `llama-server --moe-cache-fit` via `--llamacpp-only`).
3. Run **Cells 1 → 3** in order (do **not** click `Run all`, because Cell 5 immediately shuts everything down!).
   - Cell 2 streams live setup logs (`--llamacpp-only` skips installing `vLLM` on 40 GB fallback).
   - Cell 3 starts the server, opens an instant wildcard-DNS **Pinggy SSH HTTPS tunnel** (`free.pinggy.io` over TCP `443`), verifies `401`/`403` unauth rejection + `200` public auth probe, and prints your exact `uv run a100-chat` and `curl` commands.
   - *Re-running Cell 3 is idempotent:* if the server is already up on port `8000`, it keeps your warm model & API key and only refreshes the Pinggy tunnel in ~3 seconds.

### Step 3: Connect Locally with `a100-chat` or `curl`
Run from your local repo root (replace URL and key with what Cell 3 printed):

```bash
# Interactive multi-turn chat (auto-detects model name; accepts host, /v1, or full URL)
uv run a100-chat \
  --base-url "https://<your-tunnel>.run.pinggy-free.link/v1" \
  --api-key "<your-sk-mistral5-key>"

# Useful flags:
#   --show-thinking     Stream dimmed reasoning tokens live
#   --once "Hello!"     Single-turn run (clean demo screenshots)
#   /clear              Reset conversation history inside interactive mode
```

Clean non-streaming `curl` (no raw SSE chunk spam):

```bash
curl -sS "https://<your-tunnel>.run.pinggy-free.link/v1/chat/completions" \
  -H "Authorization: Bearer <your-sk-mistral5-key>" \
  -H "Content-Type: application/json" \
  -d '{"model":"mistral5-nano-40gb","stream":false,"messages":[{"role":"user","content":"Explain in 3 bullets why MoE models run fast on A100."}]}' \
  | jq -r '.choices[0].message.content'
```

### Step 4: Stop Billing
Run **Cell 5** (or let Cell 4's `MAX_SESSION_MINUTES = 60` watchdog expire) to terminate the tunnel, stop the server, and call `runtime.unassign()`.

---

## 3. Workflow B — Run the A100 & G4 Benchmark Arena

Use [notebooks/01_a100_g4_vllm_arena.ipynb](notebooks/01_a100_g4_vllm_arena.ipynb) to benchmark the full 3-model Triad (`Mistral 5 Nano`, `Qwen3.8-27B`, `Qwen4-35B-A3B`) with **MTP=3 vs. MTP=off ablation**, **SLO Goodput sweeps**, **20-prompt quality/tool-call sanity check**, **SHA-256 provenance manifest**, and **3 PNG charts**.

1. *(Optional, 0 CCU)* Run [notebooks/00_cpu_preflight.ipynb](notebooks/00_cpu_preflight.ipynb) on a **Free CPU** runtime to validate `HF_TOKEN`, repo access, `validate_all_cpu.py`, and dry-runs across all 3 tiers.
2. Open [notebooks/01_a100_g4_vllm_arena.ipynb](notebooks/01_a100_g4_vllm_arena.ipynb) on **A100 + High-RAM** or **G4 GPU**.
3. Run **Cells 1 → 3**:
   - **Default profile:** `configs/benchmarks/fast_validation_profile.yaml` (~30–35 min on G4, ~60–75 min on A100 80GB).
   - **Full production profile:** change `BENCH_PROFILE` in Cell 3 to `configs/benchmarks/arena_profile.yaml` (32 prompts/level across `[1, 4, 16, 32]`).
   - `--purge-hf-cache-between-models` cleans downloaded checkpoints between models so sequential runs stay below Colab's ~200 GB ephemeral disk ceiling.
   - Cell 3 streams live logs and executes inside `try ... finally:` to copy `BENCHMARK_REPORT.md`, `provenance_manifest.json`, raw JSONs, logs, and PNG charts to `/content/drive/MyDrive/vllm-a100-arena/<run_id>/` before calling `runtime.unassign()`.

CLI alias for bare-metal or SSH hosts:

```bash
uv run python scripts/run_a100_g4_arena.py --profile configs/benchmarks/fast_validation_profile.yaml --purge-hf-cache-between-models
uv run a100-report results/runs/<run_id>
```

---

## 4. Supported Hardware Tiers & Model Matrix

| Colab / Server Tier | Guard Status (`a100-guard`) | Config Directory | Mistral 5 Nano (95B / A6.7B) | Qwen3.8-27B | Qwen4-35B-A3B |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A100 80GB (`sm_80`)** | `A100_80GB_NATIVE` | `configs/models/a100_80gb/` | SM80-patched `vLLM` + `hf_stream` + `PIECEWISE` | Stock `vLLM` (`BF16`) + `runai_streamer` | Stock `vLLM` (`MXFP4`, `fp8` KV, Engram CPU offload) |
| **G4 96GB (`RTX PRO 6000 Blackwell, sm_120`)** | `G4_BLACKWELL_96GB_NATIVE` | `configs/models/g4_blackwell_96gb/` | Stock `vLLM` (`load-format mistral`) | Stock `vLLM` (`BF16`) + `runai_streamer` | Stock `vLLM` (`FP8`, `--moe-backend marlin`, Engram CPU offload) |
| **A100 40GB** *(explicit opt-in)* | `FALLBACK_A100_40GB_USER_APPROVED` | `configs/models/fallback_40gb/` | `llama-server --moe-cache-fit` (`UD-Q4_K_XL`, no MTP) | `llama-server` (`UD-Q4_K_XL`, 32K) | `llama-server` (`UD-Q4_K_XL`, `-ot per_layer_token_embd=CPU`, MTP=2) |
| **L4 / T4 / other** | Abort (`exit 43`) + unassign | — | Rejected automatically to protect CCUs | — | — |

---

## 5. Public Reference & Availability Notes

- **Public repository:** `iheb24/inference-google-collab` is public and Apache-2.0 licensed. All 3 notebooks clone directly without a `GITHUB_TOKEN` (and automatically support `GITHUB_TOKEN` if you fork the repo privately).
- **Colab availability vs. personal GCP quotas:** Colab Pro's **A100 + High-RAM** and **G4 GPU** pools are separate from personal GCP quotas (which are commonly capped at 1× 24 GB GPU globally). Google Colab Support does not reserve consumer Pro SKUs—retry off-peak (~06:00–12:00 UTC / 07:00–13:00 CET) for A100 80GB, use **G4 96GB**, or run the same stack on dedicated zero-quota GPU clouds via [deploy/bare-metal/docker-compose.yml](deploy/bare-metal/docker-compose.yml).

---

## 6. CLI Reference & Documentation Map

- `uv run a100-guard` — 3-tier hardware guard with explicit `APPROVE-40GB` gate
- `uv run a100-serve --config <yaml> --dry-run` — resolve & inspect launch commands (`HF_XET_HIGH_PERFORMANCE=1`, scrubbed `hf_transfer`)
- `uv run a100-bench` (or [scripts/run_a100_g4_arena.py](scripts/run_a100_g4_arena.py)) — full Triad benchmark runner
- `uv run a100-report <run_dir>` — verify SHA-256 provenance manifest & render Markdown + PNG charts
- `uv run a100-chat --base-url <url> --api-key <key>` — interactive streaming chat client
- `uv run a100-validate-cpu` — 7-stage offline CPU, pointer & repo-hygiene validation suite

Deep-dive docs:
- [docs/state-of-a100-late-2026.md](docs/state-of-a100-late-2026.md) — `sm_80` vs Hopper/Blackwell, Marlin kernels, `PIECEWISE` graphs, MTP, Engram UVA, `hf_xet`
- [docs/colab-to-bare-metal.md](docs/colab-to-bare-metal.md) — 4 virtualization gaps, SXM4 vs PCIe, Docker Compose, NVMe + NUMA tuning
- [docs/benchmark-credibility.md](docs/benchmark-credibility.md) — Provenance manifest, telemetry throttling checks, cache-busting, 20-prompt quality gate
