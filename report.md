# A100 & G4 vLLM Arena — Benchmark Report

## Provenance & Credibility Header

- **Tier Status:** `FALLBACK_A100_40GB_USER_APPROVED`
- **Benchmark Profile:** `configs/benchmarks/fast_validation_profile.yaml` (explicitly overriding the default 40GB `llamacpp_40gb_profile.yaml` to measure `c=[1, 8, 32]`)
- **Integrity Check:** `PASS`
- **Manifest SHA-256:** `99a20aebfcc1cf1ebe78affa84ecb371c8890f0a69cc86b9fa58dab1a25cfd64`
- **GPU:** `NVIDIA A100-SXM4-40GB` (`40960 MiB`, UUID `GPU-728f546f-0f48-a044-aa05-01af396e260c`)
- **Power Cap / Driver / VBIOS:** `400.0 W` | `580.82.07` | `92.00.45.00.03`
- **Host RAM:** `83.47 GiB`
- **Software Stack:** Python `3.13.18`, PyTorch `2.14.1+cu130`, vLLM `None`, Triton `3.8.0`, llama-server `version: 1.2.0-dev (build 1, commit f48be4f)`, `HF_XET_HIGH_PERFORMANCE=1`
- **Thermal/Power Throttling Detected:** `NO`
- **Git Commit:** `ce32cee8d5788954402c8ea5a82b59f1c040e0dc`
- **Timestamp (UTC):** `2026-12-31T12:22:31.313205+00:00` to `2026-12-31T12:55:18.870573+00:00` (32m 47s total)

> **WARNING:** This run executed on an explicitly user-approved **A100 40GB fallback** (`100% llama-server`). Do not compare these numbers directly against native A100 80GB or G4 96GB all-vLLM results.

## Cold-Start Weight Loading

| Model | Backend | MTP ON Load (s) | MTP OFF Load (s) |
| :--- | :--- | ---: | ---: |
| Mistral 5 Nano (`llama-server --moe-cache-fit`, 40GB Fallback) | `llamacpp_server` | 618.72 | — |
| Qwen3.8-27B (`llama-server UD-Q4_K_XL`, 40GB Fallback) | `llamacpp_server` | 130.14 | — |
| Qwen4-35B-A3B (`llama-server UD-Q4_K_XL` + CPU Engram, 40GB Fallback) | `llamacpp_server` | 184.19 | 8.65 |

## Concurrency Sweep & SLO Goodput Leaderboard

| Model | Conc | Tok/s | Req/s | Goodput (req/s) | Goodput (%) | TTFT p50/p99 (ms) | TPOT p50/p99 (ms) | ITL p99 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mistral 5 Nano (`--moe-cache-fit`) | 1 | 67.1 | 0.17 | 0.17 | 100.0% | 1129 / 1313 | 11.9 / 12.8 | 16.5 |
| Mistral 5 Nano (`--moe-cache-fit`) | 8 | 67.9 | 0.18 | 0.01 | 8.3% | 32161 / 40678 | 11.8 / 11.9 | 16.1 |
| Mistral 5 Nano (`--moe-cache-fit`) | 32 | 67.7 | 0.18 | 0.01 | 8.3% | 32363 / 62875 | 11.9 / 11.9 | 16.1 |
| Qwen3.8-27B (`UD-Q4_K_XL`) | 1 | 47.5 | 0.12 | 0.12 | 100.0% | 791 / 800 | 19.1 / 19.1 | 19.7 |
| Qwen3.8-27B (`UD-Q4_K_XL`) | 8 | 47.5 | 0.12 | 0.01 | 8.3% | 45306 / 57441 | 19.1 / 19.1 | 19.7 |
| Qwen3.8-27B (`UD-Q4_K_XL`) | 32 | 47.5 | 0.12 | 0.01 | 8.3% | 45375 / 88935 | 19.1 / 19.1 | 19.7 |
| Qwen4-35B-A3B (`UD-Q4_K_XL` + CPU Engram) | 1 | 131.9 | 0.34 | 0.34 | 100.0% | 382 / 386 | 6.6 / 7.2 | 26.5 |
| Qwen4-35B-A3B (`UD-Q4_K_XL` + CPU Engram) | 8 | 132.8 | 0.35 | 0.03 | 8.3% | 16235 / 20810 | 6.6 / 6.8 | 26.2 |
| Qwen4-35B-A3B (`UD-Q4_K_XL` + CPU Engram) | 32 | 132.3 | 0.34 | 0.03 | 8.3% | 16373 / 32065 | 6.6 / 6.9 | 26.4 |

## MTP Speculative Decoding Ablation (MTP=2 vs. MTP=off)

| Model | Conc | MTP OFF (tok/s) | MTP ON (tok/s) | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B (`UD-Q4_K_XL` + CPU Engram) | 1 | 99.4 | 132.4 | **1.33x** |
| Qwen4-35B-A3B (`UD-Q4_K_XL` + CPU Engram) | 8 | 99.2 | 134.2 | **1.35x** |

## 20-Prompt Deterministic Quality & Tool-Call Sanity

| Model | Overall | Math | Coding | Tool Calling | Constraints |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Mistral 5 Nano (`--moe-cache-fit`) | **20/20** (100.0%) | 5/5 | 5/5 | 5/5 | 5/5 |
| Qwen3.8-27B (`UD-Q4_K_XL`) | **20/20** (100.0%) | 5/5 | 5/5 | 5/5 | 5/5 |
| Qwen4-35B-A3B (`UD-Q4_K_XL` + CPU Engram) | **20/20** (100.0%) | 5/5 | 5/5 | 5/5 | 5/5 |

## Server Log Notes (`llama-server --moe-cache-fit`)

From the Mistral 5 Nano `llama-server` startup and slot timing log:

- **Memory layout:** `--moe-cache-fit` detected `50,677 MiB` total model weights against `40,013 MiB` free VRAM and `82,679 MiB` available RAM. It pinned `46,512 MiB` of routed experts in host RAM using Direct I/O (`-lm dio`) and allocated a **`30,018 MiB`** hot expert cache directly in A100 VRAM (`40,013 free - 4,379 model - 374 context - 4,145 compute - 1,024 margin - 72`).
- **Resolved flags:** `-cmoe --moe-cache-mib 30018 --moe-cache-host-mib 0 --moe-cache-cpu-share 0.00 -lm dio -t 6 -tb 6 -ub 8192 -b 8192`
- **Pure decode speed (1K context):** `82.5` to `84.4 tok/s` (`~11.85` to `12.04 ms/token`) after warmup, with `prompt eval` at `~800` to `825 tok/s` (`~1.07 s` for `~875` tokens).
- **Long-context probe (~13,458 prompt tokens):** Prompt prefill completed in **`6.30 s` (`2,135 tok/s`)**, and decode sustained **`76.1` to `77.2 tok/s`** (`~13.0 ms/token`).
- **20-prompt sanity eval:** Every prompt completed cleanly with zero truncations (`n_slots = 1`, `n_ctx_slot = 32768`), reaching `85.1 tok/s` peak on short coding outputs.

## Charts

The original generated charts from the Colab run (`pareto_ttft_vs_throughput.png`, `itl_vs_concurrency.png`, and `mtp_ablation_speedup.png`) are stored in Google Drive alongside the raw JSON files and `provenance_manifest.json`.
