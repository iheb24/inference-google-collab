# Benchmark Credibility & Auditability Methodology

Public GPU benchmarks often fail basic scrutiny because of silent prefix-cache hits, unlogged thermal throttling, apples-to-oranges engine mixes, or missing quality checks after aggressive quantization/backport patches. This harness implements six safeguards by default.

---

## 1. Tamper-Evident Provenance Manifest (`provenance_manifest.json`)
Every `a100-bench` run writes a canonical JSON manifest containing:
- **Exact Hardware Identity:** GPU name, UUID, VRAM (`MiB`), `power_limit_w`, driver version, VBIOS, P-state, max SM/mem clocks, and host RAM (`GiB`).
- **Explicit Tier Stamp:** `A100_80GB_NATIVE`, `G4_BLACKWELL_96GB_NATIVE`, or `FALLBACK_A100_40GB_USER_APPROVED` — 40 GB fallback and Blackwell G4 runs can never masquerade as native A100 80 GB results.
- **Software Versions & Git SHA:** Python, PyTorch, vLLM, Triton, `huggingface_hub`, `hf_xet`, `HF_XET_HIGH_PERFORMANCE`, and whether deprecated `HF_HUB_ENABLE_HF_TRANSFER` was detected.
- **SHA-256 Integrity Hashes:** Hashes of `prompts/sanity_eval_20.jsonl`, every `result_*.json` file, and a self-hash (`manifest_sha256`) verified automatically by `a100-report`.

## 2. Background Power, VRAM & Throttle Telemetry
During every model run, `GpuTelemetrySampler` polls `nvidia-smi` every 2 seconds for:
- `power.draw` (min / mean / peak Watts)
- `temperature.gpu` (peak °C)
- `memory.used` (peak MiB)
- `clocks.sm` (mean MHz)
- `clocks_event_reasons.active` (flags thermal/power/SW-cap throttling events in the final Markdown report)

## 3. Cold Automatic Prefix Cache (APC) Isolation
With `bust_prefix_cache: true` (default in `configs/benchmarks/arena_profile.yaml`), every prompt begins with a unique `[run-nonce-<uuid>-idx-<i>]` prefix. This prevents repeated benchmark prompts from silently hitting vLLM's Automatic Prefix Cache and reporting artificially low `TTFT`.

## 4. Warmup Discard
The first 8 requests per server start (`warmup.num_requests: 8`) run and are discarded before any metrics are recorded, keeping Triton JIT compilation and CUDA allocator stabilization out of `p99` tails.

## 5. Percentile & SLO Goodput Metrics
Averages hide tail latency. The native async OpenAI SSE harness (`src/a100_arena/sse_bench.py`) records `p50`, `p90`, and `p99` for `TTFT`, `TPOT`, `ITL`, and `E2EL`, plus **Goodput** (`req/s` and `%` meeting *both* `TTFT <= 1500 ms` and `TPOT <= 40 ms`). Identical client logic runs against all three models.

## 6. 20-Prompt Quality & Tool-Call Sanity Gate
When applying SM80 patches or quantization formats to Hopper-native models, silent numerical regressions can break reasoning or tool calls while still streaming fast tokens. `prompts/sanity_eval_20.jsonl` deterministically scores:
- 5 math/reasoning problems (`exact_number`)
- 5 Python coding tasks executed in an isolated `-I` subprocess with 3s timeout (`python_assert`)
- 5 OpenAI function/tool-calling tasks (`tool_call`)
- 5 strict JSON & formatting constraints (`json_keys`, `json_equals`, `exact_bullets`, `regex_constraints`)
