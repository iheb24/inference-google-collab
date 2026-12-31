"""Native async OpenAI SSE streaming benchmark engine with SLO Goodput & cache-busting."""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from a100_arena.config import SLOConfig


def percentile(values: list[float], p: float) -> float:
    """Linear interpolation percentile (matching numpy default)."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (p / 100.0) * (len(sorted_vals) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    weight = rank - low
    return sorted_vals[low] * (1.0 - weight) + sorted_vals[high] * weight


def make_synthetic_prompt(target_tokens: int, *, bust_prefix_cache: bool, seed_idx: int) -> str:
    """Generate a repeatable ~target_tokens prompt with optional UUID prefix-cache nonce."""
    nonce_header = f"[run-nonce-{uuid.uuid4().hex}-idx-{seed_idx}] " if bust_prefix_cache else ""
    filler_unit = (
        "Analyze Ampere SM80 memory bandwidth, PagedAttention block tables, and MoE expert routing "
        "trade-offs for long-context serving. "
    )
    # Rough approximation (~4 chars/token) sufficient for cross-model relative sweeps.
    approx_chars = max(64, target_tokens * 4)
    repeats = max(1, approx_chars // len(filler_unit))
    body = (filler_unit * repeats)[:approx_chars]
    return (
        f"{nonce_header}{body}\n\n"
        "Provide a structured, concise technical summary covering key bottlenecks."
    )


@dataclass
class RequestSample:
    ok: bool
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    e2el_ms: float = 0.0
    itl_list_ms: list[float] | None = None
    output_tokens: int = 0
    error: str | None = None


@dataclass
class SweepSummary:
    concurrency: int
    input_tokens_target: int
    output_tokens_target: int
    num_prompts: int
    completed_requests: int
    failed_requests: int
    duration_s: float
    request_throughput_rps: float
    output_throughput_tps: float
    goodput_rps: float
    goodput_pct: float
    slo_ttft_ms: float
    slo_tpot_ms: float
    ttft_p50_ms: float
    ttft_p90_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p90_ms: float
    tpot_p99_ms: float
    itl_p50_ms: float
    itl_p90_ms: float
    itl_p99_ms: float
    e2el_p50_ms: float
    e2el_p90_ms: float
    e2el_p99_ms: float
    engine: str = "sse_native"
    bust_prefix_cache: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_stream_delta_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    return (
        (delta.get("content") or "")
        + (delta.get("reasoning_content") or "")
        + (delta.get("reasoning") or "")
    )


async def _send_streaming_request(
    client: httpx.AsyncClient,
    url: str,
    model_name: str,
    prompt: str,
    output_tokens: int,
    semaphore: asyncio.Semaphore,
    timeout_s: float,
) -> RequestSample:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with semaphore:
        t_start = time.perf_counter()
        t_first: float | None = None
        t_prev: float | None = None
        itl_list: list[float] = []
        chunk_tokens = 0
        usage_tokens: int | None = None

        try:
            async with client.stream("POST", url, json=payload, timeout=timeout_s) as resp:
                if resp.status_code != 200:
                    err_body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                    return RequestSample(ok=False, error=f"HTTP {resp.status_code}: {err_body}")

                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    usage = event.get("usage")
                    if isinstance(usage, dict) and usage.get("completion_tokens"):
                        usage_tokens = int(usage["completion_tokens"])
                    timings = event.get("timings")
                    if usage_tokens is None and isinstance(timings, dict) and timings.get("predicted_n"):
                        usage_tokens = int(timings["predicted_n"])

                    text = _extract_stream_delta_text(event)
                    if text:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        elif t_prev is not None:
                            itl_list.append((now - t_prev) * 1000.0)
                        t_prev = now
                        chunk_tokens += 1

            t_end = time.perf_counter()
            if t_first is None:
                return RequestSample(ok=False, error="Stream finished without content tokens")

            out_toks = usage_tokens if usage_tokens is not None else chunk_tokens
            ttft_ms = (t_first - t_start) * 1000.0
            e2el_ms = (t_end - t_start) * 1000.0
            decode_ms = max(0.0, (t_end - t_first) * 1000.0)
            tpot_ms = decode_ms / max(1, out_toks - 1) if out_toks > 1 else 0.0
            return RequestSample(
                ok=True,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                e2el_ms=e2el_ms,
                itl_list_ms=itl_list,
                output_tokens=out_toks,
            )
        except Exception as exc:
            return RequestSample(ok=False, error=str(exc))


async def run_sse_sweep(
    *,
    base_url: str,
    model_name: str,
    concurrency: int,
    num_prompts: int,
    input_tokens: int,
    output_tokens: int,
    slos: SLOConfig,
    bust_prefix_cache: bool = True,
    timeout_s: float = 180.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> SweepSummary:
    """Execute a bounded-concurrency OpenAI SSE sweep and aggregate p50/p90/p99 + Goodput."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    semaphore = asyncio.Semaphore(concurrency)
    prompts = [
        make_synthetic_prompt(input_tokens, bust_prefix_cache=bust_prefix_cache, seed_idx=i)
        for i in range(num_prompts)
    ]

    limits = httpx.Limits(
        max_connections=max(64, concurrency * 2), max_keepalive_connections=concurrency
    )
    t0 = time.perf_counter()
    async with httpx.AsyncClient(limits=limits, transport=transport) as client:
        tasks = [
            _send_streaming_request(
                client=client,
                url=url,
                model_name=model_name,
                prompt=p,
                output_tokens=output_tokens,
                semaphore=semaphore,
                timeout_s=timeout_s,
            )
            for p in prompts
        ]
        samples = await asyncio.gather(*tasks)
    duration_s = max(1e-6, time.perf_counter() - t0)

    ok_samples = [s for s in samples if s.ok]
    failed = len(samples) - len(ok_samples)
    ttfts = [s.ttft_ms for s in ok_samples]
    tpots = [s.tpot_ms for s in ok_samples]
    e2els = [s.e2el_ms for s in ok_samples]
    itls = [v for s in ok_samples if s.itl_list_ms for v in s.itl_list_ms]
    total_out_tokens = sum(s.output_tokens for s in ok_samples)

    good_count = sum(1 for s in ok_samples if s.ttft_ms <= slos.ttft_ms and s.tpot_ms <= slos.tpot_ms)

    return SweepSummary(
        concurrency=concurrency,
        input_tokens_target=input_tokens,
        output_tokens_target=output_tokens,
        num_prompts=num_prompts,
        completed_requests=len(ok_samples),
        failed_requests=failed,
        duration_s=round(duration_s, 3),
        request_throughput_rps=round(len(ok_samples) / duration_s, 3),
        output_throughput_tps=round(total_out_tokens / duration_s, 2),
        goodput_rps=round(good_count / duration_s, 3),
        goodput_pct=round((good_count / num_prompts) * 100.0, 2) if num_prompts else 0.0,
        slo_ttft_ms=slos.ttft_ms,
        slo_tpot_ms=slos.tpot_ms,
        ttft_p50_ms=round(percentile(ttfts, 50), 2),
        ttft_p90_ms=round(percentile(ttfts, 90), 2),
        ttft_p99_ms=round(percentile(ttfts, 99), 2),
        tpot_p50_ms=round(percentile(tpots, 50), 2),
        tpot_p90_ms=round(percentile(tpots, 90), 2),
        tpot_p99_ms=round(percentile(tpots, 99), 2),
        itl_p50_ms=round(percentile(itls, 50), 2),
        itl_p90_ms=round(percentile(itls, 90), 2),
        itl_p99_ms=round(percentile(itls, 99), 2),
        e2el_p50_ms=round(percentile(e2els, 50), 2),
        e2el_p90_ms=round(percentile(e2els, 90), 2),
        e2el_p99_ms=round(percentile(e2els, 99), 2),
        engine="sse_native",
        bust_prefix_cache=bust_prefix_cache,
    )
