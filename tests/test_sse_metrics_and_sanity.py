"""Tests for SSE streaming metrics, Goodput, 20-prompt sanity eval, provenance, and reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from a100_arena.config import SLOConfig
from a100_arena.provenance import build_provenance_manifest, verify_provenance_manifest
from a100_arena.report import generate_report
from a100_arena.sanity_eval import load_sanity_dataset, strip_thinking_blocks, verify_item
from a100_arena.sse_bench import make_synthetic_prompt, percentile, run_sse_sweep

REPO_ROOT = Path(__file__).resolve().parent.parent


class _SSEByteStream(httpx.AsyncByteStream):
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens

    async def __aiter__(self):
        for tok in self._tokens:
            chunk = {"choices": [{"delta": {"content": tok}}]}
            yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
        usage_chunk = {"choices": [], "usage": {"completion_tokens": len(self._tokens)}}
        yield f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        return


def _mock_sse_handler(request: httpx.Request) -> httpx.Response:
    assert request.url.path == "/v1/chat/completions"
    tokens = ["Ampere", " SM80", " runs", " Marlin", " kernels."]
    return httpx.Response(
        status_code=200,
        headers={"Content-Type": "text/event-stream"},
        stream=_SSEByteStream(tokens),
    )


def test_percentile_linear_interpolation():
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 0) == 10.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 100) == 40.0
    assert percentile([], 99) == 0.0


def test_prefix_cache_bust_nonces_are_unique():
    p1 = make_synthetic_prompt(64, bust_prefix_cache=True, seed_idx=0)
    p2 = make_synthetic_prompt(64, bust_prefix_cache=True, seed_idx=0)
    assert p1.startswith("[run-nonce-")
    assert p1 != p2

    p3 = make_synthetic_prompt(64, bust_prefix_cache=False, seed_idx=0)
    assert not p3.startswith("[run-nonce-")


async def test_sse_sweep_against_mock_server():
    transport = httpx.MockTransport(_mock_sse_handler)
    summary = await run_sse_sweep(
        base_url="http://mock-vllm.local",
        model_name="mock-model",
        concurrency=2,
        num_prompts=4,
        input_tokens=32,
        output_tokens=5,
        slos=SLOConfig(ttft_ms=1500.0, tpot_ms=40.0, itl_ms=45.0),
        bust_prefix_cache=True,
        transport=transport,
    )

    assert summary.completed_requests == 4
    assert summary.failed_requests == 0
    assert summary.output_throughput_tps > 0
    assert summary.goodput_pct == 100.0
    assert summary.ttft_p50_ms >= 0


async def test_sse_sweep_reads_llamacpp_timings_and_reasoning():
    class _LlamaTimingsStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"reasoning":"think step"}}]}\n\n'
            yield b'data: {"choices":[{"delta":{"content":"done"}}]}\n\n'
            yield b'data: {"choices":[{"finish_reason":"stop","delta":{}}],"timings":{"predicted_n":205}}\n\n'
            yield b"data: [DONE]\n\n"

        async def aclose(self) -> None:
            return

    def _handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={"Content-Type": "text/event-stream"},
            stream=_LlamaTimingsStream(),
        )

    summary = await run_sse_sweep(
        base_url="http://mock-llama.local",
        model_name="mistral5-nano-40gb",
        concurrency=1,
        num_prompts=1,
        input_tokens=32,
        output_tokens=205,
        slos=SLOConfig(ttft_ms=1500.0, tpot_ms=40.0, itl_ms=45.0),
        transport=httpx.MockTransport(_handler),
    )
    assert summary.completed_requests == 1
    assert summary.output_throughput_tps > 100.0  # 205 predicted_n counted in full


def test_strip_thinking_blocks():
    assert strip_thinking_blocks("<think>chain of thought</think>\n398") == "398"
    assert strip_thinking_blocks("[THINK]reasoning[/THINK]\n{\"arch\":\"AMPERE\"}") == '{"arch":"AMPERE"}'
    assert strip_thinking_blocks("plain text") == "plain text"


def test_sanity_dataset_schema_and_verifiers():
    dataset_path = REPO_ROOT / "prompts" / "sanity_eval_20.jsonl"
    items = load_sanity_dataset(dataset_path)
    assert len(items) == 20
    counts: dict[str, int] = {}
    for item in items:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    assert counts == {"math": 5, "coding": 5, "tool_calling": 5, "constraints": 5}

    # Test representative verifier checks
    by_id = {it["id"]: it for it in items}
    assert verify_item(by_id["math_01"], {"content": "398"})[0] is True
    assert verify_item(by_id["math_01"], {"content": "399"})[0] is False
    assert (
        verify_item(
            by_id["code_01"],
            {
                "content": (
                    "```python\n"
                    "def fib(n: int) -> int:\n"
                    "    a, b = 0, 1\n"
                    "    for _ in range(n):\n"
                    "        a, b = b, a + b\n"
                    "    return a\n"
                    "```"
                )
            },
        )[0]
        is True
    )
    assert (
        verify_item(
            by_id["tool_01"],
            {
                "tool_calls": [
                    {
                        "function": {
                            "name": "query_gpu_telemetry",
                            "arguments": '{"host":"gpu-node-01","metrics":["temp"]}',
                        }
                    }
                ]
            },
        )[0]
        is True
    )
    assert (
        verify_item(by_id["const_01"], {"content": '{"gpu":"A100","arch":"SM80","vram_gb":80}'})[0]
        is True
    )
    assert (
        verify_item(by_id["const_02"], {"content": "- one\n- two\n- three"})[0] is True
    )
    assert (
        verify_item(
            by_id["const_03"],
            {"content": "PagedAttention partitions key value memory into noncontiguous blocks."},
        )[0]
        is True
    )
    assert (
        verify_item(by_id["const_04"], {"content": '{"ttft_ms":1500,"tpot_ms":40}'})[0] is True
    )


def test_provenance_manifest_tamper_detection_and_report_generation(tmp_path: Path):
    sample_result = {
        "model_id": "qwen3_8_27b_bf16",
        "display_name": "Qwen3.8-27B (Unquantized Dense BF16)",
        "backend": "stock_vllm",
        "cold_start_seconds": {"mtp_on": 112.4, "mtp_off": 108.1},
        "concurrency_sweep": [
            {
                "concurrency": 1,
                "output_throughput_tps": 42.0,
                "request_throughput_rps": 0.1,
                "goodput_rps": 0.1,
                "goodput_pct": 100.0,
                "ttft_p50_ms": 180.0,
                "ttft_p99_ms": 210.0,
                "tpot_p50_ms": 23.0,
                "tpot_p99_ms": 25.0,
                "itl_p99_ms": 26.0,
            },
            {
                "concurrency": 8,
                "output_throughput_tps": 215.5,
                "request_throughput_rps": 0.5,
                "goodput_rps": 0.48,
                "goodput_pct": 96.0,
                "ttft_p50_ms": 340.0,
                "ttft_p99_ms": 480.0,
                "tpot_p50_ms": 28.0,
                "tpot_p99_ms": 34.0,
                "itl_p99_ms": 38.0,
            },
        ],
        "mtp_ablation": {
            "enabled": True,
            "mtp_on": [{"concurrency": 1, "output_throughput_tps": 42.0}],
            "mtp_off": [{"concurrency": 1, "output_throughput_tps": 21.0}],
        },
        "sanity_eval": {
            "total_passed": 19,
            "total_items": 20,
            "accuracy_pct": 95.0,
            "by_category": {
                "math": {"passed": 5, "total": 5},
                "coding": {"passed": 5, "total": 5},
                "tool_calling": {"passed": 4, "total": 5},
                "constraints": {"passed": 5, "total": 5},
            },
        },
    }
    res_file = tmp_path / "result_qwen3_8_27b_bf16.json"
    res_file.write_text(json.dumps(sample_result, indent=2), encoding="utf-8")

    manifest = build_provenance_manifest(
        tier_status="A100_80GB_NATIVE",
        hardware={"gpu_name": "NVIDIA A100-SXM4-80GB", "vram_mib": 81920, "gpu_uuid": "GPU-123"},
        result_files=[res_file],
        sanity_dataset_path=REPO_ROOT / "prompts" / "sanity_eval_20.jsonl",
        repo_root=REPO_ROOT,
    )
    m_path = tmp_path / "provenance_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    ok, errors = verify_provenance_manifest(m_path)
    assert ok is True
    assert errors == []

    report_path = generate_report(tmp_path)
    md = report_path.read_text(encoding="utf-8")
    assert "A100_80GB_NATIVE" in md
    assert "Integrity Check:** `PASS`" in md
    assert "**2.00x**" in md
    assert (tmp_path / "pareto_ttft_vs_throughput.png").is_file()
    assert (tmp_path / "itl_vs_concurrency.png").is_file()
    assert (tmp_path / "mtp_ablation_speedup.png").is_file()

    # Tamper detection
    res_file.write_text(res_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    ok_after, errors_after = verify_provenance_manifest(m_path)
    assert ok_after is False
    assert any("SHA-256 mismatch" in e for e in errors_after)
