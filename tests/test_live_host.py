"""Tests for live hosting helpers, Pinggy URL extraction, API key redaction, and a100-chat client."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from a100_arena.chat_client import normalize_base_url, stream_chat_turn
from a100_arena.config import load_model_config
from a100_arena.launcher import _redact_api_key, build_launch_command
from a100_arena.live_host import (
    extract_pinggy_url,
    format_client_snippets,
    generate_temp_api_key,
    resolve_mistral5_config_for_tier,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_generate_temp_api_key_unique_and_unambiguous():
    k1 = generate_temp_api_key()
    k2 = generate_temp_api_key()
    assert k1.startswith("sk-mistral5-")
    assert len(k1) >= 44
    assert k1 != k2
    for key in (k1, k2):
        suffix = key.removeprefix("sk-mistral5-")
        assert not any(ch in suffix for ch in "0O1Il")


def test_extract_pinggy_url():
    pinggy_sample = (
        "You are authenticated as anonymous\n"
        "https://dashboard.pinggy.io\n"
        "https://xyz-123.a.free.pinggy.link\n"
        "https://pinggy.io\n"
    )
    assert extract_pinggy_url(pinggy_sample) == "https://xyz-123.a.free.pinggy.link"
    assert extract_pinggy_url("https://dashboard.pinggy.io https://pinggy.io") is None


def test_resolve_mistral5_config_for_all_tiers():
    p80 = resolve_mistral5_config_for_tier("A100_80GB_NATIVE", REPO_ROOT)
    pg4 = resolve_mistral5_config_for_tier("G4_BLACKWELL_96GB_NATIVE", REPO_ROOT)
    p40 = resolve_mistral5_config_for_tier("FALLBACK_A100_40GB_USER_APPROVED", REPO_ROOT)
    assert p80.is_file() and "a100_80gb" in str(p80)
    assert pg4.is_file() and "g4_blackwell_96gb" in str(pg4)
    assert p40.is_file() and "fallback_40gb" in str(p40)
    with pytest.raises(ValueError, match="Unsupported tier_status"):
        resolve_mistral5_config_for_tier("UNKNOWN", REPO_ROOT)


def test_api_key_injection_and_log_redaction():
    secret = "sk-mistral5-SUPERSECRETTOKEN"
    for rel in (
        "configs/models/a100_80gb/mistral5_nano.yaml",
        "configs/models/g4_blackwell_96gb/mistral5_nano.yaml",
        "configs/models/fallback_40gb/mistral5_nano_llamacpp_40gb.yaml",
    ):
        cfg = load_model_config(REPO_ROOT / rel)
        cmd, _, _ = build_launch_command(cfg, mtp_enabled=False, api_key=secret)
        assert "--api-key" in cmd
        assert secret in cmd
        redacted = _redact_api_key(cmd, secret)
        assert secret not in redacted
        assert "<REDACTED_API_KEY>" in redacted


def test_format_client_snippets_has_only_chat_cli_and_clean_curl():
    out = format_client_snippets(
        "https://demo-1.a.free.pinggy.link/v1", "sk-mistral5-abc", "mistral5-nano-40gb"
    )
    assert "uv run a100-chat" in out
    assert '"stream":false' in out
    assert "jq -r '.choices[0].message.content'" in out
    assert "Bearer sk-mistral5-abc" in out
    assert "mistral5-nano-40gb" in out
    assert "import json, httpx" not in out
    assert "from openai import" not in out


def test_chat_client_handles_reasoning_empty_choices_and_timings():
    events = [
        {"choices": [{"delta": {"reasoning_content": "Hmm "}}]},
        {"choices": [{"delta": {"content": "\n\nHello "}}]},
        {"choices": [{"delta": {"content": "world!"}}]},
        {"choices": [], "timings": {"predicted_n": 120, "predicted_per_second": 70.3}},
    ]
    sse_bytes = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_bytes.encode("utf-8"),
        )

    res = stream_chat_turn(
        base_url="http://mock.local/v1",
        api_key="sk-test",
        model_name="mistral5-nano-40gb",
        messages=[{"role": "user", "content": "hi"}],
        console=Console(quiet=True),
        prompt_prefix="[bold cyan]Model >[/bold cyan] ",
        transport=httpx.MockTransport(handler),
    )
    assert res["content"] == "Hello world!"
    assert res["reasoning"] == "Hmm "
    assert res["output_tokens"] == 120
    assert res["tok_per_s"] == 70.3


def test_normalize_base_url():
    expected = "https://demo.run.pinggy-free.link/v1"
    assert normalize_base_url("https://demo.run.pinggy-free.link") == expected
    assert normalize_base_url("https://demo.run.pinggy-free.link/") == expected
    assert normalize_base_url("https://demo.run.pinggy-free.link/v1") == expected
    assert normalize_base_url("https://demo.run.pinggy-free.link/v1/chat/completions") == expected
    assert normalize_base_url("https://demo.run.pinggy-free.link/v1/models") == expected
