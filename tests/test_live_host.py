"""Tests for live hosting helpers, API key injection, and log redaction."""

from pathlib import Path

import pytest

from a100_arena.config import load_model_config
from a100_arena.launcher import _redact_api_key, build_launch_command
from a100_arena.live_host import (
    extract_trycloudflare_url,
    format_client_snippets,
    generate_temp_api_key,
    resolve_mistral5_config_for_tier,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_generate_temp_api_key_unique_and_prefixed():
    k1 = generate_temp_api_key()
    k2 = generate_temp_api_key()
    assert k1.startswith("sk-mistral5-")
    assert len(k1) >= 40
    assert k1 != k2


def test_extract_trycloudflare_url():
    sample = "2026-12-29 INF |  https://silver-llama-42.trycloudflare.com   |"
    assert extract_trycloudflare_url(sample) == "https://silver-llama-42.trycloudflare.com"
    assert extract_trycloudflare_url("https://api.trycloudflare.com/tunnel") is None
    assert extract_trycloudflare_url("no tunnel yet") is None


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


def test_format_client_snippets_includes_url_key_model():
    out = format_client_snippets("https://demo-1.trycloudflare.com/v1", "sk-mistral5-abc", "mistral5-nano")
    assert "https://demo-1.trycloudflare.com/v1/chat/completions" in out
    assert "Bearer sk-mistral5-abc" in out
    assert 'model="mistral5-nano"' in out
