"""Validate all model configs, benchmark profiles, and SM80 safety constraints."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from a100_arena.config import ModelConfig, load_arena_profile, load_model_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_80gb_configs_load_and_have_sm80_flags():
    configs_dir = REPO_ROOT / "configs" / "models" / "a100_80gb"
    paths = sorted(configs_dir.glob("*.yaml"))
    assert len(paths) == 3

    loaded = {p.stem: load_model_config(p) for p in paths}

    # Mistral 5 Nano
    m5 = loaded["mistral5_nano"]
    assert m5.backend == "patched_vllm_hf_stream"
    assert any("PIECEWISE" in a for a in m5.vllm_args)
    assert m5.mtp_speculative_config is not None
    assert m5.mtp_speculative_config.num_speculative_tokens == 3
    assert m5.bare_metal_override is not None
    assert "Ampere-Mixed" in m5.bare_metal_override.model_repo

    # Qwen3.8-27B BF16 baseline
    q38 = loaded["qwen3_8_27b_bf16"]
    assert q38.backend == "stock_vllm"
    assert "bfloat16" in q38.vllm_args
    assert "runai_streamer" in q38.vllm_args

    # Qwen4-35B-A3B Engram CPU offload + FP8 KV (no nvfp4)
    q4 = loaded["qwen4_35b_a3b"]
    assert q4.backend == "stock_vllm"
    assert "--kv-cache-dtype" in q4.vllm_args
    idx = q4.vllm_args.index("--kv-cache-dtype")
    assert q4.vllm_args[idx + 1] == "fp8"
    assert any("cpu_offload" in a and "true" in a for a in q4.vllm_args)


def test_all_40gb_fallback_configs_load_and_tag_warnings():
    configs_dir = REPO_ROOT / "configs" / "models" / "fallback_40gb"
    paths = sorted(configs_dir.glob("*.yaml"))
    assert len(paths) == 3
    for p in paths:
        cfg = load_model_config(p)
        assert cfg.tier == "fallback_40gb"
        assert cfg.engine_warning


def test_nvfp4_kv_cache_rejected_on_sm80():
    with pytest.raises(ValidationError, match="nvfp4"):
        ModelConfig(
            id="bad_model",
            display_name="Bad NVFP4 Model",
            model_repo="org/model",
            served_model_name="bad",
            estimated_vram_gb=20.0,
            vllm_args=["--kv-cache-dtype", "nvfp4"],
        )


def test_no_nvfp4_anywhere_in_yaml_configs():
    for path in (REPO_ROOT / "configs" / "models").rglob("*.yaml"):
        cfg = load_model_config(path)
        for arg in [*cfg.vllm_args, *cfg.llamacpp_args]:
            assert "nvfp4" not in arg.lower(), f"Found nvfp4 arg {arg!r} in {path}"
        if cfg.bare_metal_override:
            for arg in cfg.bare_metal_override.extra_vllm_args:
                assert "nvfp4" not in arg.lower(), f"Found nvfp4 arg {arg!r} in {path}"


def test_arena_profile_loads():
    profile = load_arena_profile(REPO_ROOT / "configs" / "benchmarks" / "arena_profile.yaml")
    assert profile.concurrency_sweep.concurrencies == [1, 4, 16, 32]
    assert profile.concurrency_sweep.bust_prefix_cache is True
    assert profile.mtp_ablation.enabled is True
    assert profile.slos.ttft_ms == 1500.0
    assert profile.slos.tpot_ms == 40.0
