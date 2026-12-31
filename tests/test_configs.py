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
        assert cfg.backend == "llamacpp_server"
        assert "--no-mmproj" in cfg.llamacpp_args
        assert cfg.engine_warning
    m40 = load_model_config(configs_dir / "mistral5_nano_llamacpp_40gb.yaml")
    assert "--moe-cache-fit" in m40.llamacpp_args
    assert m40.startup_timeout_s == 1200.0
    assert m40.mtp_speculative_config is None
    q4_40 = load_model_config(configs_dir / "qwen4_35b_a3b_llamacpp_40gb.yaml")
    assert "-ot" in q4_40.llamacpp_args and "per_layer_token_embd=CPU" in q4_40.llamacpp_args
    assert q4_40.mtp_speculative_config is not None
    assert q4_40.mtp_speculative_config.num_speculative_tokens == 2
    q38_40 = load_model_config(configs_dir / "qwen3_8_27b_llamacpp_40gb.yaml")
    assert "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL" in q38_40.llamacpp_args


def test_all_g4_blackwell_configs_load():
    configs_dir = REPO_ROOT / "configs" / "models" / "g4_blackwell_96gb"
    paths = sorted(configs_dir.glob("*.yaml"))
    assert len(paths) == 3
    for p in paths:
        cfg = load_model_config(p)
        assert cfg.tier == "g4_blackwell_96gb"
        assert cfg.backend == "stock_vllm"
    # Verify nvfp4 KV is permitted on Blackwell sm_120 schema
    nvfp4_cfg = ModelConfig(
        id="g4_nvfp4",
        display_name="G4 NVFP4",
        tier="g4_blackwell_96gb",
        model_repo="org/model",
        served_model_name="g4-nvfp4",
        estimated_vram_gb=25.0,
        vllm_args=["--kv-cache-dtype", "nvfp4"],
    )
    assert nvfp4_cfg.tier == "g4_blackwell_96gb"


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

    fast = load_arena_profile(REPO_ROOT / "configs" / "benchmarks" / "fast_validation_profile.yaml")
    assert fast.concurrency_sweep.concurrencies == [1, 8, 32]
    assert fast.mtp_ablation.enabled is True
