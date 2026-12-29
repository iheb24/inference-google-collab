"""Tests for launch command generation, MTP toggling, bare-metal overrides, and env hygiene."""

from pathlib import Path

from a100_arena.config import load_model_config
from a100_arena.launcher import build_launch_command

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_mistral5_colab_vs_bare_metal_and_mtp_toggle():
    cfg = load_model_config(REPO_ROOT / "configs" / "models" / "a100_80gb" / "mistral5_nano.yaml")

    cmd_on, env, warnings = build_launch_command(
        cfg,
        mtp_enabled=True,
        bare_metal=False,
        base_env={"HF_HUB_ENABLE_HF_TRANSFER": "1", "PATH": "/usr/bin"},
    )
    assert "a100_arena.mistral5_a100_entry" in cmd_on
    assert "hf_stream" in cmd_on
    assert "--speculative-config" in cmd_on
    assert env["HF_XET_HIGH_PERFORMANCE"] == "1"
    assert "HF_HUB_ENABLE_HF_TRANSFER" not in env
    assert any("deprecated" in w.lower() for w in warnings)

    cmd_off, _, _ = build_launch_command(cfg, mtp_enabled=False, bare_metal=False)
    assert "--speculative-config" not in cmd_off

    cmd_bm, _, _ = build_launch_command(cfg, mtp_enabled=True, bare_metal=True)
    assert cmd_bm[0:2] == ["vllm", "serve"]
    assert "xfalcox/NemoChonk-Nano-95B-A7B-Preview-Ampere-Mixed" in cmd_bm
    assert "runai_streamer" in cmd_bm
    assert "hf_stream" not in cmd_bm


def test_qwen4_stock_vllm_flags():
    cfg = load_model_config(REPO_ROOT / "configs" / "models" / "a100_80gb" / "qwen4_35b_a3b.yaml")
    cmd, env, _ = build_launch_command(cfg, mtp_enabled=True, port=8001)
    assert cmd[0:2] == ["vllm", "serve"]
    assert "--port" in cmd and "8001" in cmd
    assert "--engram-config" in cmd
    assert "fp8" in cmd
    assert "--speculative-config" in cmd
    assert env["HF_XET_HIGH_PERFORMANCE"] == "1"


def test_40gb_llamacpp_fallback_command():
    cfg = load_model_config(
        REPO_ROOT / "configs" / "models" / "fallback_40gb" / "mistral5_nano_llamacpp_40gb.yaml"
    )
    cmd, _, warnings = build_launch_command(cfg, mtp_enabled=False)
    assert cmd[0] == "llama-server"
    assert "--moe-cache-fit" in cmd
    assert "--cache-ram" in cmd
    assert any("UD-Q4_K_XL" in a for a in cmd)
    assert any("llama-server" in w for w in warnings)
