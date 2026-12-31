"""Unit tests for the strict A100 80GB guard and explicit-approval 40GB fallback gate."""

from pathlib import Path

import pytest

from a100_arena.gpu_guard import (
    EXIT_CODE_40GB_REJECTED,
    EXIT_CODE_UNSUPPORTED,
    GuardAbortError,
    classify_tier,
    enforce_guard,
    probe_hardware,
)
from a100_arena.gpu_guard import main as guard_main

SMI_A100_80GB = (
    "NVIDIA A100-SXM4-80GB, GPU-80gb, 81920, 400.0, 550.90.07, 92.00.25.00.01, P0, 1410, 1593"
)
SMI_A100_40GB = (
    "NVIDIA A100-SXM4-40GB, GPU-40gb, 40960, 400.0, 550.90.07, 92.00.25.00.01, P0, 1410, 1215"
)
SMI_L4_24GB = "NVIDIA L4, GPU-l4, 23034, 72.0, 550.90.07, 95.04.58.00.00, P0, 2040, 6251"


def test_a100_80gb_passes_natively(tmp_path: Path):
    hw = probe_hardware(injected_csv=SMI_A100_80GB, host_ram_gib=167.0)
    assert classify_tier(hw) == "A100_80GB"
    decision = enforce_guard(hw, repo_root=tmp_path)
    assert decision.tier_status == "A100_80GB_NATIVE"
    assert decision.config_dir == tmp_path / "configs" / "models" / "a100_80gb"


def test_a100_40gb_aborts_without_explicit_approval(tmp_path: Path):
    hw = probe_hardware(injected_csv=SMI_A100_40GB, host_ram_gib=83.0)
    assert classify_tier(hw) == "A100_40GB"
    with pytest.raises(GuardAbortError) as exc_info:
        enforce_guard(hw, approve_40gb_flag=False, interactive=False, repo_root=tmp_path)
    assert exc_info.value.exit_code == EXIT_CODE_40GB_REJECTED


def test_a100_40gb_interactive_rejects_wrong_phrase(tmp_path: Path):
    hw = probe_hardware(injected_csv=SMI_A100_40GB, host_ram_gib=83.0)
    with pytest.raises(GuardAbortError) as exc_info:
        enforce_guard(
            hw,
            interactive=True,
            input_fn=lambda _: "yes",
            repo_root=tmp_path,
        )
    assert exc_info.value.exit_code == EXIT_CODE_40GB_REJECTED


def test_a100_40gb_interactive_accepts_exact_approval_phrase(tmp_path: Path):
    hw = probe_hardware(injected_csv=SMI_A100_40GB, host_ram_gib=83.0)
    decision = enforce_guard(
        hw,
        interactive=True,
        input_fn=lambda _: "APPROVE-40GB",
        repo_root=tmp_path,
    )
    assert decision.tier_status == "FALLBACK_A100_40GB_USER_APPROVED"
    assert decision.config_dir == tmp_path / "configs" / "models" / "fallback_40gb"


def test_a100_40gb_cli_flag_approved(tmp_path: Path):
    hw = probe_hardware(injected_csv=SMI_A100_40GB, host_ram_gib=83.0)
    decision = enforce_guard(hw, approve_40gb_flag=True, repo_root=tmp_path)
    assert decision.tier_status == "FALLBACK_A100_40GB_USER_APPROVED"
    assert "cli_flag" in decision.approved_via


def test_l4_aborts_unsupported(tmp_path: Path):
    hw = probe_hardware(injected_csv=SMI_L4_24GB, host_ram_gib=53.0)
    assert classify_tier(hw) == "UNSUPPORTED"
    with pytest.raises(GuardAbortError) as exc_info:
        enforce_guard(hw, approve_40gb_flag=True, repo_root=tmp_path)
    assert exc_info.value.exit_code == EXIT_CODE_UNSUPPORTED


SMI_G4_96GB = "NVIDIA RTX PRO 6000 Blackwell Server Edition, GPU-g4, 97887, 600.0, 580.82.07, 98.00.12.00.01, P0, 2617, 14001"


def test_g4_blackwell_96gb_passes_natively(tmp_path: Path):
    hw = probe_hardware(injected_csv=SMI_G4_96GB, host_ram_gib=167.0)
    assert classify_tier(hw) == "G4_96GB"
    decision = enforce_guard(hw, repo_root=tmp_path)
    assert decision.tier_status == "G4_BLACKWELL_96GB_NATIVE"
    assert decision.config_dir == tmp_path / "configs" / "models" / "g4_blackwell_96gb"


def test_guard_cli_exit_codes():
    assert guard_main(["--simulate-smi", SMI_A100_80GB]) == 0
    assert guard_main(["--simulate-smi", SMI_G4_96GB]) == 0
    assert guard_main(["--simulate-smi", SMI_A100_40GB]) == EXIT_CODE_40GB_REJECTED
    assert guard_main(["--simulate-smi", SMI_A100_40GB, "--approve-40gb-fallback"]) == 0
    assert guard_main(["--simulate-smi", SMI_L4_24GB]) == EXIT_CODE_UNSUPPORTED
