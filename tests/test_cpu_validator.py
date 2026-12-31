"""Tests for the comprehensive offline CPU validation suite."""

from a100_arena.cpu_validator import run_all_validations


def test_cpu_validator_passes_all_stages():
    checks = run_all_validations()
    assert len(checks) == 7
    names = {c.name for c in checks}
    assert "Repo Hygiene & Secrets" in names
    for check in checks:
        assert check.passed is True, f"{check.name} failed: {check.detail}"
