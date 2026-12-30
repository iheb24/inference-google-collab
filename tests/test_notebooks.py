"""Validate Jupyter notebooks are well-formed nbformat v4 and enforce CCU safeguards."""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_nb(rel_path: str) -> dict:
    return json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def test_cpu_preflight_notebook_valid():
    nb = _load_nb("notebooks/00_cpu_preflight.ipynb")
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4
    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "HF_TOKEN" in all_src
    assert "--dry-run" in all_src


def test_a100_g4_arena_notebook_valid_and_auto_unassigns():
    nb = _load_nb("notebooks/01_a100_g4_vllm_arena.ipynb")
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["machine_shape"] == "hm"
    assert len(nb["cells"]) >= 3
    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "a100_arena.gpu_guard" in all_src
    assert "subprocess.Popen" in all_src
    assert "finally:" in all_src
    assert "runtime.unassign()" in all_src
    assert "setup_colab_fast.sh" in all_src


def test_mistral5_live_host_notebook_valid_and_secured():
    nb = _load_nb("notebooks/02_mistral5_nano_live_host.ipynb")
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["machine_shape"] == "hm"
    assert len(nb["cells"]) == 6
    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "generate_temp_api_key" in all_src
    assert "PinggySSHTunnel" in all_src
    assert "--llamacpp-only" in all_src
    assert "server_already_up" in all_src
    assert "MAX_SESSION_MINUTES" in all_src
    assert "401, 403" in all_src
    assert "01_a100_g4_vllm_arena.ipynb" in all_src
    assert "finally:" in all_src
    assert "runtime.unassign()" in all_src
