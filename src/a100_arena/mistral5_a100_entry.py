"""Entrypoint wrapper applying computator1200's SM80 patch & hf_stream loader before vLLM."""

from __future__ import annotations

import importlib
import logging
import os
import sys
from pathlib import Path

log = logging.getLogger("a100_arena.mistral5_a100_entry")


def _apply_sm80_patch(plugin_dir: Path) -> None:
    if not plugin_dir.is_dir():
        raise FileNotFoundError(
            f"Mistral 5 Nano SM80 plugin directory not found: {plugin_dir}. "
            "Run scripts/setup_colab_fast.sh first to clone computator1200/NemoChonk-Nano-95B-A7B-A100-vLLM."
        )
    str_dir = str(plugin_dir.resolve())
    if str_dir not in sys.path:
        sys.path.insert(0, str_dir)

    # Support the plugin's module conventions dynamically without hard-failing on minor renames.
    for candidate in ("patch_vllm", "a100_patch", "nemochonk_a100"):
        if (plugin_dir / f"{candidate}.py").is_file() or (plugin_dir / candidate).is_dir():
            mod = importlib.import_module(candidate)
            if hasattr(mod, "apply_patch"):
                mod.apply_patch()
            log.info("Applied SM80 patch module: %s", candidate)
            return

    log.warning(
        "No standard patch module (patch_vllm/a100_patch/nemochonk_a100) found in %s; "
        "proceeding with plugin on PYTHONPATH.",
        plugin_dir,
    )


def main() -> int:
    plugin_dir = Path(os.environ.get("NEMOCHONK_PLUGIN_DIR", ".third_party/nemochonk_a100_vllm"))
    _apply_sm80_patch(plugin_dir)

    from vllm.entrypoints.cli.main import main as vllm_cli_main  # type: ignore[import-not-found]

    vllm_cli_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
