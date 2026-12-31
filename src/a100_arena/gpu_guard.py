"""Strict A100 80GB hardware guard with explicit-approval 40GB fallback."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from rich.console import Console
from rich.panel import Panel

TierStatus = Literal[
    "A100_80GB_NATIVE",
    "G4_BLACKWELL_96GB_NATIVE",
    "FALLBACK_A100_40GB_USER_APPROVED",
]
HardwareClass = Literal["A100_80GB", "G4_96GB", "A100_40GB", "UNSUPPORTED"]

EXIT_CODE_40GB_REJECTED = 42
EXIT_CODE_UNSUPPORTED = 43
EXACT_APPROVAL_PHRASE = "APPROVE-40GB"

NVIDIA_SMI_QUERY = (
    "name,uuid,memory.total,power.limit,driver_version,vbios_version,"
    "pstate,clocks.max.sm,clocks.max.memory"
)


class GuardAbortError(RuntimeError):
    """Raised when the hardware does not meet policy requirements."""

    def __init__(self, message: str, exit_code: int) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class HardwareInfo:
    gpu_name: str
    gpu_uuid: str
    vram_mib: int
    power_limit_w: float | None
    driver_version: str
    vbios_version: str
    pstate: str
    max_sm_clock_mhz: int | None
    max_mem_clock_mhz: int | None
    host_ram_gib: float
    raw_line: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GuardDecision:
    hardware: HardwareInfo
    hardware_class: HardwareClass
    tier_status: TierStatus
    config_dir: Path
    approved_via: str


def _parse_float(val: str) -> float | None:
    cleaned = val.strip()
    if not cleaned or cleaned.lower() in {"n/a", "[n/a]", "[not supported]"}:
        return None
    return float(cleaned)


def _parse_int(val: str) -> int | None:
    fval = _parse_float(val)
    return int(round(fval)) if fval is not None else None


def detect_host_ram_gib() -> float:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024**3), 2)
    except (ValueError, OSError, AttributeError):
        pass
    return 0.0


def parse_nvidia_smi_csv(line: str, host_ram_gib: float | None = None) -> HardwareInfo:
    first_line = line.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 9:
        raise GuardAbortError(
            f"Unexpected nvidia-smi output ({len(parts)} fields): {first_line!r}",
            exit_code=EXIT_CODE_UNSUPPORTED,
        )
    vram_mib = _parse_int(parts[2])
    if vram_mib is None:
        raise GuardAbortError(
            f"Could not parse VRAM from nvidia-smi output: {parts[2]!r}",
            exit_code=EXIT_CODE_UNSUPPORTED,
        )
    return HardwareInfo(
        gpu_name=parts[0],
        gpu_uuid=parts[1],
        vram_mib=vram_mib,
        power_limit_w=_parse_float(parts[3]),
        driver_version=parts[4],
        vbios_version=parts[5],
        pstate=parts[6],
        max_sm_clock_mhz=_parse_int(parts[7]),
        max_mem_clock_mhz=_parse_int(parts[8]),
        host_ram_gib=host_ram_gib if host_ram_gib is not None else detect_host_ram_gib(),
        raw_line=first_line,
    )


def probe_hardware(
    injected_csv: str | None = None,
    host_ram_gib: float | None = None,
) -> HardwareInfo:
    """Query the first NVIDIA GPU via nvidia-smi or parse an injected CSV line."""
    if injected_csv is not None:
        return parse_nvidia_smi_csv(injected_csv, host_ram_gib=host_ram_gib)

    if shutil.which("nvidia-smi") is None:
        raise GuardAbortError(
            "nvidia-smi not found. This guard must run on an NVIDIA GPU host (e.g. Colab A100).",
            exit_code=EXIT_CODE_UNSUPPORTED,
        )
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={NVIDIA_SMI_QUERY}",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise GuardAbortError(
            f"Failed to query nvidia-smi: {exc}",
            exit_code=EXIT_CODE_UNSUPPORTED,
        ) from exc

    if not proc.stdout.strip():
        raise GuardAbortError(
            "nvidia-smi returned no GPU entries.",
            exit_code=EXIT_CODE_UNSUPPORTED,
        )
    return parse_nvidia_smi_csv(proc.stdout, host_ram_gib=host_ram_gib)


def classify_tier(hw: HardwareInfo) -> HardwareClass:
    name_upper = hw.gpu_name.upper()
    if "A100" in name_upper and hw.vram_mib >= 75000:
        return "A100_80GB"
    if ("RTX PRO 6000" in name_upper or "BLACKWELL" in name_upper) and hw.vram_mib >= 88000:
        return "G4_96GB"
    if "A100" in name_upper and 36000 <= hw.vram_mib < 75000:
        return "A100_40GB"
    return "UNSUPPORTED"


def enforce_guard(
    hw: HardwareInfo,
    approve_40gb_flag: bool = False,
    interactive: bool = False,
    input_fn: Callable[[str], str] = input,
    repo_root: Path | None = None,
    console: Console | None = None,
) -> GuardDecision:
    """Enforce A100 80GB policy with explicit opt-in approval required for A100 40GB."""
    root = repo_root or Path.cwd()
    out = console or Console()
    hw_class = classify_tier(hw)

    if hw_class == "A100_80GB":
        return GuardDecision(
            hardware=hw,
            hardware_class=hw_class,
            tier_status="A100_80GB_NATIVE",
            config_dir=root / "configs" / "models" / "a100_80gb",
            approved_via="native_80gb",
        )

    if hw_class == "G4_96GB":
        return GuardDecision(
            hardware=hw,
            hardware_class=hw_class,
            tier_status="G4_BLACKWELL_96GB_NATIVE",
            config_dir=root / "configs" / "models" / "g4_blackwell_96gb",
            approved_via="native_g4_96gb",
        )

    if hw_class == "A100_40GB":
        fallback_dir = root / "configs" / "models" / "fallback_40gb"
        if approve_40gb_flag:
            return GuardDecision(
                hardware=hw,
                hardware_class=hw_class,
                tier_status="FALLBACK_A100_40GB_USER_APPROVED",
                config_dir=fallback_dir,
                approved_via="cli_flag:--approve-40gb-fallback",
            )

        if interactive:
            warning_text = (
                f"[bold yellow]Colab allocated {hw.gpu_name} ({hw.vram_mib} MiB VRAM, "
                f"{hw.host_ram_gib:.1f} GiB RAM) instead of A100 80GB.[/bold yellow]\n\n"
                "Trade-offs if you continue on 40GB fallback (100% llama.cpp / llama-server):\n"
                "  • Mistral 5 Nano switches to llama-server --moe-cache-fit (UD-Q4_K_XL, no MTP)\n"
                "  • Qwen4-35B-A3B runs llama-server UD-Q4_K_XL + -ot per_layer_token_embd=CPU + MTP draft=2\n"
                "  • Qwen3.8-27B runs llama-server UD-Q4_K_XL (100% GPU resident, 32K ctx)\n"
                "  • Provenance manifest will be stamped [bold]FALLBACK_A100_40GB_USER_APPROVED[/bold]\n\n"
                f"To explicitly approve, type [bold green]{EXACT_APPROVAL_PHRASE}[/bold green]. "
                "Anything else aborts to protect your CCUs."
            )
            out.print(Panel(warning_text, title="A100 80GB Unavailable — Explicit Approval Gate"))
            sys.stdout.flush()
            try:
                answer = input_fn(f"Confirmation [{EXACT_APPROVAL_PHRASE} / abort]: ").strip()
            except EOFError:
                answer = ""
            if answer == EXACT_APPROVAL_PHRASE:
                return GuardDecision(
                    hardware=hw,
                    hardware_class=hw_class,
                    tier_status="FALLBACK_A100_40GB_USER_APPROVED",
                    config_dir=fallback_dir,
                    approved_via=f"interactive:{EXACT_APPROVAL_PHRASE}",
                )

        raise GuardAbortError(
            f"Allocated {hw.gpu_name} ({hw.vram_mib} MiB VRAM) instead of A100 80GB, and "
            f"40GB fallback was NOT explicitly approved (pass --approve-40gb-fallback or enter "
            f"'{EXACT_APPROVAL_PHRASE}' interactively). Aborting to protect compute units.",
            exit_code=EXIT_CODE_40GB_REJECTED,
        )

    raise GuardAbortError(
        f"Unsupported GPU allocated: {hw.gpu_name} ({hw.vram_mib} MiB VRAM). "
        "This suite requires an NVIDIA A100 80GB, G4 (RTX PRO 6000 96GB), "
        "or explicitly approved A100 40GB.",
        exit_code=EXIT_CODE_UNSUPPORTED,
    )


def maybe_unassign_colab_runtime() -> bool:
    """Release Google Colab VM if running inside Colab."""
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        runtime.unassign()
        return True
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="a100-guard",
        description="Verify A100 80GB allocation and gate A100 40GB fallback behind explicit approval.",
    )
    parser.add_argument(
        "--approve-40gb-fallback",
        action="store_true",
        help="Explicitly approve running configs/models/fallback_40gb on an A100 40GB.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help=f"Prompt interactively for '{EXACT_APPROVAL_PHRASE}' if an A100 40GB is detected.",
    )
    parser.add_argument(
        "--unassign-on-abort",
        action="store_true",
        help="Call google.colab.runtime.unassign() before exiting on guard rejection.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the guard decision JSON.",
    )
    parser.add_argument(
        "--simulate-smi",
        type=str,
        default=None,
        help="Inject a synthetic nvidia-smi CSV line (for dry-run/CI testing).",
    )
    args = parser.parse_args(argv)
    console = Console()

    try:
        hw = probe_hardware(injected_csv=args.simulate_smi)
        decision = enforce_guard(
            hw,
            approve_40gb_flag=args.approve_40gb_fallback,
            interactive=args.interactive,
            console=console,
        )
    except GuardAbortError as exc:
        console.print(f"[bold red]GUARD ABORT ({exc.exit_code}):[/bold red] {exc}")
        if args.unassign_on_abort:
            unassigned = maybe_unassign_colab_runtime()
            if unassigned:
                console.print("[yellow]Colab runtime unassigned to stop CCU burn.[/yellow]")
        return exc.exit_code

    payload = {
        "tier_status": decision.tier_status,
        "hardware_class": decision.hardware_class,
        "approved_via": decision.approved_via,
        "config_dir": str(decision.config_dir),
        "hardware": decision.hardware.to_dict(),
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
