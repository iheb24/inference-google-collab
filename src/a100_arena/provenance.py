"""Tamper-evident provenance manifest and background nvidia-smi telemetry sampler."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TELEMETRY_QUERY = (
    "power.draw,temperature.gpu,memory.used,clocks.sm,clocks.mem,clocks_event_reasons.active"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _llama_server_version() -> str | None:
    if shutil.which("llama-server") is None:
        return None
    try:
        proc = subprocess.run(
            ["llama-server", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        output = (proc.stdout or "") + "\n" + (proc.stderr or "")
        for line in output.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
    except (subprocess.SubprocessError, OSError):
        return None
    return None


def _git_commit_sha(repo_root: Path | None = None) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root or Path.cwd(),
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.stdout.strip() or None
    except (subprocess.SubprocessError, OSError):
        return None


@dataclass
class TelemetrySummary:
    samples: int = 0
    available: bool = False
    power_min_w: float | None = None
    power_mean_w: float | None = None
    power_peak_w: float | None = None
    temp_peak_c: float | None = None
    vram_peak_mib: int | None = None
    sm_clock_mean_mhz: float | None = None
    throttle_events: list[str] = field(default_factory=list)
    throttled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_active_throttle(reason: str) -> bool:
    cleaned = reason.strip().lower()
    if not cleaned or cleaned in {"0x0000000000000000", "none", "not active", "[not supported]"}:
        return False
    # Idle / app-clock hints are normal; thermal/power/sw-cap flags indicate throttling.
    if cleaned in {"0x0000000000000001"}:
        return False
    return True


class GpuTelemetrySampler:
    """Polls nvidia-smi in a background thread to document power & thermal integrity."""

    def __init__(self, interval_s: float = 2.0) -> None:
        self.interval_s = interval_s
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._has_smi = shutil.which("nvidia-smi") is not None
        self._powers: list[float] = []
        self._temps: list[float] = []
        self._vrams: list[int] = []
        self._sm_clocks: list[float] = []
        self._throttle_events: set[str] = set()

    def _sample_once(self) -> None:
        if not self._has_smi:
            return
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    f"--query-gpu={TELEMETRY_QUERY}",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                return
            self._powers.append(float(parts[0]))
            self._temps.append(float(parts[1]))
            self._vrams.append(int(round(float(parts[2]))))
            self._sm_clocks.append(float(parts[3]))
            reason = parts[5]
            if _is_active_throttle(reason):
                self._throttle_events.add(reason)
        except (subprocess.SubprocessError, OSError, ValueError, IndexError):
            return

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._sample_once()
            self._stop_event.wait(self.interval_s)

    def start(self) -> None:
        if not self._has_smi:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> TelemetrySummary:
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=5.0)
            self._thread = None
        if not self._powers:
            return TelemetrySummary(available=self._has_smi)
        events = sorted(self._throttle_events)
        return TelemetrySummary(
            samples=len(self._powers),
            available=True,
            power_min_w=round(min(self._powers), 2),
            power_mean_w=round(sum(self._powers) / len(self._powers), 2),
            power_peak_w=round(max(self._powers), 2),
            temp_peak_c=round(max(self._temps), 1),
            vram_peak_mib=max(self._vrams),
            sm_clock_mean_mhz=round(sum(self._sm_clocks) / len(self._sm_clocks), 1),
            throttle_events=events,
            throttled=len(events) > 0,
        )

    def __enter__(self) -> GpuTelemetrySampler:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


def build_provenance_manifest(
    *,
    tier_status: str,
    hardware: dict[str, Any],
    result_files: list[Path],
    sanity_dataset_path: Path | None = None,
    telemetry_by_model: dict[str, dict[str, Any]] | None = None,
    started_at_utc: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Assemble a SHA-256 tamper-evident provenance manifest for a benchmark run."""
    file_hashes = {
        str(p.name): sha256_file(p) for p in sorted(result_files) if p.is_file()
    }
    sanity_sha = (
        sha256_file(sanity_dataset_path)
        if sanity_dataset_path is not None and sanity_dataset_path.is_file()
        else None
    )
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "tier_status": tier_status,
        "started_at_utc": started_at_utc or datetime.now(timezone.utc).isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_sha": _git_commit_sha(repo_root),
        "hardware": hardware,
        "software": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": _pkg_version("torch"),
            "vllm": _pkg_version("vllm"),
            "triton": _pkg_version("triton"),
            "llama_server": _llama_server_version(),
            "huggingface_hub": _pkg_version("huggingface-hub"),
            "hf_xet": _pkg_version("hf-xet"),
            "hf_xet_high_performance": os.environ.get("HF_XET_HIGH_PERFORMANCE", "unset"),
            "deprecated_hf_transfer_env_present": "HF_HUB_ENABLE_HF_TRANSFER" in os.environ,
        },
        "sanity_dataset_sha256": sanity_sha,
        "result_file_sha256": file_hashes,
        "telemetry": telemetry_by_model or {},
    }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    return manifest


def verify_provenance_manifest(manifest_path: Path) -> tuple[bool, list[str]]:
    """Verify manifest self-hash and every referenced result file SHA-256."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    recorded_self = data.pop("manifest_sha256", None)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual_self = hashlib.sha256(canonical).hexdigest()
    if recorded_self != actual_self:
        errors.append(f"manifest_sha256 mismatch: expected {recorded_self}, got {actual_self}")

    run_dir = manifest_path.parent
    for rel_name, expected_hash in data.get("result_file_sha256", {}).items():
        target = run_dir / rel_name
        if not target.is_file():
            errors.append(f"Missing result file: {rel_name}")
            continue
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            errors.append(f"SHA-256 mismatch for {rel_name}: expected {expected_hash}, got {actual_hash}")

    return (len(errors) == 0, errors)
