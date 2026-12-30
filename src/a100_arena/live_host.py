"""Helpers for hosting Mistral 5 Nano on Colab behind a temporary API key + Pinggy SSH HTTPS tunnel."""

from __future__ import annotations

import os
import re
import secrets
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

_HTTPS_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+")
# Exclude lookalike characters (0, O, 1, I, l) so temporary keys are never misread from screenshots.
_UNAMBIGUOUS_ALPHABET = "abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"

_TIER_TO_MISTRAL5_CONFIG = {
    "A100_80GB_NATIVE": "configs/models/a100_80gb/mistral5_nano.yaml",
    "G4_BLACKWELL_96GB_NATIVE": "configs/models/g4_blackwell_96gb/mistral5_nano.yaml",
    "FALLBACK_A100_40GB_USER_APPROVED": "configs/models/fallback_40gb/mistral5_nano_llamacpp_40gb.yaml",
}


def generate_temp_api_key(prefix: str = "sk-mistral5", length: int = 32) -> str:
    """Generate a cryptographically random temporary bearer key using unambiguous characters."""
    token = "".join(secrets.choice(_UNAMBIGUOUS_ALPHABET) for _ in range(length))
    return f"{prefix}-{token}"


def extract_pinggy_url(log_text: str) -> str | None:
    """Extract the instant wildcard-DNS HTTPS URL printed by free.pinggy.io SSH tunnels."""
    for candidate in _HTTPS_URL_RE.findall(log_text):
        lower = candidate.lower()
        if "pinggy" not in lower:
            continue
        if "dashboard" in lower or lower in {"https://pinggy.io", "https://free.pinggy.io"}:
            continue
        return candidate
    return None


def resolve_mistral5_config_for_tier(tier_status: str, repo_root: Path | None = None) -> Path:
    """Map a gpu_guard tier_status string to the matching Mistral 5 Nano YAML config."""
    rel = _TIER_TO_MISTRAL5_CONFIG.get(tier_status)
    if rel is None:
        raise ValueError(
            f"Unsupported tier_status for Mistral 5 Nano live hosting: {tier_status!r}. "
            f"Expected one of {sorted(_TIER_TO_MISTRAL5_CONFIG)}."
        )
    root = repo_root or Path.cwd()
    return root / rel


def ensure_pinggy_ssh_key(key_path: Path = Path("/tmp/pinggy_ed25519")) -> Path:
    """Generate a passwordless ed25519 SSH key for non-interactive Pinggy tunnel startup."""
    if key_path.is_file():
        return key_path
    key_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-f", str(key_path), "-q", "-N", ""],
        check=True,
    )
    return key_path


class PinggySSHTunnel:
    """Context manager exposing a local HTTP port over free.pinggy.io (instant wildcard DNS + HTTPS)."""

    def __init__(
        self,
        *,
        port: int = 8000,
        key_path: Path = Path("/tmp/pinggy_ed25519"),
        startup_timeout_s: float = 45.0,
    ) -> None:
        self.port = port
        self.key_path = key_path
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen[str] | None = None
        self.public_url: str | None = None
        self._recent_lines: deque[str] = deque(maxlen=60)
        self._reader_thread: threading.Thread | None = None

    @property
    def public_base_url(self) -> str:
        if not self.public_url:
            raise RuntimeError("Pinggy SSH tunnel has not established a public URL yet.")
        return f"{self.public_url}/v1"

    def _drain_output(self) -> None:
        if self.proc is None or self.proc.stdout is None:
            return
        for line in self.proc.stdout:
            self._recent_lines.append(line.rstrip())
            if self.public_url is None:
                found = extract_pinggy_url(line)
                if found:
                    self.public_url = found

    def __enter__(self) -> PinggySSHTunnel:
        ssh_key = ensure_pinggy_ssh_key(self.key_path)
        self.proc = subprocess.Popen(
            [
                "ssh",
                "-i",
                str(ssh_key),
                "-p",
                "443",
                "-T",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                "-o",
                "ServerAliveInterval=30",
                "-R",
                f"0:127.0.0.1:{self.port}",
                "free.pinggy.io",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self._reader_thread = threading.Thread(target=self._drain_output, daemon=True)
        self._reader_thread.start()

        deadline = time.perf_counter() + self.startup_timeout_s
        while time.perf_counter() < deadline:
            if self.public_url is not None:
                return self
            if self.proc.poll() is not None:
                tail = "\n".join(self._recent_lines)
                self.__exit__(None, None, None)
                raise RuntimeError(f"Pinggy SSH exited early ({tail})")
            time.sleep(0.5)

        tail = "\n".join(self._recent_lines)
        self.__exit__(None, None, None)
        raise TimeoutError(
            f"Timed out waiting {self.startup_timeout_s}s for Pinggy URL. Logs:\n{tail}"
        )

    def __exit__(self, *_: object) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.proc = None


def format_client_snippets(public_base_url: str, api_key: str, model_name: str) -> str:
    """Return demo-ready local a100-chat CLI and clean non-streaming curl commands."""
    base = public_base_url.rstrip("/")
    return (
        f"=== Mistral 5 Nano Live Endpoint ===\n"
        f"Base URL : {base}\n"
        f"Model    : {model_name}\n"
        f"API Key  : {api_key}\n\n"
        f"--- 1. Local Interactive Chat Binary (from repo root) ---\n"
        f"uv run a100-chat \\\n"
        f'  --base-url "{base}" \\\n'
        f'  --api-key "{api_key}"\n\n'
        f"--- 2. Clean curl (non-streaming JSON) ---\n"
        f"curl -sS {base}/chat/completions \\\n"
        f'  -H "Authorization: Bearer {api_key}" \\\n'
        f'  -H "Content-Type: application/json" \\\n'
        f'  -d \'{{"model":"{model_name}","stream":false,'
        f'"messages":[{{"role":"user","content":"Explain in 3 short bullets why MoE models run fast on A100."}}]}}\' \\\n'
        f"  | jq -r '.choices[0].message.content'\n"
    )
