"""Helpers for hosting Mistral 5 Nano on Colab behind a temporary API key + Cloudflare Quick Tunnel."""

from __future__ import annotations

import os
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import httpx

CLOUDFLARED_LINUX_AMD64_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
_TRYCLOUDFLARE_RE = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")

_TIER_TO_MISTRAL5_CONFIG = {
    "A100_80GB_NATIVE": "configs/models/a100_80gb/mistral5_nano.yaml",
    "G4_BLACKWELL_96GB_NATIVE": "configs/models/g4_blackwell_96gb/mistral5_nano.yaml",
    "FALLBACK_A100_40GB_USER_APPROVED": "configs/models/fallback_40gb/mistral5_nano_llamacpp_40gb.yaml",
}


def generate_temp_api_key(prefix: str = "sk-mistral5") -> str:
    """Generate a cryptographically random temporary bearer API key (~192 bits of entropy)."""
    return f"{prefix}-{secrets.token_urlsafe(24)}"


def extract_trycloudflare_url(log_text: str) -> str | None:
    """Extract the ephemeral trycloudflare.com HTTPS URL from cloudflared output."""
    match = _TRYCLOUDFLARE_RE.search(log_text)
    return match.group(0) if match else None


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


def ensure_cloudflared_binary(bin_path: Path = Path("/tmp/cloudflared")) -> Path:
    """Locate cloudflared on PATH or download the official Linux amd64 binary."""
    existing = shutil.which("cloudflared")
    if existing:
        return Path(existing)
    if bin_path.is_file() and os.access(bin_path, os.X_OK):
        return bin_path

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = bin_path.with_suffix(".download")
    with httpx.stream("GET", CLOUDFLARED_LINUX_AMD64_URL, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)
    tmp_path.chmod(0o755)
    tmp_path.replace(bin_path)
    return bin_path


class CloudflareQuickTunnel:
    """Context manager exposing a local HTTP port over an ephemeral HTTPS trycloudflare.com tunnel."""

    def __init__(
        self,
        *,
        port: int = 8000,
        bin_path: Path | None = None,
        startup_timeout_s: float = 60.0,
    ) -> None:
        self.port = port
        self.bin_path = bin_path
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen[str] | None = None
        self.public_url: str | None = None
        self._recent_lines: deque[str] = deque(maxlen=50)
        self._reader_thread: threading.Thread | None = None

    @property
    def public_base_url(self) -> str:
        if not self.public_url:
            raise RuntimeError("Cloudflare tunnel has not established a public URL yet.")
        return f"{self.public_url}/v1"

    def _drain_output(self) -> None:
        if self.proc is None or self.proc.stdout is None:
            return
        for line in self.proc.stdout:
            self._recent_lines.append(line.rstrip())
            if self.public_url is None:
                found = extract_trycloudflare_url(line)
                if found:
                    self.public_url = found

    def __enter__(self) -> CloudflareQuickTunnel:
        exe = self.bin_path if self.bin_path is not None else ensure_cloudflared_binary()
        self.proc = subprocess.Popen(
            [str(exe), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"],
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
                raise RuntimeError(f"cloudflared exited early ({tail})")
            time.sleep(0.5)

        tail = "\n".join(self._recent_lines)
        self.__exit__(None, None, None)
        raise TimeoutError(
            f"Timed out waiting {self.startup_timeout_s}s for trycloudflare.com URL. Logs:\n{tail}"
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
    """Return copy-paste curl and OpenAI Python SDK streaming snippets."""
    base = public_base_url.rstrip("/")
    return (
        f"=== Mistral 5 Nano Live Endpoint ===\n"
        f"Base URL : {base}\n"
        f"Model    : {model_name}\n"
        f"API Key  : {api_key}\n\n"
        f"--- curl (streaming SSE) ---\n"
        f"curl -N {base}/chat/completions \\\n"
        f'  -H "Authorization: Bearer {api_key}" \\\n'
        f'  -H "Content-Type: application/json" \\\n'
        f"  -d '{{\"model\":\"{model_name}\",\"stream\":true,"
        f"\"messages\":[{{\"role\":\"user\",\"content\":\"Hello Mistral 5 Nano!\"}}]}}'\n\n"
        f"--- Python (openai SDK, streaming) ---\n"
        f"from openai import OpenAI\n\n"
        f"client = OpenAI(\n"
        f'    base_url="{base}",\n'
        f'    api_key="{api_key}",\n'
        f")\n"
        f"stream = client.chat.completions.create(\n"
        f'    model="{model_name}",\n'
        f'    messages=[{{"role": "user", "content": "Hello Mistral 5 Nano!"}}],\n'
        f"    stream=True,\n"
        f")\n"
        f"for chunk in stream:\n"
        f"    delta = chunk.choices[0].delta.content\n"
        f"    if delta:\n"
        f'        print(delta, end="", flush=True)\n'
    )
