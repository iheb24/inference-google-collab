"""Helpers for hosting Mistral 5 Nano on Colab behind a temporary API key + Pinggy SSH HTTPS tunnel."""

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
_HTTPS_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+")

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


def ensure_cloudflared_binary(bin_path: Path = Path("/tmp/cloudflared")) -> Path:
    """Locate cloudflared on PATH or download the official Linux amd64 binary (legacy fallback)."""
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
    """Legacy fallback tunnel using trycloudflare.com (prefer PinggySSHTunnel for instant DNS + httpx)."""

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
            [
                str(exe),
                "tunnel",
                "--no-autoupdate",
                "--protocol",
                "http2",
                "--url",
                f"http://127.0.0.1:{self.port}",
            ],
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
    """Return demo-ready a100-chat, clean non-streaming curl, and standalone httpx Python snippets."""
    base = public_base_url.rstrip("/")
    return (
        f"=== Mistral 5 Nano Live Endpoint ===\n"
        f"Base URL : {base}\n"
        f"Model    : {model_name}\n"
        f"API Key  : {api_key}\n\n"
        f"--- 1. Interactive Terminal Chat (Recommended) ---\n"
        f'.venv/bin/a100-chat --base-url "{base}" --api-key "{api_key}" --model "{model_name}"\n\n'
        f"--- 2. Clean curl (non-streaming JSON, great for demo screenshots) ---\n"
        f"curl -sS {base}/chat/completions \\\n"
        f'  -H "Authorization: Bearer {api_key}" \\\n'
        f'  -H "Content-Type: application/json" \\\n'
        f'  -d \'{{"model":"{model_name}","stream":false,'
        f'"messages":[{{"role":"user","content":"Explain in 3 short bullets why MoE models run fast on A100."}}]}}\' \\\n'
        f"  | jq -r '.choices[0].message.content'\n\n"
        f"--- 3. Standalone Python (httpx SSE, shows [thinking...] + speed + clean newline) ---\n"
        f"import json, httpx\n"
        f'url = "{base}/chat/completions"\n'
        f'headers = {{"Authorization": "Bearer {api_key}", "Content-Type": "application/json"}}\n'
        f'payload = {{"model": "{model_name}", "stream": True, "messages": [{{"role": "user", "content": "Hello!"}}]}}\n'
        f"shown_think = False\n"
        f'with httpx.stream("POST", url, headers=headers, json=payload, timeout=120) as r:\n'
        f"    for line in r.iter_lines():\n"
        f'        if not line.startswith("data:") or line[5:].strip() == "[DONE]": continue\n'
        f"        ev = json.loads(line[5:])\n"
        f'        ch = ev.get("choices") or []\n'
        f"        if not ch: continue\n"
        f'        d = ch[0].get("delta") or {{}}\n'
        f'        if (d.get("reasoning_content") or d.get("reasoning")) and not shown_think:\n'
        f'            print("[thinking...]", end=" ", flush=True); shown_think = True\n'
        f'        if d.get("content"):\n'
        f'            print(d["content"], end="", flush=True)\n'
        f"print()\n"
    )
