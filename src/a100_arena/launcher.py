"""Unified server launcher for stock vLLM, SM80-patched Mistral 5 Nano, and llama-server fallback."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

import httpx

from a100_arena.config import ModelConfig, load_model_config

log = logging.getLogger("a100_arena.launcher")


def _strip_arg_pair(args: list[str], flag: str) -> list[str]:
    result: list[str] = []
    skip_next = False
    for item in args:
        if skip_next:
            skip_next = False
            continue
        if item == flag:
            skip_next = True
            continue
        if item.startswith(f"{flag}="):
            continue
        result.append(item)
    return result


def build_env(
    cfg: ModelConfig,
    base_env: dict[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Build launch environment, enabling HF_XET_HIGH_PERFORMANCE and scrubbing hf_transfer."""
    env = dict(os.environ if base_env is None else base_env)
    warnings: list[str] = []

    if "HF_HUB_ENABLE_HF_TRANSFER" in env:
        env.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
        warnings.append(
            "Scrubbed deprecated HF_HUB_ENABLE_HF_TRANSFER (removed in huggingface_hub v1.0+); "
            "using HF_XET_HIGH_PERFORMANCE=1 instead."
        )

    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    if cfg.plugin_dir:
        env["NEMOCHONK_PLUGIN_DIR"] = cfg.plugin_dir
    return env, warnings


def _redact_api_key(cmd: list[str], api_key: str | None) -> list[str]:
    if not api_key:
        return list(cmd)
    return ["<REDACTED_API_KEY>" if token == api_key else token for token in cmd]


def build_launch_command(
    cfg: ModelConfig,
    *,
    mtp_enabled: bool = True,
    host: str = "127.0.0.1",
    port: int = 8000,
    bare_metal: bool = False,
    api_key: str | None = None,
    base_env: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str], list[str]]:
    """Return (command_argv, env_dict, warnings) for the given model config and options."""
    env, warnings = build_env(cfg, base_env=base_env)
    auth_args = ["--api-key", api_key] if api_key else []

    if bare_metal and cfg.bare_metal_override is not None:
        override = cfg.bare_metal_override
        extra = list(override.extra_vllm_args)
        base_args = _strip_arg_pair(list(cfg.vllm_args), "--load-format")
        base_args.extend(extra)
        cmd = [
            "vllm",
            "serve",
            override.model_repo,
            "--host",
            host,
            "--port",
            str(port),
            "--served-model-name",
            cfg.served_model_name,
            *base_args,
            *auth_args,
        ]
        if mtp_enabled and cfg.mtp_speculative_config is not None:
            cmd.extend(
                [
                    "--speculative-config",
                    json.dumps(cfg.mtp_speculative_config.model_dump(), separators=(",", ":")),
                ]
            )
        return cmd, env, warnings

    if cfg.backend == "llamacpp_server":
        if cfg.engine_warning:
            warnings.append(cfg.engine_warning)
        mtp_args: list[str] = []
        if mtp_enabled and cfg.mtp_speculative_config is not None:
            mtp_args = [
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                str(cfg.mtp_speculative_config.num_speculative_tokens),
            ]
        cmd = [
            cfg.server_binary,
            "--host",
            host,
            "--port",
            str(port),
            *cfg.llamacpp_args,
            *mtp_args,
            *auth_args,
        ]
        return cmd, env, warnings

    common_args = [
        "--host",
        host,
        "--port",
        str(port),
        "--served-model-name",
        cfg.served_model_name,
        *cfg.vllm_args,
        *auth_args,
    ]
    if mtp_enabled and cfg.mtp_speculative_config is not None:
        common_args.extend(
            [
                "--speculative-config",
                json.dumps(cfg.mtp_speculative_config.model_dump(), separators=(",", ":")),
            ]
        )

    if cfg.backend == "patched_vllm_hf_stream":
        cmd = [
            sys.executable,
            "-m",
            "a100_arena.mistral5_a100_entry",
            "serve",
            cfg.model_repo,
            "--load-format",
            "hf_stream",
            *common_args,
        ]
    else:
        cmd = ["vllm", "serve", cfg.model_repo, *common_args]

    return cmd, env, warnings


class ManagedModelServer:
    """Context manager launching a model server subprocess and measuring cold-start load time."""

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        mtp_enabled: bool = True,
        host: str = "127.0.0.1",
        port: int = 8000,
        bare_metal: bool = False,
        api_key: str | None = None,
        log_path: Path | None = None,
        startup_timeout_s: float = 900.0,
    ) -> None:
        self.cfg = cfg
        self.mtp_enabled = mtp_enabled
        self.host = host
        self.port = port
        self.bare_metal = bare_metal
        self.api_key = api_key
        self.log_path = log_path or Path(
            f"server_{cfg.id}_{'mtp_on' if mtp_enabled else 'mtp_off'}.log"
        )
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen[str] | None = None
        self._log_fh: object | None = None
        self.cold_start_seconds: float | None = None
        self.warnings: list[str] = []

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _wait_ready(self) -> float:
        t0 = time.perf_counter()
        deadline = t0 + self.startup_timeout_s
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        with httpx.Client(timeout=5.0) as client:
            while time.perf_counter() < deadline:
                if self.proc is not None and self.proc.poll() is not None:
                    raise RuntimeError(
                        f"Server exited prematurely with code {self.proc.returncode}. "
                        f"See {self.log_path}"
                    )
                try:
                    r_health = client.get(f"{self.base_url}/health")
                    if r_health.status_code == 200:
                        r_models = client.get(f"{self.base_url}/v1/models", headers=headers)
                        if r_models.status_code == 200:
                            return round(time.perf_counter() - t0, 2)
                except httpx.HTTPError:
                    pass
                time.sleep(2.0)
        raise TimeoutError(
            f"Server for {self.cfg.id} did not become healthy within {self.startup_timeout_s}s. "
            f"See {self.log_path}"
        )

    def __enter__(self) -> ManagedModelServer:
        cmd, env, warnings = build_launch_command(
            self.cfg,
            mtp_enabled=self.mtp_enabled,
            host=self.host,
            port=self.port,
            bare_metal=self.bare_metal,
            api_key=self.api_key,
        )
        self.warnings = warnings
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.log_path.open("w", encoding="utf-8")
        self._log_fh = fh
        redacted = _redact_api_key(cmd, self.api_key)
        fh.write(f"# Command: {shlex.join(redacted)}\n")
        for w in warnings:
            fh.write(f"# WARNING: {w}\n")
        fh.flush()

        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            self.cold_start_seconds = self._wait_ready()
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_: object) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=20)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()  # type: ignore[union-attr]
            except Exception:
                pass
            self._log_fh = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="a100-serve",
        description="Launch or dry-run a model server config for A100 80GB (or 40GB fallback).",
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to model YAML config.")
    parser.add_argument(
        "--mtp",
        choices=["on", "off"],
        default="on",
        help="Toggle built-in Multi-Token Prediction speculative decoding.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--bare-metal",
        action="store_true",
        help="Apply bare_metal_override (e.g. NVMe + Ampere-Mixed checkpoint for Mistral 5 Nano).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional bearer API key enforced by vLLM / llama-server (redacted in logs and dry-run output).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved command and env vars without starting the server.",
    )
    args = parser.parse_args(argv)

    cfg = load_model_config(args.config)
    mtp_enabled: bool = args.mtp == "on"
    cmd, env, warnings = build_launch_command(
        cfg,
        mtp_enabled=mtp_enabled,
        host=args.host,
        port=args.port,
        bare_metal=args.bare_metal,
        api_key=args.api_key,
    )

    for w in warnings:
        print(f"[WARNING] {w}", file=sys.stderr)

    if args.dry_run:
        redacted = _redact_api_key(cmd, args.api_key)
        output = {
            "model_id": cfg.id,
            "backend": cfg.bare_metal_override.backend
            if (args.bare_metal and cfg.bare_metal_override)
            else cfg.backend,
            "mtp_enabled": mtp_enabled,
            "bare_metal": args.bare_metal,
            "api_key_enabled": bool(args.api_key),
            "env": {
                "HF_XET_HIGH_PERFORMANCE": env["HF_XET_HIGH_PERFORMANCE"],
                "NEMOCHONK_PLUGIN_DIR": env.get("NEMOCHONK_PLUGIN_DIR"),
                "deprecated_hf_transfer_present": "HF_HUB_ENABLE_HF_TRANSFER" in env,
            },
            "command_argv": redacted,
            "command_shell": shlex.join(redacted),
        }
        print(json.dumps(output, indent=2))
        return 0

    proc = subprocess.run(cmd, env=env)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
