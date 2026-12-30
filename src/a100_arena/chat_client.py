"""Interactive & single-shot OpenAI-compatible terminal chat client (`a100-chat`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import httpx
from rich.console import Console


def normalize_base_url(base_url: str) -> str:
    """Accept host, /v1, /v1/chat/completions, or /v1/models and return canonical .../v1."""
    cleaned = base_url.strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1/models", "/models"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip("/")
            break
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def detect_first_model_id(
    base_url: str,
    api_key: str,
    *,
    timeout_s: float = 15.0,
    transport: httpx.BaseTransport | None = None,
) -> str:
    url = f"{normalize_base_url(base_url)}/models"
    with httpx.Client(timeout=timeout_s, transport=transport) as client:
        resp = client.get(url, headers={"Authorization": f"Bearer {api_key}"})
        resp.raise_for_status()
        data = resp.json().get("data") or []
    if not data:
        raise RuntimeError(f"No models returned from {url}")
    return str(data[0]["id"])


def stream_chat_turn(
    *,
    base_url: str,
    api_key: str,
    model_name: str,
    messages: list[dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.7,
    show_thinking: bool = False,
    timeout_s: float = 180.0,
    console: Console | None = None,
    transport: httpx.BaseTransport | None = None,
    prompt_prefix: str = "",
) -> dict[str, Any]:
    """Stream one chat completion turn cleanly, handling reasoning chunks & empty choices."""
    out = console or Console()
    url = f"{normalize_base_url(base_url)}/chat/completions"
    payload = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    t0 = time.perf_counter()
    t_first: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    thinking_chunks = 0
    thinking_notice_shown = False
    usage_tokens: int | None = None
    server_tps: float | None = None

    with httpx.Client(timeout=timeout_s, transport=transport) as client:
        with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"HTTP {resp.status_code}: {body}")

            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                usage = event.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    usage_tokens = int(usage["completion_tokens"])
                timings = event.get("timings")
                if isinstance(timings, dict):
                    if usage_tokens is None and timings.get("predicted_n"):
                        usage_tokens = int(timings["predicted_n"])
                    if timings.get("predicted_per_second"):
                        server_tps = float(timings["predicted_per_second"])

                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                reasoning_delta = (delta.get("reasoning_content") or "") + (delta.get("reasoning") or "")
                if reasoning_delta:
                    if t_first is None:
                        t_first = time.perf_counter()
                    reasoning_parts.append(reasoning_delta)
                    thinking_chunks += 1
                    if show_thinking:
                        out.print(reasoning_delta, end="", style="dim", markup=False)
                    elif not thinking_notice_shown:
                        out.print("[thinking...]", end=" ", style="dim")
                        sys.stdout.flush()
                        thinking_notice_shown = True

                content_delta = delta.get("content") or ""
                if content_delta:
                    if not content_parts:
                        content_delta = content_delta.lstrip("\r\n")
                        if not content_delta:
                            continue
                        if thinking_notice_shown and not show_thinking:
                            out.print(f" ({thinking_chunks} chunks)", style="dim")
                        elif show_thinking and reasoning_parts:
                            out.print()
                        if prompt_prefix:
                            out.print(prompt_prefix, end="")
                    if t_first is None:
                        t_first = time.perf_counter()
                    content_parts.append(content_delta)
                    out.print(content_delta, end="", markup=False)
                    sys.stdout.flush()

    t_end = time.perf_counter()
    out.print()  # Always emit trailing newline so zsh never prints '%'

    total_s = max(1e-6, t_end - t0)
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else 0.0
    out_toks = usage_tokens if usage_tokens is not None else (len(content_parts) + thinking_chunks)
    tps = server_tps if server_tps is not None else (out_toks / total_s)
    stats_line = f"[{tps:.1f} tok/s | TTFT {ttft_ms:.0f} ms | {out_toks} tok]"
    out.print(stats_line, style="dim cyan")

    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "ttft_ms": round(ttft_ms, 1),
        "tok_per_s": round(tps, 2),
        "output_tokens": out_toks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="a100-chat",
        description="Interactive streaming chat client for live Colab / bare-metal vLLM & llama-server endpoints.",
    )
    parser.add_argument("--base-url", default=os.environ.get("A100_BASE_URL"))
    parser.add_argument("--api-key", default=os.environ.get("A100_API_KEY"))
    parser.add_argument("--model", default=None, help="Auto-detected from /v1/models if omitted.")
    parser.add_argument("--system", default=None, help="Optional system prompt.")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--show-thinking", action="store_true", help="Print reasoning tokens dimmed.")
    parser.add_argument("--once", default=None, help="Send a single prompt and exit (great for demo screenshots).")
    args = parser.parse_args(argv)

    console = Console()
    if not args.base_url or not args.api_key:
        console.print("[red]Error:[/red] pass --base-url and --api-key (or set A100_BASE_URL / A100_API_KEY).")
        return 2

    base_url = normalize_base_url(args.base_url)
    model_name = args.model or detect_first_model_id(base_url, args.api_key)
    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    if args.once is not None:
        messages.append({"role": "user", "content": args.once})
        stream_chat_turn(
            base_url=base_url,
            api_key=args.api_key,
            model_name=model_name,
            messages=messages,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            show_thinking=args.show_thinking,
            console=console,
        )
        return 0

    console.print(
        f"[bold green]Connected to {model_name}[/bold green] ({base_url}) "
        "— type [bold]/clear[/bold] to reset, [bold]exit[/bold] or Ctrl-D to quit.\n"
    )
    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye.")
            return 0
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            console.print("Bye.")
            return 0
        if user_input.lower() == "/clear":
            messages = [{"role": "system", "content": args.system}] if args.system else []
            console.print("[dim]History cleared.[/dim]")
            continue

        messages.append({"role": "user", "content": user_input})
        try:
            result = stream_chat_turn(
                base_url=base_url,
                api_key=args.api_key,
                model_name=model_name,
                messages=messages,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                show_thinking=args.show_thinking,
                console=console,
                prompt_prefix="[bold cyan]Model >[/bold cyan] ",
            )
            messages.append({"role": "assistant", "content": result["content"]})
        except Exception as exc:
            console.print(f"\n[red]Request failed:[/red] {exc}")
            messages.pop()


if __name__ == "__main__":
    raise SystemExit(main())
