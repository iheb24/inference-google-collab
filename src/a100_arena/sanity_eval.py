"""Deterministic 20-prompt quality, coding, tool-call, and constraint sanity evaluator."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx


def load_sanity_dataset(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            items.append(json.loads(stripped))
    return items


def _extract_code_block(text: str) -> str:
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text.strip()


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*\n?", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\n?```$", "", stripped)
    return stripped.strip()


def strip_thinking_blocks(text: str) -> str:
    """Remove matched <think>...</think> or [THINK]...[/THINK] reasoning blocks."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"\[THINK\].*?\[/THINK\]", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def verify_item(item: dict[str, Any], message: dict[str, Any]) -> tuple[bool, str]:
    """Deterministically verify a chat completion message against a sanity item spec."""
    verifier = item["verifier"]
    content = strip_thinking_blocks(message.get("content") or "")
    tool_calls = message.get("tool_calls") or []

    if verifier == "exact_number":
        expected = str(item["expected"]).replace(",", "").strip()
        numbers = re.findall(r"-?\d[\d,]*", content)
        if not numbers:
            return False, f"no integer found in {content!r}"
        got = numbers[-1].replace(",", "")
        return (got == expected), f"expected={expected} got={got}"

    if verifier == "python_assert":
        code = _extract_code_block(content)
        script = f"{code}\n\n{item['assert_code']}\nprint('OK')\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
        except subprocess.TimeoutExpired:
            return False, "python execution timed out (3s)"
        if proc.returncode == 0 and "OK" in proc.stdout:
            return True, "assertions passed"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, f"rc={proc.returncode}: {err[-1] if err else 'assertion failed'}"

    if verifier == "tool_call":
        expected_tool = item["expected_tool"]
        required_args = item.get("required_args", [])
        if not tool_calls:
            return False, "no tool_calls returned"
        fn = (tool_calls[0].get("function") or {})
        name = fn.get("name")
        if name != expected_tool:
            return False, f"expected tool {expected_tool}, got {name}"
        raw_args = fn.get("arguments", "{}")
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError as exc:
            return False, f"invalid tool JSON args: {exc}"
        if not isinstance(parsed_args, dict):
            return False, "tool args did not decode to dict"
        missing = [k for k in required_args if k not in parsed_args]
        if missing:
            return False, f"missing required args: {missing}"
        return True, f"tool={name} args_ok"

    if verifier == "json_keys":
        try:
            obj = json.loads(_strip_json_fences(content))
        except json.JSONDecodeError as exc:
            return False, f"invalid JSON: {exc}"
        if not isinstance(obj, dict):
            return False, "JSON root is not an object"
        req = set(item["required_keys"])
        keys = set(obj.keys())
        if item.get("exact_keys"):
            ok = keys == req
        else:
            ok = req.issubset(keys)
        return ok, f"expected_keys={sorted(req)} got={sorted(keys)}"

    if verifier == "json_equals":
        try:
            obj = json.loads(_strip_json_fences(content))
        except json.JSONDecodeError as exc:
            return False, f"invalid JSON: {exc}"
        expected = item["expected_dict"]
        return (obj == expected), f"expected={expected} got={obj}"

    if verifier == "exact_bullets":
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        bullets = [ln for ln in lines if ln.startswith("- ")]
        ok = len(lines) == item["expected_count"] and len(bullets) == item["expected_count"]
        return ok, f"lines={len(lines)} bullets={len(bullets)} expected={item['expected_count']}"

    if verifier == "regex_constraints":
        for ch in item.get("forbid_chars", []):
            if ch in content:
                return False, f"forbidden char {ch!r} present"
        pattern = item["must_match"]
        ok = bool(re.match(pattern, content))
        return ok, "regex matched" if ok else f"regex failed for {content!r}"

    return False, f"unknown verifier: {verifier}"


def run_sanity_eval(
    *,
    base_url: str,
    model_name: str,
    dataset_path: Path,
    temperature: float = 0.0,
    max_tokens: int = 768,
    timeout_s: float = 120.0,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Run all sanity prompts synchronously against /v1/chat/completions and score accuracy."""
    items = load_sanity_dataset(dataset_path)
    url = f"{base_url.rstrip('/')}/v1/chat/completions"

    results: list[dict[str, Any]] = []
    by_category: dict[str, dict[str, int]] = {}

    with httpx.Client(timeout=timeout_s, transport=transport) as client:
        for item in items:
            cat = item["category"]
            by_category.setdefault(cat, {"passed": 0, "total": 0})
            by_category[cat]["total"] += 1

            payload: dict[str, Any] = {
                "model": model_name,
                "messages": [{"role": "user", "content": item["prompt"]}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if item.get("tools"):
                payload["tools"] = item["tools"]
                payload["tool_choice"] = "auto"

            try:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                body = resp.json()
                message = body["choices"][0]["message"]
                passed, detail = verify_item(item, message)
                had_reasoning = bool(message.get("reasoning_content"))
            except Exception as exc:
                passed, detail, had_reasoning = False, f"request_error: {exc}", False

            if passed:
                by_category[cat]["passed"] += 1
            results.append(
                {
                    "id": item["id"],
                    "category": cat,
                    "passed": passed,
                    "detail": detail,
                    "had_reasoning_content": had_reasoning,
                }
            )

    total_passed = sum(1 for r in results if r["passed"])
    total = len(results)
    return {
        "model_name": model_name,
        "dataset_path": str(dataset_path),
        "total_passed": total_passed,
        "total_items": total,
        "accuracy_pct": round((total_passed / total) * 100.0, 2) if total else 0.0,
        "by_category": by_category,
        "items": results,
    }
