"""Comprehensive offline CPU validation suite exercising every non-GPU code path."""

from __future__ import annotations

import ast
import asyncio
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console
from rich.table import Table

from a100_arena.config import SLOConfig, load_arena_profile, load_model_config
from a100_arena.gpu_guard import (
    EXIT_CODE_40GB_REJECTED,
    EXIT_CODE_UNSUPPORTED,
    GuardAbortError,
    enforce_guard,
    probe_hardware,
)
from a100_arena.launcher import build_launch_command
from a100_arena.live_host import (
    extract_pinggy_url,
    format_client_snippets,
    generate_temp_api_key,
    resolve_mistral5_config_for_tier,
)
from a100_arena.provenance import build_provenance_manifest, verify_provenance_manifest
from a100_arena.report import generate_report
from a100_arena.sanity_eval import load_sanity_dataset, run_sanity_eval, strip_thinking_blocks
from a100_arena.sse_bench import run_sse_sweep


@dataclass(frozen=True)
class ValidationCheck:
    name: str
    passed: bool
    detail: str


_REFERENCE_ANSWERS: dict[str, dict[str, Any]] = {
    "math_01": {"content": "398"},
    "math_02": {"content": "1245184"},
    "math_03": {"content": "26"},
    "math_04": {"content": "6"},
    "math_05": {"content": "200"},
    "code_01": {
        "content": (
            "```python\n"
            "def fib(n: int) -> int:\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n"
            "```"
        )
    },
    "code_02": {
        "content": (
            "```python\n"
            "def is_palindrome(s: str) -> bool:\n"
            "    cleaned = ''.join(ch.lower() for ch in s if ch.isalnum())\n"
            "    return cleaned == cleaned[::-1]\n"
            "```"
        )
    },
    "code_03": {
        "content": (
            "```python\n"
            "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    out = []\n"
            "    for start, end in sorted(intervals):\n"
            "        if not out or start > out[-1][1]:\n"
            "            out.append([start, end])\n"
            "        else:\n"
            "            out[-1][1] = max(out[-1][1], end)\n"
            "    return out\n"
            "```"
        )
    },
    "code_04": {
        "content": (
            "```python\n"
            "import math\n"
            "def percentile(values: list[float], p: float) -> float:\n"
            "    sv = sorted(values)\n"
            "    rank = (p / 100.0) * (len(sv) - 1)\n"
            "    lo, hi = math.floor(rank), math.ceil(rank)\n"
            "    return sv[lo] * (1.0 - (rank - lo)) + sv[hi] * (rank - lo)\n"
            "```"
        )
    },
    "code_05": {
        "content": (
            "```python\n"
            "def binary_search(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        if nums[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
            "```"
        )
    },
    "tool_01": {
        "tool_calls": [
            {
                "function": {
                    "name": "query_gpu_telemetry",
                    "arguments": json.dumps(
                        {"host": "gpu-node-01", "metrics": ["temperature", "memory"]}
                    ),
                }
            }
        ]
    },
    "tool_02": {
        "tool_calls": [
            {
                "function": {
                    "name": "convert_currency",
                    "arguments": json.dumps(
                        {"amount": 1500, "from_currency": "USD", "to_currency": "EUR"}
                    ),
                }
            }
        ]
    },
    "tool_03": {
        "tool_calls": [
            {
                "function": {
                    "name": "create_jira_issue",
                    "arguments": json.dumps(
                        {"project": "INFRA", "title": "Upgrade vLLM to nightly", "priority": "High"}
                    ),
                }
            }
        ]
    },
    "tool_04": {
        "tool_calls": [
            {
                "function": {
                    "name": "list_largest_files",
                    "arguments": json.dumps({"path": "/mnt/nvme/hf_cache", "limit": 5}),
                }
            }
        ]
    },
    "tool_05": {
        "tool_calls": [
            {
                "function": {
                    "name": "get_benchmark_percentile",
                    "arguments": json.dumps(
                        {"run_id": "run_20261228_a100", "metric": "ttft", "percentile": 99}
                    ),
                }
            }
        ]
    },
    "const_01": {"content": '{"gpu":"NVIDIA A100","arch":"SM80","vram_gb":80}'},
    "const_02": {
        "content": (
            "- Decoding reads active weights from HBM every token step.\n"
            "- Low batch sizes leave Tensor Cores mostly idle.\n"
            "- Memory bandwidth caps achievable tokens per second."
        )
    },
    "const_03": {
        "content": "PagedAttention partitions key value cache memory into noncontiguous blocks for efficient serving."
    },
    "const_04": {"content": '{"ttft_ms":1500,"tpot_ms":40}'},
    "const_05": {"content": '{"arch":"AMPERE"}'},
}


class _MockSSEStream(httpx.AsyncByteStream):
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens

    async def __aiter__(self):
        for tok in self._tokens:
            chunk = {"choices": [{"delta": {"content": tok}}]}
            yield f"data: {json.dumps(chunk)}\n\n".encode()
        yield f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': len(self._tokens)}})}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        return


def _check_config_matrix(repo_root: Path) -> ValidationCheck:
    model_dirs = ["a100_80gb", "g4_blackwell_96gb", "fallback_40gb"]
    loaded_models = []
    for sub in model_dirs:
        paths = sorted((repo_root / "configs" / "models" / sub).glob("*.yaml"))
        if len(paths) != 3:
            return ValidationCheck(
                "Config Matrix", False, f"Expected 3 YAMLs in {sub}, got {len(paths)}"
            )
        for p in paths:
            loaded_models.append(load_model_config(p))

    fallback_models = [m for m in loaded_models if m.tier == "fallback_40gb"]
    for fm in fallback_models:
        assert fm.backend == "llamacpp_server", f"40GB fallback {fm.id} must use llamacpp_server"
        assert "--no-mmproj" in fm.llamacpp_args, f"40GB fallback {fm.id} missing --no-mmproj"

    m40 = next(m for m in loaded_models if m.id == "mistral5_nano_llamacpp_40gb")
    assert "--moe-cache-fit" in m40.llamacpp_args, "40GB fallback missing --moe-cache-fit"
    assert any("UD-Q4_K_XL" in a for a in m40.llamacpp_args), "40GB fallback missing UD-Q4_K_XL"
    assert m40.mtp_speculative_config is None, "40GB fallback must omit MTP"

    q4_40 = next(m for m in loaded_models if m.id == "qwen4_35b_a3b_llamacpp_40gb")
    assert "-ot" in q4_40.llamacpp_args and "per_layer_token_embd=CPU" in q4_40.llamacpp_args
    assert q4_40.mtp_speculative_config is not None
    assert q4_40.mtp_speculative_config.num_speculative_tokens == 2

    profiles = sorted((repo_root / "configs" / "benchmarks").glob("*.yaml"))
    if len(profiles) < 3:
        return ValidationCheck(
            "Config Matrix", False, f"Expected >=3 benchmark profiles, got {len(profiles)}"
        )
    for p in profiles:
        load_arena_profile(p)

    return ValidationCheck(
        "Config Matrix",
        True,
        f"{len(loaded_models)} model configs (3 tiers) + {len(profiles)} benchmark profiles valid",
    )


def _check_guard_matrix(repo_root: Path) -> ValidationCheck:
    scenarios = [
        (
            "NVIDIA A100-SXM4-80GB, GPU-80, 81920, 400.0, 580.82, 92.00, P0, 1410, 1593",
            167.0,
            False,
            False,
            None,
            "A100_80GB_NATIVE",
        ),
        (
            "NVIDIA RTX PRO 6000 Blackwell Server Edition, GPU-g4, 97887, 600.0, 580.82, 98.00, P0, 2617, 14001",
            167.0,
            False,
            False,
            None,
            "G4_BLACKWELL_96GB_NATIVE",
        ),
        (
            "NVIDIA A100-SXM4-40GB, GPU-40, 40960, 400.0, 580.82, 92.00, P0, 1410, 1215",
            83.0,
            False,
            False,
            EXIT_CODE_40GB_REJECTED,
            None,
        ),
        (
            "NVIDIA A100-SXM4-40GB, GPU-40, 40960, 400.0, 580.82, 92.00, P0, 1410, 1215",
            83.0,
            False,
            True,
            None,
            "FALLBACK_A100_40GB_USER_APPROVED",
        ),
        (
            "NVIDIA L4, GPU-l4, 23034, 72.0, 580.82, 95.04, P0, 2040, 6251",
            53.0,
            True,
            False,
            EXIT_CODE_UNSUPPORTED,
            None,
        ),
    ]
    for smi, ram, flag, interactive, expected_exit, expected_tier in scenarios:
        hw = probe_hardware(injected_csv=smi, host_ram_gib=ram)
        if expected_exit is not None:
            try:
                enforce_guard(hw, approve_40gb_flag=flag, interactive=interactive, repo_root=repo_root)
            except GuardAbortError as exc:
                assert exc.exit_code == expected_exit, (
                    f"Expected exit {expected_exit}, got {exc.exit_code}"
                )
            else:
                return ValidationCheck("Hardware Guard Matrix", False, f"Expected abort for {smi}")
        else:
            decision = enforce_guard(
                hw,
                approve_40gb_flag=flag,
                interactive=interactive,
                input_fn=lambda _: "APPROVE-40GB",
                repo_root=repo_root,
                console=Console(quiet=True),
            )
            assert decision.tier_status == expected_tier, (
                f"Expected {expected_tier}, got {decision.tier_status}"
            )

    return ValidationCheck(
        "Hardware Guard Matrix",
        True,
        "5/5 scenarios verified (80GB, G4 96GB, 40GB reject/approve, L4 reject)",
    )


def _check_launch_matrix(repo_root: Path) -> ValidationCheck:
    model_paths = sorted((repo_root / "configs" / "models").rglob("*.yaml"))
    count = 0
    for path in model_paths:
        cfg = load_model_config(path)
        for mtp, bm in [(True, False), (False, False), (True, True)]:
            cmd, env, _ = build_launch_command(
                cfg,
                mtp_enabled=mtp,
                bare_metal=bm,
                base_env={"HF_HUB_ENABLE_HF_TRANSFER": "1", "PATH": "/usr/bin"},
            )
            assert cmd and isinstance(cmd[0], str)
            assert env["HF_XET_HIGH_PERFORMANCE"] == "1"
            assert "HF_HUB_ENABLE_HF_TRANSFER" not in env
            if mtp and cfg.mtp_speculative_config is not None:
                if cfg.backend == "llamacpp_server":
                    assert "--spec-type" in cmd and "draft-mtp" in cmd
                else:
                    assert "--speculative-config" in cmd
            if not mtp:
                assert "--speculative-config" not in cmd
                assert "--spec-type" not in cmd
            count += 1
        cmd_auth, _, _ = build_launch_command(cfg, mtp_enabled=False, api_key="sk-test-123")
        assert "--api-key" in cmd_auth and "sk-test-123" in cmd_auth
    key = generate_temp_api_key()
    assert key.startswith("sk-mistral5-")
    suffix = key.removeprefix("sk-mistral5-")
    assert not any(ch in suffix for ch in "0O1Il"), f"Ambiguous char in temp key: {suffix}"
    snippets = format_client_snippets("https://abc.run.pinggy-free.link/v1", key, "mistral5-nano")
    assert "uv run a100-chat" in snippets and "curl -sS" in snippets
    assert "import json, httpx" not in snippets
    assert (
        extract_pinggy_url("https://abc-12-34.a.free.pinggy.link  https://dashboard.pinggy.io")
        == "https://abc-12-34.a.free.pinggy.link"
    )
    assert strip_thinking_blocks("<think>step 1</think>42") == "42"
    assert strip_thinking_blocks('[THINK]reasoning[/THINK]\n{"arch":"AMPERE"}') == '{"arch":"AMPERE"}'
    assert resolve_mistral5_config_for_tier("A100_80GB_NATIVE", repo_root).is_file()
    assert resolve_mistral5_config_for_tier("G4_BLACKWELL_96GB_NATIVE", repo_root).is_file()
    assert resolve_mistral5_config_for_tier("FALLBACK_A100_40GB_USER_APPROVED", repo_root).is_file()
    return ValidationCheck(
        "Command & Env Matrix",
        True,
        f"{count}/{count} combos + --api-key + live_host helpers verified (hf_transfer scrubbed)",
    )


def _check_end_to_end_mock_pipeline(repo_root: Path) -> ValidationCheck:
    dataset_path = repo_root / "prompts" / "sanity_eval_20.jsonl"
    items = load_sanity_dataset(dataset_path)
    prompt_to_id = {it["prompt"]: it["id"] for it in items}

    def async_sse_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            headers={"Content-Type": "text/event-stream"},
            stream=_MockSSEStream(["Blackwell", " and", " Ampere", " vLLM", " ok."]),
        )

    def sync_sanity_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["messages"][0]["content"]
        item_id = prompt_to_id[prompt]
        msg = _REFERENCE_ANSWERS[item_id]
        return httpx.Response(
            status_code=200,
            json={"choices": [{"message": msg}]},
        )

    slos = SLOConfig(ttft_ms=1500.0, tpot_ms=40.0, itl_ms=45.0)
    sweep_c1 = asyncio.run(
        run_sse_sweep(
            base_url="http://mock-vllm.local",
            model_name="mock-model",
            concurrency=1,
            num_prompts=4,
            input_tokens=64,
            output_tokens=5,
            slos=slos,
            bust_prefix_cache=True,
            transport=httpx.MockTransport(async_sse_handler),
        )
    ).to_dict()
    sweep_c8 = asyncio.run(
        run_sse_sweep(
            base_url="http://mock-vllm.local",
            model_name="mock-model",
            concurrency=8,
            num_prompts=8,
            input_tokens=64,
            output_tokens=5,
            slos=slos,
            bust_prefix_cache=True,
            transport=httpx.MockTransport(async_sse_handler),
        )
    ).to_dict()
    assert sweep_c1["completed_requests"] == 4 and sweep_c8["completed_requests"] == 8

    sanity = run_sanity_eval(
        base_url="http://mock-vllm.local",
        model_name="mock-model",
        dataset_path=dataset_path,
        transport=httpx.MockTransport(sync_sanity_handler),
    )
    if sanity["total_passed"] != 20:
        failed = [it for it in sanity["items"] if not it["passed"]]
        return ValidationCheck(
            "Mock E2E Pipeline", False, f"Sanity {sanity['total_passed']}/20 failed: {failed}"
        )

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        res_file = run_dir / "result_mock_g4.json"
        res_file.write_text(
            json.dumps(
                {
                    "model_id": "mock_g4",
                    "display_name": "Mock G4 Model",
                    "backend": "stock_vllm",
                    "cold_start_seconds": {"mtp_on": 90.0, "mtp_off": 88.0},
                    "concurrency_sweep": [sweep_c1, sweep_c8],
                    "mtp_ablation": {
                        "enabled": True,
                        "mtp_on": [sweep_c1],
                        "mtp_off": [
                            {
                                **sweep_c1,
                                "output_throughput_tps": max(
                                    1.0, sweep_c1["output_throughput_tps"] / 2.0
                                ),
                            }
                        ],
                    },
                    "sanity_eval": sanity,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        manifest = build_provenance_manifest(
            tier_status="G4_BLACKWELL_96GB_NATIVE",
            hardware={
                "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                "vram_mib": 97887,
                "gpu_uuid": "GPU-mock",
            },
            result_files=[res_file],
            sanity_dataset_path=dataset_path,
            repo_root=repo_root,
        )
        manifest_path = run_dir / "provenance_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        ok, errs = verify_provenance_manifest(manifest_path)
        assert ok, f"Manifest verification failed: {errs}"

        report_path = generate_report(run_dir)
        md = report_path.read_text(encoding="utf-8")
        assert "G4_BLACKWELL_96GB_NATIVE" in md
        assert "Colab G4" in md
        for png in (
            "pareto_ttft_vs_throughput.png",
            "itl_vs_concurrency.png",
            "mtp_ablation_speedup.png",
        ):
            p = run_dir / png
            assert p.is_file() and p.stat().st_size > 1000, f"Missing/empty chart: {png}"

    return ValidationCheck(
        "Mock E2E Pipeline",
        True,
        "SSE sweep + 20/20 sanity eval + SHA-256 manifest + report + 3 PNG charts verified",
    )


def _check_notebooks_and_shell(repo_root: Path) -> ValidationCheck:
    nb_paths = [
        repo_root / "notebooks" / "00_cpu_preflight.ipynb",
        repo_root / "notebooks" / "01_a100_g4_vllm_arena.ipynb",
        repo_root / "notebooks" / "02_mistral5_nano_live_host.ipynb",
    ]
    parsed_cells = 0
    for nb_path in nb_paths:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            sanitized_lines = []
            for line in cell["source"]:
                stripped = line.lstrip()
                if stripped.startswith(("%", "!")):
                    sanitized_lines.append("# " + line)
                else:
                    sanitized_lines.append(line)
            ast.parse("".join(sanitized_lines), filename=str(nb_path))
            parsed_cells += 1

    shell_paths = [
        repo_root / "scripts" / "setup_colab_fast.sh",
        repo_root / "deploy" / "bare-metal" / "tune_bare_metal_a100.sh",
    ]
    for sh_path in shell_paths:
        proc = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            return ValidationCheck(
                "Notebooks & Shell", False, f"bash -n failed on {sh_path}: {proc.stderr}"
            )

    return ValidationCheck(
        "Notebooks & Shell",
        True,
        f"{len(nb_paths)} notebooks ({parsed_cells} code cells AST-valid) + {len(shell_paths)} shell scripts bash -n OK",
    )


def _check_markdown_pointers(repo_root: Path) -> ValidationCheck:
    """Verify every relative link and Colab badge path in README.md and docs/*.md resolves on disk."""
    md_files = [repo_root / "README.md", *sorted((repo_root / "docs").glob("*.md"))]
    link_re = re.compile(r"\]\(([^)]+)\)")
    colab_prefix = "https://colab.research.google.com/github/iheb24/inference-google-collab/blob/main/"
    checked = 0
    broken: list[str] = []

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        for raw_target in link_re.findall(text):
            target = raw_target.strip().split("#", 1)[0]
            if not target:
                continue
            if target.startswith(colab_prefix):
                rel = target[len(colab_prefix) :]
                if not (repo_root / rel).exists():
                    broken.append(f"{md_path.name} -> {raw_target}")
                checked += 1
            elif not target.startswith(("http://", "https://", "mailto:")):
                if not (md_path.parent / target).exists():
                    broken.append(f"{md_path.name} -> {raw_target}")
                checked += 1

    if broken:
        return ValidationCheck("Markdown Pointers", False, f"Broken links: {', '.join(broken)}")
    return ValidationCheck(
        "Markdown Pointers",
        True,
        f"{checked}/{checked} relative & Colab badge pointers valid across {len(md_files)} docs",
    )


def _check_repo_hygiene_and_secrets(repo_root: Path) -> ValidationCheck:
    """Verify full Apache-2.0 license, clean notebooks, and no leaked secrets or personal paths."""
    issues: list[str] = []

    license_path = repo_root / "LICENSE"
    if not license_path.is_file():
        issues.append("Missing LICENSE file")
    else:
        lic_text = license_path.read_text(encoding="utf-8")
        if (
            "Apache License" not in lic_text
            or "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION" not in lic_text
        ):
            issues.append("LICENSE is missing full Apache-2.0 text")

    for nb_path in sorted((repo_root / "notebooks").glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            if cell.get("outputs") or cell.get("execution_count") is not None:
                issues.append(f"{nb_path.name} cell {idx} has saved output or execution_count")

    # Build personal-path pattern dynamically so this validator does not self-match.
    forbidden_patterns: list[tuple[str, re.Pattern[str]]] = [
        ("github_pat", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
        ("github_fine_grained_pat", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
        ("hf_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
        ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
        ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
        ("macos_user_path", re.compile(r"/" + r"Users/[A-Za-z0-9._-]+/")),
    ]

    scan_dirs = ["src", "scripts", "tests", "notebooks", "configs", "deploy", "docs", "prompts"]
    scan_files = [
        repo_root / "README.md",
        repo_root / "report.md",
        repo_root / "pyproject.toml",
        repo_root / ".pre-commit-config.yaml",
        repo_root / ".github" / "workflows" / "ci.yml",
    ]
    targets: list[Path] = [p for p in scan_files if p.is_file()]
    for sub in scan_dirs:
        sub_path = repo_root / sub
        if not sub_path.is_dir():
            continue
        for p in sorted(sub_path.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".png"}:
                targets.append(p)

    for path in targets:
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(repo_root)
        for label, pattern in forbidden_patterns:
            if pattern.search(text):
                issues.append(f"{rel}: matched {label}")

    if issues:
        return ValidationCheck("Repo Hygiene & Secrets", False, "; ".join(issues))
    return ValidationCheck(
        "Repo Hygiene & Secrets",
        True,
        f"Apache-2.0 OK, clean notebooks, {len(targets)} files scanned (0 leaks)",
    )


def run_all_validations(repo_root: Path | None = None) -> list[ValidationCheck]:
    root = repo_root or Path(__file__).resolve().parents[2]
    return [
        _check_config_matrix(root),
        _check_guard_matrix(root),
        _check_launch_matrix(root),
        _check_end_to_end_mock_pipeline(root),
        _check_notebooks_and_shell(root),
        _check_markdown_pointers(root),
        _check_repo_hygiene_and_secrets(root),
    ]


def main() -> int:
    console = Console()
    checks = run_all_validations()
    table = Table(title="Offline CPU Validation Suite")
    table.add_column("Stage", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Detail")
    all_ok = True
    for ch in checks:
        all_ok = all_ok and ch.passed
        table.add_row(ch.name, "[green]PASS[/green]" if ch.passed else "[red]FAIL[/red]", ch.detail)
    console.print(table)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
