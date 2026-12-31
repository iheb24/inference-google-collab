"""End-to-end benchmark orchestrator: Server lifecycle -> Warmup -> Sweeps -> MTP ablation -> Sanity."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console

from a100_arena.config import ArenaProfile, ModelConfig, load_arena_profile, load_model_config
from a100_arena.gpu_guard import GuardAbortError, enforce_guard, probe_hardware
from a100_arena.launcher import ManagedModelServer
from a100_arena.provenance import GpuTelemetrySampler, build_provenance_manifest
from a100_arena.sanity_eval import run_sanity_eval
from a100_arena.sse_bench import run_sse_sweep


def _run_vllm_bench_optional(
    *,
    base_url: str,
    model_repo: str,
    served_name: str,
    concurrency: int,
    num_prompts: int,
    input_tokens: int,
    output_tokens: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    result_dir: Path,
    result_filename: str,
) -> dict[str, Any] | None:
    """Optionally invoke `vllm bench serve` when requested and installed."""
    if shutil.which("vllm") is None:
        return None
    cmd = [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "vllm",
        "--base-url",
        base_url,
        "--model",
        model_repo,
        "--served-model-name",
        served_name,
        "--dataset-name",
        "random",
        "--random-input-len",
        str(input_tokens),
        "--random-output-len",
        str(output_tokens),
        "--num-prompts",
        str(num_prompts),
        "--max-concurrency",
        str(concurrency),
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,90,99",
        "--goodput",
        f"ttft:{int(ttft_slo_ms)}",
        f"tpot:{int(tpot_slo_ms)}",
        "--save-result",
        "--result-dir",
        str(result_dir),
        "--result-filename",
        result_filename,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out_file = result_dir / result_filename
    if proc.returncode == 0 and out_file.is_file():
        return json.loads(out_file.read_text(encoding="utf-8"))
    return None


def benchmark_single_model(
    cfg: ModelConfig,
    profile: ArenaProfile,
    *,
    run_dir: Path,
    port: int = 8000,
    bare_metal: bool = False,
    skip_mtp_ablation: bool = False,
    use_vllm_bench: bool = False,
    console: Console | None = None,
) -> tuple[Path, dict[str, Any]]:
    out = console or Console(stderr=True)
    out.print(f"\n[bold cyan]=== Benchmarking {cfg.display_name} ({cfg.id}) ===[/bold cyan]")

    model_record: dict[str, Any] = {
        "model_id": cfg.id,
        "display_name": cfg.display_name,
        "architecture": cfg.architecture,
        "tier": cfg.tier,
        "backend": cfg.bare_metal_override.backend
        if (bare_metal and cfg.bare_metal_override)
        else cfg.backend,
        "model_repo": cfg.bare_metal_override.model_repo
        if (bare_metal and cfg.bare_metal_override)
        else cfg.model_repo,
        "served_model_name": cfg.served_model_name,
        "quantization_note": cfg.quantization_note,
        "engine_warning": cfg.engine_warning,
        "cold_start_seconds": {},
        "concurrency_sweep": [],
        "long_context_probe": [],
        "mtp_ablation": {"enabled": False, "mtp_on": [], "mtp_off": []},
        "sanity_eval": None,
    }
    telemetry = GpuTelemetrySampler(interval_s=2.0)
    telemetry.start()

    try:
        # Phase 1: Primary run with MTP enabled (when supported)
        mtp_available = cfg.mtp_speculative_config is not None
        log_on = run_dir / f"server_{cfg.id}_mtp_on.log"
        with ManagedModelServer(
            cfg,
            mtp_enabled=mtp_available,
            port=port,
            bare_metal=bare_metal,
            log_path=log_on,
            startup_timeout_s=cfg.startup_timeout_s,
        ) as srv:
            model_record["cold_start_seconds"]["mtp_on" if mtp_available else "default"] = (
                srv.cold_start_seconds
            )
            out.print(f"[green]Server healthy in {srv.cold_start_seconds}s[/green]")

            # Warmup (discarded)
            if profile.warmup.num_requests > 0:
                out.print(f"Running {profile.warmup.num_requests} warmup requests (discarded)...")
                asyncio.run(
                    run_sse_sweep(
                        base_url=srv.base_url,
                        model_name=cfg.served_model_name,
                        concurrency=min(4, profile.warmup.num_requests),
                        num_prompts=profile.warmup.num_requests,
                        input_tokens=profile.warmup.input_tokens,
                        output_tokens=profile.warmup.output_tokens,
                        slos=profile.slos,
                        bust_prefix_cache=True,
                    )
                )

            # Concurrency sweep
            for conc in profile.concurrency_sweep.concurrencies:
                out.print(
                    f"Concurrency sweep c={conc} "
                    f"({profile.concurrency_sweep.input_tokens} in / "
                    f"{profile.concurrency_sweep.output_tokens} out)..."
                )
                summary = asyncio.run(
                    run_sse_sweep(
                        base_url=srv.base_url,
                        model_name=cfg.served_model_name,
                        concurrency=conc,
                        num_prompts=profile.concurrency_sweep.prompts_per_level,
                        input_tokens=profile.concurrency_sweep.input_tokens,
                        output_tokens=profile.concurrency_sweep.output_tokens,
                        slos=profile.slos,
                        bust_prefix_cache=profile.concurrency_sweep.bust_prefix_cache,
                    )
                ).to_dict()
                if use_vllm_bench and cfg.backend != "llamacpp_server":
                    vb = _run_vllm_bench_optional(
                        base_url=srv.base_url,
                        model_repo=model_record["model_repo"],
                        served_name=cfg.served_model_name,
                        concurrency=conc,
                        num_prompts=profile.concurrency_sweep.prompts_per_level,
                        input_tokens=profile.concurrency_sweep.input_tokens,
                        output_tokens=profile.concurrency_sweep.output_tokens,
                        ttft_slo_ms=profile.slos.ttft_ms,
                        tpot_slo_ms=profile.slos.tpot_ms,
                        result_dir=run_dir,
                        result_filename=f"vllm_bench_{cfg.id}_c{conc}.json",
                    )
                    if vb is not None:
                        summary["vllm_bench_ref"] = f"vllm_bench_{cfg.id}_c{conc}.json"
                model_record["concurrency_sweep"].append(summary)

            # Long-context prefill probe
            for conc in profile.long_context_probe.concurrencies:
                out.print(
                    f"Long-context probe c={conc} "
                    f"({profile.long_context_probe.input_tokens} in / "
                    f"{profile.long_context_probe.output_tokens} out)..."
                )
                lc = asyncio.run(
                    run_sse_sweep(
                        base_url=srv.base_url,
                        model_name=cfg.served_model_name,
                        concurrency=conc,
                        num_prompts=profile.long_context_probe.prompts_per_level,
                        input_tokens=profile.long_context_probe.input_tokens,
                        output_tokens=profile.long_context_probe.output_tokens,
                        slos=profile.slos,
                        bust_prefix_cache=profile.long_context_probe.bust_prefix_cache,
                        timeout_s=300.0,
                    )
                ).to_dict()
                model_record["long_context_probe"].append(lc)

            # MTP ON slice (reuse warmed server)
            run_ablation = (
                profile.mtp_ablation.enabled and mtp_available and not skip_mtp_ablation
            )
            if run_ablation:
                model_record["mtp_ablation"]["enabled"] = True
                for conc in profile.mtp_ablation.concurrencies:
                    out.print(f"MTP ablation (ON) c={conc}...")
                    rec = asyncio.run(
                        run_sse_sweep(
                            base_url=srv.base_url,
                            model_name=cfg.served_model_name,
                            concurrency=conc,
                            num_prompts=profile.mtp_ablation.prompts_per_level,
                            input_tokens=profile.mtp_ablation.input_tokens,
                            output_tokens=profile.mtp_ablation.output_tokens,
                            slos=profile.slos,
                            bust_prefix_cache=True,
                        )
                    ).to_dict()
                    model_record["mtp_ablation"]["mtp_on"].append(rec)

            # 20-prompt deterministic sanity eval
            sanity_path = Path(profile.sanity_eval.dataset_path)
            if sanity_path.is_file():
                out.print(f"Running 20-prompt sanity eval ({sanity_path})...")
                model_record["sanity_eval"] = run_sanity_eval(
                    base_url=srv.base_url,
                    model_name=cfg.served_model_name,
                    dataset_path=sanity_path,
                    temperature=profile.sanity_eval.temperature,
                    max_tokens=profile.sanity_eval.max_tokens,
                    timeout_s=profile.sanity_eval.timeout_seconds,
                )

        # Phase 2: MTP OFF ablation
        if model_record["mtp_ablation"]["enabled"]:
            log_off = run_dir / f"server_{cfg.id}_mtp_off.log"
            with ManagedModelServer(
                cfg,
                mtp_enabled=False,
                port=port,
                bare_metal=bare_metal,
                log_path=log_off,
                startup_timeout_s=cfg.startup_timeout_s,
            ) as srv_off:
                model_record["cold_start_seconds"]["mtp_off"] = srv_off.cold_start_seconds
                out.print(f"[green]MTP-OFF server healthy in {srv_off.cold_start_seconds}s[/green]")
                if profile.warmup.num_requests > 0:
                    asyncio.run(
                        run_sse_sweep(
                            base_url=srv_off.base_url,
                            model_name=cfg.served_model_name,
                            concurrency=min(4, profile.warmup.num_requests),
                            num_prompts=profile.warmup.num_requests,
                            input_tokens=profile.warmup.input_tokens,
                            output_tokens=profile.warmup.output_tokens,
                            slos=profile.slos,
                            bust_prefix_cache=True,
                        )
                    )
                for conc in profile.mtp_ablation.concurrencies:
                    out.print(f"MTP ablation (OFF) c={conc}...")
                    rec = asyncio.run(
                        run_sse_sweep(
                            base_url=srv_off.base_url,
                            model_name=cfg.served_model_name,
                            concurrency=conc,
                            num_prompts=profile.mtp_ablation.prompts_per_level,
                            input_tokens=profile.mtp_ablation.input_tokens,
                            output_tokens=profile.mtp_ablation.output_tokens,
                            slos=profile.slos,
                            bust_prefix_cache=True,
                        )
                    ).to_dict()
                    model_record["mtp_ablation"]["mtp_off"].append(rec)
    finally:
        telem_summary = telemetry.stop().to_dict()

    out_path = run_dir / f"result_{cfg.id}.json"
    out_path.write_text(json.dumps(model_record, indent=2) + "\n", encoding="utf-8")
    return out_path, telem_summary


def _purge_hf_hub_cache(console: Console) -> None:
    """Remove cached HF and llama.cpp model files between runs to stay within Colab's ~200 GB disk."""
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        hub_dir = Path(env_hub)
    else:
        hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
        hub_dir = hf_home / "hub"
    if hub_dir.is_dir():
        removed_hf = 0
        for child in hub_dir.iterdir():
            if child.is_dir() and child.name.startswith("models--"):
                shutil.rmtree(child, ignore_errors=True)
                removed_hf += 1
        if removed_hf:
            console.print(f"[dim]Purged {removed_hf} cached HF model dir(s) from {hub_dir}.[/dim]")

    llama_dirs: list[Path] = []
    if os.environ.get("LLAMA_CACHE"):
        llama_dirs.append(Path(os.environ["LLAMA_CACHE"]))
    if os.environ.get("XDG_CACHE_HOME"):
        llama_dirs.append(Path(os.environ["XDG_CACHE_HOME"]) / "llama.cpp")
    llama_dirs.append(Path.home() / ".cache" / "llama.cpp")

    seen: set[Path] = set()
    for ldir in llama_dirs:
        resolved = ldir.resolve()
        if resolved in seen or not ldir.is_dir():
            continue
        seen.add(resolved)
        removed_llama = 0
        for child in ldir.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except OSError:
                    continue
            removed_llama += 1
        if removed_llama:
            console.print(f"[dim]Purged {removed_llama} cached llama.cpp item(s) from {ldir}.[/dim]")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="a100-bench",
        description="Run the A100 & G4 vLLM Arena benchmark suite with provenance & GPU guard.",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path("configs/benchmarks/arena_profile.yaml"),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        type=Path,
        default=None,
        help="Explicit model YAML paths. Defaults to all configs in guard-selected tier directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--bare-metal", action="store_true")
    parser.add_argument("--skip-mtp-ablation", action="store_true")
    parser.add_argument("--use-vllm-bench", action="store_true")
    parser.add_argument("--approve-40gb-fallback", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument(
        "--purge-hf-cache-between-models",
        action="store_true",
        help="Delete models--* directories from HF hub cache between models to avoid Colab's ~200 GB disk wall.",
    )
    args = parser.parse_args(argv)

    console = Console()
    started_at = datetime.now(timezone.utc).isoformat()
    try:
        hw = probe_hardware()
        decision = enforce_guard(
            hw,
            approve_40gb_flag=args.approve_40gb_fallback,
            interactive=args.interactive,
            console=console,
        )
    except GuardAbortError as exc:
        console.print(f"[bold red]GUARD ABORT ({exc.exit_code}):[/bold red] {exc}")
        return exc.exit_code

    profile = load_arena_profile(args.profile)
    model_paths = (
        args.models if args.models is not None else sorted(decision.config_dir.glob("*.yaml"))
    )
    if not model_paths:
        console.print(f"[red]No model YAML configs found in {decision.config_dir}[/red]")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_files: list[Path] = []
    telemetry_by_model: dict[str, dict[str, Any]] = {}

    for idx, m_path in enumerate(model_paths):
        cfg = load_model_config(m_path)
        res_file, telem = benchmark_single_model(
            cfg,
            profile,
            run_dir=args.output_dir,
            port=args.port,
            bare_metal=args.bare_metal,
            skip_mtp_ablation=args.skip_mtp_ablation,
            use_vllm_bench=args.use_vllm_bench,
            console=console,
        )
        result_files.append(res_file)
        telemetry_by_model[cfg.id] = telem
        if args.purge_hf_cache_between_models and idx < len(model_paths) - 1:
            _purge_hf_hub_cache(console)

    manifest = build_provenance_manifest(
        tier_status=decision.tier_status,
        hardware=decision.hardware.to_dict(),
        result_files=result_files,
        sanity_dataset_path=Path(profile.sanity_eval.dataset_path),
        telemetry_by_model=telemetry_by_model,
        started_at_utc=started_at,
    )
    manifest_path = args.output_dir / "provenance_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    console.print(f"[bold green]Saved provenance manifest:[/bold green] {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
