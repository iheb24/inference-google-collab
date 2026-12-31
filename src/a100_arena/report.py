"""Report & chart generator turning raw benchmark JSON + provenance into Markdown + PNGs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from a100_arena.provenance import verify_provenance_manifest


def _load_run_records(run_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(run_dir.glob("result_*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def _plot_pareto(records: list[dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for rec in records:
        sweeps = rec.get("concurrency_sweep") or []
        if not sweeps:
            continue
        xs = [s["output_throughput_tps"] for s in sweeps]
        ys = [s["ttft_p99_ms"] for s in sweeps]
        ax.plot(xs, ys, marker="o", linewidth=2, label=rec["display_name"])
        for s in sweeps:
            ax.annotate(
                f"c={s['concurrency']}",
                (s["output_throughput_tps"], s["ttft_p99_ms"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )
    ax.set_xlabel("Output Throughput (tok/s)")
    ax.set_ylabel("TTFT p99 (ms)")
    ax.set_title("Pareto Frontier: Throughput vs. TTFT p99")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_itl(records: list[dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for rec in records:
        sweeps = rec.get("concurrency_sweep") or []
        if not sweeps:
            continue
        xs = [s["concurrency"] for s in sweeps]
        ys = [s["itl_p99_ms"] for s in sweeps]
        ax.plot(xs, ys, marker="s", linewidth=2, label=rec["display_name"])
    ax.axhline(45.0, color="crimson", linestyle=":", label="SLO target (45 ms)")
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("ITL p99 (ms)")
    ax.set_title("Inter-Token Latency p99 vs. Concurrency")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_mtp_ablation(records: list[dict[str, Any]], out_path: Path) -> None:
    labels: list[str] = []
    speedups: list[float] = []
    for rec in records:
        abl = rec.get("mtp_ablation") or {}
        if not abl.get("enabled"):
            continue
        on_map = {s["concurrency"]: s["output_throughput_tps"] for s in abl.get("mtp_on", [])}
        off_map = {s["concurrency"]: s["output_throughput_tps"] for s in abl.get("mtp_off", [])}
        for conc in sorted(set(on_map) & set(off_map)):
            if off_map[conc] > 0:
                labels.append(f"{rec['model_id']}\n(c={conc})")
                speedups.append(round(on_map[conc] / off_map[conc], 2))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if labels:
        bars = ax.bar(labels, speedups, color="#2563eb")
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        for bar, val in zip(bars, speedups, strict=False):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.04,
                f"{val:.2f}x",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )
    else:
        ax.text(0.5, 0.5, "No MTP ablation data recorded", ha="center", va="center")
    ax.set_ylabel("Speedup (MTP=3 / MTP=off)")
    ax.set_title("Native Multi-Token Prediction (MTP) Speculative Speedup")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_report(run_dir: Path) -> Path:
    manifest_path = run_dir / "provenance_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing provenance_manifest.json in {run_dir}")

    ok, errors = verify_provenance_manifest(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = _load_run_records(run_dir)

    _plot_pareto(records, run_dir / "pareto_ttft_vs_throughput.png")
    _plot_itl(records, run_dir / "itl_vs_concurrency.png")
    _plot_mtp_ablation(records, run_dir / "mtp_ablation_speedup.png")

    hw = manifest.get("hardware", {})
    tier = manifest.get("tier_status", "UNKNOWN")
    sw = manifest.get("software", {})
    telem = manifest.get("telemetry", {})
    throttle_any = any(t.get("throttled") for t in telem.values() if isinstance(t, dict))

    sw_parts = [
        f"Python `{sw.get('python')}`",
        f"PyTorch `{sw.get('torch')}`",
        f"vLLM `{sw.get('vllm')}`",
        f"Triton `{sw.get('triton')}`",
    ]
    if sw.get("llama_server"):
        sw_parts.append(f"llama-server `{sw.get('llama_server')}`")
    sw_parts.append(f"`HF_XET_HIGH_PERFORMANCE={sw.get('hf_xet_high_performance')}`")

    lines = [
        "# A100 & G4 vLLM Arena — Benchmark Report",
        "",
        "## Provenance & Credibility Header",
        "",
        f"- **Tier Status:** `{tier}`",
        f"- **Integrity Check:** `{'PASS' if ok else 'FAIL'}`"
        + (f" ({'; '.join(errors)})" if errors else ""),
        f"- **Manifest SHA-256:** `{manifest.get('manifest_sha256')}`",
        f"- **GPU:** `{hw.get('gpu_name')}` (`{hw.get('vram_mib')} MiB`, UUID `{hw.get('gpu_uuid')}`)",
        f"- **Power Cap / Driver / VBIOS:** `{hw.get('power_limit_w')} W` | "
        f"`{hw.get('driver_version')}` | `{hw.get('vbios_version')}`",
        f"- **Host RAM:** `{hw.get('host_ram_gib')} GiB`",
        f"- **Software Stack:** {', '.join(sw_parts)}",
        f"- **Thermal/Power Throttling Detected:** `{'YES' if throttle_any else 'NO'}`",
        f"- **Git Commit:** `{manifest.get('git_commit_sha')}`",
        f"- **Timestamp (UTC):** `{manifest.get('started_at_utc')}` → `{manifest.get('completed_at_utc')}`",
        "",
    ]

    if tier == "FALLBACK_A100_40GB_USER_APPROVED":
        lines.extend(
            [
                "> **WARNING:** This run executed on an explicitly user-approved **A100 40GB fallback**.",
                "> Do not compare these numbers directly against native A100 80GB all-vLLM results.",
                "",
            ]
        )
    elif tier == "G4_BLACKWELL_96GB_NATIVE":
        lines.extend(
            [
                "> **INFO:** This run executed on **Colab G4 (NVIDIA RTX PRO 6000 Blackwell 96GB, `sm_120`)**.",
                "> Do not conflate Blackwell (`sm_120`) numbers with Ampere A100 (`sm_80`) baselines.",
                "",
            ]
        )

    # Cold-start table
    lines.extend(
        [
            "## Cold-Start Weight Loading",
            "",
            "| Model | Backend | MTP ON Load (s) | MTP OFF Load (s) |",
            "| :--- | :--- | ---: | ---: |",
        ]
    )
    for rec in records:
        cs = rec.get("cold_start_seconds") or {}
        on_s = cs.get("mtp_on", cs.get("default", "—"))
        off_s = cs.get("mtp_off", "—")
        lines.append(f"| {rec['display_name']} | `{rec['backend']}` | {on_s} | {off_s} |")

    # Main concurrency sweep table
    lines.extend(
        [
            "",
            "## Concurrency Sweep & SLO Goodput Leaderboard",
            "",
            "| Model | Conc | Tok/s | Req/s | Goodput (req/s) | Goodput (%) | TTFT p50/p99 (ms) | TPOT p50/p99 (ms) | ITL p99 (ms) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rec in records:
        for s in rec.get("concurrency_sweep") or []:
            lines.append(
                f"| {rec['display_name']} | {s['concurrency']} | {s['output_throughput_tps']:.1f} | "
                f"{s['request_throughput_rps']:.2f} | {s['goodput_rps']:.2f} | {s['goodput_pct']:.1f}% | "
                f"{s['ttft_p50_ms']:.0f} / {s['ttft_p99_ms']:.0f} | "
                f"{s['tpot_p50_ms']:.1f} / {s['tpot_p99_ms']:.1f} | {s['itl_p99_ms']:.1f} |"
            )

    # MTP ablation table
    lines.extend(
        [
            "",
            "## MTP Speculative Decoding Ablation (MTP=3 vs. MTP=off)",
            "",
            "| Model | Conc | MTP OFF (tok/s) | MTP ON (tok/s) | Speedup |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for rec in records:
        abl = rec.get("mtp_ablation") or {}
        if not abl.get("enabled"):
            continue
        on_map = {s["concurrency"]: s["output_throughput_tps"] for s in abl.get("mtp_on", [])}
        off_map = {s["concurrency"]: s["output_throughput_tps"] for s in abl.get("mtp_off", [])}
        for conc in sorted(set(on_map) & set(off_map)):
            sp = on_map[conc] / off_map[conc] if off_map[conc] > 0 else 0.0
            lines.append(
                f"| {rec['display_name']} | {conc} | {off_map[conc]:.1f} | {on_map[conc]:.1f} | **{sp:.2f}x** |"
            )

    # Sanity scorecard
    lines.extend(
        [
            "",
            "## 20-Prompt Deterministic Quality & Tool-Call Sanity",
            "",
            "| Model | Overall | Math | Coding | Tool Calling | Constraints |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rec in records:
        se = rec.get("sanity_eval")
        if not se:
            continue
        bc = se.get("by_category") or {}

        def _fmt(cat: str, by_cat: dict[str, Any] = bc) -> str:
            d = by_cat.get(cat)
            return f"{d['passed']}/{d['total']}" if d else "—"

        lines.append(
            f"| {rec['display_name']} | **{se['total_passed']}/{se['total_items']}** ({se['accuracy_pct']:.1f}%) | "
            f"{_fmt('math')} | {_fmt('coding')} | {_fmt('tool_calling')} | {_fmt('constraints')} |"
        )

    lines.extend(
        [
            "",
            "## Charts",
            "",
            "![Pareto TTFT vs Throughput](pareto_ttft_vs_throughput.png)",
            "",
            "![ITL vs Concurrency](itl_vs_concurrency.png)",
            "",
            "![MTP Ablation Speedup](mtp_ablation_speedup.png)",
            "",
        ]
    )

    report_path = run_dir / "BENCHMARK_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="a100-report",
        description="Verify provenance manifest and render Markdown + PNG benchmark report.",
    )
    parser.add_argument(
        "run_dir", type=Path, help="Directory containing result_*.json and provenance_manifest.json"
    )
    args = parser.parse_args(argv)
    report_path = generate_report(args.run_dir)
    print(f"Generated report: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
