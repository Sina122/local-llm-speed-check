"""Command-line interface for local-llm-speed-check."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from local_llm_speed_check import __version__
from local_llm_speed_check.estimator import (
    QUANT_BITS_PER_WEIGHT,
    ModelRecommendation,
    rank_models,
)
from local_llm_speed_check.hardware import HardwareInfo, detect_hardware
from local_llm_speed_check.runner import (
    DEFAULT_OLLAMA_URL,
    LiveBenchmarkResult,
    ToolStatus,
    detect_local_tools,
    run_live_benchmarks,
)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="local-llm-speed-check",
        description="Estimate local LLM memory fit and decode speed for your hardware.",
    )
    parser.add_argument(
        "--context",
        type=int,
        default=8192,
        help="Context window length in tokens (default: 8192).",
    )
    parser.add_argument(
        "--quant",
        type=str,
        default="Q4_K_M",
        choices=list(QUANT_BITS_PER_WEIGHT.keys()),
        help="Quantization format (default: Q4_K_M).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Maximum number of ranked models to display (default: 10).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Benchmark installed Ollama models and show measured TTFT and TPS.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print structured JSON output instead of a table.",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_URL,
        help="Ollama API base URL (default: http://localhost:11434).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _format_table(
    hardware: HardwareInfo,
    tools: ToolStatus,
    recs: list[ModelRecommendation],
    live: bool,
    live_results: list[LiveBenchmarkResult] | None = None,
) -> str:
    """Format hardware summary, tool status, and ranked model table."""
    lines: list[str] = []
    lines.append("=== Hardware Summary ===")
    lines.append(f"OS:       {hardware.os_name} {hardware.os_release} ({hardware.architecture})")
    lines.append(
        f"CPU:      {hardware.cpu_model} "
        f"({hardware.physical_cores} physical / {hardware.logical_cores} logical cores)"
    )
    lines.append(f"RAM:      {hardware.ram_free_gb:.2f} GB free / {hardware.ram_total_gb:.2f} GB total")
    if hardware.gpus:
        for idx, gpu in enumerate(hardware.gpus):
            lines.append(
                f"GPU {idx}:    {gpu.name} "
                f"({gpu.vram_free_gb:.2f} GB free / {gpu.vram_total_gb:.2f} GB total)"
            )
    else:
        lines.append("GPU:      None detected (CPU-only mode)")
    lines.append(f"Disk:     {hardware.disk_free_gb:.2f} GB free")
    lines.append(
        f"Runtimes: Ollama API={'yes' if tools.ollama_api_reachable else 'no'} "
        f"(installed={len(tools.ollama_models)}), "
        f"llama.cpp={'yes' if tools.llama_cli else 'no'}"
    )
    lines.append("")

    headers = [
        "Model",
        "Quant",
        "Weights",
        "KV",
        "Total",
        "Fit Tier",
        "Est. TPS",
    ]
    if live:
        headers.extend(["Live TTFT", "Live TPS"])

    rows: list[list[str]] = []
    for rec in recs:
        row = [
            rec.model.id,
            rec.quant,
            f"{rec.weights_gb:.2f}G",
            f"{rec.kv_cache_gb:.2f}G",
            f"{rec.total_required_gb:.2f}G",
            rec.fit_tier.value,
            f"{rec.estimated_tps:.1f}" if rec.estimated_tps > 0 else "-",
        ]
        if live:
            ttft = f"{rec.measured_ttft_ms:.1f}ms" if rec.measured_ttft_ms is not None else "-"
            tps = f"{rec.measured_tps:.1f}" if rec.measured_tps is not None else "-"
            row.extend([ttft, tps])
        rows.append(row)

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(values: list[str]) -> str:
        return " | ".join(val.ljust(widths[i]) for i, val in enumerate(values))

    lines.append(fmt_row(headers))
    lines.append("-+-".join("-" * w for w in widths))
    for row in rows:
        lines.append(fmt_row(row))

    if live and live_results:
        lines.append("")
        lines.append("=== Live Ollama Benchmarks ===")
        for res in live_results:
            lines.append(
                f"{res.model_tag}: TTFT={res.ttft_ms:.1f}ms | TPS={res.tps:.1f} ({res.eval_count} tokens)"
            )

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    hardware = detect_hardware()
    tools = detect_local_tools(base_url=args.ollama_url)
    recommendations = rank_models(
        hardware=hardware,
        quant=args.quant,
        context_length=args.context,
        top=args.top,
    )

    live_results: list[LiveBenchmarkResult] = []
    if args.live:
        live_results = run_live_benchmarks(
            recommendations=recommendations,
            tool_status=tools,
        )

    if args.json_output:
        payload = {
            "hardware": hardware.to_dict(),
            "tools": tools.to_dict(),
            "recommendations": [rec.to_dict() for rec in recommendations],
            "live_benchmarks": [res.to_dict() for res in live_results],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(
            _format_table(
                hardware,
                tools,
                recommendations,
                live=args.live,
                live_results=live_results,
            )
        )

    return 0
