"""Optional live tool detection and benchmarking for Ollama and llama.cpp."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import shutil
import time
from typing import Any
import urllib.error
import urllib.request

from local_llm_speed_check.estimator import ModelRecommendation


@dataclass(frozen=True)
class ToolStatus:
    """Availability status for local LLM runtimes."""

    ollama_cli: bool
    ollama_api_reachable: bool
    ollama_models: list[str]
    llama_cli: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize tool status to a JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class LiveBenchmarkResult:
    """Measured TTFT and decode TPS from a live runtime."""

    model_tag: str
    ttft_ms: float
    tps: float
    eval_count: int


def detect_ollama(
    base_url: str = "http://localhost:11434",
    timeout: float = 1.5,
) -> tuple[bool, bool, list[str]]:
    """Detect Ollama CLI and query running Ollama API for installed models."""
    cli_found = shutil.which("ollama") is not None
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(tags_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [
            item.get("name", "")
            for item in payload.get("models", [])
            if isinstance(item, dict) and item.get("name")
        ]
        return cli_found, True, models
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return cli_found, False, []


def detect_llama_cpp() -> bool:
    """Detect if llama.cpp CLI (`llama-cli` or `llama-bench`) is in PATH."""
    return (
        shutil.which("llama-cli") is not None
        or shutil.which("llama-bench") is not None
    )


def detect_local_tools(base_url: str = "http://localhost:11434") -> ToolStatus:
    """Detect installed local LLM runtimes."""
    ollama_cli, api_ok, models = detect_ollama(base_url=base_url)
    return ToolStatus(
        ollama_cli=ollama_cli,
        ollama_api_reachable=api_ok,
        ollama_models=models,
        llama_cli=detect_llama_cpp(),
    )


def benchmark_ollama_model(
    model_tag: str,
    prompt: str = "Explain what a CPU cache is in two short sentences.",
    base_url: str = "http://localhost:11434",
    timeout: float = 60.0,
) -> LiveBenchmarkResult:
    """Stream a prompt to Ollama `/api/generate` and measure TTFT and TPS."""
    url = f"{base_url.rstrip('/')}/api/generate"
    body = json.dumps(
        {
            "model": model_tag,
            "prompt": prompt,
            "stream": True,
            "options": {"num_predict": 48, "temperature": 0.0},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start_ns = time.perf_counter_ns()
    first_token_ns: int | None = None
    chunk_count = 0
    eval_count = 0
    eval_duration_ns = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            chunk = json.loads(line)
            if chunk.get("response") and first_token_ns is None:
                first_token_ns = time.perf_counter_ns()
            if chunk.get("response"):
                chunk_count += 1
            if chunk.get("done"):
                eval_count = int(chunk.get("eval_count") or chunk_count)
                eval_duration_ns = int(chunk.get("eval_duration") or 0)
                break

    end_ns = time.perf_counter_ns()
    if first_token_ns is None:
        first_token_ns = end_ns

    ttft_ms = round((first_token_ns - start_ns) / 1_000_000.0, 1)
    if eval_duration_ns > 0 and eval_count > 0:
        tps = round(eval_count / (eval_duration_ns / 1_000_000_000.0), 1)
    else:
        gen_sec = max(0.001, (end_ns - first_token_ns) / 1_000_000_000.0)
        tps = round(max(1, eval_count or chunk_count) / gen_sec, 1)

    return LiveBenchmarkResult(
        model_tag=model_tag,
        ttft_ms=ttft_ms,
        tps=tps,
        eval_count=eval_count or chunk_count,
    )


def run_live_benchmarks(
    recommendations: list[ModelRecommendation],
    tool_status: ToolStatus,
    base_url: str = "http://localhost:11434",
) -> list[LiveBenchmarkResult]:
    """Benchmark installed Ollama models that match the recommendation list."""
    if not tool_status.ollama_api_reachable or not tool_status.ollama_models:
        return []

    installed = set(tool_status.ollama_models)
    results: list[LiveBenchmarkResult] = []
    for rec in recommendations:
        tag = rec.model.ollama_tag
        if tag in installed:
            try:
                bench = benchmark_ollama_model(tag, base_url=base_url)
                rec.measured_ttft_ms = bench.ttft_ms
                rec.measured_tps = bench.tps
                results.append(bench)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                continue
    return results
