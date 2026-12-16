"""Optional live tool detection and benchmarking for Ollama and llama.cpp."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from local_llm_speed_check.estimator import ModelRecommendation

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_IPV4_URL = "http://127.0.0.1:11434"


@dataclass(frozen=True)
class ToolStatus:
    """Availability status for local LLM runtimes."""

    ollama_cli: bool
    ollama_api_reachable: bool
    ollama_models: list[str]
    llama_cli: bool
    ollama_base_url: str = DEFAULT_OLLAMA_IPV4_URL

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

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark result to a JSON-safe dictionary."""
        return asdict(self)


def normalize_ollama_url(raw_url: str) -> str:
    """Normalize OLLAMA_HOST or user-supplied URL into an HTTP base URL."""
    value = raw_url.strip().rstrip("/")
    if not value:
        return DEFAULT_OLLAMA_IPV4_URL
    if "://" not in value:
        value = f"http://{value}"

    parsed = urllib.parse.urlsplit(value)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    if host in {"0.0.0.0", "::", "[::]"}:
        host = "127.0.0.1"
    port = parsed.port or 11434
    return f"{scheme}://{host}:{port}"


def _candidate_ollama_urls(base_url: str | None = None) -> list[str]:
    """Return ordered candidate Ollama base URLs, preferring 127.0.0.1 over localhost."""
    candidates: list[str] = []

    if base_url and base_url.rstrip("/") != DEFAULT_OLLAMA_URL:
        candidates.append(normalize_ollama_url(base_url))

    env_host = os.environ.get("OLLAMA_HOST", "").strip()
    if env_host:
        candidates.append(normalize_ollama_url(env_host))

    candidates.append(DEFAULT_OLLAMA_IPV4_URL)
    candidates.append(DEFAULT_OLLAMA_URL)

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for url in candidates:
        if url not in seen:
            seen.add(url)
            unique.append(url)
    return unique


def _find_ollama_cli() -> bool:
    """Detect the ollama CLI binary in PATH or standard Windows install locations."""
    if shutil.which("ollama") is not None:
        return True

    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    program_files = os.environ.get("ProgramFiles", "").strip()
    candidates: list[Path] = []
    if local_app_data:
        candidates.append(Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe")
    if program_files:
        candidates.append(Path(program_files) / "Ollama" / "ollama.exe")

    return any(path.is_file() for path in candidates)


def detect_ollama(
    base_url: str = DEFAULT_OLLAMA_URL,
    timeout: float = 2.0,
) -> tuple[bool, bool, list[str], str]:
    """Detect Ollama CLI and query running Ollama API for installed models."""
    cli_found = _find_ollama_cli()
    for candidate_url in _candidate_ollama_urls(base_url):
        tags_url = f"{candidate_url}/api/tags"
        req = urllib.request.Request(tags_url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            models = [
                item.get("name", "")
                for item in payload.get("models", [])
                if isinstance(item, dict) and item.get("name")
            ]
            return cli_found, True, models, candidate_url
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            continue

    return cli_found, False, [], _candidate_ollama_urls(base_url)[0]


def detect_llama_cpp() -> bool:
    """Detect if llama.cpp CLI (`llama-cli` or `llama-bench`) is in PATH."""
    return (
        shutil.which("llama-cli") is not None
        or shutil.which("llama-bench") is not None
    )


def detect_local_tools(base_url: str = DEFAULT_OLLAMA_URL) -> ToolStatus:
    """Detect installed local LLM runtimes."""
    ollama_cli, api_ok, models, resolved_url = detect_ollama(base_url=base_url)
    return ToolStatus(
        ollama_cli=ollama_cli,
        ollama_api_reachable=api_ok,
        ollama_models=models,
        llama_cli=detect_llama_cpp(),
        ollama_base_url=resolved_url,
    )


def benchmark_ollama_model(
    model_tag: str,
    prompt: str = "Explain what a CPU cache is in two short sentences.",
    base_url: str = DEFAULT_OLLAMA_IPV4_URL,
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


def _match_installed_tag(catalog_tag: str, installed_models: list[str]) -> str | None:
    """Match a catalog Ollama tag against installed model names."""
    if catalog_tag in installed_models:
        return catalog_tag

    base_no_latest = catalog_tag.removesuffix(":latest")
    for installed in installed_models:
        if installed == f"{base_no_latest}:latest" or installed == base_no_latest:
            return installed
        if installed.startswith(f"{catalog_tag}-"):
            return installed
    return None


def run_live_benchmarks(
    recommendations: list[ModelRecommendation],
    tool_status: ToolStatus,
    base_url: str | None = None,
) -> list[LiveBenchmarkResult]:
    """Benchmark installed Ollama models and attach results to recommendations."""
    if not tool_status.ollama_api_reachable or not tool_status.ollama_models:
        return []

    target_url = base_url or tool_status.ollama_base_url or DEFAULT_OLLAMA_IPV4_URL
    results_by_tag: dict[str, LiveBenchmarkResult] = {}

    for rec in recommendations:
        matched_tag = _match_installed_tag(rec.model.ollama_tag, tool_status.ollama_models)
        if not matched_tag:
            continue
        if matched_tag not in results_by_tag:
            try:
                results_by_tag[matched_tag] = benchmark_ollama_model(
                    matched_tag,
                    base_url=target_url,
                )
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                continue
        bench = results_by_tag[matched_tag]
        rec.measured_ttft_ms = bench.ttft_ms
        rec.measured_tps = bench.tps

    # Also benchmark any installed Ollama models not matched in the displayed top list
    for installed_tag in tool_status.ollama_models:
        if installed_tag in results_by_tag:
            continue
        try:
            results_by_tag[installed_tag] = benchmark_ollama_model(
                installed_tag,
                base_url=target_url,
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            continue

    return list(results_by_tag.values())
