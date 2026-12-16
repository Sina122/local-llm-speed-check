"""Offline memory footprint estimator and model ranker."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any

from local_llm_speed_check.hardware import HardwareInfo

QUANT_BITS_PER_WEIGHT: dict[str, float] = {
    "Q4_K_M": 4.85,
    "Q5_K_M": 5.70,
    "Q6_K": 6.56,
    "Q8_0": 8.50,
    "FP16": 16.00,
}

GPU_DRIVER_BUFFER_GB = 0.75
SYSTEM_RAM_BUFFER_GB = 2.00
GGUF_METADATA_OVERHEAD_GB = 0.15


class FitTier(str, Enum):
    """Memory fit classification for a model on target hardware."""

    FULL_GPU = "Full GPU"
    HYBRID = "Hybrid GPU+RAM"
    CPU_ONLY = "CPU Only"
    TOO_LARGE = "Too Large"


TIER_PRIORITY: dict[FitTier, int] = {
    FitTier.FULL_GPU: 0,
    FitTier.HYBRID: 1,
    FitTier.CPU_ONLY: 2,
    FitTier.TOO_LARGE: 3,
}


@dataclass(frozen=True)
class ModelSpec:
    """Model architecture metadata from the curated catalog."""

    id: str
    name: str
    family: str
    params_b: float
    num_layers: int
    num_kv_heads: int
    head_dim: int
    default_context: int
    ollama_tag: str
    hf_repo: str
    tags: list[str]


@dataclass
class ModelRecommendation:
    """Memory footprint, fit tier, and speed estimate for one model."""

    model: ModelSpec
    quant: str
    context_length: int
    weights_gb: float
    kv_cache_gb: float
    os_buffer_gb: float
    total_required_gb: float
    fit_tier: FitTier
    gpu_offload_pct: float
    estimated_tps: float
    measured_ttft_ms: float | None = None
    measured_tps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation to a JSON-safe dictionary."""
        return {
            "id": self.model.id,
            "name": self.model.name,
            "family": self.model.family,
            "params_b": self.model.params_b,
            "ollama_tag": self.model.ollama_tag,
            "hf_repo": self.model.hf_repo,
            "quant": self.quant,
            "context_length": self.context_length,
            "weights_gb": self.weights_gb,
            "kv_cache_gb": self.kv_cache_gb,
            "os_buffer_gb": self.os_buffer_gb,
            "total_required_gb": self.total_required_gb,
            "fit_tier": self.fit_tier.value,
            "gpu_offload_pct": self.gpu_offload_pct,
            "estimated_tps": self.estimated_tps,
            "measured_ttft_ms": self.measured_ttft_ms,
            "measured_tps": self.measured_tps,
        }


def load_catalog(catalog_path: Path | None = None) -> list[ModelSpec]:
    """Load the curated model catalog from JSON."""
    path = catalog_path or (Path(__file__).resolve().parent / "models_catalog.json")
    with open(path, "r", encoding="utf-8") as fh:
        raw_items = json.load(fh)
    return [ModelSpec(**item) for item in raw_items]


def estimate_weights_gb(params_b: float, quant: str) -> float:
    """Estimate GGUF model weight size in GiB."""
    norm_quant = quant.upper()
    if norm_quant not in QUANT_BITS_PER_WEIGHT:
        supported = ", ".join(QUANT_BITS_PER_WEIGHT)
        raise ValueError(f"Unsupported quantization '{quant}'. Supported: {supported}")
    bits = QUANT_BITS_PER_WEIGHT[norm_quant]
    raw_bytes = params_b * 1_000_000_000 * (bits / 8.0)
    return round((raw_bytes / (1024.0**3)) + GGUF_METADATA_OVERHEAD_GB, 2)


def estimate_kv_cache_gb(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    context_length: int,
    kv_bytes_per_elem: int = 2,
) -> float:
    """Estimate FP16 KV cache memory in GiB for a given context length."""
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    # 2 tensors (K and V) per layer
    total_bytes = (
        2 * num_layers * num_kv_heads * head_dim * context_length * kv_bytes_per_elem
    )
    return round(total_bytes / (1024.0**3), 2)


def _estimate_gpu_bandwidth_gbps(hardware: HardwareInfo) -> float:
    """Heuristic memory bandwidth (GB/s) for the detected GPU or unified pool."""
    gpu = hardware.primary_gpu
    if gpu is None:
        return 0.0
    name = gpu.name.lower()
    if gpu.backend == "apple_silicon":
        if "ultra" in name:
            return 800.0
        if "max" in name:
            return 400.0
        if "pro" in name:
            return 200.0
        return 120.0
    if "4090" in name or "5090" in name:
        return 1008.0
    if "4080" in name or "3090" in name:
        return 736.0
    if "4070" in name or "3080" in name:
        return 504.0
    if "4060" in name or "3060" in name or "3070" in name:
        return 272.0
    if gpu.vram_total_gb >= 20:
        return 700.0
    if gpu.vram_total_gb >= 12:
        return 450.0
    if gpu.vram_total_gb >= 6:
        return 250.0
    return 150.0


def _estimate_ram_bandwidth_gbps(hardware: HardwareInfo) -> float:
    """Conservative DDR4/DDR5 system RAM bandwidth heuristic (GB/s)."""
    if hardware.physical_cores >= 12:
        return 55.0
    if hardware.physical_cores >= 6:
        return 42.0
    return 30.0


def _estimate_tps(
    hardware: HardwareInfo,
    weights_gb: float,
    kv_cache_gb: float,
    fit_tier: FitTier,
    gpu_offload_pct: float,
) -> float:
    """Estimate decode Tokens Per Second (TPS) from memory bandwidth."""
    if fit_tier == FitTier.TOO_LARGE:
        return 0.0

    # Active bytes read per generated token (weights + partial KV cache)
    active_gb = max(0.5, weights_gb + (kv_cache_gb * 0.25))
    ram_bw = _estimate_ram_bandwidth_gbps(hardware)

    if fit_tier == FitTier.CPU_ONLY:
        tps = (ram_bw / active_gb) * 0.65
        return round(max(0.5, tps), 1)

    gpu_bw = _estimate_gpu_bandwidth_gbps(hardware)
    if fit_tier == FitTier.FULL_GPU:
        tps = (gpu_bw / active_gb) * 0.75
        return round(max(1.0, tps), 1)

    # Hybrid GPU+RAM: PCIe / CPU bottleneck slows token generation heavily
    gpu_frac = max(0.05, min(0.95, gpu_offload_pct / 100.0))
    ram_frac = 1.0 - gpu_frac
    effective_bw = 1.0 / ((gpu_frac / max(1.0, gpu_bw)) + (ram_frac / max(1.0, ram_bw)))
    tps = (effective_bw / active_gb) * 0.55
    return round(max(0.5, tps), 1)


def evaluate_model(
    model: ModelSpec,
    hardware: HardwareInfo,
    quant: str = "Q4_K_M",
    context_length: int = 8192,
) -> ModelRecommendation:
    """Compute memory breakdown, fit tier, and estimated TPS for one model."""
    norm_quant = quant.upper()
    weights_gb = estimate_weights_gb(model.params_b, norm_quant)
    kv_cache_gb = estimate_kv_cache_gb(
        num_layers=model.num_layers,
        num_kv_heads=model.num_kv_heads,
        head_dim=model.head_dim,
        context_length=context_length,
    )
    model_footprint_gb = weights_gb + kv_cache_gb

    vram_total = hardware.total_vram_gb
    ram_total = hardware.ram_total_gb

    if vram_total > 0:
        usable_vram = max(0.0, vram_total - GPU_DRIVER_BUFFER_GB)
        if model_footprint_gb <= usable_vram:
            fit_tier = FitTier.FULL_GPU
            os_buffer_gb = GPU_DRIVER_BUFFER_GB
            gpu_offload_pct = 100.0
        elif hardware.unified_memory:
            # On unified memory, VRAM pool already represents max GPU-accessible RAM
            usable_ram = max(0.0, ram_total - SYSTEM_RAM_BUFFER_GB)
            if model_footprint_gb <= usable_ram:
                fit_tier = FitTier.CPU_ONLY
                os_buffer_gb = SYSTEM_RAM_BUFFER_GB
                gpu_offload_pct = 0.0
            else:
                fit_tier = FitTier.TOO_LARGE
                os_buffer_gb = SYSTEM_RAM_BUFFER_GB
                gpu_offload_pct = 0.0
        else:
            usable_ram = max(0.0, ram_total - SYSTEM_RAM_BUFFER_GB)
            combined_usable = usable_vram + usable_ram
            if model_footprint_gb <= combined_usable and usable_vram >= 1.5:
                fit_tier = FitTier.HYBRID
                os_buffer_gb = round(GPU_DRIVER_BUFFER_GB + SYSTEM_RAM_BUFFER_GB, 2)
                gpu_offload_pct = round(min(99.0, (usable_vram / model_footprint_gb) * 100.0), 1)
            elif model_footprint_gb <= usable_ram:
                fit_tier = FitTier.CPU_ONLY
                os_buffer_gb = SYSTEM_RAM_BUFFER_GB
                gpu_offload_pct = 0.0
            else:
                fit_tier = FitTier.TOO_LARGE
                os_buffer_gb = round(GPU_DRIVER_BUFFER_GB + SYSTEM_RAM_BUFFER_GB, 2)
                gpu_offload_pct = 0.0
    else:
        usable_ram = max(0.0, ram_total - SYSTEM_RAM_BUFFER_GB)
        os_buffer_gb = SYSTEM_RAM_BUFFER_GB
        gpu_offload_pct = 0.0
        fit_tier = FitTier.CPU_ONLY if model_footprint_gb <= usable_ram else FitTier.TOO_LARGE

    total_required_gb = round(model_footprint_gb + os_buffer_gb, 2)
    est_tps = _estimate_tps(hardware, weights_gb, kv_cache_gb, fit_tier, gpu_offload_pct)

    return ModelRecommendation(
        model=model,
        quant=norm_quant,
        context_length=context_length,
        weights_gb=weights_gb,
        kv_cache_gb=kv_cache_gb,
        os_buffer_gb=os_buffer_gb,
        total_required_gb=total_required_gb,
        fit_tier=fit_tier,
        gpu_offload_pct=gpu_offload_pct,
        estimated_tps=est_tps,
    )


def rank_models(
    hardware: HardwareInfo,
    catalog: list[ModelSpec] | None = None,
    quant: str = "Q4_K_M",
    context_length: int = 8192,
    top: int | None = None,
) -> list[ModelRecommendation]:
    """Evaluate and rank all catalog models for the given hardware."""
    models = catalog if catalog is not None else load_catalog()
    evaluations = [
        evaluate_model(model, hardware, quant=quant, context_length=context_length)
        for model in models
    ]

    def sort_key(rec: ModelRecommendation) -> tuple[int, float, float]:
        tier_rank = TIER_PRIORITY[rec.fit_tier]
        if rec.fit_tier == FitTier.TOO_LARGE:
            # Closest to fitting first
            return (tier_rank, rec.total_required_gb, -rec.estimated_tps)
        # Prefer best fit tier, then larger capable models that still fit, then faster TPS
        return (tier_rank, -rec.model.params_b, -rec.estimated_tps)

    evaluations.sort(key=sort_key)
    if top is not None and top > 0:
        return evaluations[:top]
    return evaluations
