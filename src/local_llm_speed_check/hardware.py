"""Automatic hardware detection using Python stdlib (with optional psutil)."""

from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass, field
import os
import platform
import shutil
import subprocess
from typing import Any

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    psutil = None


@dataclass(frozen=True)
class GPUInfo:
    """Detected GPU device details."""

    name: str
    vram_total_gb: float
    vram_free_gb: float
    backend: str = "nvidia"


@dataclass(frozen=True)
class HardwareInfo:
    """Host system hardware summary."""

    os_name: str
    os_release: str
    architecture: str
    cpu_model: str
    physical_cores: int
    logical_cores: int
    ram_total_gb: float
    ram_free_gb: float
    disk_free_gb: float
    gpus: list[GPUInfo] = field(default_factory=list)
    unified_memory: bool = False

    @property
    def primary_gpu(self) -> GPUInfo | None:
        """Return the GPU with the largest total VRAM, or None."""
        if not self.gpus:
            return None
        return max(self.gpus, key=lambda gpu: gpu.vram_total_gb)

    @property
    def total_vram_gb(self) -> float:
        """Return total VRAM across detected GPUs (or primary unified pool)."""
        if not self.gpus:
            return 0.0
        if self.unified_memory:
            return self.gpus[0].vram_total_gb
        return round(sum(gpu.vram_total_gb for gpu in self.gpus), 2)

    @property
    def free_vram_gb(self) -> float:
        """Return free VRAM across detected GPUs."""
        if not self.gpus:
            return 0.0
        if self.unified_memory:
            return self.gpus[0].vram_free_gb
        return round(sum(gpu.vram_free_gb for gpu in self.gpus), 2)

    def to_dict(self) -> dict[str, Any]:
        """Serialize hardware info to a JSON-safe dictionary."""
        data = asdict(self)
        data["total_vram_gb"] = self.total_vram_gb
        data["free_vram_gb"] = self.free_vram_gb
        return data


def _run_command(cmd: list[str], timeout: float = 3.0) -> str | None:
    """Run a subprocess command and return stdout if successful."""
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def parse_nvidia_smi_output(output: str) -> list[GPUInfo]:
    """Parse CSV output from `nvidia-smi --query-gpu=name,memory.total,memory.free`."""
    gpus: list[GPUInfo] = []
    if not output:
        return gpus

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        name = parts[0] or "NVIDIA GPU"
        try:
            total_mib = float(parts[1])
            free_mib = float(parts[2])
        except ValueError:
            continue
        gpus.append(
            GPUInfo(
                name=name,
                vram_total_gb=round(total_mib / 1024.0, 2),
                vram_free_gb=round(free_mib / 1024.0, 2),
                backend="nvidia",
            )
        )
    return gpus


def _detect_nvidia_gpus() -> list[GPUInfo]:
    """Query NVIDIA GPUs via nvidia-smi if available."""
    if not shutil.which("nvidia-smi"):
        return []
    output = _run_command(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ]
    )
    if not output:
        return []
    return parse_nvidia_smi_output(output)


def _detect_amd_gpus_linux() -> list[GPUInfo]:
    """Best-effort detection of AMD GPUs via rocm-smi or sysfs."""
    if shutil.which("rocm-smi"):
        output = _run_command(["rocm-smi", "--showmeminfo", "vram", "--csv"])
        if output:
            gpus: list[GPUInfo] = []
            for line in output.splitlines()[1:]:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    try:
                        total_bytes = float(parts[1])
                        used_bytes = float(parts[2])
                        total_gb = round(total_bytes / (1024.0**3), 2)
                        free_gb = round(max(0.0, total_bytes - used_bytes) / (1024.0**3), 2)
                        gpus.append(
                            GPUInfo(
                                name=f"AMD GPU ({parts[0]})",
                                vram_total_gb=total_gb,
                                vram_free_gb=free_gb,
                                backend="amd",
                            )
                        )
                    except ValueError:
                        continue
            if gpus:
                return gpus

    drm_root = "/sys/class/drm"
    if os.path.isdir(drm_root):
        gpus = []
        for entry in sorted(os.listdir(drm_root)):
            vram_file = os.path.join(drm_root, entry, "device", "mem_info_vram_total")
            used_file = os.path.join(drm_root, entry, "device", "mem_info_vram_used")
            if os.path.isfile(vram_file):
                try:
                    with open(vram_file, "r", encoding="utf-8") as fh:
                        total_bytes = int(fh.read().strip())
                    used_bytes = 0
                    if os.path.isfile(used_file):
                        with open(used_file, "r", encoding="utf-8") as fh:
                            used_bytes = int(fh.read().strip())
                    gpus.append(
                        GPUInfo(
                            name=f"AMD GPU ({entry})",
                            vram_total_gb=round(total_bytes / (1024.0**3), 2),
                            vram_free_gb=round(max(0, total_bytes - used_bytes) / (1024.0**3), 2),
                            backend="amd",
                        )
                    )
                except (OSError, ValueError):
                    continue
        if gpus:
            return gpus

    return []


def detect_cpu_model() -> str:
    """Detect human-readable CPU model name."""
    system = platform.system()
    if system == "Linux" and os.path.isfile("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        _, _, value = line.partition(":")
                        if value.strip():
                            return value.strip()
        except OSError:
            pass
    elif system == "Darwin":
        brand = _run_command(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return brand
    processor = platform.processor().strip()
    return processor or platform.machine() or "Unknown CPU"


def detect_core_counts() -> tuple[int, int]:
    """Return (physical_cores, logical_cores)."""
    logical = os.cpu_count() or 1
    if psutil is not None:
        try:
            phys = psutil.cpu_count(logical=False)
            log = psutil.cpu_count(logical=True)
            if phys and log:
                return int(phys), int(log)
        except Exception:
            pass

    system = platform.system()
    if system == "Darwin":
        phys_str = _run_command(["sysctl", "-n", "hw.physicalcpu"])
        if phys_str and phys_str.isdigit():
            return int(phys_str), logical
    elif system == "Linux" and os.path.isfile("/proc/cpuinfo"):
        try:
            physical_ids: set[tuple[str, str]] = set()
            current_phys = "0"
            current_core = ""
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        if current_core:
                            physical_ids.add((current_phys, current_core))
                        current_phys = "0"
                        current_core = ""
                    elif stripped.startswith("physical id"):
                        current_phys = stripped.partition(":")[2].strip()
                    elif stripped.startswith("core id"):
                        current_core = stripped.partition(":")[2].strip()
            if current_core:
                physical_ids.add((current_phys, current_core))
            if physical_ids:
                return len(physical_ids), logical
        except OSError:
            pass

    return max(1, logical // 2) if logical > 1 else 1, logical


def detect_ram_gb() -> tuple[float, float]:
    """Return (total_ram_gb, free_ram_gb)."""
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            return (
                round(vm.total / (1024.0**3), 2),
                round(vm.available / (1024.0**3), 2),
            )
        except Exception:
            pass

    system = platform.system()
    if system == "Linux" and os.path.isfile("/proc/meminfo"):
        total_kb = 0
        avail_kb = 0
        free_kb = 0
        try:
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        total_kb = int(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        avail_kb = int(line.split()[1])
                    elif line.startswith("MemFree:"):
                        free_kb = int(line.split()[1])
            effective_avail = avail_kb or free_kb
            return (
                round(total_kb / (1024.0**2), 2),
                round(effective_avail / (1024.0**2), 2),
            )
        except (OSError, ValueError, IndexError):
            pass

    if system == "Darwin":
        mem_bytes_str = _run_command(["sysctl", "-n", "hw.memsize"])
        if mem_bytes_str and mem_bytes_str.isdigit():
            total_gb = round(int(mem_bytes_str) / (1024.0**3), 2)
            # Conservative fallback estimate without psutil on macOS
            return total_gb, round(total_gb * 0.6, 2)

    if system == "Windows":  # pragma: no cover - platform specific
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return (
                round(stat.ullTotalPhys / (1024.0**3), 2),
                round(stat.ullAvailPhys / (1024.0**3), 2),
            )

    return 0.0, 0.0


def detect_disk_free_gb(path: str = ".") -> float:
    """Return free disk space in GB for the given path."""
    try:
        usage = shutil.disk_usage(path)
        return round(usage.free / (1024.0**3), 2)
    except OSError:
        return 0.0


def detect_gpus(ram_total_gb: float, ram_free_gb: float) -> tuple[list[GPUInfo], bool]:
    """Detect GPUs and return (gpus, unified_memory)."""
    nvidia_gpus = _detect_nvidia_gpus()
    if nvidia_gpus:
        return nvidia_gpus, False

    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin" and machine in {"arm64", "aarch64"}:
        # Apple Silicon shares unified memory; macOS typically allows ~75% for Metal.
        metal_total = round(ram_total_gb * 0.75, 2)
        metal_free = round(min(ram_free_gb, metal_total), 2)
        chip_name = detect_cpu_model()
        return (
            [
                GPUInfo(
                    name=f"{chip_name} (Unified Memory)",
                    vram_total_gb=metal_total,
                    vram_free_gb=metal_free,
                    backend="apple_silicon",
                )
            ],
            True,
        )

    if system == "Linux":
        amd_gpus = _detect_amd_gpus_linux()
        if amd_gpus:
            return amd_gpus, False

    return [], False


def detect_hardware(disk_path: str = ".") -> HardwareInfo:
    """Detect complete local system hardware profile."""
    ram_total_gb, ram_free_gb = detect_ram_gb()
    physical_cores, logical_cores = detect_core_counts()
    gpus, unified_memory = detect_gpus(ram_total_gb, ram_free_gb)

    return HardwareInfo(
        os_name=platform.system(),
        os_release=platform.release(),
        architecture=platform.machine(),
        cpu_model=detect_cpu_model(),
        physical_cores=physical_cores,
        logical_cores=logical_cores,
        ram_total_gb=ram_total_gb,
        ram_free_gb=ram_free_gb,
        disk_free_gb=detect_disk_free_gb(disk_path),
        gpus=gpus,
        unified_memory=unified_memory,
    )
