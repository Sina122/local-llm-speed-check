"""Unit tests for local-llm-speed-check."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_llm_speed_check.cli import main as cli_main
from local_llm_speed_check.estimator import (
    FitTier,
    ModelSpec,
    estimate_kv_cache_gb,
    estimate_weights_gb,
    evaluate_model,
    load_catalog,
    rank_models,
)
from local_llm_speed_check.hardware import (
    GPUInfo,
    HardwareInfo,
    detect_hardware,
    parse_nvidia_smi_output,
)
from local_llm_speed_check.runner import (
    ToolStatus,
    benchmark_ollama_model,
    detect_local_tools,
    normalize_ollama_url,
    run_live_benchmarks,
)


class TestHardwareDetection(unittest.TestCase):
    """Tests for hardware parsing and detection fallbacks."""

    def test_parse_nvidia_smi_single_and_multi_gpu(self) -> None:
        sample = (
            "NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 7420\n"
            "NVIDIA GeForce RTX 3090, 24576, 23000\n"
            "BadLineWithoutNumbers, N/A, N/A\n"
        )
        gpus = parse_nvidia_smi_output(sample)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0].name, "NVIDIA GeForce RTX 4060 Laptop GPU")
        self.assertAlmostEqual(gpus[0].vram_total_gb, 8.0, places=1)
        self.assertAlmostEqual(gpus[0].vram_free_gb, 7.25, places=1)
        self.assertEqual(gpus[1].vram_total_gb, 24.0)

    def test_parse_nvidia_smi_empty(self) -> None:
        self.assertEqual(parse_nvidia_smi_output(""), [])

    @patch("local_llm_speed_check.hardware.detect_gpus", return_value=([], False))
    @patch("local_llm_speed_check.hardware.detect_ram_gb", return_value=(16.0, 10.5))
    @patch("local_llm_speed_check.hardware.detect_core_counts", return_value=(8, 16))
    @patch("local_llm_speed_check.hardware.detect_cpu_model", return_value="Intel Core i7-13650HX")
    @patch("local_llm_speed_check.hardware.detect_disk_free_gb", return_value=120.5)
    def test_detect_hardware_cpu_only(
        self,
        _mock_disk: object,
        _mock_cpu: object,
        _mock_cores: object,
        _mock_ram: object,
        _mock_gpus: object,
    ) -> None:
        hw = detect_hardware()
        self.assertEqual(hw.cpu_model, "Intel Core i7-13650HX")
        self.assertEqual(hw.physical_cores, 8)
        self.assertEqual(hw.logical_cores, 16)
        self.assertEqual(hw.ram_total_gb, 16.0)
        self.assertEqual(hw.total_vram_gb, 0.0)
        self.assertIsNone(hw.primary_gpu)


class TestEstimatorAndRanker(unittest.TestCase):
    """Tests for memory math, fit tier classification, and ranking."""

    def setUp(self) -> None:
        self.model_7b = ModelSpec(
            id="qwen2.5:7b",
            name="Qwen 2.5 7B Instruct",
            family="Qwen",
            params_b=7.61,
            num_layers=28,
            num_kv_heads=4,
            head_dim=128,
            default_context=32768,
            ollama_tag="qwen2.5:7b",
            hf_repo="Qwen/Qwen2.5-7B-Instruct-GGUF",
            tags=["general"],
        )
        self.model_70b = ModelSpec(
            id="llama3.3:70b",
            name="Llama 3.3 70B Instruct",
            family="Llama",
            params_b=70.6,
            num_layers=80,
            num_kv_heads=8,
            head_dim=128,
            default_context=131072,
            ollama_tag="llama3.3:70b",
            hf_repo="bartowski/Llama-3.3-70B-Instruct-GGUF",
            tags=["general"],
        )

    def test_weights_and_kv_cache_scaling(self) -> None:
        w_q4 = estimate_weights_gb(7.61, "Q4_K_M")
        w_q8 = estimate_weights_gb(7.61, "Q8_0")
        w_fp16 = estimate_weights_gb(7.61, "FP16")
        self.assertLess(w_q4, w_q8)
        self.assertLess(w_q8, w_fp16)

        kv_4k = estimate_kv_cache_gb(28, 4, 128, 4096)
        kv_8k = estimate_kv_cache_gb(28, 4, 128, 8192)
        self.assertAlmostEqual(kv_8k, kv_4k * 2, places=1)

    def test_fit_tiers(self) -> None:
        rtx_4060 = HardwareInfo(
            os_name="Linux",
            os_release="6.8",
            architecture="x86_64",
            cpu_model="i7-13650HX",
            physical_cores=14,
            logical_cores=20,
            ram_total_gb=16.0,
            ram_free_gb=11.0,
            disk_free_gb=100.0,
            gpus=[GPUInfo("RTX 4060", 8.0, 7.5, "nvidia")],
        )
        rec_7b = evaluate_model(self.model_7b, rtx_4060, quant="Q4_K_M", context_length=8192)
        self.assertEqual(rec_7b.fit_tier, FitTier.FULL_GPU)
        self.assertEqual(rec_7b.gpu_offload_pct, 100.0)
        self.assertGreater(rec_7b.estimated_tps, 20.0)

        rec_70b = evaluate_model(self.model_70b, rtx_4060, quant="Q4_K_M", context_length=8192)
        self.assertEqual(rec_70b.fit_tier, FitTier.TOO_LARGE)
        self.assertEqual(rec_70b.estimated_tps, 0.0)

        model_14b = ModelSpec(
            id="qwen2.5:14b",
            name="Qwen 2.5 14B",
            family="Qwen",
            params_b=14.8,
            num_layers=48,
            num_kv_heads=8,
            head_dim=128,
            default_context=32768,
            ollama_tag="qwen2.5:14b",
            hf_repo="Qwen/Qwen2.5-14B-Instruct-GGUF",
            tags=["general"],
        )
        rec_14b = evaluate_model(model_14b, rtx_4060, quant="Q4_K_M", context_length=8192)
        self.assertEqual(rec_14b.fit_tier, FitTier.HYBRID)
        self.assertGreater(rec_14b.gpu_offload_pct, 0.0)
        self.assertLess(rec_14b.gpu_offload_pct, 100.0)

        cpu_host = HardwareInfo(
            os_name="Linux",
            os_release="6.8",
            architecture="x86_64",
            cpu_model="Xeon",
            physical_cores=8,
            logical_cores=16,
            ram_total_gb=32.0,
            ram_free_gb=24.0,
            disk_free_gb=200.0,
            gpus=[],
        )
        rec_cpu = evaluate_model(self.model_7b, cpu_host, quant="Q4_K_M", context_length=4096)
        self.assertEqual(rec_cpu.fit_tier, FitTier.CPU_ONLY)

    def test_ranking_order(self) -> None:
        catalog = load_catalog()
        hw = HardwareInfo(
            os_name="Linux",
            os_release="6.8",
            architecture="x86_64",
            cpu_model="i7",
            physical_cores=8,
            logical_cores=16,
            ram_total_gb=16.0,
            ram_free_gb=12.0,
            disk_free_gb=100.0,
            gpus=[GPUInfo("RTX 4060", 8.0, 7.5, "nvidia")],
        )
        ranked = rank_models(hw, catalog=catalog, quant="Q4_K_M", context_length=8192)
        tier_order = [rec.fit_tier for rec in ranked]
        priority_map = {
            FitTier.FULL_GPU: 0,
            FitTier.HYBRID: 1,
            FitTier.CPU_ONLY: 2,
            FitTier.TOO_LARGE: 3,
        }
        numeric_tiers = [priority_map[t] for t in tier_order]
        self.assertEqual(numeric_tiers, sorted(numeric_tiers))
        self.assertEqual(ranked[0].fit_tier, FitTier.FULL_GPU)


class _FakeHTTPResponse:
    """Minimal file-like mock for urllib.request.urlopen."""

    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines
        self._raw = b"".join(lines)

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._raw

    def __iter__(self):
        return iter(self._lines)


class TestRunnerAndCLI(unittest.TestCase):
    """Tests for Windows Ollama detection, OLLAMA_HOST normalization, live benchmarking, and CLI JSON."""

    def test_normalize_ollama_url(self) -> None:
        self.assertEqual(normalize_ollama_url("0.0.0.0:11434"), "http://127.0.0.1:11434")
        self.assertEqual(normalize_ollama_url("http://0.0.0.0"), "http://127.0.0.1:11434")
        self.assertEqual(normalize_ollama_url("127.0.0.1:11435"), "http://127.0.0.1:11435")

    @patch.dict(os.environ, {"OLLAMA_HOST": "0.0.0.0:11435"}, clear=False)
    @patch("local_llm_speed_check.runner.shutil.which", return_value=None)
    @patch("local_llm_speed_check.runner.urllib.request.urlopen")
    def test_detect_local_tools_respects_ollama_host_and_windows_path(
        self,
        mock_urlopen: object,
        _mock_which: object,
    ) -> None:
        tags_payload = json.dumps({"models": [{"name": "custom-model:latest"}]}).encode("utf-8")
        mock_urlopen.return_value = _FakeHTTPResponse([tags_payload])  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmpdir:
            win_dir = Path(tmpdir) / "Programs" / "Ollama"
            win_dir.mkdir(parents=True)
            (win_dir / "ollama.exe").write_text("", encoding="utf-8")

            with patch.dict(os.environ, {"LOCALAPPDATA": tmpdir}, clear=False):
                status = detect_local_tools()

        self.assertTrue(status.ollama_cli)
        self.assertTrue(status.ollama_api_reachable)
        self.assertEqual(status.ollama_base_url, "http://127.0.0.1:11435")
        self.assertEqual(status.ollama_models, ["custom-model:latest"])
        called_req = mock_urlopen.call_args[0][0]  # type: ignore[attr-defined]
        self.assertEqual(called_req.full_url, "http://127.0.0.1:11435/api/tags")

    @patch.dict(os.environ, {"OLLAMA_HOST": ""}, clear=False)
    @patch("local_llm_speed_check.runner.shutil.which", return_value="/usr/local/bin/ollama")
    @patch("local_llm_speed_check.runner.urllib.request.urlopen")
    def test_mocked_ollama_detection_prefers_ipv4_and_benchmarks_extra_models(
        self,
        mock_urlopen: object,
        _mock_which: object,
    ) -> None:
        tags_payload = json.dumps({"models": [{"name": "qwen2.5:7b-instruct-q4_K_M"}, {"name": "my-custom:latest"}]}).encode("utf-8")
        stream_qwen = [
            json.dumps({"response": "A CPU ", "done": False}).encode("utf-8") + b"\n",
            json.dumps(
                {
                    "response": "",
                    "done": True,
                    "eval_count": 20,
                    "eval_duration": 500_000_000,
                }
            ).encode("utf-8")
            + b"\n",
        ]
        stream_custom = [
            json.dumps({"response": "Cache ", "done": False}).encode("utf-8") + b"\n",
            json.dumps(
                {
                    "response": "",
                    "done": True,
                    "eval_count": 10,
                    "eval_duration": 500_000_000,
                }
            ).encode("utf-8")
            + b"\n",
        ]

        mock_urlopen.side_effect = [  # type: ignore[attr-defined]
            _FakeHTTPResponse([tags_payload]),
            _FakeHTTPResponse(stream_qwen),
            _FakeHTTPResponse(stream_custom),
        ]

        status = detect_local_tools()
        self.assertTrue(status.ollama_api_reachable)
        self.assertEqual(status.ollama_base_url, "http://127.0.0.1:11434")

        hw = HardwareInfo(
            os_name="Windows",
            os_release="11",
            architecture="AMD64",
            cpu_model="i7",
            physical_cores=8,
            logical_cores=16,
            ram_total_gb=16.0,
            ram_free_gb=10.0,
            disk_free_gb=100.0,
            gpus=[GPUInfo("RTX 4060", 8.0, 7.5, "nvidia")],
        )
        recs = rank_models(hw, quant="Q4_K_M", context_length=8192, top=10)
        results = run_live_benchmarks(recs, status)
        self.assertEqual(len(results), 2)
        qwen_rec = next(r for r in recs if r.model.ollama_tag == "qwen2.5:7b")
        self.assertAlmostEqual(qwen_rec.measured_tps or 0.0, 40.0, places=1)
        self.assertIsNotNone(qwen_rec.measured_ttft_ms)

    def test_run_live_benchmarks_skips_when_unreachable(self) -> None:
        status = ToolStatus(
            ollama_cli=False,
            ollama_api_reachable=False,
            ollama_models=[],
            llama_cli=False,
        )
        self.assertEqual(run_live_benchmarks([], status), [])

    @patch("local_llm_speed_check.cli.detect_local_tools")
    @patch("local_llm_speed_check.cli.detect_hardware")
    def test_cli_json_output(self, mock_hw: object, mock_tools: object) -> None:
        mock_hw.return_value = HardwareInfo(  # type: ignore[attr-defined]
            os_name="Linux",
            os_release="6.8",
            architecture="x86_64",
            cpu_model="Test CPU",
            physical_cores=4,
            logical_cores=8,
            ram_total_gb=16.0,
            ram_free_gb=12.0,
            disk_free_gb=50.0,
            gpus=[],
        )
        mock_tools.return_value = ToolStatus(  # type: ignore[attr-defined]
            ollama_cli=False,
            ollama_api_reachable=False,
            ollama_models=[],
            llama_cli=False,
        )

        buf = io.StringIO()
        with patch("sys.stdout", new=buf):
            rc = cli_main(["--context", "4096", "--quant", "Q4_K_M", "--top", "3", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertIn("hardware", data)
        self.assertIn("tools", data)
        self.assertIn("live_benchmarks", data)
        self.assertEqual(len(data["recommendations"]), 3)


if __name__ == "__main__":
    unittest.main()
