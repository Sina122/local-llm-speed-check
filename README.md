# local-llm-speed-check

`local-llm-speed-check` is a Command-Line Interface (CLI) tool that checks if local Large Language Model (LLM) files fit on your computer.

## Architecture Overview

This tool calculates memory use without Ollama or `llama.cpp` installed. It reads your hardware specifications and ranks a curated catalog of GPT-Generated Unified Format (GGUF) models.

The tool performs three main tasks:

- **Hardware Detection**: Reads Operating System (OS), Central Processing Unit (CPU) cores, Random Access Memory (RAM), Graphics Processing Unit (GPU) Video Random Access Memory (VRAM), and free disk space.
- **Offline Memory Estimation**: Calculates model weight size, Key-Value (KV) cache size for your context length, and OS safety buffers. It assigns each model to a fit tier (`Full GPU`, `Hybrid GPU+RAM`, `CPU Only`, or `Too Large`) and estimates Tokens Per Second (TPS).
- **Optional Live Benchmark**: Detects a local Ollama Application Programming Interface (API) or `llama-cli` binary. When you pass `--live`, it measures real Time To First Token (TTFT) and real TPS on installed models.

## Prerequisites and Environment

Verify these requirements before you install the tool:

- Python 3.9 or newer.
- Standard Python library (no mandatory external packages).
- Optional: `psutil` package for extended CPU and RAM telemetry.
- Optional: NVIDIA System Management Interface (`nvidia-smi`) for NVIDIA GPU detection.
- Optional: Ollama running at `http://localhost:11434` or `llama-cli` in your system `PATH` for live benchmarks.

## Deployment Steps

1. Clone the repository to your computer:

   ```bash
   git clone https://github.com/Sina122/local-llm-speed-check.git
   ```

2. Open the project directory:

   ```bash
   cd local-llm-speed-check
   ```

3. Install the package in editable mode:

   ```bash
   pip install -e .
   ```

4. Run the offline estimator with default settings (`Q4_K_M` quantization and `8192` token context):

   ```bash
   local-llm-speed-check
   ```

5. Run the estimator with custom context length, quantization, and JSON (JavaScript Object Notation) output:

   ```bash
   local-llm-speed-check --context 16384 --quant Q5_K_M --top 8 --json
   ```

6. Run live benchmarks against installed Ollama models:

   ```bash
   local-llm-speed-check --live
   ```

## Verification and Troubleshooting

1. Run the unit test suite to verify all calculations and parsers:

   ```bash
   PYTHONPATH=src python3 -m unittest discover -s tests -v
   ```

2. Run the module directly if the `local-llm-speed-check` command is not in your `PATH`:

   ```bash
   PYTHONPATH=src python3 -m local_llm_speed_check --top 5
   ```

3. If `nvidia-smi` does not return GPU data, verify that your NVIDIA driver is installed and active.
4. If `--live` shows no measured results, start the Ollama service and verify that `http://localhost:11434/api/tags` responds.
