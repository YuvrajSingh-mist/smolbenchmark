# Dense LLM Benchmark — Mac Mini M4 16GB

Dense (non-reasoning) instruct models on Mac Mini M4 with llama.cpp, Ollama, and MLX-LM.

Published write-up: [yuvrajsingh.io](https://yuvrajsingh.io/posts/mac-mini-m4-non-reasoning-benchmark/)  
Charts: [`artifacts/charts/`](./artifacts/charts/)

Harness: [`benchmark_non_reasoning.sh`](./benchmark_non_reasoning.sh). Parent setup: [../README.md](../README.md).

## Sweep & Workload

- **Platform:** Mac Mini M4 16 GB unified LPDDR5 (10-core CPU, 10-core Metal GPU, 16-core ANE unused), macOS Sequoia
- **Backends:** `llama.cpp` (Metal, `-ngl 99 --parallel 1 -fa 1 --no-cache-prompt --cache-ram 0`) · `Ollama` · `MLX-LM` (`mlx_lm.server`, 4-bit, `--prompt-cache-size 0 --decode-concurrency 1`)
- **Sweep:** `prompt ∈ {256, 512, 1024, 2048, 4096}` tok × `gen ∈ {256, 512, 1024}` tok (**15 cells/model**) × **20 reqs/combo**
- **aiperf workload:** Synthetic prompts only (no external dataset); `--synthetic-input-tokens-mean` and `--output-tokens-mean` set to the `(ctx, gen)` pair, stddev `0`, `--endpoint-type chat`, streaming, concurrency `1`, `--random-seed 42`, `20` requests
- **Server context:** `6144` tokens (Nemotron-Mini-4B is capped at `4096`, so `ctx=4096` cells are skipped → 117/120 cells)
- **Canonical cell:** `ctx=4096, gen=1024`
- **Key metric:** `output tok/J = OSL_p50 ÷ (decode_power_W × p50_decode_s)` — decode-phase energy only (`sudo powermetrics` Combined CPU+GPU+ANE rail)

## Report and chart helpers

The benchmark calls [`lib/generate_report.py`](lib/generate_report.py) to write the run’s `report.md`. To regenerate it manually from this suite folder:

```bash
python3 lib/generate_report.py <artifact-dir>
```

This suite has no chart generator.
