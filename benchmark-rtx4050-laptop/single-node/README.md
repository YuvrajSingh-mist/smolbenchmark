# RTX 4050 Laptop (6 GB VRAM) — Single-Node Benchmark

Single-node `llama.cpp` CUDA (`SM_89`, Ada Lovelace) + `aiperf` sweep adapted from [`benchmark-mac-mini-m4/mixture-of-experts/benchmark-moe.sh`](../../benchmark-mac-mini-m4/mixture-of-experts/benchmark-moe.sh).

## Hardware Target
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB GDDR6 VRAM, Ada Lovelace `SM_89`)
- **System RAM:** 8 GB free RAM available for partial MoE expert offload (`-ngl`)
- **Telemetry:**
  - `nvidia-smi` at 50 ms (`power.draw`, `temperature.gpu`, `clocks.sm`, `memory.used`)
  - `ps -o rss=` at 50 ms on the `llama-server` PID (system RAM RSS)

## Metrics
- **Output `tok/J` (decode-phase):** `OSL_p50 / (decode_power_W × p50_decode_s)`, classifying `nvidia-smi` samples using `request_ack_ns` → `request_end_ns` from `profile_export.jsonl`.
- **Speed / latency:** `aiperf` p50 (`tok/s`, `TTFT`, `ITL`, `E2E`) over 20 requests at concurrency 1.

## Prerequisites (Linux or WSL2)

`benchmark.sh` runs pre-flight checks automatically:
- Verifies `nvidia-smi` (GPU, VRAM, driver) and system RAM
- Auto-creates `~/venv` and installs `aiperf` + `huggingface_hub` (`hf`) if missing
- Auto-clones/pulls and builds `llama.cpp` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`) unless `--skip-build` is passed

You only need `tmux`, `cmake`, `build-essential`, and the NVIDIA driver + CUDA toolkit (`nvcc`) installed on the machine.

## Candidate Models (Sorted Newest First)

### Pure 6 GB VRAM (`--suite vram`, `-ngl 99`)
| Model | Released | Params (Active) | Q4_K_M Size | Notes |
|---|---|---:|---:|---|
| `LFM3-1.7B` | Oct 2026 | 1.73B | ~1.1 GB | Liquid AI 3rd-gen dense |
| `Ling-3.0-Tiny` | Aug 2026 | 7.9B (1.3B) MoE | ~4.4 GB | Latent KV on 6/24 layers |
| `LFM2.5-2.6B` | Jul 2026 | 2.7B | ~1.67 GB | Hybrid conv+attn (minimal KV) |
| `Granite-4.1-3B` | Apr 2026 | 3.4B | ~1.9 GB | IBM dense enterprise/tool |
| `Gemma-4-E2B-it` | Apr 2026 | 5.1B (2.3B eff.) | ~3.1 GB | Dense elastic baseline |
| `Qwen3.5-4B` | Feb 2026 | 4.66B | ~2.7–3.0 GB | Sweet-spot 4B |
| `Qwen3.5-2B` | Feb 2026 | 2.27B | ~1.3–1.5 GB | Ultra-fast 2B |
| `SmallThinker-4B-A0.6B` | 2025 | 4B (0.6B) MoE | ~2.6 GB | Very fast sparse MoE |
| `Trinity-Nano-Preview` | 2025 | 6B (1B) MoE | ~3.7 GB | Fits cleanly in 6 GB |
| `Granite-4.0-H-Tiny` | 2025 | 7B (1B) MoE | ~4.4 GB | Hybrid Mamba-2 + MoE |
| `Ternary-Bonsai-2-9B` | Nov 2026 | 9B (1.58-bit `Q2_0`) | ~2.5 GB | PrismML Qwen3.5-9B ternary (upstream `llama.cpp >= b11556`) |
| `Ternary-Bonsai-2-4B` | Nov 2026 | 4B (1.58-bit `Q2_0`) | ~1.1 GB | PrismML Qwen3.5-4B ternary (upstream `llama.cpp >= b11556`) |
| `Ternary-Bonsai-2-2B` | Nov 2026 | 2B (1.58-bit `Q2_0`) | ~0.55 GB | PrismML Qwen3.5-2B ternary (upstream `llama.cpp >= b11556`) |

### Hybrid 6 GB VRAM + 8 GB Free RAM (`--suite hybrid`, partial `-ngl`)
| Model | Released | Params (Active) | Size | Default `-ngl` |
|---|---|---:|---:|---:|
| `Ternary-Bonsai-2.5-27B` | Nov 2026 | 27B (1.58-bit `Q2_0`) | ~7.2 GB | `32` |
| `Mellum-2.1-12B-A2.5B` | Sep 2026 | 12.15B (2.5B) MoE | ~8.07 GB | `16` |
| `LFM2.5-8B-A1B` | May 2026 | 8.47B (1.5B) MoE | ~5.16–5.47 GB | `22` |

## Usage
```bash
# Validate plan without starting servers
bash benchmark.sh --dry-run

# Run pure 6 GB VRAM models first
bash benchmark.sh --suite vram

# Run hybrid MoE models (VRAM + system RAM offload)
bash benchmark.sh --suite hybrid

# Filter to a single model or resume an interrupted sweep
bash benchmark.sh --only qwen3.5
bash benchmark.sh --resume artifacts/rtx4050-vram-YYYYMMDD-HHMM
```
