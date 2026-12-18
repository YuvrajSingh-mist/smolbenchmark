# benchmark-tablets

Tablet Edge Gallery / Pipette benches live **here** (not under `benchmark-mobile/`).

| Path | What it is |
|------|------------|
| `google-edge-gallery/` | Fork of [Google AI Edge Gallery](https://github.com/google-ai-edge/gallery) with in-app OpenAI server (`openserver/OpenAiLlmServer.kt`) over LiteRT-LM. Per-request `"accelerator": "cpu"\|"gpu"` (normalized to `CPU`/`GPU`) reloads the engine. |
| `pipette-clients/` | Fork of [Liquid AI Pipette](https://github.com/Liquid4All/pipette-clients) with OpenAI server + `POST /admin/load` for CPU vs Vulkan. |
| `benchmark-edge-gallery-chat.sh` | Host aiperf harness (CPU vs GPU, thermals, optional battery-slope W). |
| `generate_edge_gallery_report.py` | Writes MoE-blog-style `REPORT.md` (titles Phone vs Tablet from `device-info.txt`). |
| `generate_thermal_charts.py` | SVG SoC temp + CPU freq charts from `thermal.log` (ADB sampler). |
| `artifacts/edge-gallery-chat/<ts>-phone-…/` or `…-tablet-…/` | Per-run outputs + `REPORT.md` + `charts/`. |

## Device (Xiaomi Pad 6)

Lab tablet: **Xiaomi Pad 6** (`23043RP34I` / `pipa`), Snapdragon 870 / Adreno 650, Tailscale **`xiaomi-pad-6`** → `100.114.239.39:5555`. Do **not** point these scripts at the OnePlus phone.

```bash
adb connect $(tailscale ip -4 xiaomi-pad-6):5555
```

## Edge Gallery — CPU vs GPU

```bash
# 1. Build + install (JDK 21 — not 17/26)
export JAVA_HOME=/opt/homebrew/opt/openjdk@21
export ANDROID_HOME=$HOME/Library/Android/sdk
cd benchmark-tablets/google-edge-gallery/Android/src
./gradlew :app:installDebug

# 2. On tablet: download/import model; Settings → "Local benchmark server" ON

# 3. Host:
cd benchmark-tablets
AIPERF_BIN=/Users/yuvrajsingh1/Data/smolbenchmark/venv/bin/aiperf \
BATTERY_WH=34.0 \
THERMAL_INTERVAL=0.5 \
/opt/homebrew/bin/bash benchmark-edge-gallery-chat.sh \
  --serial "$(tailscale ip -4 xiaomi-pad-6):5555" \
  --backend both \
  --model LFM2.5-230M-int8 \
  --reqs 20 \
  --prompt-lengths "128 512 1024" \
  --gen-lengths "64 128"

# Attach: tmux attach -t edge-gallery-bench
# Report:  artifacts/edge-gallery-chat/<ts>/REPORT.md
```

`--resume <dir>` skips combos that already have `profile_export_aiperf.json`.

**Accelerator note:** Gallery labels are `CPU`/`GPU`. The server normalizes lowercase aiperf extras (`cpu`/`gpu`). Without that, LiteRT silently stayed on CPU.

**tok/J note:** whole-device battery-slope only — not Mac MoE decode-only tok/J.

## Recent reports

| Run | Device | Model | Notes |
|-----|--------|-------|-------|
| `artifacts/edge-gallery-chat/20260909-1343-phone-oneplus-10r/REPORT.md` | **Phone** OnePlus 10R | LFM2.5-230M-int4 | CPU decode faster; GPU lower TTFT; GPU throttled |
| `artifacts/edge-gallery-chat/20260908-0200-tablet-xiaomi-pad-6/REPORT.md` | **Tablet** Xiaomi Pad 6 | LFM2.5-230M-int8 | Real CPU vs GPU (GPU decode ~+34–40%) |
| `artifacts/edge-gallery-chat/20260907-0243-tablet-xiaomi-pad-6/REPORT.md` | **Tablet** Xiaomi Pad 6 | Qwen2.5-1.5B-Instruct | Pre-fix; GPU path was actually CPU |

## Pipette iOS (Chat + OpenAI, CPU/Metal)

OpenAI lab path uses **llama.cpp** (CPU = `n_gpu_layers: 0`, Metal = `99`) — **not MLX**.
MLX remains a separate benchmark engine in the same app. Simulator builds force CPU
(no Metal in the sim slice).

```bash
cd benchmark-tablets/pipette-clients
# needs vendor/llama.cpp (tag in vendor/llama.cpp.tag)
./ios/build.sh sim -configuration Debug          # no device
./ios/build.sh device -configuration Debug       # real iPad/iPhone + signing
```

In the app: **Chat** tab (Edge Gallery–style bubbles) loads a downloaded GGUF with
CPU/Metal, and Settings → **Lab / Benchmark** starts the OpenAI server
(`/v1/chat/completions`, `/admin/load`). Host: `iproxy 8080 8080` then
`benchmark-mobile/Android/benchmark-pipette-ios-chat.sh`.

## Pipette (Android)

Harness still under `../benchmark-mobile/Android/benchmark-pipette-chat.sh` for now; client sources are `pipette-clients/` here.

```bash
cd benchmark-tablets/pipette-clients
./android/build.sh installDebug
```

## Dry-run

```bash
cd benchmark-tablets
/opt/homebrew/bin/bash benchmark-edge-gallery-chat.sh --backend both --dry-run
```
