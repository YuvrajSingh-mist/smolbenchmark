#!/usr/bin/env python3
"""Generate report.md for a Raspberry Pi 5 benchmark artifact directory (v2).

Per-combo power only — same shape as Jetson generate_run_report.py:
  <base>/<backend>/<model>/gen<G>/ctx<C>/power.log
  <base>/<backend>/<model>/gen<G>/ctx<C>/combo_info.json

Usage: python3 generate_report.py <base_dir> [skipped_str]
"""
import re, sys, json, os, glob
from datetime import datetime

base_dir = sys.argv[1]
# Accept old 4-arg invocations (base, tegra_log, timing_log, skipped) for one release;
# v2 ignores the middle two and only uses per-combo power.log.
if len(sys.argv) >= 5:
    skipped_arg = sys.argv[4]
elif len(sys.argv) >= 3:
    skipped_arg = sys.argv[2]
else:
    skipped_arg = ""
report_path = os.path.join(base_dir, "report.md")

skipped = [s for s in skipped_arg.split("||") if s] if skipped_arg else []

# ── Per-combo power: each combo has its own power.log (or legacy tegrastats.log)
def parse_combo_power(artifact_dir):
    for name in ("power.log", "tegrastats.log"):
        tlog = os.path.join(artifact_dir, name)
        pw, cpu, gpu, tj = [], [], [], []
        try:
            for line in open(tlog):
                pw_m  = re.search(r'VDD_CPU_GPU_CV (\d+)mW', line)
                cpu_m = re.search(r'cpu@([\d.]+)C', line)
                gpu_m = re.search(r'gpu@([\d.]+)C', line)
                tj_m  = re.search(r'tj@([\d.]+)C',  line)
                if pw_m:
                    pw.append(int(pw_m.group(1)) / 1000.0)
                    if cpu_m: cpu.append(float(cpu_m.group(1)))
                    if gpu_m: gpu.append(float(gpu_m.group(1)))
                    if tj_m:  tj.append(float(tj_m.group(1)))
        except FileNotFoundError:
            continue
        if not pw:
            continue
        return (
            sum(pw)  / len(pw),
            sum(cpu) / len(cpu) if cpu else None,
            sum(gpu) / len(gpu) if gpu else None,
            max(tj)             if tj  else None,
        )
    return None, None, None, None

def get_combo_quant(artifact_dir):
    try:
        return json.load(open(os.path.join(artifact_dir, "combo_info.json"))).get("quant", "?")
    except Exception:
        return "?"

# ── Discover result files ─────────────────────────────────────────────────────
results = []
for json_path in sorted(glob.glob(f"{base_dir}/**/profile_export_aiperf.json", recursive=True)):
    rel   = os.path.relpath(json_path, base_dir)
    parts = rel.split(os.sep)
    if len(parts) < 5: continue
    backend    = parts[0]
    model_name = parts[1]
    gen = int(re.sub(r'\D', '', parts[2]))
    ctx = int(re.sub(r'\D', '', parts[3]))
    artifact_dir = os.path.dirname(json_path)
    try: d = json.load(open(json_path))
    except: continue
    def g(key, stat="avg"): return (d.get(key, {}) or {}).get(stat)
    avg_pw, avg_cpu, avg_gpu, peak_tj = parse_combo_power(artifact_dir)
    tps = g("output_token_throughput_per_user")
    tok_j = (tps / avg_pw) if (tps and avg_pw) else None
    results.append({
        "backend": backend, "model": model_name,
        "quant": get_combo_quant(artifact_dir),
        "prompt": ctx, "gen": gen,
        "isl": g("input_sequence_length"), "osl": g("output_sequence_length"),
        "osl_mis": g("osl_mismatch_diff_pct"),
        "ttft_avg": g("time_to_first_token"), "ttft_p50": g("time_to_first_token","p50"),
        "ttft_p90": g("time_to_first_token","p90"), "ttft_p99": g("time_to_first_token","p99"),
        "t2t_avg":  g("time_to_second_token"),"t2t_p50":  g("time_to_second_token","p50"),
        "t2t_p90":  g("time_to_second_token","p90"),"t2t_p99": g("time_to_second_token","p99"),
        "itl_avg":  g("inter_token_latency"), "itl_p50": g("inter_token_latency","p50"),
        "itl_p90":  g("inter_token_latency","p90"), "itl_p99": g("inter_token_latency","p99"),
        "tps": tps, "req_s": g("request_throughput"),
        "e2e_avg": g("e2e_output_token_throughput"),
        "e2e_p50": g("e2e_output_token_throughput","p50"),
        "e2e_p90": g("e2e_output_token_throughput","p90"),
        "e2e_p99": g("e2e_output_token_throughput","p99"),
        "rl_avg":  g("request_latency"),    "rl_p50":  g("request_latency","p50"),
        "rl_p90":  g("request_latency","p90"), "rl_p99": g("request_latency","p99"),
        "pre_avg": g("prefill_throughput_per_user"),
        "pre_p50": g("prefill_throughput_per_user","p50"),
        "pre_p90": g("prefill_throughput_per_user","p90"),
        "pre_p99": g("prefill_throughput_per_user","p99"),
        "power_w": avg_pw, "avg_cpu_c": avg_cpu, "avg_gpu_c": avg_gpu,
        "peak_tj_c": peak_tj, "tok_j": tok_j,
    })
results.sort(key=lambda r: (r["backend"], r["model"], r["gen"], r["prompt"]))

# ── Thermal summary: aggregate per-combo power across all combos per model ────
thermal_acc = {}
for r in results:
    k = f"{r['backend']}:{r['model']}"
    thermal_acc.setdefault(k, {"pw": [], "cpu": [], "gpu": [], "tj": []})
    if r["power_w"]   is not None: thermal_acc[k]["pw"].append(r["power_w"])
    if r["avg_cpu_c"] is not None: thermal_acc[k]["cpu"].append(r["avg_cpu_c"])
    if r["avg_gpu_c"] is not None: thermal_acc[k]["gpu"].append(r["avg_gpu_c"])
    if r["peak_tj_c"] is not None: thermal_acc[k]["tj"].append(r["peak_tj_c"])

thermal = {}
for k, v in thermal_acc.items():
    peak = max(v["tj"]) if v["tj"] else None
    thermal[k] = {
        "avg_pw":  sum(v["pw"])  / len(v["pw"])  if v["pw"]  else None,
        "avg_cpu": sum(v["cpu"]) / len(v["cpu"]) if v["cpu"] else None,
        "avg_gpu": sum(v["gpu"]) / len(v["gpu"]) if v["gpu"] else None,
        "peak_tj": peak,
        "throttled": peak is not None and peak > 85,
    }

best_tokj = {}
for r in results:
    k = f"{r['backend']}:{r['model']}"
    if r["tok_j"] is not None:
        if k not in best_tokj or r["tok_j"] > best_tokj[k]["tok_j"]: best_tokj[k] = r

lines = []
def L(s=""): lines.append(s)
def fmt(v, fs, fb="—"): return format(v, fs) if v is not None else fb

L("# Tiny LLM Benchmark — Raspberry Pi 5")
L()
L(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  ")
L(f"**Backends:** {', '.join(sorted(set(r['backend'] for r in results))) or '—'}  ")
L(f"**Sweep:** prompt ∈ {{128,512,1024,2048}} tok × gen ∈ {{64,128,256}} tok  ")
L(f"**Power:** per-combo PMIC `power.log` (v2; no global timing-window fallback)  ")
L(f"**Artifacts:** `{base_dir}`")
L()

if skipped:
    L("## Skipped / Failed Models")
    for s in skipped: L(f"- {s}")
    L()

backends_present = sorted(set(r["backend"] for r in results))
for backend in backends_present:
    backend_results = [r for r in results if r["backend"] == backend]
    L(f"## Full Results — {backend}")
    L()
    L("> Power = PMIC rail-sum avg over that combo's `power.log` (aiperf window only).")
    L()
    H = ("| Model | Quant | ISL | OSL | OSL mis% "
         "| TTFT avg | p50 | p90 | p99 "
         "| T2T avg | p50 | p90 | p99 "
         "| ITL avg | p50 | p90 | p99 "
         "| Tok/s | Req/s "
         "| E2E avg | p50 | p90 | p99 "
         "| RL avg | p50 | p90 | p99 "
         "| Prefill avg | p50 | p90 | p99 "
         "| Power (W) | **Tok/J** |")
    S = ("|-------|:-----:|---:|---:|---:"
         "|---:|---:|---:|---:"
         "|---:|---:|---:|---:"
         "|---:|---:|---:|---:"
         "|---:|---:"
         "|---:|---:|---:|---:"
         "|---:|---:|---:|---:"
         "|---:|---:|---:|---:"
         "|---:|---:|")
    L(H); L(S)
    for r in backend_results:
        L(f"| {r['model']} | {r['quant']} "
          f"| {fmt(r['isl'],'.0f')} | {fmt(r['osl'],'.1f')} | {fmt(r['osl_mis'],'.2f')} "
          f"| {fmt(r['ttft_avg'],'.1f')} | {fmt(r['ttft_p50'],'.1f')} | {fmt(r['ttft_p90'],'.1f')} | {fmt(r['ttft_p99'],'.1f')} "
          f"| {fmt(r['t2t_avg'],'.2f')} | {fmt(r['t2t_p50'],'.2f')} | {fmt(r['t2t_p90'],'.2f')} | {fmt(r['t2t_p99'],'.2f')} "
          f"| {fmt(r['itl_avg'],'.2f')} | {fmt(r['itl_p50'],'.2f')} | {fmt(r['itl_p90'],'.2f')} | {fmt(r['itl_p99'],'.2f')} "
          f"| {fmt(r['tps'],'.2f')} | {fmt(r['req_s'],'.3f')} "
          f"| {fmt(r['e2e_avg'],'.2f')} | {fmt(r['e2e_p50'],'.2f')} | {fmt(r['e2e_p90'],'.2f')} | {fmt(r['e2e_p99'],'.2f')} "
          f"| {fmt(r['rl_avg'],'.1f')} | {fmt(r['rl_p50'],'.1f')} | {fmt(r['rl_p90'],'.1f')} | {fmt(r['rl_p99'],'.1f')} "
          f"| {fmt(r['pre_avg'],'.1f')} | {fmt(r['pre_p50'],'.1f')} | {fmt(r['pre_p90'],'.1f')} | {fmt(r['pre_p99'],'.1f')} "
          f"| {fmt(r['power_w'],'.2f')} | **{fmt(r['tok_j'],'.3f')}** |")
    L()

L("## Best Output Tok/J per Model")
L()
L("| Backend | Model | Quant | Best Tok/J | ISL | OSL | Tok/s | Power (W) |")
L("|---------|-------|:-----:|----------:|---:|---:|---:|---:|")
for key in sorted(best_tokj.keys()):
    b = best_tokj[key]
    L(f"| {b['backend']} | {b['model']} | {b['quant']} | **{fmt(b['tok_j'],'.3f')}** "
      f"| {fmt(b['isl'],'.0f')} | {fmt(b['osl'],'.1f')} "
      f"| {fmt(b['tps'],'.2f')} | {fmt(b['power_w'],'.2f')} |")

L()
L("## Thermal Summary")
L()
L("| Backend | Model | Avg Power (W) | Avg CPU (°C) | Avg GPU (°C) | Peak TJ (°C) | Throttled |")
L("|---------|-------|---:|---:|---:|---:|:---:|")
for key in sorted(thermal.keys()):
    t = thermal[key]
    backend, name = key.split(":", 1)
    L(f"| {backend} | {name} | {fmt(t['avg_pw'],'.2f')} | {fmt(t['avg_cpu'],'.1f')} "
      f"| {fmt(t['avg_gpu'],'.1f')} | {fmt(t['peak_tj'],'.1f')} "
      f"| {'YES ⚠' if t['throttled'] else 'No'} |")

L()
L("---")
L(f"*Generated by `benchmark_all_cpu.sh` (v2) on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
L(f"*{len(results)} rows  |  {len(set(r['backend'] for r in results))} backends  |  {len(set(r['model'] for r in results))} models*")

with open(report_path, "w") as f:
    f.write("\n".join(lines) + "\n")

print(f"\n  Report → {report_path}")
print(f"  {len(results)} rows across {len(backends_present)} backend(s)")
missing_power = sum(1 for r in results if r["power_w"] is None)
if missing_power:
    print(f"  WARNING: {missing_power} cell(s) have no per-combo power.log — tok/J blank (v1 global logs are not used)")
