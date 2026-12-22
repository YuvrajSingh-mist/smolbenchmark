#!/usr/bin/env python3
"""Generate report.md for a benchmark artifact directory.

Usage: python3 lib/generate_report.py <base_dir> [skipped_str]
"""
import re, sys, json, os, glob
from datetime import datetime

base_dir    = sys.argv[1]
skipped_arg = sys.argv[2] if len(sys.argv) > 2 else ""
report_path = os.path.join(base_dir, "report.md")
skipped     = [s for s in skipped_arg.split("||") if s] if skipped_arg else []

# ── powermetrics loader ───────────────────────────────────────────────────────
# Returns list of (epoch_s, combined_mw, cpu_c, gpu_c).
# Each block in the log starts with a "Sampled system activity" timestamp line,
# followed by power and temperature lines for that sample interval.
def load_powermetrics(log_path):
    records = []
    cur = {}
    ts_re = re.compile(r'Sampled system activity \(\w+ (\w+ +\d+ +\d+:\d+:\d+ +\d{4})')
    pw_re = re.compile(r'Combined Power \(CPU \+ GPU \+ ANE\):\s+(\d+)\s+mW')
    cp_re = re.compile(r'CPU die temperature:\s+([\d.]+)')
    gp_re = re.compile(r'GPU die temperature:\s+([\d.]+)')
    try:
        for line in open(log_path):
            m = ts_re.search(line)
            if m:
                if cur.get('ts') is not None and cur.get('mw') is not None:
                    records.append((cur['ts'], cur['mw'], cur.get('cpu'), cur.get('gpu')))
                try:
                    cur = {'ts': datetime.strptime(m.group(1).strip(), '%b %d %H:%M:%S %Y').timestamp(), 'mw': None}
                except ValueError:
                    cur = {}
                continue
            p = pw_re.search(line)
            if p and cur: cur['mw'] = int(p.group(1))
            c = cp_re.search(line)
            if c and cur: cur['cpu'] = float(c.group(1))
            g = gp_re.search(line)
            if g and cur: cur['gpu'] = float(g.group(1))
        if cur.get('ts') is not None and cur.get('mw') is not None:
            records.append((cur['ts'], cur['mw'], cur.get('cpu'), cur.get('gpu')))
    except FileNotFoundError:
        pass
    return records

# ── phase-separated tok/J ─────────────────────────────────────────────────────
# Uses profile_export.jsonl (written by aiperf alongside profile_export_aiperf.json)
# for exact per-request prefill/decode timestamps, then classifies each
# powermetrics sample into the phase whose window it falls in.
#
# tok/J = OSL_p50 / (decode_power_W × p50_decode_s)
#   — decode energy only, same method as Bonsai generate_report.py
#
# Fallback: if jsonl is absent or has no profiling records, reconstructs phase
# windows from TTFT p50 and request latency p50 (less accurate but still
# better than whole-combo averaging).
def compute_tok_j(artifact_dir, pm_records):
    aiperf_path = os.path.join(artifact_dir, "profile_export_aiperf.json")
    jsonl_path  = os.path.join(artifact_dir, "profile_export.jsonl")

    try:
        d = json.load(open(aiperf_path))
    except Exception:
        return (None,) * 8

    def p50(k): return (d.get(k) or {}).get("p50")

    osl_p50     = p50("output_sequence_length")
    ttft_p50_ms = p50("time_to_first_token")
    rl_p50_ms   = p50("request_latency")
    t0_str      = d.get("start_time")

    if not pm_records:
        return (None,) * 8

    all_mw  = [mw for _, mw, _, _ in pm_records]
    all_cpu = [c  for _, _,  c, _ in pm_records if c is not None]
    all_gpu = [g  for _, _,  _, g in pm_records if g is not None]
    total_avg_pw_w = (sum(all_mw) / len(all_mw)) / 1000.0 if all_mw else None
    avg_cpu_c      = sum(all_cpu) / len(all_cpu) if all_cpu else None
    avg_gpu_c      = sum(all_gpu) / len(all_gpu) if all_gpu else None
    peak_cpu_c     = max(all_cpu) if all_cpu else None

    t0 = None
    if t0_str:
        try: t0 = datetime.fromisoformat(t0_str).timestamp()
        except Exception: pass

    # Load per-request phase windows from jsonl
    per_req = []
    if os.path.exists(jsonl_path):
        with open(jsonl_path) as fj:
            for line in fj:
                line = line.strip()
                if not line: continue
                try:
                    meta = json.loads(line).get("metadata", {})
                    if (meta.get("benchmark_phase") == "profiling"
                            and "request_start_ns" in meta
                            and "request_ack_ns"   in meta
                            and "request_end_ns"   in meta):
                        per_req.append((
                            meta["request_start_ns"] / 1e9,
                            meta["request_ack_ns"]   / 1e9,
                            meta["request_end_ns"]   / 1e9,
                        ))
                except Exception:
                    continue

    prefill_mw, decode_mw = [], []
    p50_decode_s = None

    if per_req:
        prefill_wins = [(s, a) for s, a, e in per_req]
        decode_wins  = [(a, e) for s, a, e in per_req]
        for ep, mw, _, _ in pm_records:
            if any(ws <= ep <= wa for ws, wa in prefill_wins):
                prefill_mw.append(mw)
            elif any(wa < ep <= we for wa, we in decode_wins):
                decode_mw.append(mw)
        durations    = sorted(e - a for _, a, e in per_req)
        p50_decode_s = durations[len(durations) // 2]

    # Fallback: reconstruct timeline from TTFT p50 + RL p50
    if (not prefill_mw or not decode_mw) and ttft_p50_ms and rl_p50_ms and t0 is not None:
        ttft_s = ttft_p50_ms / 1000.0
        rl_s   = rl_p50_ms   / 1000.0
        n_reqs = len(per_req) or int((d.get("request_count") or {}).get("avg") or 20)
        for ep, mw, _, _ in pm_records:
            elapsed = ep - t0
            if elapsed < 0: continue
            req_idx = int(elapsed / rl_s)
            if req_idx >= n_reqs: continue
            if (elapsed - req_idx * rl_s) <= ttft_s:
                prefill_mw.append(mw)
            else:
                decode_mw.append(mw)
        if p50_decode_s is None:
            p50_decode_s = max(rl_s - ttft_s, 0.001)

    def median_w(lst): return sorted(lst)[len(lst) // 2] / 1000.0 if lst else total_avg_pw_w

    prefill_pw_w = median_w(prefill_mw)
    decode_pw_w  = median_w(decode_mw)
    decode_j     = (decode_pw_w * p50_decode_s) if (decode_pw_w and p50_decode_s) else None
    tok_j        = (osl_p50 / decode_j)         if (osl_p50 and decode_j and decode_j > 0) else None

    return tok_j, prefill_pw_w, decode_pw_w, decode_j, total_avg_pw_w, avg_cpu_c, avg_gpu_c, peak_cpu_c

# ── RSS peak ──────────────────────────────────────────────────────────────────
def parse_combo_rss(artifact_dir):
    rss_path = os.path.join(artifact_dir, "rss.log")
    samples = []
    try:
        for line in open(rss_path):
            line = line.strip()
            if line.isdigit():
                samples.append(int(line))
    except FileNotFoundError:
        return None
    return max(samples) / 1024.0 if samples else None  # KB → MB

def get_combo_quant(artifact_dir):
    try:
        return json.load(open(os.path.join(artifact_dir, "combo_info.json"))).get("quant", "?")
    except Exception:
        return "?"

# ── Collect results ───────────────────────────────────────────────────────────
results = []
for json_path in sorted(glob.glob(f"{base_dir}/**/profile_export_aiperf.json", recursive=True)):
    rel   = os.path.relpath(json_path, base_dir)
    parts = rel.split(os.sep)
    if len(parts) < 5: continue
    backend      = parts[0]
    model_name   = parts[1]
    gen          = int(re.sub(r'\D', '', parts[2]))
    ctx          = int(re.sub(r'\D', '', parts[3]))
    artifact_dir = os.path.dirname(json_path)
    try: d = json.load(open(json_path))
    except: continue
    def g(key, stat="avg"): return (d.get(key, {}) or {}).get(stat)

    pm_records  = load_powermetrics(os.path.join(artifact_dir, "powermetrics.log"))
    tok_j, prefill_pw, decode_pw, decode_j, total_avg_pw, avg_cpu_c, avg_gpu_c, peak_cpu_c = \
        compute_tok_j(artifact_dir, pm_records)
    peak_rss_mb = parse_combo_rss(artifact_dir)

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
        "tps": g("output_token_throughput_per_user"),
        "tps_p50": g("output_token_throughput_per_user","p50"),
        "req_s": g("request_throughput"),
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
        # power
        "total_avg_pw": total_avg_pw,
        "prefill_pw":   prefill_pw,
        "decode_pw":    decode_pw,
        "decode_j":     decode_j,
        "avg_cpu_c":    avg_cpu_c,
        "avg_gpu_c":    avg_gpu_c,
        "peak_cpu_c":   peak_cpu_c,
        "tok_j":        tok_j,        # OSL_p50 / decode_j  (decode-energy only)
        "peak_rss_mb":  peak_rss_mb,
    })
results.sort(key=lambda r: (r["backend"], r["model"], r["gen"], r["prompt"]))

# ── Thermal summary (per backend:model, across all combos) ───────────────────
thermal_acc = {}
for r in results:
    k = f"{r['backend']}:{r['model']}"
    thermal_acc.setdefault(k, {"pw": [], "cpu": [], "gpu": [], "tj": []})
    if r["total_avg_pw"] is not None: thermal_acc[k]["pw"].append(r["total_avg_pw"])
    if r["avg_cpu_c"]    is not None: thermal_acc[k]["cpu"].append(r["avg_cpu_c"])
    if r["avg_gpu_c"]    is not None: thermal_acc[k]["gpu"].append(r["avg_gpu_c"])
    if r["peak_cpu_c"]   is not None: thermal_acc[k]["tj"].append(r["peak_cpu_c"])

thermal = {}
for k, v in thermal_acc.items():
    peak = max(v["tj"]) if v["tj"] else None
    thermal[k] = {
        "avg_pw":   sum(v["pw"])  / len(v["pw"])  if v["pw"]  else None,
        "avg_cpu":  sum(v["cpu"]) / len(v["cpu"]) if v["cpu"] else None,
        "avg_gpu":  sum(v["gpu"]) / len(v["gpu"]) if v["gpu"] else None,
        "peak_cpu": peak,
        "throttled": peak is not None and peak > 95,
    }

best_tokj = {}
for r in results:
    k = f"{r['backend']}:{r['model']}"
    if r["tok_j"] is not None:
        if k not in best_tokj or r["tok_j"] > best_tokj[k]["tok_j"]: best_tokj[k] = r

lines = []
def L(s=""): lines.append(s)
def fmt(v, fs, fb="—"): return format(v, fs) if v is not None else fb

L("# LLM Benchmark — Mac Mini M4 16GB")
L()
L(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  ")
L(f"**Backends:** {', '.join(sorted(set(r['backend'] for r in results)))}  ")
L(f"**Sweep:** prompt ∈ {{256,512,1024,2048,4096}} tok × gen ∈ {{256,512,1024}} tok  ")
L(f"**Power:** macOS powermetrics — Combined (CPU + GPU + ANE) at 500 ms  ")
L(f"**Tok/J:** OSL p50 / (decode power W × p50 decode s) — decode phase only  ")
L(f"**Artifacts:** `{base_dir}`")
L()

if skipped:
    L("## Skipped / Failed Models")
    for s in skipped: L(f"- {s}")
    L()

for backend in sorted(set(r["backend"] for r in results)):
    backend_results = [r for r in results if r["backend"] == backend]
    L(f"## Full Results — {backend}")
    L()
    L("> **Prefill W** / **Decode W**: median powermetrics samples classified by per-request phase windows from `profile_export.jsonl`.  ")
    L("> **Tok/J** = OSL p50 ÷ (Decode W × p50 decode duration) — decode energy only.")
    L()
    H = ("| Model | Quant | ISL | OSL | OSL mis% "
         "| TTFT p50 | p90 | p99 "
         "| ITL p50 | p90 | p99 "
         "| Tok/s p50 | Req/s "
         "| RL p50 | p90 | p99 "
         "| Prefill TPS p50 | p90 "
         "| Total W | Prefill W | Decode W | Peak RAM MB | **Tok/J** |")
    S = ("|-------|:-----:|---:|---:|---:"
         "|---:|---:|---:"
         "|---:|---:|---:"
         "|---:|---:"
         "|---:|---:|---:"
         "|---:|---:"
         "|---:|---:|---:|---:|---:|")
    L(H); L(S)
    for r in backend_results:
        L(f"| {r['model']} | {r['quant']} "
          f"| {fmt(r['isl'],'.0f')} | {fmt(r['osl'],'.1f')} | {fmt(r['osl_mis'],'.2f')} "
          f"| {fmt(r['ttft_p50'],'.1f')} | {fmt(r['ttft_p90'],'.1f')} | {fmt(r['ttft_p99'],'.1f')} "
          f"| {fmt(r['itl_p50'],'.2f')} | {fmt(r['itl_p90'],'.2f')} | {fmt(r['itl_p99'],'.2f')} "
          f"| {fmt(r['tps_p50'],'.2f')} | {fmt(r['req_s'],'.3f')} "
          f"| {fmt(r['rl_p50'],'.1f')} | {fmt(r['rl_p90'],'.1f')} | {fmt(r['rl_p99'],'.1f')} "
          f"| {fmt(r['pre_p50'],'.1f')} | {fmt(r['pre_p90'],'.1f')} "
          f"| {fmt(r['total_avg_pw'],'.2f')} | {fmt(r['prefill_pw'],'.2f')} | {fmt(r['decode_pw'],'.2f')} "
          f"| {fmt(r['peak_rss_mb'],'.0f')} | **{fmt(r['tok_j'],'.4f')}** |")
    L()

L("## Best Tok/J per Model")
L()
L("| Backend | Model | Quant | **Best Tok/J** | ISL | OSL | Tok/s p50 | Prefill W | Decode W |")
L("|---------|-------|:-----:|--------------:|---:|---:|---:|---:|---:|")
for key in sorted(best_tokj.keys()):
    b = best_tokj[key]
    L(f"| {b['backend']} | {b['model']} | {b['quant']} | **{fmt(b['tok_j'],'.4f')}** "
      f"| {fmt(b['isl'],'.0f')} | {fmt(b['osl'],'.1f')} "
      f"| {fmt(b['tps_p50'],'.2f')} | {fmt(b['prefill_pw'],'.2f')} | {fmt(b['decode_pw'],'.2f')} |")

L()
L("## Thermal Summary")
L()
L("| Backend | Model | Avg Total W | Avg CPU °C | Avg GPU °C | Peak CPU °C | Throttled |")
L("|---------|-------|---:|---:|---:|---:|:---:|")
for key in sorted(thermal.keys()):
    t = thermal[key]
    backend, name = key.split(":", 1)
    L(f"| {backend} | {name} | {fmt(t['avg_pw'],'.2f')} | {fmt(t['avg_cpu'],'.1f')} "
      f"| {fmt(t['avg_gpu'],'.1f')} | {fmt(t['peak_cpu'],'.1f')} "
      f"| {'YES ⚠' if t['throttled'] else 'No'} |")

L()
L("## Methodology")
L()
L("- **Power rail**: Combined (CPU + GPU + ANE) from macOS `powermetrics` at 50 ms interval")
L("- **Phase separation**: exact per-request prefill/decode windows from `profile_export.jsonl`")
L("  (`request_start_ns` → `request_ack_ns` = prefill, `request_ack_ns` → `request_end_ns` = decode)")
L("- **Prefill / Decode W**: median of powermetrics samples classified into each phase")
L("- **Tok/J**: `OSL_p50 / (decode_power_W × p50_decode_s)` — output tokens per joule of decode energy")
L("- **Fallback**: timeline reconstruction from TTFT p50 + RL p50 if `profile_export.jsonl` absent")
L("- **Peak RAM**: max RSS of inference process sampled at 500 ms during combo run")
L("- **Concurrency**: 1")
L()
L("---")
L(f"*Generated by `benchmark_non_reasoning.sh` on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
L(f"*{len(results)} rows  |  {len(set(r['backend'] for r in results))} backends  |  {len(set(r['model'] for r in results))} models*")

with open(report_path, "w") as f:
    f.write("\n".join(lines) + "\n")

print(f"\n  Report → {report_path}")
print(f"  {len(results)} rows across {len(sorted(set(r['backend'] for r in results)))} backend(s)")
