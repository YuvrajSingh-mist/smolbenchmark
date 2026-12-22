#!/usr/bin/env python3
"""Generate report.md for a RTX 4050 benchmark artifact directory.

Usage: python3 lib/generate_report.py <base_dir>
"""
import sys, json, os, glob, statistics
from datetime import datetime

# Must stay aligned with EXL3_SOURCES in benchmark.sh (+ ingest_rtx4050_leaderboard.py).
EXL3_PUBLISH_MODELS = frozenset({
    "lfm3-1.7b",
    "qwen3.5-4b",
    "qwen3.5-2b",
    "trinity-nano",
    "lfm2.5-8b-a1b",
})

def load_nvidia_smi(log_path):
    rows = []
    if not os.path.exists(log_path):
        return rows
    for line in open(log_path):
        parts = [p.strip() for p in line.strip().split(",")]
        if len(parts) < 5:
            continue
        try:
            ts = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            pw = float(parts[1])
            temp = float(parts[2])
            clk = float(parts[3])
            vram = float(parts[4])
            rows.append((ts, pw, temp, clk, vram))
        except ValueError:
            continue
    return rows

def load_decode_windows(jsonl_path):
    wins = []
    if not os.path.exists(jsonl_path):
        return wins
    for line in open(jsonl_path):
        try:
            d = json.loads(line)
            # aiperf jsonl nests timing under metadata; older exports used top-level keys.
            meta = d.get("metadata") if isinstance(d.get("metadata"), dict) else d
            s = meta.get("request_ack_ns") or meta.get("request_start_ns")
            e = meta.get("request_end_ns")
            if s and e:
                wins.append((s / 1e9, e / 1e9))
        except Exception:
            continue
    return wins

def load_rss_mb(rss_path):
    vals = []
    if not os.path.exists(rss_path):
        return None
    for line in open(rss_path):
        s = line.strip()
        if s.isdigit():
            vals.append(int(s) / 1024.0)
    return max(vals) if vals else None

def main(base_dir):
    report_path = os.path.join(base_dir, "report.md")
    cells = []
    # <backend>/<family>/<model>/gen*/ctx*/profile_export_aiperf.json
    pattern = os.path.join(base_dir, "*", "*", "*", "gen*", "ctx*", "profile_export_aiperf.json")
    for jf in sorted(glob.glob(pattern)):
        cdir = os.path.dirname(jf)
        info_f = os.path.join(cdir, "combo_info.json")
        info = json.load(open(info_f)) if os.path.exists(info_f) else {}
        rel = os.path.relpath(cdir, base_dir)
        path_backend = rel.split(os.sep)[0] if rel else "?"
        d = json.load(open(jf))
        tps = (d.get("output_token_throughput_per_user") or {}).get("p50")
        osl = (d.get("output_sequence_length") or {}).get("p50") or info.get("gen")
        ttft = (d.get("time_to_first_token") or {}).get("p50")
        itl = (d.get("inter_token_latency") or {}).get("p50")
        e2e = (d.get("request_latency") or {}).get("p50")

        smi = load_nvidia_smi(os.path.join(cdir, "nvidia_smi.log"))
        wins = load_decode_windows(os.path.join(cdir, "profile_export.jsonl"))
        dec_pw = None
        decode_matched = False
        if smi and wins:
            dec_samples = [r[1] for r in smi if any(a <= r[0] <= b for a, b in wins)]
            if dec_samples:
                dec_pw = statistics.median(dec_samples)
                decode_matched = True
        if dec_pw is None and smi:
            dec_pw = statistics.median(r[1] for r in smi)

        tok_j = None
        if osl and dec_pw and tps and dec_pw > 0 and tps > 0:
            p50_decode_s = osl / tps
            tok_j = osl / (dec_pw * p50_decode_s)

        peak_vram = max((r[4] for r in smi), default=None)
        peak_temp = max((r[2] for r in smi), default=None)
        avg_clk = statistics.mean(r[3] for r in smi) if smi else None
        peak_rss = load_rss_mb(os.path.join(cdir, "rss.log"))

        cells.append({
            "backend": info.get("backend", path_backend),
            "model": info.get("model", "?"),
            "suite": info.get("suite", "?"),
            "family": info.get("family", "?"),
            "quant": info.get("quant", "?"),
            "ngl": info.get("ngl", "?"),
            "ctx": info.get("ctx", "?"),
            "gen": info.get("gen", "?"),
            "tok_s": tps,
            "tok_j": tok_j,
            "ttft_ms": ttft,
            "itl_ms": itl,
            "e2e_ms": e2e,
            "dec_pw": dec_pw,
            "decode_matched": decode_matched,
            "vram_mb": peak_vram,
            "rss_mb": peak_rss,
            "temp_c": peak_temp,
            "clk_mhz": avg_clk,
        })

    lines = [
        "# RTX 4050 Laptop Single-Node Benchmark Report",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Quantization (fair comparison)",
        "",
        "- **llama.cpp / Ollama GGUF:** dense + moe = `Q4_K_M` for every model; ternary family = native `Q2_0` (do not cross-compare bit-width with Q4_K_M).",
        "- **ExLlamaV3:** `EXL3-4bpw` (~4 bits/weight) for every mapped model — closest fair match to Q4_K_M.",
        "",
        "| Backend | Model | Suite | Family | Quant | -ngl | ctx | gen | tok/s (p50) | tok/J (decode) | TTFT (ms) | ITL (ms) | Decode W | Peak VRAM (MB) | Peak RSS (MB) | Peak GPU C | Avg SM MHz |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def f(v, n=1):
        return "-" if v is None else f"{v:.{n}f}"

    for c in cells:
        lines.append(
            f"| {c['backend']} | {c['model']} | {c['suite']} | {c['family']} | {c['quant']} | {c['ngl']} | {c['ctx']} | {c['gen']} | "
            f"{f(c['tok_s'],2)} | {f(c['tok_j'],3)} | {f(c['ttft_ms'],1)} | {f(c['itl_ms'],2)} | "
            f"{f(c['dec_pw'],1)} | {f(c['vram_mb'],0)} | {f(c['rss_mb'],0)} | {f(c['temp_c'],0)} | {f(c['clk_mhz'],0)} |"
        )

    matched = sum(1 for c in cells if c.get("decode_matched"))
    lines += [
        "",
        f"_Decode W matched request windows for {matched}/{len(cells)} cells "
        f"(else falls back to median of full nvidia-smi window)._",
        "",
    ]

    exl = [c for c in cells if c.get("backend") == "exllamav3"]
    if exl:
        pub = [c for c in exl if c.get("model") in EXL3_PUBLISH_MODELS]
        held = [c for c in exl if c.get("model") not in EXL3_PUBLISH_MODELS]
        lines += [
            "## ExLlamaV3 — leaderboard eligibility",
            "",
            f"- **Publishable (stock wheel):** {len(pub)} cells — models in `EXL3_SOURCES` "
            f"({', '.join(sorted(EXL3_PUBLISH_MODELS))})",
        ]
        if held:
            by_model = {}
            for c in held:
                by_model.setdefault(c.get("model", "?"), 0)
                by_model[c["model"]] += 1
            detail = ", ".join(f"`{m}` ({n})" for m, n in sorted(by_model.items()))
            lines += [
                f"- **Not for leaderboard / HF official ExLlama:** {len(held)} cells — {detail}. "
                "Not in EXL3_SOURCES / stock loader only (see README).",
            ]
        lines.append("")

    with open(report_path, "w") as out:
        out.write("\n".join(lines) + "\n")
    print(f"Wrote {report_path} ({len(cells)} cells, decode-matched={matched})")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 lib/generate_report.py <base_dir>", file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1])
