#!/usr/bin/env python3
"""MoE-blog-style summary report for a benchmark-edge-gallery-chat.sh run.

Usage: generate_edge_gallery_report.py <run_base> [<out_md>]

Walks either:
  <run_base>/{cpu,gpu}/gen<G>/ctx<P>/profile_export_aiperf.json   (CPU vs GPU)
  <run_base>/gen<G>/ctx<P>/profile_export_aiperf.json             (legacy single)

Reads each backend's thermal.log + battery.log (+ optional load_phase.json /
combo_meta.json / battery_timeseries.csv) and writes REPORT.md.

tok/J here is WHOLE-DEVICE (battery % slope), NOT Mac MoE decode-only
  OSL_p50 / (decode_power_W × p50_decode_s). Do not cross-compare.

Per-combo W / tok/J are duration-weighted **proxies** of that same energy pool
when no per-request power timestamps exist (typical unrooted Android).
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

BASE = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(BASE, "REPORT.md")

COMFORT_DEFAULT = 47.9


def load_json(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def stat(D, name, field):
    m = D.get(name) if D else None
    return m.get(field) if isinstance(m, dict) else None


def first_stat(D, names, fields=("p50", "avg")):
    for name in names:
        for field in fields:
            v = stat(D, name, field)
            if v is not None:
                return v
    return None


def decode_tps(D):
    return first_stat(
        D,
        (
            "output_token_throughput_per_user",
            "active_decode_throughput",
            "output_token_throughput",
        ),
    )


def prefill_tps(D):
    return first_stat(
        D,
        (
            "prefill_throughput_per_user",
            "active_prefill_throughput",
            "prefill_throughput",
        ),
    )


def num(x, nd=1):
    if x is None:
        return "—"
    try:
        return f"{float(x):,.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def discover_backends(base):
    found = []
    for be in ("cpu", "gpu"):
        if glob.glob(os.path.join(base, be, "gen*", "ctx*", "profile_export_aiperf.json")):
            found.append(be)
    if found:
        return found
    if glob.glob(os.path.join(base, "gen*", "ctx*", "profile_export_aiperf.json")):
        return [""]
    return []


def load_combos(base, be):
    pattern = (
        os.path.join(base, be, "gen*", "ctx*", "profile_export_aiperf.json")
        if be
        else os.path.join(base, "gen*", "ctx*", "profile_export_aiperf.json")
    )
    combos = []
    for jp in sorted(glob.glob(pattern)):
        parts = jp.split(os.sep)
        gen = next((p for p in parts if p.startswith("gen")), "?")
        ctx = next((p for p in parts if p.startswith("ctx")), "?")
        d = load_json(jp)
        meta = load_json(os.path.join(os.path.dirname(jp), "combo_meta.json")) or {}
        if d:
            combos.append((ctx, gen, d, jp, meta))
    return combos


def load_thermal(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split(",")
            if len(p) >= 8:
                try:
                    rows.append([float(x) for x in p[:9]])
                except ValueError:
                    pass
    return rows


def load_battery(path):
    batt = {}
    if not os.path.exists(path):
        return batt
    with open(path) as f:
        for line in f:
            if "=" in line:
                k, v = line.strip().split("=", 1)
                batt[k.strip()] = v.strip()
    return batt


def mx(rows, i):
    vals = [r[i] for r in rows if i < len(r)]
    return max(vals) if vals else None


def pctl(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    i = int(round((p / 100.0) * (len(s) - 1)))
    return s[max(0, min(len(s) - 1, i))]


def throttle_verdict(rows):
    if len(rows) < 3:
        return "—"
    freqs = [r[7] for r in rows]
    peak = max(freqs) if freqs else 0
    tail = freqs[len(freqs) // 2 :]
    tail_avg = sum(tail) / len(tail) if tail else 0
    frac_low = sum(1 for f in freqs if f < 0.55 * peak) / len(freqs) if peak else 0
    if peak and (tail_avg < 0.6 * peak) and (mx(rows, 1) or 0) > 70:
        return (
            f"Yes — freq collapsed to ~{tail_avg:.0f} MHz of {peak:.0f} MHz peak "
            f"({100*frac_low:.0f}% samples <55% peak)"
        )
    return f"No — sustained ~{tail_avg:.0f} MHz (peak {peak:.0f} MHz)"


def comfort_verdict(rows, comfort_c: float):
    batt = [r[6] for r in rows if len(r) > 6]
    if not batt:
        return "—"
    peak = max(batt)
    over = sum(1 for b in batt if b >= comfort_c) / len(batt)
    flag = "YES" if peak >= comfort_c else "no"
    return f"{flag} — battery peak {peak:.1f}°C (threshold {comfort_c:g}°C; {100*over:.1f}% samples ≥ threshold)"


def out_tokens(d):
    # Prefer sum of counted tokens; aiperf often puts total in avg for total_output_tokens
    v = stat(d, "total_output_tokens", "avg")
    if v is None:
        v = stat(d, "output_token_count", "sum")
    return float(v) if v is not None else 0.0


def combo_duration_s(d, meta):
    if meta.get("duration_s"):
        try:
            return float(meta["duration_s"])
        except (TypeError, ValueError):
            pass
    v = stat(d, "benchmark_duration", "avg")
    return float(v) if v is not None else 0.0


def tokj(batt, combos):
    avg_w = batt.get("avg_whole_device_w", "")
    tot_out = sum(out_tokens(d) for _, _, d, _, _ in combos)
    sum_dur = sum(combo_duration_s(d, meta) for _, _, d, _, meta in combos)
    try:
        if avg_w not in ("", "na") and float(avg_w) > 0 and sum_dur > 0 and tot_out > 0:
            return f"{tot_out / (float(avg_w) * sum_dur):.3f}"
    except Exception:
        pass
    return ""


def energy_j_from_batt(batt):
    ej = batt.get("energy_j_proxy", "")
    if ej not in ("", "na"):
        try:
            return float(ej)
        except ValueError:
            pass
    # reconstruct from level drop + Wh
    try:
        b0 = float(batt.get("battery_level_start", "nan"))
        b1 = float(batt.get("battery_level_end", "nan"))
        wh = float(batt.get("battery_wh", "nan"))
        if b0 > b1 and wh > 0:
            return (b0 - b1) / 100.0 * wh * 3600.0
    except ValueError:
        pass
    return None


def combo_energy_proxies(batt, combos):
    """Duration-weighted share of whole-backend energy → proxy W and tok/J per combo."""
    ej = energy_j_from_batt(batt)
    if ej is None or ej <= 0 or not combos:
        return {}
    durs = [combo_duration_s(d, meta) for _, _, d, _, meta in combos]
    total_d = sum(durs)
    if total_d <= 0:
        return {}
    out = {}
    for (ctx, gen, d, _, meta), dur in zip(combos, durs):
        share = dur / total_d
        e = ej * share
        toks = out_tokens(d)
        w = e / dur if dur > 0 else None
        tj = toks / e if e > 0 and toks > 0 else None
        out[(ctx, gen)] = {"energy_j": e, "w": w, "tok_j": tj, "share": share, "dur": dur}
    return out


def ascii_heatmap(combos, value_fn, title, unit=""):
    """Markdown table heat map: rows=ctx, cols=gen."""
    ctxs = sorted({int(c[0][3:]) for c in combos if c[0].startswith("ctx")})
    gens = sorted({int(c[1][3:]) for c in combos if c[1].startswith("gen")})
    grid = {}
    for ctx, gen, d, _, meta in combos:
        try:
            grid[(int(ctx[3:]), int(gen[3:]))] = value_fn(d, meta)
        except Exception:
            pass
    vals = [v for v in grid.values() if v is not None]
    if not vals:
        return [f"*({title}: no values)*", ""]
    lo, hi = min(vals), max(vals)

    def cell(v):
        if v is None:
            return "—"
        if hi > lo:
            # shade intensity via number only (markdown has no colors)
            return f"{v:.1f}"
        return f"{v:.1f}"

    lines = [f"**{title}**" + (f" ({unit})" if unit else ""), ""]
    header = "| ctx \\ gen | " + " | ".join(str(g) for g in gens) + " |"
    sep = "|---|" + "|".join(["---:"] * len(gens)) + "|"
    lines.extend([header, sep])
    for ct in ctxs:
        row = [str(ct)] + [cell(grid.get((ct, g))) for g in gens]
        lines.append("| " + " | ".join(row) + " |")
    if hi > lo:
        lines.append("")
        lines.append(f"> Range {lo:.1f}–{hi:.1f} {unit}. (Markdown table = heat map stand-in; see charts/ for SVG.)")
    lines.append("")
    return lines


def combo_row(ctx, gen, d):
    ttft = (
        f"{num(stat(d,'time_to_first_token','p50'),0)}/"
        f"{num(stat(d,'time_to_first_token','p90'),0)}/"
        f"{num(stat(d,'time_to_first_token','p99'),0)}"
    )
    itl = num(stat(d, "inter_token_latency", "p50"), 0)
    dec = num(decode_tps(d))
    pre = num(prefill_tps(d))
    e2e = num(stat(d, "e2e_output_token_throughput", "avg"))
    i_n = num(stat(d, "input_sequence_length", "avg"), 0)
    o_n = num(stat(d, "output_sequence_length", "avg"), 0)
    err = num(stat(d, "request_error_rate", "avg"))
    label = f"{ctx[3:]}+{gen[3:]}"
    return label, ttft, itl, dec, pre, e2e, i_n, o_n, err


def device_label(base: str) -> tuple[str, str]:
    info_path = os.path.join(base, "device-info.txt")
    lines: list[str] = []
    if os.path.exists(info_path):
        with open(info_path) as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    model = lines[0] if lines else ""
    codename = lines[1] if len(lines) > 1 else ""
    if model == "CPH2423" or codename == "OP5567L1":
        return "Phone", "OnePlus 10R (CPH2423)"
    if model == "23043RP34I" or codename == "pipa":
        return "Tablet", "Xiaomi Pad 6 (23043RP34I)"
    if "pad" in (model + codename).lower() or codename in ("pipa",):
        return "Tablet", model or codename or "unknown"
    if model or codename:
        return "Phone", model or codename
    return "Device", "unknown"


backends = discover_backends(BASE)
kind, pretty = device_label(BASE)
L = []
A = L.append

A(f"# Edge Gallery (LiteRT-LM) — {kind} Benchmark Summary")
A("")
A(
    "> Metric layout mirrors the Mac Mini M4 MoE blog: latency/throughput from "
    "`aiperf profile` + **real SoC temps** (`dumpsys thermalservice` / tsens) + "
    "optional **whole-device battery-slope W**. Decode-only W / tok/J "
    "(`OSL_p50 / (decode_W × decode_s)`) needs a power rail unrooted Android "
    "cannot expose — do **not** cross-compare to Mac MoE tok/J."
)
A("")
A(f"**Device:** {kind} — {pretty}")
A(f"**Run dir:** `{BASE}`")
A(f"**Backends:** {', '.join(b or 'default' for b in backends) or 'none'}")
A("")

# ── Caveats (always) ──────────────────────────────────────────────────────────
A("## Caveats (how energy is recorded)")
A("")
A(
    "- **No per-request power timestamps** on this path. Energy is a **whole-device "
    "battery % slope** over each backend pass (`avg_W = Δ% × BATTERY_WH / hours`)."
)
A(
    "- **tok/J** = Σ output tokens / (avg_W × Σ combo `benchmark_duration`). "
    "Includes screen/OS/radios — **system** tok/J, not decode-rail tok/J."
)
A(
    "- Per-combo W / tok/J below (when shown) are **duration-weighted shares** of "
    "that same energy pool — an honest **proxy**, not a shunt measurement."
)
A(
    "- Chunked profile kept: each `gen×ctx` cell is its own aiperf artifact. "
    "Warmup / load-phase files appear on runs from the updated harness."
)
A(
    "- See also `CAVEATS.md` in the run dir (written by the harness on new runs)."
)
A("")

by_be = {}
for be in backends:
    root = os.path.join(BASE, be) if be else BASE
    combos = load_combos(BASE, be)
    rows = load_thermal(os.path.join(root, "thermal.log"))
    batt = load_battery(os.path.join(root, "battery.log"))
    load = load_json(os.path.join(root, "load_phase.json")) or {}
    comfort_c = float(batt.get("comfort_c") or COMFORT_DEFAULT)
    proxies = combo_energy_proxies(batt, combos)
    by_be[be or "default"] = {
        "combos": combos,
        "rows": rows,
        "batt": batt,
        "load": load,
        "proxies": proxies,
        "comfort_c": comfort_c,
    }

    title = be.upper() if be else "Server default"
    A(f"## {title} — latency & throughput")
    A("")
    if combos:
        A(
            "| Combo | TTFT p50/p90/p99 (ms) | ITL p50 (ms) | Decode (tok/s) | "
            "Prefill (tok/s) | E2E out (tok/s) | In/Out seq | Err% |"
        )
        A("|---|---:|---:|---:|---:|---:|---|---:|")
        for ctx, gen, d, _, _meta in combos:
            label, ttft, itl, dec, pre, e2e, i_n, o_n, err = combo_row(ctx, gen, d)
            A(f"| {label} | {ttft} | {itl} | {dec} | {pre} | {e2e} | {i_n}/{o_n} | {err} |")
        A("")
        A(
            "> Keep `--concurrency 1`: Edge Gallery serializes one LiteRT conversation "
            "per model; higher concurrency measures queue wait in TTFT/prefill. "
            "TTFT/ITL columns remain **p50** (stable); thermal section uses **peak TJ**."
        )
        A("")
    else:
        A("*(no aiperf JSONs found)*")
        A("")

    # Heat maps
    A(f"### {title} — combo heat maps")
    A("")
    L.extend(
        ascii_heatmap(
            combos,
            lambda d, _m: decode_tps(d),
            "Decode tok/s (p50/avg preferred)",
            "tok/s",
        )
    )
    L.extend(
        ascii_heatmap(
            combos,
            lambda d, _m: stat(d, "time_to_first_token", "p50"),
            "TTFT p50",
            "ms",
        )
    )

    if proxies:
        A(f"### {title} — proxy power heat map (duration-weighted share of backend energy)")
        A("")
        A(
            "> **Proxy:** `E_combo = E_backend × (dur_combo / Σ dur)`. "
            "`W_combo = E_combo / dur_combo`. Not a per-combo meter."
        )
        A("")
        A("| Combo | Dur (s) | Share | E proxy (J) | W proxy | tok/J proxy |")
        A("|---|---:|---:|---:|---:|---:|")
        for ctx, gen, d, _, meta in combos:
            key = (ctx, gen)
            px = proxies.get(key, {})
            label = f"{ctx[3:]}+{gen[3:]}"
            share = px.get("share")
            share_s = num(100 * share, 1) if share is not None else "—"
            A(
                f"| {label} | {num(px.get('dur'), 1)} | {share_s}% | "
                f"{num(px.get('energy_j'), 1)} | {num(px.get('w'), 2)} | {num(px.get('tok_j'), 3)} |"
            )
        A("")
        # Build fake combos list values via ctx/gen keys for heatmap
        def _w_fn(d, m):
            for c, g, dd, _, mm in combos:
                if dd is d:
                    return proxies.get((c, g), {}).get("w")
            return None

        L.extend(ascii_heatmap(combos, _w_fn, "W proxy per combo", "W"))


    if load:
        A(f"### {title} — model load phase")
        A("")
        A("| Metric | value |")
        A("|---|---:|")
        A(f"| First completion wall time | **{num(load.get('wall_ms'), 0)} ms** |")
        A(f"| HTTP | {load.get('http_code', '—')} |")
        A(f"| Note | {load.get('note', '—')} |")
        A("")

    A(f"### {title} — power & energy (whole-device)")
    A("")
    A("| Metric | value |")
    A("|---|---:|")
    avg_w = batt.get("avg_whole_device_w", "")
    b0 = batt.get("battery_level_start", "")
    b1 = batt.get("battery_level_end", "")
    sys_tokj = tokj(batt, combos)
    mah = batt.get("mah_drop_proxy", "")
    ej = batt.get("energy_j_proxy", "")
    if avg_w not in ("", "na"):
        A(
            f"| Whole-device avg W (battery-slope {b0}%→{b1}%) | "
            f"**{avg_w} W** (SYSTEM-wide — includes screen/OS) |"
        )
        if ej not in ("", "na"):
            A(f"| Energy proxy (J) | **{ej}** (= Δ% × BATTERY_WH × 3600) |")
        if mah not in ("", "na"):
            A(f"| ΔmAh proxy | **{mah}** (Wh/3.87 V nominal) |")
        if sys_tokj:
            A(f"| Whole-device tok/J (system) | **{sys_tokj}** |")
        A("| Decode-only W / tok/J (Mac-blog style) | **not measurable** |")
        A(f"| Method | `{batt.get('energy_method', 'battery_percent_slope')}` |")
    else:
        A(
            "| Avg power (W) | **battery-slope not available** — set `BATTERY_WH` "
            "and run unplugged long enough for ≥1% drop |"
        )
        A("| Decode-only W / tok/J | **not measurable** |")
    warm = batt.get("warmup_request_count", "")
    if warm:
        A(f"| aiperf warmup requests | {warm} |")
    A("")

    A(f"### {title} — thermal (peak TJ + comfort)")
    A("")
    A("| Block | Peak °C | p50 °C |")
    A("|---|---:|---:|")
    for name, idx in (("CPU", 1), ("GPU", 2), ("NPU", 3), ("Battery", 6)):
        col = [r[idx] for r in rows if len(r) > idx]
        A(f"| {name} | {num(mx(rows, idx))} | {num(pctl(col, 50))} |")
    A(f"| CPU max freq | {num(mx(rows, 7), 0)} MHz | {num(pctl([r[7] for r in rows], 50), 0)} MHz |")
    A(f"| **Throttled?** | **{throttle_verdict(rows)}** | |")
    A(f"| **Comfort (≥{comfort_c:g}°C batt)?** | **{comfort_verdict(rows, comfort_c)}** | |")
    A(f"| Thermal samples | {len(rows)} | |")
    A("")

# CPU vs GPU comparison
if "cpu" in by_be and "gpu" in by_be:
    A("## CPU vs GPU comparison")
    A("")
    A(
        "| Combo | CPU decode tok/s | GPU decode tok/s | Δ% | "
        "CPU TTFT p50 | GPU TTFT p50 | CPU peak °C | GPU peak °C |"
    )
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    cpu_map = {(c[0], c[1]): c[2] for c in by_be["cpu"]["combos"]}
    gpu_map = {(c[0], c[1]): c[2] for c in by_be["gpu"]["combos"]}
    keys = sorted(set(cpu_map) | set(gpu_map))
    for ctx, gen in keys:
        cd = cpu_map.get((ctx, gen))
        gd = gpu_map.get((ctx, gen))
        c_dec = decode_tps(cd) if cd else None
        g_dec = decode_tps(gd) if gd else None
        delta = "—"
        try:
            if c_dec and g_dec and float(c_dec) > 0:
                delta = f"{100.0 * (float(g_dec) - float(c_dec)) / float(c_dec):+.1f}%"
        except Exception:
            pass
        label = f"{ctx[3:]}+{gen[3:]}"
        A(
            f"| {label} | {num(c_dec)} | {num(g_dec)} | {delta} | "
            f"{num(stat(cd,'time_to_first_token','p50') if cd else None, 0)} | "
            f"{num(stat(gd,'time_to_first_token','p50') if gd else None, 0)} | "
            f"{num(mx(by_be['cpu']['rows'], 1))} | {num(mx(by_be['gpu']['rows'], 1))} |"
        )
    A("")
    A(
        "> Peak °C columns are whole-backend-pass peaks (not per-combo). "
        "Positive Δ% means GPU decode faster than CPU."
    )
    A("")

with open(OUT, "w") as f:
    f.write("\n".join(L) + "\n")

# Also ensure CAVEATS.md exists for older runs
caveats_path = os.path.join(BASE, "CAVEATS.md")
if not os.path.exists(caveats_path):
    with open(caveats_path, "w") as f:
        f.write(
            "# Measurement caveats\n\n"
            "See REPORT.md § Caveats. Energy is whole-device battery % slope; "
            "per-combo W/tok/J are duration-weighted proxies when present.\n"
        )

n_combos = sum(len(v["combos"]) for v in by_be.values())
n_therm = sum(len(v["rows"]) for v in by_be.values())
print(f"wrote {OUT} ({len(backends)} backends, {n_combos} combos, {n_therm} thermal samples)")
