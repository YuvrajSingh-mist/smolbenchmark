#!/usr/bin/env python3
"""SoC thermal + CPU frequency charts from Edge Gallery thermal.log (ADB sampler).

Usage:
  python3 generate_thermal_charts.py <run_base> [<out_dir>]

Reads <run_base>/{cpu,gpu}/thermal.log columns:
  ts_epoch_s,cpu_c,gpu_c,npu_c,ddr_c,pmic_c,batt_c,cpu_max_mhz,rss_mb

Writes SVG (no matplotlib) into <out_dir> (default <run_base>/charts/):
  freq_over_time.svg, temps_over_time.svg, mhz_hist.svg
"""
from __future__ import annotations

import math
import os
import sys
from collections import Counter

BASE = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(BASE, "charts")


def load(path: str):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 8:
                continue
            try:
                rows.append([float(x) for x in parts[:9]])
            except ValueError:
                continue
    return rows


def downsample(rows, n=400):
    if len(rows) <= n:
        return rows
    step = max(1, len(rows) // n)
    out = rows[::step]
    if out[-1] is not rows[-1]:
        out.append(rows[-1])
    return out


def svg_line(series, width=900, height=320, y_label="", title="", y_min=None, y_max=None, ref=None):
    """series: list of (name, [(t_min, y), ...], color)."""
    pad_l, pad_r, pad_t, pad_b = 56, 20, 36, 40
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    all_y = [y for _, pts, _ in series for _, y in pts]
    all_t = [t for _, pts, _ in series for t, _ in pts]
    if not all_y:
        return ""
    ymin = y_min if y_min is not None else min(all_y)
    ymax = y_max if y_max is not None else max(all_y)
    if ymax <= ymin:
        ymax = ymin + 1
    t0, t1 = min(all_t), max(all_t)
    if t1 <= t0:
        t1 = t0 + 1

    def x(t):
        return pad_l + (t - t0) / (t1 - t0) * plot_w

    def y(v):
        return pad_t + (1 - (v - ymin) / (ymax - ymin)) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui,sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
        f'<text x="{pad_l}" y="22" font-size="14" font-weight="600">{title}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+plot_h}" stroke="#ccc"/>',
        f'<line x1="{pad_l}" y1="{pad_t+plot_h}" x2="{pad_l+plot_w}" y2="{pad_t+plot_h}" stroke="#ccc"/>',
        f'<text x="12" y="{pad_t+plot_h/2}" transform="rotate(-90 12 {pad_t+plot_h/2})" '
        f'fill="#555">{y_label}</text>',
        f'<text x="{pad_l}" y="{height-10}" fill="#555">time (min)</text>',
        f'<text x="{pad_l-8}" y="{pad_t+4}" text-anchor="end" fill="#666">{ymax:.0f}</text>',
        f'<text x="{pad_l-8}" y="{pad_t+plot_h}" text-anchor="end" fill="#666">{ymin:.0f}</text>',
    ]
    if ref is not None:
        yy = y(ref)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy}" x2="{pad_l+plot_w}" y2="{yy}" '
            f'stroke="#c44" stroke-dasharray="4 3"/>'
            f'<text x="{pad_l+plot_w-4}" y="{yy-4}" text-anchor="end" fill="#c44" font-size="11">'
            f'{ref:g}</text>'
        )
    lx, ly = pad_l + 8, pad_t + 14
    for name, pts, color in series:
        if len(pts) < 2:
            continue
        d = "M " + " L ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in pts)
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.5"/>')
        parts.append(f'<rect x="{lx}" y="{ly-9}" width="10" height="10" fill="{color}"/>')
        parts.append(f'<text x="{lx+14}" y="{ly}" fill="#333">{name}</text>')
        lx += 12 + 7 * len(name) + 28
    parts.append("</svg>")
    return "\n".join(parts)


def svg_hist(counts, title, width=700, height=280):
    if not counts:
        return ""
    keys = sorted(counts)
    vals = [counts[k] for k in keys]
    pad_l, pad_r, pad_t, pad_b = 50, 20, 36, 50
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    vmax = max(vals) or 1
    bw = plot_w / max(len(keys), 1) * 0.8
    gap = plot_w / max(len(keys), 1)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui,sans-serif" font-size="11">',
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
        f'<text x="{pad_l}" y="22" font-size="14" font-weight="600">{title}</text>',
        f'<line x1="{pad_l}" y1="{pad_t+plot_h}" x2="{pad_l+plot_w}" y2="{pad_t+plot_h}" stroke="#ccc"/>',
        f'<text x="{pad_l}" y="{height-12}" fill="#555">CPU max freq bin (MHz)</text>',
    ]
    for i, (k, v) in enumerate(zip(keys, vals)):
        h = v / vmax * plot_h
        xx = pad_l + i * gap + (gap - bw) / 2
        yy = pad_t + plot_h - h
        parts.append(f'<rect x="{xx:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="#3b82f6"/>')
        if i % max(1, len(keys) // 8) == 0:
            parts.append(
                f'<text x="{xx+bw/2:.1f}" y="{pad_t+plot_h+14}" text-anchor="middle" fill="#555">{int(k)}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def series_from(rows, col, color, name):
    if not rows:
        return name, [], color
    t0 = rows[0][0]
    pts = [((r[0] - t0) / 60.0, r[col]) for r in downsample(rows)]
    return name, pts, color


def main():
    os.makedirs(OUT, exist_ok=True)
    backends = []
    for be in ("cpu", "gpu"):
        rows = load(os.path.join(BASE, be, "thermal.log"))
        if rows:
            backends.append((be, rows))
    if not backends:
        print("no thermal.log found under", BASE)
        sys.exit(1)

    # Frequency over time
    freq_series = [
        series_from(rows, 7, "#2563eb" if be == "cpu" else "#dc2626", f"{be.upper()} pass · CPU MHz")
        for be, rows in backends
    ]
    open(os.path.join(OUT, "freq_over_time.svg"), "w").write(
        svg_line(
            freq_series,
            title="CPU frequency over time (ADB scaling_cur_freq max across cores)",
            y_label="MHz",
            y_min=0,
            y_max=3000,
            ref=1500,
        )
    )

    # Temps: SoC (cpu_c) + battery
    temp_series = []
    colors = {"cpu": ("#2563eb", "#93c5fd"), "gpu": ("#dc2626", "#fca5a5")}
    for be, rows in backends:
        c1, c2 = colors.get(be, ("#333", "#999"))
        temp_series.append(series_from(rows, 1, c1, f"{be.upper()} · SoC °C"))
        temp_series.append(series_from(rows, 6, c2, f"{be.upper()} · batt °C"))
    open(os.path.join(OUT, "temps_over_time.svg"), "w").write(
        svg_line(
            temp_series,
            title="SoC + battery temperature over time (dumpsys thermalservice)",
            y_label="°C",
            ref=47.9,
        )
    )

    # Hist for GPU pass (throttling visible) or first available
    be, rows = backends[-1] if any(b == "gpu" for b, _ in backends) else backends[0]
    for be2, rows2 in backends:
        if be2 == "gpu":
            be, rows = be2, rows2
            break
    bins = Counter(int(round(r[7] / 100.0) * 100) for r in rows)
    open(os.path.join(OUT, "mhz_hist.svg"), "w").write(
        svg_hist(bins, f"{be.upper()} pass — CPU freq histogram (peak throttle view)")
    )

    # tiny stats sidecar
    stats = []
    for be, rows in backends:
        mhz = [r[7] for r in rows]
        cpu = [r[1] for r in rows]
        stats.append(
            f"{be}: n={len(rows)} mhz_p50={sorted(mhz)[len(mhz)//2]:.0f} "
            f"mhz<1500={100*sum(1 for m in mhz if m<1500)/len(mhz):.1f}% "
            f"cpu_max={max(cpu):.0f}C"
        )
    open(os.path.join(OUT, "stats.txt"), "w").write("\n".join(stats) + "\n")
    print("wrote", OUT)
    for s in stats:
        print(" ", s)


if __name__ == "__main__":
    main()
