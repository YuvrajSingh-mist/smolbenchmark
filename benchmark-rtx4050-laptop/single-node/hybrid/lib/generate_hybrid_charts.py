#!/usr/bin/env python3
"""Charts for RTX 4050 laptop hybrid suite (llama.cpp + Ollama).

Run from this folder after a completed hybrid artifact tree. Writes PNGs to
artifacts/charts/hybrid_*.png (referenced by BLOG.md). Only cells with
at least 18 valid requests are plotted; partial/timeout cells are excluded.

tok/J and decode_power_W match generate_report.py: median nvidia-smi power.draw
in request windows from profile_export.jsonl (same window definition as the
GPU suite report; on hybrid long-prefill rows this can include prefill time).
"""

import json
import statistics
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts/rtx4050-hybrid-20261218-0609"
OUT_DIR = ROOT / "artifacts/charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROMPT_LENGTHS = [4096, 8192, 16384, 30720]
GEN_LENGTHS = [256, 512, 1024]
FOCUS_GEN = 256
COMMON_30K_GEN = 256
PROMPT_XPOS = {p: i for i, p in enumerate(PROMPT_LENGTHS)}
PROMPT_LABELS = [f"{p // 1024}K" for p in PROMPT_LENGTHS]

MODELS_BY_FAMILY = {
    "moe": [
        "lfm2.5-8b-a1b",
        "ling-mini-2.0",
        "mellum2.1-12b-a2.5b",
        "gpt-oss-20b",
    ],
    "non-reasoning": [
        "gemma-4-12b-it",
        "ministral-3-14b-instruct-2512",
    ],
}
ALL_MODELS = [m for grp in MODELS_BY_FAMILY.values() for m in grp]
BACKENDS = [("llama.cpp", "llama.cpp", "#1976D2", "o", "-"), ("ollama", "Ollama", "#EF6C00", "s", "--")]
BACKEND_COLORS = {"llama.cpp": "#1976D2", "ollama": "#EF6C00"}
BACKEND_LABELS = {"llama.cpp": "llama.cpp", "ollama": "Ollama"}

sns.set_theme(style="darkgrid", font_scale=1.05)


def save(fig, name):
    path = OUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.name}")


def load_nvidia_smi(log_path):
    rows = []
    if not log_path.exists():
        return rows
    for line in log_path.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            ts = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            rows.append((ts, float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
        except ValueError:
            continue
    return rows


def load_decode_windows(jsonl_path):
    wins = []
    if not jsonl_path.exists():
        return wins
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            meta = d.get("metadata") if isinstance(d.get("metadata"), dict) else d
            s = meta.get("request_ack_ns") or meta.get("request_start_ns")
            e = meta.get("request_end_ns")
            if s and e:
                wins.append((s / 1e9, e / 1e9))
        except Exception:
            continue
    return wins


def compute_decode_power_and_tok_j(combo_dir, d):
    def p50(k):
        return (d.get(k) or {}).get("p50")

    tps = p50("output_token_throughput_per_user")
    osl = p50("output_sequence_length")
    smi = load_nvidia_smi(combo_dir / "nvidia_smi.log")
    wins = load_decode_windows(combo_dir / "profile_export.jsonl")
    dec_pw = None
    if smi and wins:
        dec_samples = [r[1] for r in smi if any(a <= r[0] <= b for a, b in wins)]
        if dec_samples:
            dec_pw = statistics.median(dec_samples)
    if dec_pw is None and smi:
        dec_pw = statistics.median(r[1] for r in smi)
    tok_j = None
    if osl and dec_pw and tps and dec_pw > 0 and tps > 0:
        p50_decode_s = osl / tps
        tok_j = osl / (dec_pw * p50_decode_s)
    peak_vram = max((r[4] for r in smi), default=None)
    return dec_pw, tok_j, peak_vram, osl, tps


def load_all_rows():
    rows = []
    for jf in sorted(ART.glob("*/*/*/gen*/ctx*/profile_export_aiperf.json")):
        combo_dir = jf.parent
        info_f = combo_dir / "combo_info.json"
        info = json.loads(info_f.read_text()) if info_f.exists() else {}
        d = json.loads(jf.read_text())

        def p50(k):
            return (d.get(k) or {}).get("p50")

        dec_pw, tok_j, vram, osl, tps = compute_decode_power_and_tok_j(combo_dir, d)
        n_req = float((d.get("request_count") or {}).get("avg") or 0)
        ctx = info.get("ctx", int(combo_dir.name[3:]))
        gen = info.get("gen", int(combo_dir.parent.name[3:]))
        tgt = gen
        mis = 100 * (osl - tgt) / tgt if osl and tgt else None
        rows.append(
            dict(
                backend=info.get("backend", "?"),
                family=info.get("family", "?"),
                model=info.get("model", "?"),
                prompt=ctx,
                gen=gen,
                tok_s=tps,
                tok_j=tok_j,
                dec_pw=dec_pw,
                vram_mb=vram,
                ttft=p50("time_to_first_token"),
                itl=p50("inter_token_latency"),
                rl=p50("request_latency"),
                prefill=p50("prefill_throughput_per_user"),
                osl=osl,
                osl_mis_pct=mis,
                n_req=n_req,
            )
        )
    return pd.DataFrame(rows)


print("Loading hybrid cells...")
df_all = load_all_rows()
df = df_all[df_all.n_req >= 18].copy()
print(f"  {len(df_all)} JSON cells, {len(df)} full (n_req>=18), backends={sorted(df.backend.unique())}")

# ── Per-model facets: metric vs prompt at gen=256 ──
def facet_plot(metric, fname, ylab, title):
    fig, axes = plt.subplots(3, 2, figsize=(12, 11), squeeze=False)
    fig.suptitle(title, fontweight="bold", fontsize=13)
    for idx, model in enumerate(ALL_MODELS):
        ax = axes[idx // 2][idx % 2]
        sub = df[(df.model == model) & (df.gen == FOCUS_GEN)]
        if sub.empty:
            ax.set_visible(False)
            continue
        for bkey, blab, color, marker, ls in BACKENDS:
            s = sub[sub.backend == bkey].sort_values("prompt")
            if s.empty:
                continue
            ax.plot(
                [PROMPT_XPOS[p] for p in s.prompt],
                s[metric],
                marker=marker,
                ls=ls,
                lw=2,
                color=color,
                label=blab,
            )
        ax.set_xticks(range(len(PROMPT_LENGTHS)))
        ax.set_xticklabels(PROMPT_LABELS)
        ax.set_title(model, fontsize=10, fontweight="bold")
        ax.set_xlabel("Prompt (tok)")
        ax.set_ylabel(ylab)
        ax.legend(fontsize=8)
    plt.tight_layout()
    save(fig, fname)


facet_plot(
    "tok_s",
    f"hybrid_tok_s_vs_prompt_gen{FOCUS_GEN}.png",
    "tok/s",
    f"Hybrid suite — output tok/s vs prompt (gen={FOCUS_GEN}, full cells)",
)
facet_plot(
    "tok_j",
    f"hybrid_tok_j_vs_prompt_gen{FOCUS_GEN}.png",
    "tok/J (GPU rail)",
    f"Hybrid suite — output tok/J vs prompt (gen={FOCUS_GEN}, GPU-only power)",
)
facet_plot(
    "ttft",
    f"hybrid_ttft_vs_prompt_gen{FOCUS_GEN}.png",
    "TTFT p50 (ms)",
    f"Hybrid suite — TTFT vs prompt (gen={FOCUS_GEN})",
)
facet_plot(
    "itl",
    f"hybrid_itl_vs_prompt_gen{FOCUS_GEN}.png",
    "ITL p50 (ms)",
    f"Hybrid suite — ITL vs prompt (gen={FOCUS_GEN})",
)
facet_plot(
    "prefill",
    f"hybrid_prefill_tput_vs_prompt_gen{FOCUS_GEN}.png",
    "Prefill tok/s",
    f"Hybrid suite — prefill tok/s vs prompt (gen={FOCUS_GEN})",
)

# ── Common 30K cell (ctx=30720, gen=256): grouped bars ──
canon = df[(df.prompt == 30720) & (df.gen == COMMON_30K_GEN)]
models_30k = [m for m in ALL_MODELS if not canon[canon.model == m].empty]
x = np.arange(len(models_30k))
w = 0.35
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 13))
for bi, (bkey, blab, color, _, _) in enumerate(BACKENDS):
    vals_ts, vals_tj, vals_w = [], [], []
    for m in models_30k:
        row = canon[(canon.backend == bkey) & (canon.model == m)]
        vals_ts.append(float(row.tok_s.iloc[0]) if not row.empty else np.nan)
        vals_tj.append(float(row.tok_j.iloc[0]) if not row.empty and row.tok_j.notna().any() else np.nan)
        vals_w.append(float(row.dec_pw.iloc[0]) if not row.empty else np.nan)
    off = (bi - 0.5) * w
    ax1.bar(x + off, vals_ts, w, label=blab, color=color)
    ax2.bar(x + off, vals_tj, w, label=blab, color=color)
    ax3.bar(x + off, vals_w, w, label=blab, color=color)
for ax in (ax1, ax2, ax3):
    ax.set_xticks(x)
    ax.set_xticklabels(models_30k, rotation=25, ha="right", fontsize=8)
    ax.legend(fontsize=8)
ax1.set_title(f"Common 30K cell (ctx=30720, gen={COMMON_30K_GEN}) — output tok/s", fontweight="bold")
ax2.set_title("Common 30K cell — output tok/J (GPU-only power)", fontweight="bold")
ax3.set_title("Common 30K cell — median GPU power in request window", fontweight="bold")
ax3.set_ylabel("W")
plt.tight_layout()
save(fig, f"hybrid_30k_gen{COMMON_30K_GEN}_comparison.png")

# ── Backend ratio at common 30K cell ──
ratios = []
for m in models_30k:
    a = canon[(canon.backend == "llama.cpp") & (canon.model == m)]
    b = canon[(canon.backend == "ollama") & (canon.model == m)]
    if a.empty or b.empty:
        continue
    ratios.append((m, float(a.tok_s.iloc[0]) / float(b.tok_s.iloc[0])))
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.axhline(1.0, color="gray", ls="--", lw=1)
if ratios:
    ax.bar([r[0] for r in ratios], [r[1] for r in ratios], color="#5C6BC0", edgecolor="white")
ax.set_title(f"llama.cpp ÷ Ollama tok/s @ ctx=30720, gen={COMMON_30K_GEN}", fontweight="bold")
ax.set_ylabel("ratio")
plt.xticks(rotation=25, ha="right", fontsize=8)
plt.tight_layout()
save(fig, "hybrid_backend_ratio_30k.png")

# ── Context retention: 30K vs 4K at gen=256 ──
rets = []
for m in ALL_MODELS:
    for bkey, blab, _, _, _ in BACKENDS:
        s4 = df[(df.backend == bkey) & (df.model == m) & (df.gen == FOCUS_GEN) & (df.prompt == 4096)]
        s30 = df[(df.backend == bkey) & (df.model == m) & (df.gen == FOCUS_GEN) & (df.prompt == 30720)]
        if s4.empty or s30.empty:
            continue
        rets.append((m, blab, 100 * float(s30.tok_s.iloc[0]) / float(s4.tok_s.iloc[0])))
fig, ax = plt.subplots(figsize=(11, 5))
if rets:
    labels = [f"{m}\n{b}" for m, b, _ in rets]
    vals = [v for _, _, v in rets]
    colors = [BACKEND_COLORS["llama.cpp" if b == "llama.cpp" else "ollama"] for _, b, _ in rets]
    ax.bar(range(len(vals)), vals, color=colors, edgecolor="white")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
ax.set_title(f"Tok/s retained: ctx 30720 vs 4096 (gen={FOCUS_GEN})", fontweight="bold")
ax.set_ylabel("% retained")
plt.tight_layout()
save(fig, "hybrid_retention_gen256.png")

print(f"\nDone — charts in {OUT_DIR}")
