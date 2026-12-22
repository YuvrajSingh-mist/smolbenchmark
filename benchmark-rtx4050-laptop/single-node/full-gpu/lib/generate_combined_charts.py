#!/usr/bin/env python3
"""Charts for RTX 4050 laptop GPU suite (llama.cpp, Ollama, ExLlamaV3).

Run from this folder after a completed artifact tree. Writes PNGs to
artifacts/charts/ (referenced by BLOG.md).

tok/J and decode_power_W match generate_report.py: median nvidia-smi power.draw
in per-request decode windows from profile_export.jsonl.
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
ART = ROOT / "artifacts/rtx4050-gpu-20261216-0318"
OUT_DIR = ROOT / "artifacts/charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROMPT_LENGTHS = [4096, 8192, 16384, 30720]
GEN_LENGTHS = [256, 512, 1024]
CANONICAL_CTX = 30720
CANONICAL_GEN = 1024
FOCUS_GEN = 1024

PROMPT_XPOS = {p: i for i, p in enumerate(PROMPT_LENGTHS)}
PROMPT_LABELS = [f"{p // 1024}K" for p in PROMPT_LENGTHS]

MODELS_BY_FAMILY = {
    "non-reasoning": [
        "gemma4-e2b",
        "granite4.1-3b",
        "lfm2.5-2.6b",
        "lfm3-1.7b",
        "qwen3.5-2b",
        "qwen3.5-4b",
    ],
    "moe": [
        "granite4-h-tiny",
        "ling-3.0-tiny-7.9b-a1.3b",
        "smallthinker-4b-a0.6b",
        "trinity-nano",
    ],
    "ternary": [
        "ternary-bonsai-2-2b",
        "ternary-bonsai-2-4b",
        "ternary-bonsai-2-9b",
    ],
}
ALL_MODELS = [m for grp in MODELS_BY_FAMILY.values() for m in grp]

EXL3_PUBLISH = frozenset({
    "lfm3-1.7b",
    "qwen3.5-4b",
    "qwen3.5-2b",
    "trinity-nano",
})

BACKENDS = [
    ("llamacpp", "llama.cpp", "-", "o"),
    ("ollama", "Ollama", "--", "s"),
    ("exllamav3", "ExLlamaV3", ":", "^"),
]

BACKEND_DIR = {
    "llamacpp": "llamacpp",
    "ollama": "ollama",
    "exllamav3": "exllamav3",
}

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


def family_for(model):
    for fam, models in MODELS_BY_FAMILY.items():
        if model in models:
            return fam
    return "?"


def load_all_rows():
    rows = []
    for bkey, bdir in BACKEND_DIR.items():
        base = ART / bdir
        if not base.exists():
            continue
        for fam_dir in base.iterdir():
            if not fam_dir.is_dir():
                continue
            for model_dir in fam_dir.iterdir():
                if not model_dir.is_dir():
                    continue
                model = model_dir.name
                if bkey == "exllamav3" and model not in EXL3_PUBLISH:
                    continue
                for gen in GEN_LENGTHS:
                    for ctx in PROMPT_LENGTHS:
                        combo = model_dir / f"gen{gen}" / f"ctx{ctx}"
                        pj = combo / "profile_export_aiperf.json"
                        if not pj.exists():
                            continue
                        d = json.loads(pj.read_text())
                        dec_pw, tok_j, vram, osl, tps = compute_decode_power_and_tok_j(combo, d)

                        def p50(k):
                            return (d.get(k) or {}).get("p50")

                        n_req = int((d.get("request_count") or {}).get("avg") or 20)
                        tgt = gen
                        mis = 100 * (osl - tgt) / tgt if osl and tgt else None
                        rows.append(
                            dict(
                                backend=bkey,
                                family=fam_dir.name,
                                model=model,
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


print("Loading cells...")
df = load_all_rows()
print(f"  {len(df)} rows, backends={sorted(df.backend.unique())}")

df_valid = df[df.n_req >= 18].copy()
df_lc = df_valid[df_valid.backend == "llamacpp"]
df_ol = df_valid[df_valid.backend == "ollama"]
df_ex = df_valid[df_valid.backend == "exllamav3"]

# ── 1. Tok/s vs prompt (gen=1024), llama.cpp facets by family ──
for fam, models in MODELS_BY_FAMILY.items():
    n = len(models)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4 * nrows), squeeze=False)
    fig.suptitle(
        f"Output Tok/s vs prompt length (gen={FOCUS_GEN}) — llama.cpp — {fam}",
        fontweight="bold",
        fontsize=13,
    )
    for idx, model in enumerate(models):
        ax = axes[idx // ncols][idx % ncols]
        sub = df_lc[(df_lc.model == model) & (df_lc.gen == FOCUS_GEN)]
        if sub.empty:
            ax.set_visible(False)
            continue
        xs = [PROMPT_XPOS[p] for p in sub.prompt]
        ax.plot(xs, sub.tok_s, "o-", color="#1976D2", lw=2)
        ax.set_xticks(range(len(PROMPT_LENGTHS)))
        ax.set_xticklabels(PROMPT_LABELS)
        ax.set_title(model, fontsize=10, fontweight="bold")
        ax.set_xlabel("Prompt (tok)")
        ax.set_ylabel("tok/s")
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)
    plt.tight_layout()
    save(fig, f"1_tok_s_vs_prompt_gen{FOCUS_GEN}_{fam}.png")

# Combined single chart (all models llama, gen=1024) — pick top 6 by canonical tok/s for readability
canon_lc = df_lc[(df_lc.prompt == CANONICAL_CTX) & (df_lc.gen == CANONICAL_GEN)]
top6 = (
    canon_lc.sort_values("tok_s", ascending=False)
    .head(6)["model"]
    .tolist()
)
fig, ax = plt.subplots(figsize=(11, 6))
for model in top6:
    sub = df_lc[(df_lc.model == model) & (df_lc.gen == FOCUS_GEN)]
    ax.plot(
        [PROMPT_XPOS[p] for p in sub.prompt],
        sub.tok_s,
        marker="o",
        lw=2,
        label=model,
    )
ax.set_xticks(range(len(PROMPT_LENGTHS)))
ax.set_xticklabels(PROMPT_LABELS)
ax.set_title(f"Output Tok/s vs prompt (gen={FOCUS_GEN}) — llama.cpp top-6 @ canonical", fontweight="bold")
ax.set_xlabel("Prompt tokens")
ax.set_ylabel("Output tok/s")
ax.legend(fontsize=8, ncol=2)
plt.tight_layout()
save(fig, f"1_tok_s_vs_prompt_gen{FOCUS_GEN}.png")

# ── EI prefill throughput vs prompt (gen=1024, llama.cpp) ──
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle(f"Prefill tok/s vs prompt (gen={FOCUS_GEN}) — llama.cpp", fontweight="bold")
for idx, model in enumerate(ALL_MODELS[:6]):
    ax = axes.flatten()[idx]
    sub = df_lc[(df_lc.model == model) & (df_lc.gen == FOCUS_GEN)]
    ax.plot([PROMPT_XPOS[p] for p in sub.prompt], sub.prefill, "s-", color="#388E3C")
    ax.set_title(model, fontsize=9)
    ax.set_xticks(range(len(PROMPT_LENGTHS)))
    ax.set_xticklabels(PROMPT_LABELS, fontsize=8)
save(fig, f"EI_prefill_tput_vs_prompt_gen{FOCUS_GEN}.png")

# ── 11. Canonical cell: grouped bars (3 backends where present) ──
canon = df_valid[(df_valid.prompt == CANONICAL_CTX) & (df_valid.gen == CANONICAL_GEN)]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 11))
x = np.arange(len(ALL_MODELS))
w = 0.25
for i, (bkey, blab, _, _) in enumerate(BACKENDS):
    vals_ts = []
    vals_tj = []
    for m in ALL_MODELS:
        row = canon[(canon.backend == bkey) & (canon.model == m)]
        vals_ts.append(float(row.tok_s.iloc[0]) if not row.empty else np.nan)
        vals_tj.append(float(row.tok_j.iloc[0]) if not row.empty and row.tok_j.notna().any() else np.nan)
    off = (i - 1) * w
    ax1.bar(x + off, vals_ts, w, label=blab)
    ax2.bar(x + off, vals_tj, w, label=blab)
for ax in (ax1, ax2):
    ax.set_xticks(x)
    ax.set_xticklabels(ALL_MODELS, rotation=35, ha="right", fontsize=8)
    ax.legend(fontsize=8)
ax1.set_title(f"Canonical ctx={CANONICAL_CTX}, gen={CANONICAL_GEN} — output tok/s", fontweight="bold")
ax2.set_title(f"Canonical — output tok/J (decode-phase, GPU power)", fontweight="bold")
plt.tight_layout()
save(fig, f"11_canonical_cell_comparison_ctx{CANONICAL_CTX}_gen{CANONICAL_GEN}.png")

# ── 2. Tok/J vs prompt (llama.cpp, gen=1024) ──
fig, ax = plt.subplots(figsize=(11, 6))
for model in top6:
    sub = df_lc[(df_lc.model == model) & (df_lc.gen == FOCUS_GEN)]
    ax.plot([PROMPT_XPOS[p] for p in sub.prompt], sub.tok_j, "o-", lw=2, label=model)
ax.set_xticks(range(len(PROMPT_LENGTHS)))
ax.set_xticklabels(PROMPT_LABELS)
ax.set_title(f"Output Tok/J vs prompt (gen={FOCUS_GEN}) — llama.cpp", fontweight="bold")
ax.set_ylabel("tok/J")
ax.legend(fontsize=8, ncol=2)
save(fig, f"2_tok_j_vs_prompt_gen{FOCUS_GEN}.png")

# ── 3. Best tok/J bar @ canonical (llama.cpp) ──
sub = canon_lc.sort_values("tok_j", ascending=False)
fig, ax = plt.subplots(figsize=(10, 5.5))
colors = sns.color_palette("viridis", len(sub))
bars = ax.bar(range(len(sub)), sub.tok_j, color=colors, edgecolor="white")
ax.set_xticks(range(len(sub)))
ax.set_xticklabels(sub.model, rotation=30, ha="right", fontsize=8)
ax.set_title(f"Best output tok/J @ ctx={CANONICAL_CTX}, gen={CANONICAL_GEN} — llama.cpp", fontweight="bold")
for bar, v in zip(bars, sub.tok_j):
    ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
save(fig, "3_best_tok_j_bar.png")

# ── 12. Backend ratio @ canonical (llama/ollama) ──
ratios = []
for m in ALL_MODELS:
    a = canon[(canon.backend == "llamacpp") & (canon.model == m)]
    b = canon[(canon.backend == "ollama") & (canon.model == m)]
    if a.empty or b.empty:
        continue
    ratios.append((m, float(a.tok_s.iloc[0]) / float(b.tok_s.iloc[0])))
ratios.sort(key=lambda t: -t[1])
fig, ax = plt.subplots(figsize=(10, 5))
ax.axhline(1.0, color="gray", ls="--", lw=1)
ax.bar([r[0] for r in ratios], [r[1] for r in ratios], color="#5C6BC0", edgecolor="white")
ax.set_title(f"llama.cpp ÷ Ollama tok/s @ canonical cell", fontweight="bold")
ax.set_ylabel("ratio")
plt.xticks(rotation=35, ha="right", fontsize=8)
save(fig, "12_backend_ratio_canonical.png")

# ExLlama overlap (4 models)
ex_models = sorted(EXL3_PUBLISH)
fig, ax = plt.subplots(figsize=(8, 4.5))
labels = []
vals = []
for m in ex_models:
    a = canon[(canon.backend == "llamacpp") & (canon.model == m)]
    e = canon[(canon.backend == "exllamav3") & (canon.model == m)]
    if a.empty or e.empty:
        continue
    labels.append(m)
    vals.append(float(a.tok_s.iloc[0]) / float(e.tok_s.iloc[0]))
ax.bar(labels, vals, color="#00897B", edgecolor="white")
ax.axhline(1.0, color="gray", ls="--")
ax.set_title("llama.cpp ÷ ExLlamaV3 tok/s @ canonical (EXL3 publish set)", fontweight="bold")
save(fig, "12_backend_ratio_canonical_exllama.png")

# ── Latency compares @ canonical ──
def compare_metric(metric, fname, ylab):
    fig, ax = plt.subplots(figsize=(12, 5.5))
    w = 0.35
    for bi, (bkey, blab) in enumerate([("llamacpp", "llama.cpp"), ("ollama", "Ollama")]):
        vals = []
        for m in ALL_MODELS:
            row = canon[(canon.backend == bkey) & (canon.model == m)]
            vals.append(float(row[metric].iloc[0]) if not row.empty else np.nan)
        ax.bar(x + (bi - 0.5) * w, vals, w, label=blab)
    ax.set_xticks(x)
    ax.set_xticklabels(ALL_MODELS, rotation=35, ha="right", fontsize=8)
    ax.set_title(f"{ylab} @ canonical — llama.cpp vs Ollama", fontweight="bold")
    ax.set_ylabel(ylab)
    ax.legend()
    save(fig, fname)


compare_metric("ttft", "5_ttft_compare.png", "TTFT p50 (ms)")
compare_metric("itl", "8_itl_compare.png", "ITL p50 (ms)")
compare_metric("rl", "10_request_latency_compare.png", "Request latency p50 (ms)")

# ── 4. Decode GPU power @ canonical ──
fig, ax = plt.subplots(figsize=(12, 5.5))
for bi, (bkey, blab) in enumerate([("llamacpp", "llama.cpp"), ("ollama", "Ollama")]):
    vals = []
    for m in ALL_MODELS:
        row = canon[(canon.backend == bkey) & (canon.model == m)]
        vals.append(float(row.dec_pw.iloc[0]) if not row.empty else np.nan)
    ax.bar(x + (bi - 0.5) * 0.35, vals, 0.35, label=blab)
ax.set_xticks(x)
ax.set_xticklabels(ALL_MODELS, rotation=35, ha="right", fontsize=8)
ax.set_title(f"Median decode GPU power (nvidia-smi) @ canonical", fontweight="bold")
ax.set_ylabel("W")
ax.legend()
save(fig, "4_avg_power_bar.png")

# ── 7. Retention: tok/s at 30K vs 4K prompt (gen=1024, llama.cpp) ──
fig, ax = plt.subplots(figsize=(10, 5))
rets = []
for m in ALL_MODELS:
    s4 = df_lc[(df_lc.model == m) & (df_lc.gen == FOCUS_GEN) & (df_lc.prompt == 4096)]["tok_s"]
    s30 = df_lc[(df_lc.model == m) & (df_lc.gen == FOCUS_GEN) & (df_lc.prompt == CANONICAL_CTX)]["tok_s"]
    if s4.empty or s30.empty:
        continue
    rets.append((m, 100 * float(s30.iloc[0]) / float(s4.iloc[0])))
rets.sort(key=lambda t: t[1])
ax.bar([r[0] for r in rets], [r[1] for r in rets], color="#7E57C2", edgecolor="white")
ax.set_title(f"Tok/s retained: ctx 30720 vs 4096 (gen={FOCUS_GEN}) — llama.cpp", fontweight="bold")
ax.set_ylabel("% retained")
plt.xticks(rotation=35, ha="right", fontsize=8)
save(fig, "7_retention.png")

# ── OSL mismatch (llama.cpp, gen=1024) ──
fig, ax = plt.subplots(figsize=(10, 5))
for m in ALL_MODELS:
    sub = df_lc[(df_lc.model == m) & (df_lc.gen == FOCUS_GEN)]
    ax.plot([PROMPT_XPOS[p] for p in sub.prompt], sub.osl_mis_pct, marker="o", label=m)
ax.axhline(0, color="gray", lw=1)
ax.axhline(-15, color="red", ls=":", lw=1)
ax.axhline(15, color="red", ls=":", lw=1)
ax.set_xticks(range(len(PROMPT_LENGTHS)))
ax.set_xticklabels(PROMPT_LABELS)
ax.set_title(f"OSL mismatch % vs prompt (gen={FOCUS_GEN}) — llama.cpp", fontweight="bold")
ax.legend(fontsize=6, ncol=3, loc="upper left")
save(fig, f"osl_mismatch_llamacpp_gen{FOCUS_GEN}.png")

print(f"\nDone — charts in {OUT_DIR}")