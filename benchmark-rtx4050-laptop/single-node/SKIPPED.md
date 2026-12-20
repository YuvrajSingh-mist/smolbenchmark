# Skipped / failed models — follow up later

## lfm2.5-2.6b (suite=gpu, family=non-reasoning, backend=exllamav3)

- **Run:** `artifacts/rtx4050-gpu-20261216-0318` (experimental cells may still exist on disk)
- **Harness:** **not** in `EXL3_SOURCES` — official ExLlama sweep is **stock exllamav3 1.7.4** only (plus tokenizers pin)
- **Pack:** `0xzknw/LFM2.5-2.6B-EXL3-4bpw` — trellis tensors tagged **`U16`**; stock exllamav3 1.7.4 loader does not support this dtype (see upstream / pack author)
- **Publish policy:** **do not** ingest experimental cells from this run to the leaderboard or HF — harness does not ship loader hacks
- **Re-enable when:** turboderp-org/exllamav3 or 0xzknw ship a stock-loadable pack

## ling-3.0-tiny-7.9b-a1.3b (suite=gpu, family=moe, backend=exllamav3)

- **Run:** `artifacts/rtx4050-gpu-20261216-0318`
- **Result:** **0/12** ExLlama cells (Ollama + llama.cpp complete for this model)
- **Pack:** `0xzknw/Ling-3.0-tiny-EXL3-4bpw` → `BailingMoeV3ForCausalLM`
- **Load:** community packs need loader fixes Tabby does not ship; Tabby may start only after manual wheel edits (not supported here)
- **Fail:** inference / smoke — `RuntimeError: reconstruct slice exceeds packed tensor bounds` in `reconstruct_hgemm` (`exl3.py` → `reconstruct.cu`)
- **Upstream:** **No newer fix** — compared **v1.7.4** vs **`master`** (Dec 2026): `reconstruct.cu`, `gated_delta_net.py`, `bailing_hybrid.py`, `exl3.py` **unchanged**; latest release still **v1.7.4**; no matching GitHub issues for this pack error. Merged [exllamav3#419](https://github.com/turboderp-org/exllamav3/pull/419) covers Ling **Flash** arch, not this EXL3 quant path.
- **Harness:** Ling removed from `EXL3_SOURCES` (ExLlama row N/A on leaderboard until a compatible pack/wheel exists)
- **Evidence:** `exllamav3/moe/ling-3.0-tiny-7.9b-a1.3b/ling-3.0-tiny-7.9b-a1.3b_server.log`

## ling-3.0-tiny-7.9b-a1.3b (suite=gpu, family=moe, backend=llamacpp)

- **Run:** `artifacts/rtx4050-gpu-20261216-0318`
- **Result:** **12/12** llama.cpp cells in the final tree (tokenizer issue was resolved for this rerun)
- **Gap:** Ollama missing **1** cell — `gen1024/ctx30720` (155/156 Ollama total)

### Same issue elsewhere (research)

This is a known **transformers / huggingface_hub strict-dataclass** problem: `config.json` stores `"kda_lower_bound": -5` (JSON int) while the built-in `bailing_hybrid` config annotates the field as `float`.

- [unsloth#13948](https://github.com/unslothai/unsloth/issues/13948) — Ling-3-tiny export hits the exact same error
- [unsloth#14136](https://github.com/unslothai/unsloth/pull/14136) (merged) — documents the cause (transformers 5.20+ built-in class + strict validation) and fixes Unsloth’s path by pointing converters at the cached snapshot / coercing types
- Broader class of bugs: [transformers#44877](https://github.com/huggingface/transformers/issues/44877), [transformers#45007](https://github.com/huggingface/transformers/pull/45007) (bulk float annotations), [sglang#52704](https://github.com/sgl-project/sglang/pull/52704) (int→float coerce on `StrictDataclassFieldValidationError`)

### Likely fixes for our harness (TODO)

1. **Local patch:** edit cached `config.json` → `"kda_lower_bound": -5.0` (or coerce in aiperf’s tokenizer load)
2. **Upgrade / pin** transformers to a release that accepts int for float fields (or use `trust_remote_code=True` with the repo’s own config if aiperf allows)
3. **Bypass HF tokenizer for synthetic aiperf** if the harness can feed token counts without AutoTokenizer for this model
4. Re-run: `bash benchmark.sh --backend llamacpp --suite gpu --only ling --resume <artifact-dir> --skip-build`

## rtx4050-hybrid-20261218-0609 — failed cells (27 confirmed + 1 in progress)

- **Run:** `artifacts/rtx4050-hybrid-20261218-0609` (`--suite hybrid --skip-build`; 144 cells = 2 backends × 6 models × 12 combos)
- **Common cause:** all cells below are **aiperf request timeouts** — 20/20 requests fail with `TimeoutError` after the `--request-timeout-seconds 180` limit (`--concurrency 1`), so each failed cell burns ~60 min (`20 × 180s ≈ 3620s`). Not context-window overflow; ctx 30720 + max gen fits in 32768.
- **Retry:** raise `REQUEST_TIMEOUT` (`benchmark.sh` line 74) and re-run with `--resume <artifact-dir> --skip-build`.

| Backend / cell | Why (one line) |
|---|---|
| `llamacpp/moe/gpt-oss-20b/gen1024/ctx30720` | Timeout — 20/20 reqs >180s (gen1024 decode too slow, partial offload) |
| `llamacpp/moe/ling-mini-2.0/gen1024/ctx30720` | Timeout — 20/20 reqs >180s (gen1024 decode too slow, partial offload) |
| `llamacpp/moe/mellum2.1-12b-a2.5b/gen1024/ctx30720` | Timeout — 20/20 reqs >180s (gen1024 decode too slow, partial offload) |
| `llamacpp/non-reasoning/gemma-4-12b-it/gen1024/ctx8192` | Timeout — 20/20 reqs >180s (gen1024 decode too slow) |
| `llamacpp/non-reasoning/gemma-4-12b-it/gen1024/ctx16384` | Timeout — 20/20 reqs >180s (gen1024 decode too slow) |
| `llamacpp/non-reasoning/gemma-4-12b-it/gen1024/ctx30720` | Timeout — 20/20 reqs >180s (gen1024 decode too slow, long ctx) |
| `llamacpp/non-reasoning/gemma-4-12b-it/gen512/ctx30720` | Timeout — 20/20 reqs >180s (30k prefill + gen512 too slow) |
| `llamacpp/non-reasoning/ministral-3-14b-instruct-2512/gen256/ctx30720` | Timeout — 20/20 reqs >180s (30k prefill too slow) |
| `llamacpp/non-reasoning/ministral-3-14b-instruct-2512/gen512/ctx16384` | Timeout — 20/20 reqs >180s (16k prefill + gen512 too slow) |
| `llamacpp/non-reasoning/ministral-3-14b-instruct-2512/gen512/ctx30720` | Timeout — 20/20 reqs >180s (30k prefill + gen512 too slow) |
| `llamacpp/non-reasoning/ministral-3-14b-instruct-2512/gen1024/ctx4096` | Timeout — 20/20 reqs >180s (gen1024 decode too slow) |
| `llamacpp/non-reasoning/ministral-3-14b-instruct-2512/gen1024/ctx8192` | Timeout — 20/20 reqs >180s (gen1024 decode too slow) |
| `llamacpp/non-reasoning/ministral-3-14b-instruct-2512/gen1024/ctx16384` | Timeout — 20/20 reqs >180s (gen1024 decode too slow) |
| `llamacpp/non-reasoning/ministral-3-14b-instruct-2512/gen1024/ctx30720` | Timeout — 20/20 reqs >180s (gen1024 decode too slow, long ctx) |
| `ollama/non-reasoning/gemma-4-12b-it/gen512/ctx30720` | Timeout — 20/20 reqs >180s (30k prefill + gen512 too slow) |
| `ollama/non-reasoning/gemma-4-12b-it/gen1024/ctx16384` | Timeout — 20/20 reqs >180s (gen1024 decode too slow) |
| `ollama/non-reasoning/gemma-4-12b-it/gen1024/ctx30720` | Timeout — 20/20 reqs >180s (gen1024 decode too slow, long ctx) |
| `ollama/non-reasoning/ministral-3-14b-instruct-2512/gen256/ctx8192` | Timeout — 20/20 reqs >180s (slow prefill/decode, partial offload) |
| `ollama/non-reasoning/ministral-3-14b-instruct-2512/gen256/ctx16384` | Timeout — 20/20 reqs >180s (16k prefill too slow) |
| `ollama/non-reasoning/ministral-3-14b-instruct-2512/gen256/ctx30720` | Timeout — 20/20 reqs >180s (30k prefill too slow) |
| `ollama/non-reasoning/ministral-3-14b-instruct-2512/gen512/ctx8192` | Timeout — 20/20 reqs >180s (slow prefill/decode, partial offload) |
| `ollama/non-reasoning/ministral-3-14b-instruct-2512/gen512/ctx16384` | Timeout — 20/20 reqs >180s (16k prefill + gen512 too slow) |
| `ollama/non-reasoning/ministral-3-14b-instruct-2512/gen512/ctx30720` | Timeout — 20/20 reqs >180s (30k prefill + gen512 too slow) |
| `ollama/non-reasoning/ministral-3-14b-instruct-2512/gen1024/ctx4096` | Timeout — 20/20 reqs >180s (gen1024 decode too slow) |
| `ollama/non-reasoning/ministral-3-14b-instruct-2512/gen1024/ctx8192` | Timeout — 20/20 reqs >180s (gen1024 decode too slow) |
| `ollama/non-reasoning/ministral-3-14b-instruct-2512/gen1024/ctx16384` | Timeout — 20/20 reqs >180s (gen1024 decode too slow) |
| `ollama/non-reasoning/ministral-3-14b-instruct-2512/gen1024/ctx30720` | Timeout — 20/20 reqs >180s (gen1024 decode too slow, long ctx) |
| `ollama/moe/ling-mini-2.0/gen1024/ctx30720` | **In progress** — 14/20 reqs already `TimeoutError`; expected to fail at ~04:00 IST |
