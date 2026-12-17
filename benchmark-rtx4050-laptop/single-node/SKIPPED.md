# Skipped / failed models — follow up later

## lfm2.5-2.6b (suite=gpu, family=non-reasoning, backend=exllamav3)

- **Run:** `artifacts/rtx4050-gpu-20261216-0318` (experimental cells may still exist on disk)
- **Harness:** **not** in `EXL3_SOURCES` — official ExLlama sweep is **stock exllamav3 1.7.4** only (plus tokenizers pin)
- **Pack:** `0xzknw/LFM2.5-2.6B-EXL3-4bpw` — trellis tensors tagged **`U16`**; wheel has no `convert_dtype` for `U16` without `patch_tabby_exllamav3.py` **P1** (bit-reinterpret to `int16`)
- **Publish policy:** **do not** ingest these cells to the leaderboard or HF “official” ExLlama dataset — upstream has not validated the loader path; tok/s is not certified fair vs other backends
- **Re-enable when:** turboderp-org/exllamav3 ships official U16/trellis support **or** 0xzknw re-exports trellis as `I16`
- **Optional local rerun:** map pack under `$EXL3_DIR`, set `EXLLAMAV3_TABBY_PATCHES=1`, run `patch_tabby_exllamav3.py`, then `--only lfm2.5-2.6b`

## ling-3.0-tiny-7.9b-a1.3b (suite=gpu, family=moe, backend=exllamav3)

- **Run:** `artifacts/rtx4050-gpu-20261216-0318`
- **Result:** **0/12** ExLlama cells (Ollama + llama.cpp complete for this model)
- **Pack:** `0xzknw/Ling-3.0-tiny-EXL3-4bpw` → `BailingMoeV3ForCausalLM`
- **Load:** `patch_tabby_exllamav3.py` (P2 `alt_key` list) required; Tabby can start
- **Fail:** inference / smoke — `RuntimeError: reconstruct slice exceeds packed tensor bounds` in `reconstruct_hgemm` (`exl3.py` → `reconstruct.cu`)
- **Upstream:** **No newer fix** — compared **v1.7.4** vs **`master`** (Dec 2026): `reconstruct.cu`, `gated_delta_net.py`, `bailing_hybrid.py`, `exl3.py` **unchanged**; latest release still **v1.7.4**; no matching GitHub issues for this pack error. Merged [exllamav3#419](https://github.com/turboderp-org/exllamav3/pull/419) covers Ling **Flash** arch, not this EXL3 quant path.
- **Harness:** Ling removed from `EXL3_SOURCES` (ExLlama row N/A on leaderboard until a compatible pack/wheel exists)
- **Evidence:** `exllamav3/moe/ling-3.0-tiny-7.9b-a1.3b/ling-3.0-tiny-7.9b-a1.3b_server.log`

## ling-3.0-tiny-7.9b-a1.3b (suite=gpu, family=moe, backend=llamacpp)

- **Run:** `artifacts/rtx4050-gpu-20261216-0318`
- **Result:** 0/12 cells — no `profile_export_aiperf.json`
- **GGUF:** present and loads in `llama-server` (`Ling-3.0-tiny-Q4_K_M.gguf`)
- **Cause:** aiperf dataset configure fails loading HF tokenizer / config for `inclusionAI/Ling-3.0-tiny`:
  `StrictDataclassFieldValidationError: Field 'kda_lower_bound' expected float, got int (value: -5)`
- **Not:** missing weights / CUDA OOM (server came up; GPU sat idle during failed configures)
- **Evidence:** `llamacpp/moe/ling-3.0-tiny-7.9b-a1.3b/*/logs/aiperf.log`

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
