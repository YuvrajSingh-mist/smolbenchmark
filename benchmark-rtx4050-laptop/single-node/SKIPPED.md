# Skipped / failed models — follow up later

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
