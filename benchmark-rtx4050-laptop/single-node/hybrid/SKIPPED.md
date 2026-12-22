# Skipped / failed hybrid cells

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
