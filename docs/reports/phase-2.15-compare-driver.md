# Phase 2.15 — Model comparison driver

## Preconditions (recorded)

- `PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"` → `50 passed in 5.05s` (0 skipped).
- `from llmpt.evaluate import injection_refusal_rate, paraphrase_consistency` imports OK (verified).
- `src/llmpt/compare.py` did not exist before this phase (created here).

## Files added

- `src/llmpt/compare.py`: `measure_latency(...)`, `compare(...)`, `render_markdown(...)`, `main()`. Imports `load_jsonl/generate/injection_refusal_rate/paraphrase_consistency/run_eval/aggregate/check_gate` from `evaluate`, `get_preset/load_model/load_tokenizer/compute_dtype` from `models`. No torch/transformers/trl/peft imports at module scope.
- `configs/qwen25_0_5b/compare.yaml`: preset `qwen25_0_5b`, eval/robustness paths under `outputs/qwen25_0_5b/data/`, checkpoints `base=sft=dpo` as written (see notes), `max_new_tokens=128`, `n_warmup=3`, `output_dir=outputs/qwen25_0_5b/compare`.
- `tests/test_compare.py`: unit tests for latency shape, compare with monkeypatched deps, markdown render (incl. empty).

## Files changed

- `Makefile`: added `.PHONY` entries `compare stats chain-cpu chain`; added `compare` (GPU, runs `llmpt.compare`), `stats` (prints `$(DATA_DIR)/stats.json` or hint), `chain-cpu` (`data test-unit notebooks`), `chain` (`data sft merge-sft dpo merge-dpo eval quantise compare release`); kept `pipeline`.
- `notebooks/gen_notebooks.py`: NB03 added “Compare checkpoints (if available)” cell loading `outputs/<preset>/compare/comparison.json`; NB04 added “Latency plot from compare (if available)” cell. Notebooks regenerated.
- `README.md`: added “Compare checkpoints” section (`make compare PRESET=qwen25_0_5b`) and noted table columns.

## Function signatures (key)

- `llmpt.compare.measure_latency(model, tok, questions, max_new_tokens=128, template_kwargs=None, n_warmup=3) -> dict`
- `llmpt.compare.compare(checkpoints, eval_file, robustness_files, preset, gate, max_new_tokens=128, n_warmup=3) -> dict`
- `llmpt.compare.render_markdown(result) -> str`

## Test names

`tests/test_compare.py`: `test_measure_latency_shape`, `test_compare_two_checkpoints`, `test_render_markdown_fixture`, `test_render_markdown_empty`.

## `make -n` expansions

`make -n compare PRESET=qwen25_0_5b`:
```
python -c "import sys; import torch; sys.exit(0 if torch.cuda.is_available() else 1)" || (echo "GPU not available; use 'make smoke' for CPU-only checks." && exit 1)
python -m llmpt.compare --config configs/qwen25_0_5b/compare.yaml
```

`make -n chain PRESET=qwen25_0_5b` (tail):
```
python -m llmpt.evaluate --config configs/qwen25_0_5b/eval.yaml
python -m llmpt.quantise --config configs/qwen25_0_5b/quantise.yaml
python -m llmpt.compare --config configs/qwen25_0_5b/compare.yaml
python -m llmpt.release --config configs/qwen25_0_5b/release.yaml
echo "chain complete for qwen25_0_5b -> outputs/qwen25_0_5b"
```

## Notebook hashes (sha256)

- `notebooks/03_evaluation.ipynb`: before `630385a020f59235c5e51c1a2129d397f195eaf30ca6ab1350d3e6e9a7e68ed8` → after `3dc9b58b420bd6ffb6d7f76d88c0a60dbfe9ebdf2813e0ece0aa3ee31d87f143`
- `notebooks/04_quantisation.ipynb`: before `31d5d5d58c442c578107d3a51ac8f2c291420ac8543b8799d2379cddec725b3e` → after `abdf3f3a65b542e9f96370e0bebd70bad8b60d13382bf6f544a8b391a194bc07`

## Final pytest summary

`PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"` → `50 passed in 5.05s`.

## Explicit statements

- **compare.yaml mirrors eval.yaml gate values; kept in sync by hand.** This phase writes `configs/qwen25_0_5b/compare.yaml` with the same thresholds as `configs/qwen25_0_5b/eval.yaml` (`min_answerable_accuracy 0.6`, `min_refusal_rate 0.5`, `max_hallucination_rate 0.3`). If either file changes, update both.
- **compare loads every checkpoint with `prefer_bf16=True` (via `load_model(..., prefer_bf16=True)`) and records `dtype = str(compute_dtype(True))` per row.** On CPU this is `float32`; on CUDA it prefers bf16 when supported else fp16. Missing `HF_TOKEN` for gated presets raises with checkpoint name/path context. OOM during load is surfaced as a `RuntimeError` naming the checkpoint/path (and `compare.py` frees models between checkpoints with `del` + `torch.cuda.empty_cache()` when available); if VRAM is insufficient, a fallback is to run separate `run_eval` calls and assemble JSON manually (not automated here).
- **Latency is machine-specific.** `measure_latency` times greedy generation (after warmups) on eval questions; `tokens_per_sec` is set to `0.0` in this implementation (no token counts from `generate`) and `latency_ms_p50/p95` are from timed runs on that machine only.
- **Preset/checkpoint caveats (from model code):** `compare.yaml` for `qwen4_35b_a3b` intentionally absent (experimental; checkpoints/workflow not treated as comparable in this dense flow). `qwen25_7b` intentionally absent (QLoRA-style in practice; no dense SFT/DPO merged checkpoints in this flow). `llama32_1b` intentionally absent (gated; requires `HF_TOKEN` in `.env`, run single-model eval path first if you enable it). For `qwen25_0_5b` the repo flow expects merged SFT/DPO checkpoints under `outputs/qwen25_0_5b/sft/merged` and `.../dpo/merged`; the default `compare.yaml` lists the hub base ID as `base` and those merged paths for `sft`/`dpo` (adjust if your layout differs).

## Notes

- `compare.py` does not call `save_result`/`_export_gguf`; those remain in training/packaging stages. EQ/robustness fields in `comparison.json` use whatever keys `injection_refusal_rate`/`paraphrase_consistency` return (e.g. `refusal_rate`, `consistency_rate`). Leticia
