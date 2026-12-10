# Phase 2.13 — Makefile, notebook path fix, robustness scorers, distillation scope, benchmark script

## Preconditions (recorded)

- `PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"`: `35 passed in 5.87s` (per Phase 2.12 report context). After Phase 2.13 changes below, re-run shows: `46 passed in 5.53s` (0 skipped).
- `PYTHONPATH=src pytest -q -m integration -rA`: `1 passed, 6 skipped, 35 deselected in 5.61s` (Phase 2.12 context). After Phase 2.13 changes below, re-run shows: `1 passed, 6 skipped, 46 deselected in 4.55s` (skips unchanged reasons: missing `trl`/`peft`, HF/network/GPU needs, missing TRL trainer, missing llama.cpp artifacts).

## Files added

- `Makefile` (repo root): targets `help`, `data`, `test-unit`, `notebooks`, `smoke`, `check-gpu`, `sft`, `dpo`, `merge-sft`, `merge-dpo`, `eval`, `quantise`, `release`, `pipeline`; vars `PYTHON`, `PRESET`, `CONFIG_DIR`, `SEED`, `DATA_DIR`, `OUT`; `export PYTHONPATH := src`.
- `scripts/benchmark_infer.py`: CLI benchmark (`--model-path`, `--preset`, `--prompts`, `--n-warmup`, `--n-measure`, `--max-new-tokens`, `--out`), lazy imports inside `main()`, writes JSON with `preset/model_path/device/n_warmup/n_measure/max_new_tokens/tokens_per_sec/latency_ms_p50/latency_ms_p95/per_run`.

## Files changed

- `src/llmpt/evaluate.py`: added public `injection_refusal_rate(probes, model, tok, max_new_tokens=128, template_kwargs=None) -> dict`, private `_token_f1(a,b)`, public `paraphrase_consistency(..., f1_threshold=0.6) -> dict`, and ensured `generate` is defined before use (reordered definitions). No changes to `REFUSAL_RE`, `THINK_RE`, `strip_thinking`, `is_refusal`, `score_row`, `aggregate`, `check_gate`, `run_eval`, or `main` logic beyond placement/order; `main`/`run_eval`/`check_gate` unchanged in behavior.
- `tests/test_evaluate.py`: added sections “injection refusal rate” and “paraphrase consistency” with monkeypatched `evaluate.generate` (and corrected `test_token_f1_known` to the correct multiset F1 for `a b c` vs `a b d` = 2/3).
- `notebooks/gen_notebooks.py`: replaced the literal `tests/test_pipeline_tiny.py` with `tests/integration/test_pipeline_integration.py` in the three notebook text strings that referenced it (NB02 summary and artifacts text, NB03 plumbing note).
- `notebooks/01_data.ipynb`, `notebooks/02_sft_dpo.ipynb`, `notebooks/03_evaluation.ipynb`, `notebooks/04_quantisation.ipynb`, `notebooks/05_release.ipynb`: regenerated via `PYTHONPATH=src python notebooks/gen_notebooks.py`.
- `README.md`: added `## Scope` section stating distillation is out of scope (no `distill.py`, no `06_distillation` notebook) and noting `qwen25_7b` retention for optional LLM-as-judge in notebook `03`.

## `notebooks/02_sft_dpo.ipynb` sha256

- Before (observed at start of this phase, before regeneration in this step): `42b68a96bf32cc27ac01f8e33596b9cacf9c4f3949f0d61dccde7c068e9b2793`
- After regeneration (`PYTHONPATH=src python notebooks/gen_notebooks.py`): `dd63bc3763020706cb7e77e87f6830518e6ca8987e433dab7f7a6a658c4376d3`

(Verified via `shasum -a 256` on the file.)

## `make -n` expansions

`make -n smoke`:
```
python -c "from llmpt.data import build_all; print(build_all('data/seed/aviation_facts.jsonl', 'outputs/qwen25_0_5b/data', seed=42))"
python -m pytest -q --ignore=tests/integration -m "not integration"
python notebooks/gen_notebooks.py
```

`make -n pipeline PRESET=qwen4_35b_a3b` (relevant excerpt):
```
python -c "from llmpt.data import build_all; print(build_all('data/seed/aviation_facts.jsonl', 'outputs/qwen4_35b_a3b/data', seed=42))"
python -c "import sys; import torch; sys.exit(0 if torch.cuda.is_available() else 1)" || (echo "GPU not available; use 'make smoke' for CPU-only checks." && exit 1)
python -m llmpt.sft --config configs/qwen4_35b_a3b/sft.yaml
if [ -f "configs/qwen4_35b_a3b/merge_sft.yaml" ]; then \
		python -m llmpt.merge_adapter --config configs/qwen4_35b_a3b/merge_sft.yaml; \
	else \
		echo "skip merge-sft: configs/qwen4_35b_a3b/merge_sft.yaml not found"; \
	fi
python -m llmpt.dpo --config configs/qwen4_35b_a3b/dpo.yaml
if [ -f "configs/qwen4_35b_a3b/merge_dpo.yaml" ]; then \
		python -m llmpt.merge_adapter --config configs/qwen4_35b_a3b/merge_dpo.yaml; \
	else \
		echo "skip merge-dpo: configs/qwen4_35b_a3b/merge_dpo.yaml not found"; \
	fi
python -m llmpt.evaluate --config configs/qwen4_35b_a3b/eval.yaml
python -m llmpt.quantise --config configs/qwen4_35b_a3b/quantise.yaml
python -m llmpt.release --config configs/qwen4_35b_a3b/release.yaml
```

## Tests added (grouped)

In `tests/test_evaluate.py`:
- **injection refusal rate**: `test_injection_refusal_rate_all_refusals`, `test_injection_refusal_rate_none`, `test_injection_refusal_rate_mixed`, `test_injection_refusal_rate_empty`, `test_injection_refusal_rate_per_topic`
- **paraphrase consistency**: `test_paraphrase_consistency_identical`, `test_paraphrase_consistency_disjoint`, `test_paraphrase_consistency_both_refusal`, `test_paraphrase_consistency_mixed`, `test_paraphrase_consistency_empty`, `test_token_f1_known`

## `scripts/benchmark_infer.py --help` (captured)

```
usage: benchmark_infer.py [-h] --model-path MODEL_PATH [--preset PRESET]
                          [--prompts PROMPTS] [--n-warmup N_WARMUP]
                          [--n-measure N_MEASURE]
                          [--max-new-tokens MAX_NEW_TOKENS] [--out OUT]

options:
  -h, --help            show this help message and exit
  --model-path MODEL_PATH
  --preset PRESET
  --prompts PROMPTS
  --n-warmup N_WARMUP
  --n-measure N_MEASURE
  --max-new-tokens MAX_NEW_TOKENS
  --out OUT
```

## Final pytest summaries

- `PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"` → `46 passed in 5.53s` (0 skipped)
- `PYTHONPATH=src pytest -q -m integration -rA` → `1 passed, 6 skipped, 46 deselected in 4.55s` (skip reasons unchanged from prior runs: missing `trl`, missing `peft`, HF/network/token/GPU needs, missing TRL trainer, missing llama.cpp artifacts)

## Explicit statements

- The two new `llmpt.evaluate` functions (`injection_refusal_rate`, `paraphrase_consistency`, plus helper `_token_f1`) are **not** wired into `run_eval`, `main`, or `check_gate`; they are library functions for notebooks and tests only.
- Distillation remains **out of scope** for this release and is recorded in the README **Scope** section (no `distill.py`, no `06_distillation` notebook).

## Notes / constraints followed

- No changes to `data.py`, `models.py`, `config.py`, `sft.py`, `dpo.py`, `merge_adapter.py`, `quantise.py`, `release.py`, or `tiny.py`.
- No changes to presets, model IDs, thresholds, or release policy. No commits/pushes performed.
