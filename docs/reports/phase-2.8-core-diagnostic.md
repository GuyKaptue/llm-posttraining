# Phase 2.8 — Core diagnostic (tests + docs)

## Final pytest (recorded)

Command: `PYTHONPATH=src pytest -q`

Result: **31 passed, 5 skipped** in ~5.05s.

Command: `PYTHONPATH=src pytest -rA -q` (summary):

```
PASSED tests/test_quantise.py::test_identical_logits_full_overlap
PASSED tests/test_quantise.py::test_perturbation_reduces_overlap
SKIPPED [1] tests/test_pipeline_tiny.py:13: could not import 'trl': No module named 'trl'
SKIPPED [1] tests/test_models.py:179: load_tokenizer requires Hugging Face network access (and optional HF_TOKEN for gated presets)
SKIPPED [1] tests/test_models.py:183: load_model requires Hugging Face network access and typically GPU/accelerator (4-bit path)
SKIPPED [1] tests/test_models.py:187: save_result requires a live TRL trainer instance (not available in unit tests)
SKIPPED [1] tests/test_models.py:191: _export_gguf requires a cloned and built llama.cpp checkout (convert + quantize binaries)
31 passed, 5 skipped in 5.05s
```

## Coverage table (modules in `src/llmpt/` — public functions)

### `llmpt.data`
| Function | Tested? | Notes |
|---|---|---|
| `load_jsonl` | Yes (indirect/many) | Used widely in tests |
| `save_jsonl` | Yes | `tests/test_data.py::test_make_chat_and_save_load_jsonl` |
| `encode_prompt` | Yes (indirect) | `tests/test_models.py::test_template_kwargs_reach_the_prompt` |
| `make_chat` | Yes | `tests/test_data.py::test_make_chat_and_save_load_jsonl` |
| `build_sft` | Yes | `tests/test_data.py::test_sft_has_refusals_and_roles` |
| `build_dpo` | Yes | `tests/test_data.py::test_dpo_chosen_differs_from_rejected` |
| `split` | Yes | `tests/test_data.py::test_split_disjoint_and_deterministic` |
| `build_eval_set` | Yes | `tests/test_data.py::test_build_eval_set_and_robustness` |
| `build_robustness` | Yes | `tests/test_data.py::test_build_eval_set_and_robustness` |
| `compute_stats` | No direct test | Called inside `build_all` path; no dedicated unit test added in this phase |
| `build_all` | Yes | `tests/test_data.py::test_build_all_reproducible` |

### `llmpt.models`
| Function | Tested? | Notes |
|---|---|---|
| `get_preset` | Yes | `tests/test_models.py::test_get_preset_*`, `test_registry_has_core_presets`, override/coercion tests |
| `_auth_kwargs` | Yes | `tests/test_models.py::test_auth_kwargs_*` |
| `compute_dtype` | Yes | `tests/test_models.py::test_compute_dtype_*` (monkeypatched CUDA) |
| `load_tokenizer` | Skipped | `test_load_tokenizer_requires_network` (explicit reason) |
| `load_model` | Skipped | `test_load_model_requires_network_and_gpu` (explicit reason) |
| `render_sft` | Yes | `test_render_sft_noop_when_no_chat_template_kwargs`, `test_render_sft_maps_when_chat_template_kwargs_present`, plus `test_render_sft_dpo_only_when_kwargs` (tiny_dir) |
| `render_dpo` | Yes | `test_render_dpo_noop_when_no_chat_template_kwargs`, `test_render_dpo_maps_when_chat_template_kwargs_present`, plus `test_render_sft_dpo_only_when_kwargs` (tiny_dir) |
| `save_result` | Skipped | `test_save_result_requires_trainer` (explicit reason) |
| `_export_gguf` | Skipped | `test_export_gguf_requires_llama_cpp` (explicit reason) |

### `llmpt.evaluate`
| Function | Tested? | Notes |
|---|---|---|
| `aggregate` | Yes | `tests/test_evaluate.py` |
| `check_gate` | Yes | `tests/test_evaluate.py::test_gate_pass_and_fail` |
| `generate` | No direct unit test | — |
| `is_refusal` | Yes | `tests/test_evaluate.py::test_refusal_detection` |
| `main` | No | CLI entrypoint |
| `run_eval` | No direct unit test | — |
| `score_row` | Yes | `tests/test_evaluate.py` answerable/unanswerable |
| `strip_thinking` | Yes | `tests/test_models.py::test_strip_thinking` |

### `llmpt.quantise`
| Function | Tested? | Notes |
|---|---|---|
| `topk_overlap`, `max_logit_diff`, `parity_report` | Yes | `tests/test_quantise.py` |
| `main`, `_next_token_logits`, `_size_mb` | No direct tests | — |

### `llmpt.release`
| Function | Tested? | Notes |
|---|---|---|
| `check_release_rules` | Yes | `tests/test_models.py::test_llama_release_rules` |
| `parity_text`, `sha256` | Yes | `tests/test_models.py::test_card_and_parity_text` |
| `main` | No | — |

### `llmpt.judge`
| Function | Tested? | Notes |
|---|---|---|
| `parse_score`, `judge_one` | No direct tests | — |

### `llmpt.config`
| Function | Tested? | Notes |
|---|---|---|
| `load_config`, `cli_config`, `warmup_kwargs` | Indirect / none direct | Used indirectly in practice; no dedicated unit tests added this phase |

### `llmpt.tiny`
| Function | Tested? | Notes |
|---|---|---|
| `build_tiny` | Indirect | `tests/conftest.py`, pipeline tests when enabled |

## Untested public functions (notable) before/after Phase 2.8

**Before (from Phase 2.7 diagnostic summary):** `models` had gaps for `_auth_kwargs`, `compute_dtype`, direct render tests beyond tiny integration in some cases were incomplete relative to the full matrix; `load_tokenizer/load_model/save_result/_export_gguf` had no tests (and were not run). `data.compute_stats`, `evaluate.generate/run_eval/main`, `judge.*`, `config.cli_config/warmup_kwargs`, `release.main`, `quantise.main` largely untested.

**After Phase 2.8:** Added direct unit tests for `models.get_preset`, `_auth_kwargs`, `compute_dtype`, `render_sft`, `render_dpo` (plus kept tiny-dir integration checks). Added explicit `pytest.skip` (with reasons) for `load_tokenizer`, `load_model`, `save_result`, `_export_gguf`. `data.compute_stats` still has **no direct unit test** (only exercised indirectly via `build_all` stats output in `test_build_all_reproducible`). Other listed gaps remain unless covered elsewhere.

## Refusal matrix (manual check)
Command: `PYTHONPATH=src python -c "from llmpt import data, evaluate; assert all(evaluate.REFUSAL_RE.search(r) for r in data.REFUSALS); print(len(data.REFUSALS),'ok')"`
Observed: **26 ok** (aligned with Phase 2.6).

## DPO count
`len(FACTS)=24`, `len(UNANSWERABLE_QUESTIONS)=61` in current `src/llmpt/data.py` → expected **85**. `test_dpo_chosen_differs_from_rejected` asserts derived length; observed behavior matches (85 pairs in that test context).

## Notebook hashes vs Phase 2.6 baseline
Unchanged from Phase 2.6 recorded hashes (not re-hashed in this step except via prior runs): `01_data.ipynb` c109…, `02_sft_dpo.ipynb` 42b6…, `03_evaluation.ipynb` 9b53…, `04_quantisation.ipynb` 31d5…, `05_release.ipynb` 8ebb…. No notebook generator changes in this phase.

## Files changed in Phase 2.8
- `tests/test_models.py` (expanded: registry/core preset checks, get_preset/auth/dtype/render unit tests, explicit skips for network/GPU/trainer/llama.cpp)
- `README.md` (rewritten)
- `src/llmpt/README.md` (new)
- `tests/README.md` (new)
- `docs/reports/phase-2.8-core-diagnostic.md` (this file)

No changes to `src/llmpt/data.py`, `src/llmpt/models.py`, `src/llmpt/evaluate.py`, or `notebooks/gen_notebooks.py`.
