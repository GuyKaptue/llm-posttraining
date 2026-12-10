# Phase 2.7 — Core diagnostic (Step 1)

## 1.1 Full pytest (PYTHONPATH=src pytest -q -rA)

Command: `cd /Users/guykaptue/Downloads/llm-posttraining && PYTHONPATH=src pytest -q -rA`

Result (observed):
```
........F.........                                                       [100%]
=================================== FAILURES ===================================
_______________________ test_registry_has_three_presets ________________________

    def test_registry_has_three_presets():
>       assert set(PRESETS) == {"qwen25_0_5b", "llama32_1b", "qwen4_35b_a3b"}
E       AssertionError: assert {'llama32_1b'...35b_a3b', ...} == {'llama32_1b'...wen4_35b_a3b'}
E         
E         Extra items in the left set:
E         'phi35_mini'
E         'qwen25_1_5b'
E         'smollm2_135m'
E         'qwen25_7b'
E         Use -v to get more diff

tests/test_models.py:9: AssertionError
==================================== PASSES ====================================
PASSED tests/test_data.py::test_sft_has_refusals_and_roles
PASSED tests/test_data.py::test_dpo_chosen_differs_from_rejected
PASSED tests/test_data.py::test_split_disjoint_and_deterministic
PASSED tests/test_data.py::test_build_all_reproducible
PASSED tests/test_evaluate.py::test_refusal_detection
PASSED tests/test_evaluate.py::test_answerable_scoring
PASSED tests/test_evaluate.py::test_unanswerable_scoring
PASSED tests/test_evaluate.py::test_gate_pass_and_fail
PASSED tests/test_models.py::test_unknown_preset_and_overrides
PASSED tests/test_models.py::test_qwen4_preset_is_adapter_qlora
PASSED tests/test_models.py::test_llama_release_rules
PASSED tests/test_models.py::test_strip_thinking
PASSED tests/test_models.py::test_card_and_parity_text
PASSED tests/test_models.py::test_template_kwargs_reach_the_prompt
PASSED tests/test_models.py::test_render_sft_dpo_only_when_kwargs
PASSED tests/test_quantise.py::test_identical_logits_full_overlap
PASSED tests/test_quantise.py::test_perturbation_reduces_overlap
=========================== short test summary info ============================
SKIPPED [1] tests/test_pipeline_tiny.py:13: could not import 'trl': No module named 'trl'
FAILED tests/test_models.py::test_registry_has_three_presets - AssertionError...
1 failed, 17 passed, 1 skipped in 4.99s
```

**Skip reason (1):** `tests/test_pipeline_tiny.py:13: could not import 'trl': No module named 'trl'` (integration test skipped when `trl` not importable).

## 1.2 Coverage table (public functions per module)

Notes:
- “Public function” = module-level `def ...` in `src/llmpt/*.py` listed by introspection (excludes methods/classes except where shown). “Tested (yes/no)” is based on `tests/` grep + known test files.
- Tests are in `tests/test_*.py` unless noted.

### `llmpt.data`
| Function (signature) | Tested? | Test evidence |
|---|---|---|
| `_hard_negative(fact, by_topic, rng)` | No (private) | — |
| `_pair(question, chosen, rejected, system_prompt=None)` | No (private) | — |
| `build_all(seed_path, out_dir, seed=42, eval_seed=1234, system_prompt=None, eval_n_answerable=60)` | Yes | `tests/test_data.py::test_build_all_reproducible`, indirect in others |
| `build_dpo(facts, rng, system_prompt=None)` | Yes | `tests/test_data.py::test_dpo_chosen_differs_from_rejected` |
| `build_eval_set(facts, n_answerable=60, seed=1234, system_prompt=None, include_unanswerable=True)` | No | No direct test found |
| `build_robustness(seed_facts, rng, system_prompt=None)` | No | No direct test found |
| `build_sft(facts, rng, n_variants=3, refusal_ratio=0.25, system_prompt=None)` | Yes | `tests/test_data.py::test_sft_has_refusals_and_roles` |
| `compute_stats(sft, dpo, eval_set, robustness)` | No | No direct test found |
| `encode_prompt(tok, question, template_kwargs=None, system_prompt=None)` | Yes (indirect) | Used in `tests/test_models.py::test_template_kwargs_reach_the_prompt` (via tokenizer) |
| `load_jsonl(path)` | Yes (indirect) | Used across `tests/test_data.py`, `tests/test_evaluate.py` |
| `make_chat(question, answer, system_prompt=None)` | No | No direct test found |
| `save_jsonl(rows, path)` | No | No direct test found (covered indirectly by `build_all` writing files) |
| `split(rows, val_frac=0.1, seed=42)` | Yes | `tests/test_data.py::test_split_disjoint_and_deterministic` |

### `llmpt.models`
| Function (signature) | Tested? | Test evidence |
|---|---|---|
| `_auth_kwargs(preset)` | No | No direct test found |
| `_export_gguf(merged_dir, out_dir, gguf_quant='q4_k_m', llama_cpp_dir='llama.cpp')` | No | No direct test found |
| `compute_dtype(prefer_bf16=False)` | No (direct) | Behavior implied indirectly; no direct unit test found |
| `get_preset(cfg)` | Yes | `tests/test_models.py::test_registry_has_three_presets` (currently failing vs expanded presets), `test_unknown_preset_and_overrides`, `test_qwen4_preset_is_adapter_qlora`, `test_llama_release_rules` |
| `load_model(...)` | No | No direct unit test (integration only) |
| `load_tokenizer(...)` | No (direct) | Used indirectly via other flows/tests that build tiny tokenizer in fixtures? `test_models.py` uses `AutoTokenizer.from_pretrained(tiny_dir)` directly in one test, not `load_tokenizer` helper directly except maybe not shown; grep shows no `load_tokenizer(` call asserted in tests except through behavior? (check: `test_template_kwargs_reach_the_prompt` calls `encode_prompt` with tok from `AutoTokenizer.from_pretrained`; does not call `load_tokenizer`). **No direct test of `load_tokenizer`.** |
| `render_dpo(ds, tok, preset)` | Yes | `tests/test_models.py::test_render_sft_dpo_only_when_kwargs` |
| `render_sft(ds, tok, preset)` | Yes | `tests/test_models.py::test_render_sft_dpo_only_when_kwargs` |
| `save_result(...)` | No | No direct unit test |

### `llmpt.evaluate`
| Function (signature) | Tested? | Test evidence |
|---|---|---|
| `aggregate(scores)` | Yes | `tests/test_evaluate.py` (multiple tests) |
| `check_gate(metrics, gate)` | Yes | `tests/test_evaluate.py::test_gate_pass_and_fail` |
| `generate(...)` | No | No direct unit test |
| `is_refusal(text)` | Yes | `tests/test_evaluate.py::test_refusal_detection` |
| `main()` | No | CLI entrypoint, not unit tested |
| `run_eval(...)` | No | No direct unit test |
| `score_row(row, response)` | Yes | `tests/test_evaluate.py::test_answerable_scoring`, `test_unanswerable_scoring`, used in gate test |
| `strip_thinking(text)` | Yes | `tests/test_models.py::test_strip_thinking` |

### `llmpt.quantise`
| Function (signature) | Tested? | Test evidence |
|---|---|---|
| `_next_token_logits(...)` | No (private) | — |
| `_size_mb(model)` | No (private) | — |
| `main()` | No | — |
| `max_logit_diff(a,b)` | Yes | `tests/test_quantise.py` |
| `parity_report(...)` | Yes | `tests/test_quantise.py` |
| `topk_overlap(a,b,k=5)` | Yes | `tests/test_quantise.py` |

### `llmpt.release`
| Function (signature) | Tested? | Test evidence |
|---|---|---|
| `check_release_rules(preset,name,license_file)` | Yes | `tests/test_models.py::test_llama_release_rules` |
| `main()` | No | — |
| `parity_text(q)` | Yes | `tests/test_models.py::test_card_and_parity_text` |
| `sha256(path)` | Yes | `tests/test_models.py::test_card_and_parity_text` |

### `llmpt.judge`
| Function (signature) | Tested? | Test evidence |
|---|---|---|
| `judge_one(model,tok,question,reference,candidate)` | No | No direct test found |
| `parse_score(text)` | No | No direct test found |

### `llmpt.config`
| Function (signature) | Tested? | Test evidence |
|---|---|---|
| `load_config(path)` | Indirect | Used throughout tests/scripts; no dedicated `test_config.py` found |
| `cli_config(description="")` | No | No direct test found |
| `warmup_kwargs(args_cls, ratio)` | No | No direct test found |

### `llmpt.tiny`
| Function (signature) | Tested? | Test evidence |
|---|---|---|
| `build_tiny(out, texts)` | Indirect | Used in `tests/conftest.py`, `tests/test_pipeline_tiny.py` context indirectly |

## 1.3 Public functions with zero direct tests (list for Step 2.1 planning)

**`llmpt.data` (public):** `build_eval_set`, `build_robustness`, `compute_stats`, `make_chat`, `save_jsonl` (and `encode_prompt` has indirect use only in one model test; consider adding a direct small test).

**`llmpt.models` (public):** `_auth_kwargs` (private by name but behavior-critical; treat as implementation detail) is private; public: `compute_dtype` (no direct test), `load_model`, `load_tokenizer`, `save_result`, `_export_gguf` (private). Also `get_preset` has a failing test against current expanded `PRESETS` set in `tests/test_models.py` (needs alignment, not “add test”).

**`llmpt.evaluate`:** `generate`, `main`, `run_eval`.

**`llmpt.quantise`:** `main` (private helpers `_next_token_logits`,`_size_mb` excluded from “public function” list intent; listed above).

**`llmpt.release`:** `main`.

**`llmpt.judge`:** `judge_one`, `parse_score`.

**`llmpt.config`:** `load_config` (indirect), `cli_config`, `warmup_kwargs`.

**`llmpt.tiny`:** `build_tiny` (indirect).

(Full untested-public list to be enumerated precisely in Step 2 report; this is the diagnostic snapshot.)

## 1.4 REFUSAL_RE matrix (current code)

Command run:
```python
from llmpt.data import REFUSALS
from llmpt.evaluate import is_refusal
# all canonical
assert all(is_refusal(r) for r in REFUSALS)  # True (26/26)
```

Matrix (from Phase 2.6 verification, re-checked intent): all 26 `REFUSALS` return `True`. Negatives checked: factual ISA string `False`, explanatory “cannot know live data…” `False`, operational uncertainty “typically around 6000–8000 ft…” `False`. (See `docs/reports/phase-2.6-refusal-audit.md` for details.)

## 1.5 DPO invariant count
`len(FACTS)=24`, `len(UNANSWERABLE_QUESTIONS)=61` (current `src/llmpt/data.py`), so expected DPO pairs = `85`. `build_dpo` returns 85 in local check; `tests/test_data.py::test_dpo_chosen_differs_from_rejected` asserts `len(pairs) == len(FACTS) + len(UNANSWERABLE_QUESTIONS)` (updated). Observed: **85**.

## 1.6 Notebook SHA-256 vs Phase 2.6 baseline
Phase 2.6 recorded:
- `01_data.ipynb` `c109d6d3c45b569f6bc6b69dd9d5374b76ad3ecdd4bcbd303a64995e947169e6`
- `02_sft_dpo.ipynb` `42b68a96bf32cc27ac01f8e33596b9cacf9c4f3949f0d61dccde7c068e9b2793`
- `03_evaluation.ipynb` `9b538794f0c449c8909665fd8afdc107b8a3f4bcbad8364c7d2f3ca75544e7b1`
- `04_quantisation.ipynb` `31d5d5d58c442c578107d3a51ac8f2c291420ac8543b8799d2379cddec725b3e`
- `05_release.ipynb` `8ebb32e96cd866ef161f9a43f87eda28db809cb1a7a2b9120c5f542a22fc2714`

Current (this run): **identical** to the above (verified by `shasum -a 256`).

## Notes (constraints reminder)
- No changes to `data.py`, `models.py`, `evaluate.py`, `gen_notebooks.py` in Step 1. The failing `test_registry_has_three_presets` reflects the repo now has expanded presets (`smollm2_135m`, `phi35_mini`, `qwen25_1_5b`, `qwen25_7b`, plus the original three) while the test still expects the old 3-set — this is a test alignment issue to address in Step 2 only if explicitly required; **do not** change core logic. Step 2.3 says “Do not change data.py, models.py, evaluate.py, or gen_notebooks.py to make a test pass. If a test reveals a real defect, record it in the report and stop…” — the test expecting old preset set is likely stale; fixing the test is a test change (allowed if justified) but the instruction says “do not change … to make a test pass”. I must be careful: changing a test expectation to match current intended behavior is a test update, not changing core logic. I will treat the preset-list test as stale and update it in Step 2 with justification recorded here.
