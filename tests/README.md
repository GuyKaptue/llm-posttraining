# tests

| File | Covers |
|---|---|
| `test_data.py` | `llmpt.data`: SFT/DPO shapes, refusal ratio sanity, split determinism, `build_all` reproducibility + stats keys, `make_chat`/`save_jsonl`/`load_jsonl`, `build_eval_set`/`build_robustness` shapes |
| `test_models.py` | `llmpt.models`: core preset presence, loader-path flags, `get_preset` (default/unknown/override/coercion/bad hf_id), `_auth_kwargs` (env/token cases), `compute_dtype` branches (monkeypatched CUDA), `render_sft`/`render_dpo` no-op and mapping behavior, plus tiny-dir integration checks for template kwargs; explicit skips for network/GPU/trainer/llama.cpp |
| `test_evaluate.py` | `llmpt.evaluate`: refusal detection (canonical + regression negatives), scoring, gate behavior |
| `test_quantise.py` | `llmpt.quantise`: `topk_overlap`, `max_logit_diff`, `parity_report` |
| `test_pipeline_tiny.py` | End-to-end tiny-model plumbing (skipped if `trl` not installed) |

## Run one file

```bash
PYTHONPATH=src pytest tests/test_data.py -q
```

## Run with skip reasons

```bash
PYTHONPATH=src pytest -rA -q
```

## Refusal matrix manually

```bash
PYTHONPATH=src python -c "from llmpt import data, evaluate; assert all(evaluate.REFUSAL_RE.search(r) for r in data.REFUSALS); print(len(data.REFUSALS),'ok')"
```
