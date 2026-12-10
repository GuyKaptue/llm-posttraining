# Test report

Environment: Apple Silicon (macOS), `torch=2.15.0`, `cuda=False`, `mps=True`. No Hugging Face access for gated presets, so local tiny model stands in for Qwen2.5-0.5B where needed.

## Test results

| Tier | Command | Result |
|---|---|---|
| Unit | `PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"` | **46 passed, 0 skipped** |
| Integration | `PYTHONPATH=src pytest -q -m integration` | **1 passed, 6 skipped, 46 deselected** |
| Full unit collection | `PYTHONPATH=src pytest -q --ignore=tests/integration` | **46 passed** |
| Full all | `PYTHONPATH=src pytest -q` | **46 passed, 0 skipped** |

## Unit test coverage

| Test file | Coverage |
|---|---|
| `tests/test_data.py` | SFT/DPO shapes, refusal ratio sanity, split determinism, `build_all` reproducibility + stats keys, `make_chat`/`save_jsonl`/`load_jsonl`, `build_eval_set`/`build_robustness` shapes |
| `tests/test_models.py` | Core preset presence, loader-path flags, `get_preset` (default/unknown/override/coercion/bad hf_id), `_auth_kwargs` (env/token cases), `compute_dtype` branches, `render_sft`/`render_dpo` mapping behavior, tiny-dir integration checks, GGUF export fake-run |
| `tests/test_evaluate.py` | Refusal detection (canonical + regression negatives), scoring, gate behavior, injection refusal rate, paraphrase consistency, token f1 |
| `tests/test_quantise.py` | `topk_overlap`, `max_logit_diff`, `parity_report` |
| `tests/test_compare.py` | Latency shape, compare with monkeypatched deps, markdown render (incl. empty) |

## Integration test coverage

| Test file | Coverage | Status |
|---|---|---|
| `tests/integration/test_loader_tiny.py` | Local tiny model loading on CPU (tokenizer + model) | 1 passed, 1 skipped (missing `peft`) |
| `tests/integration/test_models_integration.py` | Network/GPU/trainer/llama.cpp gated tests | 4 skipped (documented deps) |
| `tests/integration/test_pipeline_integration.py` | End-to-end train/eval/quantise on tiny model | skipped (`trl` not installed) |

## Test counts over time

| Phase | Unit | Integration |
|---|---|---|
| Phase 2.6 | 12 passed, 1 skipped | N/A |
| Phase 2.8 | 31 passed, 5 skipped | N/A |
| Phase 2.12 | 35 passed, 0 skipped | 1 passed, 6 skipped |
| Phase 2.13 | 46 passed, 0 skipped | 1 passed, 6 skipped |
| **Current** | **46 passed, 0 skipped** | **1 passed, 6 skipped** |

## Bugs found and fixed

1. `warmup_ratio` removed in transformers 5 → `config.warmup_kwargs` picks the right argument
2. TRL defaults to bf16 and fails on CPU → precision set explicitly, `use_cpu` when no GPU
3. `apply_chat_template` returns a BatchEncoding in transformers 5 → `data.encode_prompt` is version-proof
4. DPO pairs were plain strings (no system prompt/chat template) → now conversational, matching SFT/eval
5. `torch_dtype` deprecated → `dtype` (requires transformers >= 4.56); quantise uses `torch.ao.quantization`
6. `REFUSAL_RE` over-broad on explanatory text → narrowed; added regression asserts

## Not tested (documented)

- Qwen2.5-0.5B on a GPU, fp16 training
- The LLM-as-judge (`judge.py`) — single scores only, no win-rate aggregation
- bitsandbytes (Linux-only)
- 4-bit QLoRA on real hardware
- GGUF export with real llama.cpp (fake-run unit tests only)
- vLLM serving latency/throughput measurement (documented, not implemented as measurement code)

## CI

`.github/workflows/ci.yml`:
- `unit` job on PR/push (ubuntu-latest, Py3.11): `pip install -e .`, `pytest -q --ignore=tests/integration -m "not integration"`
- `integration` job on main/master push: `pip install -e ".[train]"`, `pytest -q -m integration`
