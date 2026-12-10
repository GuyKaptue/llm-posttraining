# Phase 2.12 — Zero-skip unit tier and GGUF unit coverage

## Preconditions (before changes)

Commands run from repo root:

1. `PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"`
- `31 passed in 5.55s`

2. `PYTHONPATH=src pytest -q -m "not integration"`
- `31 passed, 1 skipped, 6 deselected in 5.55s`
- Skip (from `-rA`): `SKIPPED [1] tests/integration/test_pipeline_integration.py:12: could not import 'trl': No module named 'trl'`

3. `PYTHONPATH=src pytest -q -m integration`
- `1 passed, 6 skipped, 31 deselected in 5.34s` (with passes/skips listed in the full `-rA` run; see Step 4.2 after changes for full post-change details)

Notes:
- The skip in (2) came from collecting `tests/integration/test_pipeline_integration.py` during unit selection (module-level `pytest.importorskip("torch","trl")` in that file) while `-m` filters after collection, so the skip line was emitted even though the test was not selected. Excluding the directory via `--ignore` prevents collection.

## Files changed

- `.github/workflows/ci.yml` (unit job command now uses `--ignore=tests/integration -m "not integration"`)
- `docs/reports/phase-2.11-two-tier-tests.md` (unit command/summary corrected; added Phase 2.12 note sections)
- `tests/test_models.py` (added “export gguf” unit tests: fake `run`, missing convert/quantize errors, and `save_result(..., run=...)` forwarding assertion)

`src/llmpt/models.py` was **not modified** in this phase.

## Exact commands per tier (after this phase)

- Unit (gating): `PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"`
- Integration (manual/CI main push): `PYTHONPATH=src pytest -q -m integration`
- Full unit collection (includes non-marked under normal tests dir rules except ignored integration dir): `PYTHONPATH=src pytest -q --ignore=tests/integration`

## Verification summaries (verbatim)

4.1 `PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"`
- `...................................                                      [100%]`
- `35 passed in 5.87s`

4.2 `PYTHONPATH=src pytest -q -m integration -rA` (excerpt summary)
- `1 passed, 6 skipped, 35 deselected in 5.61s`
- Skip reasons recorded:
  - `SKIPPED [1] tests/integration/test_pipeline_integration.py:12: could not import 'trl': No module named 'trl'`
  - `SKIPPED [1] tests/integration/test_loader_tiny.py:29: tiny model load failed (likely missing deps): No module named 'peft'`
  - `SKIPPED [1] tests/integration/test_models_integration.py:6: load_tokenizer requires Hugging Face network access (and optional HF_TOKEN for gated presets)`
  - `SKIPPED [1] tests/integration/test_models_integration.py:10: load_model requires Hugging Face network access and typically GPU/accelerator (4-bit path)`
  - `SKIPPED [1] tests/integration/test_models_integration.py:14: save_result requires a live TRL trainer instance (not available in unit tests)`
  - `SKIPPED [1] tests/integration/test_models_integration.py:18: _export_gguf requires a cloned and built llama.cpp checkout (convert + quantize binaries)`

4.3 `PYTHONPATH=src pytest -q --ignore=tests/integration`
- `...................................                                      [100%]`
- `35 passed in 5.87s`

## `grep -rn "_export_gguf|model-q4_k_m|Q4_K_M" tests/test_models.py`

Before (from pre-change grep): no matches.

After:
- `tests/test_models.py:181:` `# ---------------------------------------------------------------- export gguf`
- `tests/test_models.py:218:` `assert any(str(a).endswith("model-f16.gguf") for a in calls[0])`
- `tests/test_models.py:219:` `assert any(str(a).endswith("model-q4_k_m.gguf") for a in calls[1])`
- `tests/test_models.py:220:` `assert "Q4_K_M" in calls[1]`
- `tests/test_models.py:224:` `llama_dir = tmp_path / "llama.cpp"`
- `tests/test_models.py:238:` `llama_cpp_dir=llama_dir,`
- `tests/test_models.py:247:` `llama_dir = tmp_path / "llama.cpp"`
- `tests/test_models.py:255:` `llama_cpp_dir=llama_dir,`
- `tests/test_models.py:262:` `llama_dir = tmp_path / "llama.cpp"`
- `tests/test_models.py:271:` `llama_cpp_dir=llama_dir,`
- `tests/test_models.py:304:` `llama_dir = tmp_path / "llama.cpp"`
- `tests/test_models.py:316:` `monkeypatch.setattr(models, "_export_gguf", lambda *a, **k: calls.append(("called", k.get("run") is fake_run)) or (out_dir / "merged" / "model-q4_k_m.gguf"))`
- `tests/test_models.py:318:` `models.save_result(_Trainer(), _Tok(), out_dir, preset, export_gguf=True, gguf_quant="q4_k_m", run=fake_run)`

## Statements (explicit)

- The unit tier now has **zero skips** because the integration directory is excluded from collection with `--ignore=tests/integration`, **not** because any test was deleted or weakened.
- `src/llmpt/models.py` was **not modified** in this phase.

## GGUF unit coverage (added in Phase 2.12)

Added in `tests/test_models.py` under “export gguf”:
- `test_export_gguf_runs_fake_commands(tmp_path, monkeypatch)`: creates fake `llama.cpp/convert_hf_to_gguf.py` and `llama.cpp/build/bin/llama-quantize`, uses a fake `run` recording argv, calls `models._export_gguf(..., gguf_quant="q4_k_m", llama_cpp_dir=..., run=fake_run)`. Asserts called twice; first argv contains `convert_hf_to_gguf.py` context/`--outfile` and an arg ending `model-f16.gguf`; second has an arg ending `model-q4_k_m.gguf` and `"Q4_K_M"` in argv; return is `tmp_path/out/model-q4_k_m.gguf`.
- `test_export_gguf_missing_convert_raises(tmp_path)`: raises `FileNotFoundError` matching `"clone llama.cpp"`.
- `test_export_gguf_missing_quantize_raises(tmp_path)`: raises `FileNotFoundError` matching `"build llama.cpp"`.
- `test_save_result_forwards_run_to_export(tmp_path, monkeypatch)`: with a stub trainer/tokenizer and `preset.merge=True`, calls `models.save_result(..., export_gguf=True, gguf_quant="q4_k_m", run=fake_run)` and asserts the patched `_export_gguf` received `run` forwarding (observed via stub).

`save_result` accepts `run` (added in Phase 2.11); the forwarding test was added here.

## CI parse check

`python -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"` → `ok`.
