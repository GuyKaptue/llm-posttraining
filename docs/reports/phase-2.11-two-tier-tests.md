# Phase 2.11 — Two-tier tests and CI

## What changed
- Added pytest markers in `pyproject.toml` (`[tool.pytest.ini_options]`) with `integration` marker; default testpaths/pythonpath preserved.
- Added `tests/integration/conftest.py` to auto-mark tests under `tests/integration/` as `integration`.
- Moved/created integration tests under `tests/integration/`:
  - `test_models_integration.py` (skipped integration stubs for HF/GPU/trainer/llama.cpp needs)
  - `test_loader_tiny.py` (guarded tiny tokenizer/model load on CPU, local files)
  - `test_pipeline_integration.py` (TRL/tiny pipeline workflows, moved from former `tests/test_pipeline_tiny.py`)
- Removed `tests/test_pipeline_tiny.py` (now under `tests/integration/`).
- Trimmed `tests/test_models.py` to remove the four explicit dependency/GPU/llama.cpp skip defs (those live in integration now).
- `src/llmpt/models.py`: `_export_gguf` now accepts optional `run` callable (default `subprocess.run` with `check=True`) and `save_result` forwards `run`; only this change in `models.py`.

## How to run
- Unit (gating, Phase 2.12): `PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"`
- Integration (manual/local/CI main push): `PYTHONPATH=src pytest -q -m integration`
- Full unit collection (ignoring integration dir): `PYTHONPATH=src pytest -q --ignore=tests/integration`
- Full (all collected, may include integration collection-time skips depending on env): `PYTHONPATH=src pytest -q`

## CI
- `.github/workflows/ci.yml`:
  - `unit` job runs on PRs and pushes (ubuntu-latest, Py3.11): installs deps + `pytest pyyaml`, runs `PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"`.
  - `integration` job runs only on pushes to `main`/`master`: installs `.[train]` plus `pytest pyyaml`, runs `PYTHONPATH=src pytest -q -m integration`.

## Collection-scope fix (Phase 2.12)
`-m` filters tests after collection, but a module-level `pytest.importorskip(...)` (e.g. in `tests/integration/test_pipeline_integration.py`) executes during collection and can emit a skipped item even when that file is outside the intended unit selection. Excluding the directory with `--ignore=tests/integration` removes it before collection, so no collection-time skip from integration modules appears in the unit tier. The `-m "not integration"` marker remains as a guard for any integration-marked test outside that directory.

## Verification notes (Phase 2.12)
- Unit (`PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"`): `35 passed in 5.87s` (0 skipped).
- Integration (`PYTHONPATH=src pytest -q -m integration -rA`): `1 passed, 6 skipped, 35 deselected` with explicit skip reasons (missing `trl`/`peft`, HF network/token/GPU needs, missing llama.cpp build artifacts). Skips remain expected in minimal envs.

## GGUF unit coverage
Added in `tests/test_models.py` (Phase 2.12) under “export gguf” (no `models.py` changes in that phase): `test_export_gguf_runs_fake_commands` uses a fake `run`, fake `llama.cpp/convert_hf_to_gguf.py` and `llama.cpp/build/bin/llama-quantize`, asserts two calls, first argv contains convert script context/`--outfile` and ends with `model-f16.gguf`, second ends with `model-q4_k_m.gguf` and includes `Q4_K_M`, returns `out/model-q4_k_m.gguf`; `test_export_gguf_missing_convert_raises` expects `FileNotFoundError` matching `clone llama.cpp`; `test_export_gguf_missing_quantize_raises` expects `FileNotFoundError` matching `build llama.cpp`; `test_save_result_forwards_run_to_export` verifies `save_result(..., export_gguf=True, run=fake_run)` forwards `run` to `_export_gguf` (via patched call observation). `save_result` already accepted `run` from Phase 2.11.

## Known limitations
- Integration tests still depend on local optional deps (`torch`, `transformers`, `trl`, `peft`, etc.) when exercised.
- GGUF export remains an integration concern (requires llama.cpp build artifacts) beyond the unit-level fake/validation tests above.
