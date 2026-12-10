# `src/llmpt`

## Modules

### `data.py`
Builds SFT/DPO/eval/robustness artifacts from seed facts.

**Public functions (module-level):** `load_jsonl`, `save_jsonl`, `encode_prompt`, `make_chat`, `build_sft`, `build_dpo`, `split`, `build_eval_set`, `build_robustness`, `compute_stats`, `build_all`.

### `models.py`
Presets and loaders (single source of truth for model-specific behavior).

**Public functions:** `get_preset`, `compute_dtype`, `load_tokenizer`, `load_model`, `render_sft`, `render_dpo`, `save_result`.  
**Private but important:** `_auth_kwargs` (HF token / gated handling), `_export_gguf` (llama.cpp conversion; requires external toolchain).

### `evaluate.py`
Refusal detection and scoring for the eval gate.

Key pieces: `REFUSAL_RE`, `is_refusal`, `strip_thinking`, `score_row`, `aggregate`, `check_gate`, `generate`, `run_eval`. Judge helpers live in `judge.py`.

### `config.py`, `sft.py`, `dpo.py`, `merge_adapter.py`, `quantise.py`, `release.py`, `judge.py`, `tiny.py`
Stage scripts/utilities wired by CLIs and `Makefile` targets. See root `README.md` and `docs/` for workflows.

## Data flow (typical)

```text
data/seed/*.jsonl
  -> llmpt.data.build_all / scripts/generate_qa.py
  -> data/processed/* (sft_*, dpo_*), eval/robustness outputs as implemented
  -> llmpt.sft / llmpt.dpo (use configs/*)
  -> llmpt.evaluate (gate)
  -> llmpt.quantise (optional parity)
  -> llmpt.release (packaged artifacts + manifest)
```

If code and older reports disagree, **code wins**; see `docs/reports/phase-2.8-core-diagnostic.md`.
