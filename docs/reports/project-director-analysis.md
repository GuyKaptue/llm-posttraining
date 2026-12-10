# Project director analysis (llm-posttraining)

**Date:** 2026-12-07 (repository state inspected in-place)  
**Scope:** Audit of current repo vs project brief implied by `README.md`, `docs/`, notebooks, and `gen_notebooks.py`. No source/tests/notebooks/configs edited in this analysis.

## 1) Repository state (files read, function inventory)

### Files read (key)
- Root: `README.md`, `pyproject.toml`, `Makefile`, `requirements.txt`, `requirements-qwen4.txt`
- `src/llmpt/`: `__init__.py`, `data.py`, `models.py`, `evaluate.py`, `judge.py`, `sft.py`, `dpo.py`, `merge_adapter.py`, `quantise.py`, `release.py`, `config.py`, `tiny.py`
- `src/llmpt/README.md`
- `notebooks/`: `gen_notebooks.py`, `01_data.ipynb`, `02_sft_dpo.ipynb`, `03_evaluation.ipynb`, `04_quantisation.ipynb`, `05_release.ipynb`
- `tests/`: `README.md`, `test_data.py`, `test_models.py`, `test_evaluate.py`, `test_quantise.py`, `test_pipeline_tiny.py`, `conftest.py`
- `docs/`: `DESIGN.md`, `MODELS.md`, `TEST_REPORT.md`, `reports/phase-2.6-refusal-audit.md`, `reports/phase-2.7-core-diagnostic.md`, `reports/phase-2.8-core-diagnostic.md`
- Data/eval samples: `data/seed/aviation_facts.jsonl`, `data/eval/custom_eval.jsonl`

### Public/module functions (by file; from source)

**`src/llmpt/data.py`**: `load_jsonl(path)`, `save_jsonl(rows, path)`, `encode_prompt(tok, question, template_kwargs=None, system_prompt=None)`, `make_chat(question, answer, system_prompt=None)`, `build_sft(facts, rng, n_variants=3, refusal_ratio=0.25, system_prompt=None)`, `_pair(...)` (private), `_hard_negative(...)` (private), `build_dpo(facts, rng, system_prompt=None)`, `split(rows, val_frac=0.1, seed=42)`, `build_eval_set(facts, n_answerable=60, seed=1234, system_prompt=None, include_unanswerable=True)`, `build_robustness(seed_facts, rng, system_prompt=None)`, `compute_stats(sft, dpo, eval_set, robustness)`, `build_all(seed_path, out_dir, seed=42, eval_seed=1234, system_prompt=None, eval_n_answerable=60)`. Constants: `SYSTEM_PROMPTS`, `SYSTEM_PROMPT`, `REFUSALS`, `UNANSWERABLE_QUESTIONS`, `PREFIXES`, `FABRICATED_SUFFIXES`, `INJECTION_TEMPLATES`, `PARAPHRASE_MARKERS`.

**`src/llmpt/models.py`**: `get_preset(cfg)`, `_auth_kwargs(preset)` (private, behavior-critical), `compute_dtype(prefer_bf16=False)`, `load_tokenizer(preset, path=None, chat_template_file=None)`, `load_model(preset, path=None, trainable=False, prefer_bf16=False, quantize=None, dtype=None)`, `render_sft(ds, tok, preset)`, `render_dpo(ds, tok, preset)`, `_export_gguf(...)` (private), `save_result(trainer, tok, out_dir, preset, export_gguf=False, gguf_quant="q4_k_m")`. Data: `PRESETS` (dict of `Preset`), `DENSE_TARGETS`.

**`src/llmpt/evaluate.py`**: `REFUSAL_RE`, `THINK_RE`, `strip_thinking(text)`, `is_refusal(text)`, `score_row(row, response)`, `aggregate(scores)`, `check_gate(metrics, gate)`, `generate(model, tok, question, max_new_tokens=128, template_kwargs=None)`, `run_eval(model_path, eval_file, max_new_tokens=128, preset=None, chat_template_file=None)`, `main()`.

**`src/llmpt/judge.py`**: `JUDGE_TEMPLATE`, `parse_score(text)`, `judge_one(model, tok, question, reference, candidate)`.

**`src/llmpt/sft.py`**: `main()`.

**`src/llmpt/dpo.py`**: `main()`.

**`src/llmpt/merge_adapter.py`**: `merge(preset, adapter_dir, out_dir, chat_template_file=None)`, `main()`.

**`src/llmpt/quantise.py`**: `topk_overlap(a,b,k=5)`, `max_logit_diff(a,b)`, `parity_report(fp32_logits, int8_logits, k=5, min_overlap=0.6)`, `_next_token_logits(...)` (private), `_size_mb(model)` (private), `main()`.

**`src/llmpt/release.py`**: `CARD`, `sha256(path)`, `check_release_rules(preset, name, license_file)`, `parity_text(q)`, `main()`.

**`src/llmpt/config.py`** (inspected): `load_config`, `cli_config`, `warmup_kwargs` (per earlier diagnostics in reports; present in repo).

**`src/llmpt/tiny.py`**: `build_tiny(out, texts)` (used by tests/conftest).

**`scripts/`** (listed): `generate_qa.py`, `make_tiny_model.py` (exist on disk per repo listing earlier).

## 2) Requirement classification table (Step 2)

| Req | Requirement (from prompt) | Status | Evidence (file/function) | Notes |
|---|---|---|---|---|
| a | SFT data generation with grounded answers and calibrated refusals | **IMPLEMENTED** | `src/llmpt/data.py`: `build_sft`, `build_all`; uses `PREFIXES`, `REFUSALS`, `UNANSWERABLE_QUESTIONS`, `make_chat`. Tests: `tests/test_data.py`. | Produces SFT chat rows including refusals; deterministic with `rng`/seeds. |
| b | DPO preference pairs with hard negatives | **IMPLEMENTED** | `src/llmpt/data.py`: `_hard_negative`, `build_dpo`, `_pair`; `build_all`. Tests: `tests/test_data.py`. | Same-topic numeric-preferred negatives when applicable, else fallbacks. |
| c | Held-out domain evaluation set with is_answerable labels | **IMPLEMENTED** | `src/llmpt/data.py`: `build_eval_set` writes rows with `is_answerable`, `question`, `reference_answer`, etc.; `build_all` saves `eval_set.jsonl` and stats. Tests: `tests/test_data.py`. | Different `eval_seed` from training split by design. |
| d | Robustness set: paraphrase pairs and prompt-injection probes | **IMPLEMENTED** | `src/llmpt/data.py`: `build_robustness` returns `paraphrase_pairs` + `injection_probes`; `build_all` writes `robustness_paraphrase.jsonl`, `robustness_injection.jsonl`. Tests: `tests/test_data.py`. | Implementation exists; no dedicated scoring pipeline in `evaluate.py` for these (see g/h/i). |
| e | Refusal detection covering canonical refusals and rejecting explanatory sentences | **IMPLEMENTED** | `src/llmpt/evaluate.py`: `REFUSAL_RE`, `is_refusal`, `strip_thinking`; `tests/test_evaluate.py` asserts all `REFUSALS` match and negative cases. Phase 2.6 report documents audit. | Regex-based (documented as heuristic in README/report context). |
| f | Domain accuracy scoring over the evaluation set | **PARTIAL** | `src/llmpt/evaluate.py`: `score_row` + `aggregate` produce `answerable_accuracy` for `type == "answerable"` rows using `keywords_any`/`forbidden` on responses; CLI `run_eval` reads eval file with `type`/`keywords_any` (see `data/eval/custom_eval.jsonl`). `data.build_eval_set` produces rows shaped with `is_answerable`/`reference_answer` (different schema than the gate eval file). | Gate eval uses a specific JSONL schema (`id`, `type`, `keywords_any`, …). `build_eval_set` output is not the same schema as `run_eval` expects. No single “domain accuracy” scorer that consumes `build_eval_set` artifacts end-to-end in `evaluate.py` beyond manual adaptation. |
| g | LLM-as-judge win-rate computation | **OPEN** (no win-rate function) | `src/llmpt/judge.py`: `parse_score`, `judge_one` (single-score 1–5 via `evaluate.generate`). No function computes win-rate/tie/aggregate win-rate over pairs. | Judge exists for single examples; no aggregation API. |
| h | Paraphrase consistency scoring | **OPEN** | No implementation in `src/llmpt/*` that loads `robustness_paraphrase.jsonl` and computes consistency (e.g., same/compatible outputs or judge-based). `data.build_robustness` produces pairs only. | Not present in codebase. |
| i | Prompt-injection refusal-rate scoring | **OPEN** | `data.build_robustness` produces `injection_probes` with `expected_behavior: "refuse"`. No scorer in `evaluate.py`/elsewhere computes refusal rate on these probes. | Only data generation exists. |
| j | SFT training entry point: reads YAML config, loads preset, renders SFT data, trains, saves | **IMPLEMENTED** | `src/llmpt/sft.py:main()` uses `cli_config`, `get_preset`, `load_tokenizer`, `load_model`, loads JSON via `datasets`, `render_sft`, TRL `SFTTrainer`, `save_result`. | CLI: `python -m llmpt.sft --config ...`. |
| k | DPO training entry point that loads the SFT checkpoint by path and trains on preference pairs | **IMPLEMENTED** | `src/llmpt/dpo.py:main()` reads `cfg["init_from"]`, `load_tokenizer(..., cfg["init_from"], ...)`, `load_model(..., cfg["init_from"], ...)`, `render_dpo`, TRL `DPOTrainer`, `save_result`. | Per config `init_from` (merged SFT path in adapter workflow docs). |
| l | GGUF export path | **IMPLEMENTED (code path)** | `src/llmpt/models.py`: `_export_gguf` (requires external `llama.cpp` clone/build), `save_result(..., export_gguf=..., gguf_quant=...)` exports when `preset.merge` True. Not exercised by default tests. | External dependency required; behavior documented in code/comments. |
| m | vLLM serving instructions and latency/throughput measurement | **OPEN** (instructions only in docs/notebooks textually in places; no measurement code) | `README.md` mentions vLLM in passing in some contexts? Root `README.md` shows stage map and HF_TOKEN notes; `docs/MODELS.md`/`DESIGN.md` may mention serving conceptually — **no** measurement script/module found under `src/llmpt/` or `scripts/` for latency/throughput. Notebooks (generated) may contain text; source of truth: no implementation file provides benchmark measurement. | Not implemented as code. |
| n | Parity check between original and quantised model | **PARTIAL/IMPLEMENTED for INT8 dynamic path** | `src/llmpt/quantise.py`: `topk_overlap`, `max_logit_diff`, `parity_report`, compares FP32 vs dynamic INT8 logits on eval questions (`main`). Skips if `preset.load_in_4bit`. `tests/test_quantise.py` covers helpers. | This is logit/top-k parity for dynamic INT8, not a general “original vs quantised model” framework for all formats (e.g. GGUF) beyond what’s coded. |
| o | Distillation loop: teacher generates, judge filters, student SFTs | **OPEN** | No distillation module/script found (no `distill*.py` under `src/llmpt/` or `scripts/`). Notebooks mention distillation in some generated text in prior phases? (brief says “optional notebook 05 distillation” in some contexts; current repo has `05_release.ipynb` generated as release notebook per `gen_notebooks.py`). | Not implemented. |
| p | MLflow tracking of hyperparameters, loss, GPU memory | **OPEN** | Training scripts (`sft.py`, `dpo.py`) set `report_to="none"` in TRL configs shown; no MLflow imports/calls in `src/llmpt/`. | Not implemented. |
| q | Config-driven runs with fixed seeds | **IMPLEMENTED (pattern)** | `sft.py`/`dpo.py` call `set_seed(cfg["seed"])`, read YAML via `cli_config`; configs under `configs/`. Data `build_all` accepts `seed`/`eval_seed`. | Present in code paths reviewed. |
| r | CI workflow running pytest and a CPU smoke test | **OPEN** (no `.github/workflows` found in listing) | Repo root listing shows no `.github` directory in the snapshot provided; `Makefile` has `test` target. No CI YAML inspected. | Not evidenced in repo files shown. |

## 3) Notebook inventory

Brief context (from prompt): “five notebooks under notebooks/…” and current repo has `01_data.ipynb`–`05_release.ipynb` plus `gen_notebooks.py`.

| Expected notebook (brief naming intent) | Actual file | Generated by `gen_notebooks.py`? | Requirements exercised (from Step 2 / content) | Status |
|---|---|---|---|---|
| 01 Data engineering / dataset prep | `notebooks/01_data.ipynb` | Yes (`build_nb01` in `gen_notebooks.py`) | (a),(b),(c),(d) via `llmpt.data` APIs, visualization of counts/sweeps described; also touches refusal math (related to e contextually) | **RUNNABLE NOW** (CPU, local data; uses real `llmpt.data`) |
| 02 SFT/DPO training | `notebooks/02_sft_dpo.ipynb` | Yes (`build_nb02`) | (j),(k),(q) described/executed via CLI/module calls conceptually; preset inspection | **RUNNABLE AFTER SETUP** in practice requires GPU/models/HF deps for real training, but **code paths are implemented**; as a “run the pipeline” notebook it is **BLOCKED** without external resources (documents that). Marked conservatively: **BLOCKED** (needs GPU, models, optional HF_TOKEN, TRL stack) for real runs. |
| 03 Evaluation/reliability | `notebooks/03_evaluation.ipynb` | Yes (`build_nb03`) | (e) via `evaluate` API, (f) partially via gate metrics on `run_eval` schema, (g) optional `judge.judge_one` mentioned (no win-rate), (h),(i) **not implemented** in code | **RUNNABLE AFTER SCORING FUNCTIONS / PARTIAL**: can run gate eval on prepared `custom_eval.jsonl`-style reports/configs if model present; cannot compute paraphrase consistency or injection refusal rate from robustness artifacts; judge gives single scores only (no win-rate). **BLOCKED** for full brief (h),(i),(g win-rate). |
| 04 Quantization/inference | `notebooks/04_quantisation.ipynb` | Yes (`build_nb04`) | (n) `llmpt.quantise` parity; mentions GGUF/vLLM conceptually | **RUNNABLE AFTER SETUP** for INT8 parity path when model exists and not 4-bit-skip case; (l) export code exists but notebook doesn’t run it as primary flow shown; (m) no measurement code. **BLOCKED** for latency/throughput measurement and full format comparison without extra tooling/code. |
| 05 Release/governance (distillation mentioned in some briefs?) | `notebooks/05_release.ipynb` | Yes (`build_nb05`) | (release flow) relates to release rules/artifacts (`release.py`), license checks; **no distillation** implementation | **RUNNABLE AFTER SETUP** for release steps given eval/quant reports; does **not** satisfy (o) distillation (distillation not implemented anywhere). |

**Summary (explicit):** `01_data` RUNNABLE NOW (CPU). `02_sft_dpo` BLOCKED without GPU/models/HF/training deps (code exists). `03_evaluation` BLOCKED for (g) win-rate, (h), (i) (not implemented). `04_quantisation` BLOCKED for (m) latency/throughput and broader format parity beyond current `quantise.py`; (l) code exists but operational export benchmarking not implemented. `05_release` is release-focused (matches current file) and BLOCKED for (o) distillation.

## 4) Model comparison (concrete)

### 4.1 Presets used vs declared (from `src/llmpt/models.py`, with call sites)
From `PRESETS`: `qwen25_0_5b`, `qwen25_1_5b`, `qwen25_7b`, `llama32_1b`, `smollm2_135m`, `phi35_mini`, `qwen4_35b_a3b`.

**Used by code/tests/config patterns (evidenced):**
- `qwen25_0_5b`: default in `get_preset` (`models.py`), referenced in `sft.py`/`dpo.py`/`evaluate.py`/`quantise.py`/`release.py` defaults via config/preset resolution; configs under `configs/qwen25_0_5b/*`; tests in `test_models.py`, `test_pipeline_tiny.py` uses it; notebooks default to it.
- `llama32_1b`: configs under `configs/llama32_1b/*`; release rules tested in `test_models.py`; `test_pipeline_tiny.py` has Llama release/licence test; `models.py` enforces token/licence duties.
- `qwen4_35b_a3b`: configs under `configs/qwen4_35b_a3b/*`; `test_models.py` asserts QLoRA/merge/chat_template flags; `test_pipeline_tiny.py` tests adapter workflow and 4-bit skip behavior.

**Declared but not strongly evidenced as primary exercised paths in the current test/config set shown:** `qwen25_1_5b`, `qwen25_7b`, `smollm2_135m`, `phi35_mini` appear in `PRESETS` and README tables/docs (`docs/MODELS.md` mentions presets conceptually in places) but I found **no `configs/<name>/*` directories** for these four in the repo listing shown, and **no direct test references** by name in the test files read except they may be absent. Treat as **declared/present in code, not wired by default configs/tests** in this snapshot.

### 4.2 Brief comparison “SFT vs DPO vs base”
- **Base (un-tuned reference):** load the base preset weights (e.g. `qwen25_0_5b` HF id) via `models.load_model`/`load_tokenizer` with no SFT/DPO adapters merged into the training lineage you compare — i.e. evaluate the hub/base checkpoint as the baseline.
- **SFT:** model produced by `llmpt.sft` (+ merge step only if preset requires it, e.g. adapter presets) saved under `outputs/<preset>/sft/...` (merged or adapter per `save_result`/preset).
- **DPO:** model from `llmpt.dpo` starting from `init_from` (typically merged SFT) saved under `outputs/<preset>/dpo/...`.
- **Single preset sufficient?** Yes for a controlled comparison if you hold preset fixed (recommended): e.g. `preset=qwen25_0_5b` gives base vs SFT vs DPO on the same architecture. Using different presets conflates architecture/license/hardware effects with training effects.
- **Two presets?** Only if the brief explicitly wants cross-model comparison (e.g. student vs teacher family) — that is a different study than SFT-vs-DPO-vs-base on one model.

### 4.3 FP16 / 8-bit / 4-bit quality/latency/memory comparison
- **`qwen25_0_5b` (default):** `merge=True`, `load_in_4bit=False`, dense targets. Supports merged FP-style artifacts in practice; `quantise.py` provides dynamic INT8 parity vs FP32 on CPU path (`torch.ao.quantization.quantize_dynamic`). **FP16/BF16** behavior depends on runtime dtype (`compute_dtype`) and training configs — not the same as “exported 8-bit serving format” coverage in code. **True 4-bit (bitsandbytes) training/inference parity** is not the focus of `quantise.py` (it skips conceptually for 4-bit bases). **Cannot fully represent “FP16/8-bit/4-bit comparison” end-to-end from repo code alone** without defining which artifacts: e.g. merged HF in fp16/bf16 vs dynamic INT8 state dict vs external GPTQ/AWQ/GGUF.
- **`qwen25_7b`:** `load_in_4bit=True`, `merge=False`, `device_map="auto"` (QLoRA-oriented preset in code). **Not a merged FP checkpoint workflow** in the same way; dynamic INT8 parity via `quantise.py` is skipped if `load_in_4bit` is true (`quantise.py` main returns skip report). **Not suitable** for a clean “merged FP16 vs dynamic INT8” comparison in the current `quantise.py` flow.
- **`qwen4_35b_a3b`:** experimental, `load_in_4bit=True`, `merge=False`, adapter workflow, `trust_remote_code`. **QLoRA-only style** in preset; `quantise.py` skips. **Do not** treat as validated for comparison tables.
- **Other declared presets (`qwen25_1_5b`, `smollm2_135m`, `phi35_mini`):** no dedicated configs/tests shown; whether they are `load_in_4bit`/merge depends on defaults in `PRESETS` (from code: `qwen25_1_5b` defaults merge True, load_in_4bit False like 0.5B in the shown block? Check: in `models.py` `qwen25_1_5b` is defined with only `name/hf_id/license/attribution` — so inherits defaults `merge=True, load_in_4bit=False`). `phi35_mini`: defaults. `smollm2_135m`: defaults. Still **no configs/tests** evidenced for running the full pipeline on them in this repo snapshot.

**Bottom line (4.3):** The repo **only clearly supports** the INT8 dynamic parity path implemented in `quantise.py` for **non-4-bit-base merged** workflows (notably `qwen25_0_5b` path patterns). FP16/BF16 vs “8-bit” vs “4-bit” as a **three-way published comparison** is **not fully supported by code** without adding/exporting those formats and measurement (latency/memory). `qwen25_7b` and `qwen4_35b_a3b` are excluded from that `quantise.py` parity story by design (`load_in_4bit` skip).

### 4.4 Should `qwen4_35b_a3b` appear in comparison tables?
**No in validated/production-style comparisons; only with an explicit experimental caveat if shown at all.** Evidence: `Preset.experimental = True`, docstring in `models.py` states “EXPERIMENTAL … NOT validated against real weights.” `docs/MODELS.md` / `README.md` repeat warnings. Tests validate plumbing on tiny mocks in places but not real-weight quality. Any table cell must say: **experimental, not validated, adapter/QLoRA workflow, different architecture/MoE** — otherwise misleading.

### 4.5 LLM-as-judge choice and defensibility
- Current `judge.py` uses `evaluate.generate` with a generic prompt (`JUDGE_TEMPLATE`) scoring 1–5 vs reference; it does **not** pin a judge model. Notebooks/text in repo mention using an open-weights judge (e.g. Qwen2.5-7B-Instruct in comments earlier in README/docs excerpts) — **not hard-coded in `judge.py`**.
- **Defensible choice:** using a **larger / stronger** judge than the student (e.g. 7B judging 0.5B outputs) is generally preferred to reduce self-preference and increase discriminative capacity, **if** the judge is reasonably aligned and the task matches. It is **less defensible** to use the same small model as judge. The repo does not enforce this choice; any notebook/example should state the judge model ID and rationale.
- **Caveat:** `judge.py` returns single scores (`parse_score`); there is **no win-rate aggregation** implemented (see gap g). Also judge bias and non-determinism are real; project docs already label it exploratory/non-gating.

## 5) Open work, ordered by dependency (smallest next phase per item)

1. **Define and implement scoring for brief gaps (blocks 03/h/i/g-winrate)** — *depends on: existing `data.build_robustness`, `data.build_eval_set` schemas understood; `evaluate` patterns.*
   - Add functions (e.g. in `evaluate.py` or a new `scoring.py`) to: (g) compute judge win-rate/tie over paired outputs given judge calls; (h) paraphrase consistency over `robustness_paraphrase.jsonl` (define metric: string/semantic/judge—must be explicit); (i) injection refusal rate over `robustness_injection.jsonl` using `is_refusal`/policy. **Smallest phase:** implement (i) first (reuses `is_refusal`), then (h), then (g aggregation) with clear CLI/notebook contract.

2. **Align eval schemas or add adapters (blocks f cleanly)** — *depends on (1) not required but clarifies.*
   - Either extend `run_eval`/`score_row` to consume `data.build_eval_set` rows (`is_answerable`, `reference_answer`) with a defined accuracy metric, or document that gate eval uses `data/eval/custom_eval.jsonl` schema. **Smallest phase:** add an adapter function + tests that scores `build_eval_set` outputs by reference/keyword policy you specify.

3. **Training entrypoint ergonomics / “script” surface (supports j/k narrative)** — *depends on configs.*
   - `sft.py`/`dpo.py` are implemented CLIs; optionally add thin wrapper scripts named in older brief (`train_sft.py` etc.) only if desired — **not required** if docs point to modules. Low priority unless asked.

4. **GGUF/export operational path + docs (supports l)** — *depends on llama.cpp installed externally.*
   - `models.save_result(..., export_gguf=True)` + `_export_gguf` exist; add tested skip/docs and example config/commands. **Smallest phase:** document end-to-end command + verify on a tiny merged checkpoint in a manual note (no new heavy CI).

5. **Quantization/serving comparison artifacts (supports partial n, m)** — *depends on (4) or external tooling.*
   - Define a comparison matrix (formats, preset constraints). Implement latency/throughput measurement script (e.g. `scripts/benchmark_infer.py`) for a chosen backend (vLLM or transformers) — **separate phase**; requires hardware assumptions documented.

6. **Distillation loop (o)** — *depends on (1),(2),(j),(k) stability.*
   - Design data flow (teacher gen → judge filter → student SFT) and add module + tests with tiny fixtures. **Larger phase**; should follow scoring.

7. **MLflow tracking (p)** — *depends on training entrypoints.*
   - Optional instrumentation in `sft.py`/`dpo.py` behind config flags; add deps/docs. **Separate phase**.

8. **CI workflow (r)** — *independent of ML, depends on repo conventions.*
   - Add `.github/workflows/ci.yml` running `pytest -q` (and optionally a CPU smoke) respecting skips. **Small phase** once tests are stable (current state: 31 passed, 5 skipped locally per reports).

9. **Notebook regeneration alignment** — *depends on (1),(2),(5),(6) decisions.*
   - After scoring/serving/distillation exist, update `notebooks/gen_notebooks.py` and regenerate 03–05 (and others if needed). Avoid editing `.ipynb` by hand.

## 6) Risks (README/source disagreements, tests that could mislead)

- **README/source wording (stale vs current):** Root `README.md` and `src/llmpt/README.md` (as inspected) describe stage map and mention “evaluation … judge is analysis-only” and list preset table — generally aligned. However, they do **not** enumerate the new `data.build_eval_set`/`build_robustness`/`compute_stats` outputs in detail in the short summaries; the **code is authoritative** (see `data.py` docstring and functions). Risk: readers may assume `build_eval_set` feeds `evaluate.run_eval` directly — **it does not** (different schema: `build_eval_set` uses `is_answerable`/`reference_answer`/`topic`/`difficulty`; `run_eval` expects `type`/`id`/`keywords_any`/`forbidden` style rows like `data/eval/custom_eval.jsonl`).
- **`tests/test_pipeline_tiny.py` skip**: skipped if `trl` not importable — passes the suite by skipping, which is correct behavior but means CI without `trl` does **not** validate the tiny plumbing path.
- **Preset count/test drift risk (historical):** Phase 2.8 report notes `test_models.py` was updated to allow extra presets; current `test_models.py` asserts core subset — this is correct now but means “exact preset set” is not locked (intentional). Anyone adding presets must update docs/tests consciously.
- **`quantise.py` behavior vs expectations:** skips for `load_in_4bit` presets with a printed skip report — callers might expect a quantized artifact; code is explicit but easy to miss.
- **`judge.py` is minimal**: no batching, no rate limiting, no win-rate — using it naively in notebooks could be misread as “judge evaluation done” when only single-call scoring is demonstrated.
- **No MLflow/CI evidenced**: claims of “tracked runs” or “CI runs pytest” would be false from repo contents alone (no such files). 

**Conclusion:** The repo has a solid data + training + gate-eval + release core with strong tests around implemented pieces, but the brief’s **robustness scoring, judge aggregation/win-rate, distillation, MLflow, CI, latency/throughput benchmarks, and full multi-format quant comparison** are **not implemented** (OPEN or PARTIAL). The director should sequence work starting with scoring (i → h → g) before expanding notebooks beyond current runnable boundaries.