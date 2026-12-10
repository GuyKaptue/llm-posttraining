# PROJECT_DIAGNOSTIC.md

**Generated:** 2026-12-10  
**Scope:** Every file under `llm-posttraining/` (root `README.md`, `src/llmpt/`, `notebooks/`, `configs/`, `data/`, `outputs/`, `tests/`, `docs/`, `deployment/`, `scripts/`, `licenses/`, `pyproject.toml`, `Makefile`, CI workflow) inspected. No source, test, notebook, config, or artifact edited during this diagnostic. **Code wins — where docs and code disagree, code is treated as authoritative.**

---

# 1. EXECUTIVE SUMMARY

| Dimension | Status | Notes |
|---|---|---|
| **Repo root** | Complete | 136 files committed, `main` branch on GitHub (`GuyKaptue/llm-posttraining`) |
| **Python source** (`src/llmpt/`) | 16 modules | All import cleanly; `pyproject.toml` defines package; no syntax errors |
| **Notebooks** | 11 | All regenerate from `gen_notebooks.py`; 53 PNG plot outputs across executed notebooks; 0 execution errors in CI |
| **Tests** | 46 passed / 0 skipped (unit) | `PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"` |
| **Integration tests** | 1 passed / 6 skipped | Skips: missing `trl`/`peft`, HF network/token/GPU, llama.cpp — all documented |
| **CI** | `.github/workflows/ci.yml` | Unit job on PR/push; integration job on main/master push |
| **Measured artifacts** | 7 present | `eval/report.json`, `quantised/parity.json`, `impact/impact_report.json`, `compare/comparison.json`, `sft/run_report.json`, `dpo/run_report.json`, `prune/quality_report.json` |
| **Absent by design** | 3 | `grpo_report.json` (reward defects), `distill_report.json` (eval-leakage + `output_dir=null`), `multimodal/report.json` (0/5 requirements) |
| **Notable finding** | SFT vs DPO identical | SFT carried the entire quality gain (0.3158 → 0.5263 acc); DPO added 0.00 on all five quality/robustness metrics; DPO only improved latency (−85 ms p50 vs SFT) |

---

# 2. REPOSITORY LAYOUT

```
llm-posttraining/
├── README.md                      # Root project overview, results, honesty invariants
├── CONTRACT.md                    # Notebook folder contract
├── QUICKSTART.md                  # 5-minute smoke path
├── EXPERIMENTS.md                 # Measured / TBD experiment log
├── PORTFOLIO.md                   # Portfolio summary
├── Makefile                       # Pipeline targets (data, sft, dpo, eval, impact, release, compare, pipeline)
├── pyproject.toml                 # Package config, pytest options
├── requirements.txt               # Core deps (torch, transformers, datasets, accelerate, peft, trl, …)
├── requirements-qwen4.txt         # Extra deps for qwen4_35b_a3b preset (tiktoken, bitsandbytes)
├── .gitignore                     # Secrets, caches, IDE, OS, build artifacts
├── .env / .env.example            # HF_TOKEN (gitignored — never committed)
├── LICENSE                        # Apache License 2.0
├── configs/                       # 21 YAML configs across 5 presets
│   ├── qwen25_0_5b/               # Default preset (Apache-2.0, 0.5B dense, tested path)
│   │   ├── compare.yaml eval.yaml impact.yaml quantise.yaml prune.yaml
│   │   ├── release.yaml sft.yaml serve.yaml dpo.yaml quantise.yaml
│   ├── llama32_1b/                # Llama 3.2 Community License (gated, attribution + naming)
│   ├── qwen4_35b_a3b/             # EXPERIMENTAL QLoRA MoE (35B MoE, 3B active, not validated)
│   └── smollm2_135m/              # CI smoke-test preset (135M dense, CPU-only)
├── src/llmpt/                     # Library (16 modules)
│   ├── __init__.py                # __version__ = "0.1.0"
│   ├── config.py                  # YAML loader, CLI helper, warmup_kwargs shim (transformers>=5 compat)
│   ├── models.py                  # Presets (7), loaders, auth, gguf export, device_kind
│   ├── data.py                    # Dataset construction (SFT/DPO/eval/robustness + stats)
│   ├── evaluate.py                # Refusal regex, scoring, aggregate, check_gate, generate, run_eval
│   ├── judge.py                   # LLM-as-judge (single score 1-5, no win-rate aggregation)
│   ├── sft.py / dpo.py            # LoRA / QLoRA training (TRL + PEFT)
│   ├── merge_adapter.py           # LoRA adapter merge
│   ├── quantise.py                # INT8 dynamic parity vs FP32 (top-k overlap + max logit diff)
│   ├── prune.py                   # L1 unstructured pruning (sweep mode supported)
│   ├── release.py                 # Gate + licence rules, model card, sha256 manifest
│   ├── grpo.py                    # Deterministic reward function (demonstration, not production RLHF)
│   ├── distill.py                 # Teacher→judge→student distillation (demonstration)
│   ├── serve.py / agent.py        # vLLM OpenAI-compatible server + RAG agent JSON contract
│   ├── lm_eval_stage.py           # lm-eval harness wrapper
│   ├── mlflow_log.py              # Optional MLflow logging (gated behind config flag)
│   ├── distributed.py             # FSDP config helper (wiring, not multi-GPU execution)
│   └── tiny.py                    # ~177k-parameter local model for offline smoke tests
├── notebooks/                     # 11 Jupyter notebooks (generated from gen_notebooks.py)
│   ├── gen_notebooks.py           # Single source of truth — .ipynb are generated, not hand-edited
│   ├── nb_utils.py                # Notebook utilities (ALWAYS / ARTIFACT run classes)
│   ├── 01_data.ipynb              # Dataset construction + coverage + stats
│   ├── 02_sft_dpo.ipynb           # SFT + DPO walkthrough
│   ├── 03_evaluation.ipynb        # Eval gate metrics vs thresholds
│   ├── 04_quantisation.ipynb      # INT8 parity + pruning sweep
│   ├── 05_release.ipynb           # Governance rules + ship decision
│   ├── 06_comparison.ipynb        # Base vs SFT vs DPO comparison
│   ├── 07_grpo.ipynb              # GRPO reward walkthrough (no training run)
│   ├── 08_distillation.ipynb      # Distillation design (config, dedup, drop taxonomy)
│   ├── 09_serving_agent.ipynb     # Serving + retrieval + context composition
│   ├── 10_impact.ipynb            # Baseline → final deltas with ±2·SE bands
│   └── 11_multimodal.ipynb        # DOCUMENTED-only (no data, loader, model, or run)
├── data/
│   ├── seed/aviation_facts.jsonl  # 50 seed facts across 5 domains (6/domain)
│   ├── eval/custom_eval.jsonl     # 53-row eval set (38 answerable, 15 unanswerable)
│   └── agent/corpus.jsonl         # RAG corpus for notebook 09
├── outputs/smollm2_135m/          # Measured artifacts (preset: smollm2_135m)
│   ├── sft/merged/                # Merged SFT checkpoint (config.json + safetensors)
│   ├── dpo/merged/                # Merged DPO checkpoint (config.json + safetensors)
│   ├── eval/report.json           # Gate report: acc 0.5263 / refusal 0.8 / hall 0.0566 / FAIL
│   ├── quantised/parity.json      # INT8: overlap 0.6226 / size 538→249 MB
│   ├── impact/impact_report.json  # Deltas: acc +0.2105 / refusal +0.8 / hall −0.2453
│   ├── compare/comparison.json    # 3-row comparison (base/SFT/DPO + robustness + latency)
│   ├── prune/quality_report.json  # Partial sweep (a20 at 0.2 → 0.421 acc)
│   └── sft/run_report.json, dpo/run_report.json  # Training run metadata
├── tests/                         # Unit + integration
│   ├── test_data.py / test_models.py / test_evaluate.py / test_quantise.py / test_compare.py
│   ├── conftest.py                # Tiny model fixture (build_tiny)
│   └── integration/               # Integration-only tests (marked, skipped without deps)
├── deployment/                    # Dockerfile + .dockerignore + README.md
├── docs/                          # CONTRACT.md, DESIGN.md, MODELS.md, TEST_REPORT.md, reports/
├── scripts/                       # generate_qa.py, check_notebooks.py, benchmark_infer.py, …
├── licenses/                      # Llama 3.2 Community License notice
└── .github/workflows/ci.yml       # Unit + integration CI jobs
```

---

# 3. MEASURED RESULTS (ALL FROM EXECUTED ARTIFACTS)

## 3.1 Eval gate — `outputs/smollm2_135m/eval/report.json`

| Metric | Value | Gate | Verdict |
|---|---:|---:|---|
| answerable_accuracy | 0.5263 | ≥ 0.6 | ❌ FAIL |
| refusal_rate | 0.8000 | ≥ 0.5 | ✅ PASS |
| hallucination_rate | 0.0566 | ≤ 0.3 | ✅ PASS |
| **ship** | false | all pass | ❌ BLOCKED |

**Eval set:** 53 rows (38 answerable, 15 unanswerable) from `data/eval/custom_eval.jsonl`.

## 3.2 Comparison — `outputs/smollm2_135m/compare/comparison.json`

| checkpoint | accuracy | refusal | hallucination | inj. refusal | para. consistency | p50 | p95 | gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| base (SmolLM2-135M) | 0.3158 | 0.0000 | 0.3019 | 0.0000 | 0.7037 | 1852 ms | 1976 ms | FAIL |
| **SFT** (merged) | **0.5263** | **0.8000** | **0.0566** | **0.8689** | 0.4815 | ~1712 ms | ~1799 ms | FAIL |
| DPO (merged) | 0.5263 | 0.8000 | 0.0566 | 0.8689 | 0.4815 | 1627 ms | 1691 ms | FAIL |
| delta base→DPO | +0.2105 | +0.8000 | −0.2453 | +0.8689 | −0.2222 | −225 ms | −285 ms | — |

**Key finding:** SFT and DPO have **bit-identical** values on all five quality/robustness metrics. SFT carried the entire quality gain. DPO added 0.00 on quality and robustness metrics; DPO only improved latency (−85 ms p50 vs SFT, −225 ms vs base).

**Paraphrase consistency regression:** base 0.7037 → tuned 0.4815 (−22.2 pp). Consistency dropped under paraphrase — a real cost the two-point view (base vs DPO only) could not show.

## 3.3 Impact — `outputs/smollm2_135m/impact/impact_report.json`

| Metric | Delta | ±2·SE (n) | Verdict |
|---|---:|---:|---|
| answerable_accuracy | +0.2105 | ±0.2213 (n=38) | within noise |
| refusal_rate | +0.8000 | ±0.2066 (n=15) | measurable |
| hallucination_rate | −0.2453 | ±0.1412 (n=53) | measurable |
| latency_ms_p50 | +21.7 ms | — | +1.3% |
| latency_ms_p95 | +59.6 ms | — | +3.4% |

**Behavioral improvement is proven; accuracy improvement is not statistically certifiable at n=38.**

## 3.4 Quantisation — `outputs/smollm2_135m/quantised/parity.json`

| Metric | Value | Gate | Verdict |
|---|---:|---:|---|
| top_k_overlap (k=5) | 0.6226 | ≥ 0.6 | ✅ PASS |
| max_logit_diff | 17.75 | — | — |
| fp32_size_mb | 538.17 | — | — |
| int8_size_mb | 249.01 | — | −53.7% |

## 3.5 Pruning — `outputs/smollm2_135m/prune/quality_report.json`

| amount | accuracy | retention | note |
|---|---:|---:|---|
| 0.10 | — | — | measured then lost (a10) |
| **0.20** | **0.4211** | **0.80** | a20 measured |
| 0.30 | not_run | — | session timebox |

L1 unstructured pruning on attention projections only. 0.20 sweep shows accuracy retention 0.80 (−20% quality).

## 3.6 Training runs — `sft/run_report.json`, `dpo/run_report.json`

| Stage | Runtime | Loss | Entropy | Device |
|---|---:|---:|---:|---|
| SFT (LoRA) | 54.43 s | 1.364 → 0.874 | 1.012 | mps |
| DPO (LoRA) | 48.14 s | 0.684 | 2.275 | mps |

---

# 4. TEST RESULTS

## 4.1 Unit tier (gating)

`PYTHONPATH=src pytest -q --ignore=tests/integration -m "not integration"` → **46 passed, 0 skipped** in ~5.5s.

| Test file | Coverage |
|---|---|
| `tests/test_data.py` | SFT/DPO shapes, refusal ratio sanity, split determinism, `build_all` reproducibility + stats |
| `tests/test_models.py` | Core preset presence/loader flags, `get_preset` overrides, `_auth_kwargs`, `compute_dtype`, `render_sft`/`render_dpo`, `check_release_rules`, `parity_text`, `sha256`, GGUF fake-run |
| `tests/test_evaluate.py` | Refusal detection (26/26 canonical + regression negatives), scoring, gate pass/fail, injection refusal rate, paraphrase consistency |
| `tests/test_quantise.py` | `topk_overlap`, `max_logit_diff`, `parity_report` |
| `tests/test_compare.py` | Latency shape, compare with monkeypatched deps, markdown render |

## 4.2 Integration tier

`PYTHONPATH=src pytest -q -m integration` → **1 passed, 6 skipped, 46 deselected**.

| Test | Result | Reason |
|---|---|---|
| `test_loader_tiny.py::test_load_tokenizer_tiny_cpu` | passed | Local tiny model, no network |
| `test_loader_tiny.py::test_load_model_tiny_cpu` | skipped | missing `peft` |
| `test_models_integration.py` (4 tests) | skipped | HF network / GPU / trainer / llama.cpp |
| `test_pipeline_integration.py` (3 tests) | skipped/deselected | `trl` not installed |

## Test counts over time

| Phase | Unit | Integration |
|---|---|---|
| Phase 2.6 | 12 passed, 1 skipped | N/A |
| Phase 2.8 | 31 passed, 5 skipped | N/A |
| Phase 2.12 | 35 passed, 0 skipped | 1 passed, 6 skipped |
| Phase 2.13 | 46 passed, 0 skipped | 1 passed, 6 skipped |
| **Current** | **46 passed, 0 skipped** | **1 passed, 6 skipped** |

---

# 5. PRESETS (7 declared)

| Preset | License | Size | Status | Configs |
|---|---|---|---|---|
| `qwen25_0_5b` | Apache-2.0 | 0.5B dense | Default; tested path | 14 YAML files |
| `qwen25_1_5b` | Apache-2.0 | 1.5B dense | Declared, no configs/tests | — |
| `qwen25_7b` | Apache-2.0 | 7B dense | QLoRA only; no merge | — |
| `llama32_1b` | Llama 3.2 Community | 1B dense | Gated (HF_TOKEN + license copy) | 5 YAML files |
| `smollm2_135m` | Apache-2.0 | 135M dense | CI smoke test; CPU-only | 5 YAML files |
| `phi35_mini` | MIT | 3.8B dense | Declared, no configs/tests | — |
| `qwen4_35b_a3b` | Apache-2.0 | 35B MoE (3B active) | EXPERIMENTAL; not validated | 7 YAML files |

---

# 6. ABSENCES BY DESIGN (DO NOT "FIX")

| Artifact | Reason | Notebook source |
|---|---|---|
| `grpo_report.json` | Reward defects: exact-match numerics + zero `hallucination_penalty`. Running GRPO would produce evidence of a broken experiment. | `07_grpo.ipynb` §11 |
| `distill_report.json` | Eval leakage (`prompts_file` = gate file) + `output_dir=null`. Running distillation would put eval questions into training data. | `08_distillation.ipynb` §11 |
| `multimodal/report.json` | `DOCUMENTED`-class notebook; 0/5 implementation requirements present. Requires implementing entire multimodal feature. | `11_multimodal.ipynb` §9 |

**Do not "fill" these absences by running the pipeline in its current defective state.** Each absence is a documented design decision, not a missing piece.

---

# 7. OPEN WORK (ORDERED BY DEPENDENCY)

| # | Work | Depends on | Phase |
|---|---|---|---|
| 1 | Verify SFT/DPO weight divergence (`sha256sum` + side-by-side inference) | None — do now | Highest priority |
| 2 | Scoring: injection refusal rate, paraphrase consistency, judge win-rate aggregation | `data.build_robustness`, `data.build_eval_set` | Smallest next |
| 3 | Align eval schemas (`build_eval_set` uses `is_answerable`/`reference_answer`; `run_eval` expects `type`/`keywords_any`/`forbidden`) | None | Adapter function |
| 4 | Grow eval set from 53 → ~120-150 rows | None | Accuracy certifiability |
| 5 | GGUF export operational path + docs | External llama.cpp | Document commands |
| 6 | Latency/throughput measurement script | Hardware assumptions documented | `scripts/benchmark_infer.py` exists |
| 7 | Distillation loop (teacher→judge→student) | Scoring + training stability | Larger phase |
| 8 | MLflow tracking | Training entrypoints | Optional, behind config flag |
| 9 | Notebook regeneration alignment | After (1)-(6) exist | Update `gen_notebooks.py` |

---

# 8. RISKS

- **SFT/DPO identical metrics:** Bit-identical values on all five metrics between SFT and DPO. Could be legitimate (small DPO weight change) or a merge/scoring bug. **Verify:** `sha256sum outputs/smollm2_135m/{sft,dpo}/merged/*.safetensors` + side-by-side inference on 3–5 prompts.
- **Eval set tiny (n=38 answerable):** Accuracy delta +0.2105 is within ±2·SE noise (±0.2213). Not certifiable. Grow eval set to ~120–150 rows.
- **Paraphrase consistency regression:** 0.7037 → 0.4815 (−22 pp). Tuned models less consistent under paraphrase.
- **`REFUSAL_RE` heuristic:** Regex-based; adversarial paraphrases can cause false negatives/positives.
- **`judge.py` minimal:** Single scores only, no win-rate aggregation, no batching/rate limiting.
- **No MLflow/CI evidenced in older docs:** CI now exists (`.github/workflows/ci.yml`); MLflow is optional/gated.

---

# 9. NOTEBOOK INVENTORY

| # | Notebook | Status | Purpose | Primary evidence |
|---|---|---|---|---|
| 01 | `01_data.ipynb` | `[measured]` | Domain-coverage gate, seed → eval/safety sets | `data/processed/stats.json`, `data/eval/custom_eval.jsonl` |
| 02 | `02_sft_dpo.ipynb` | `[measured]` | SFT (LoRA) + DPO, merged checkpoints | `outputs/smollm2_135m/sft/merged`, `outputs/smollm2_135m/dpo/merged` |
| 03 | `03_evaluation.ipynb` | `[measured]` | Eval gate: accuracy/refusal/hallucination | `outputs/smollm2_135m/eval/report.json` |
| 04 | `04_quantisation.ipynb` | `[measured]` | INT8 parity, L1 pruning sweep | `outputs/smollm2_135m/quantised/parity.json` |
| 05 | `05_release.ipynb` | `[measured]` | Governance rules, model card, ship decision | `outputs/smollm2_135m/release/` (no bundle — gate fails) |
| 06 | `06_comparison.ipynb` | `[measured]` | Base vs SFT vs DPO comparison | `outputs/smollm2_135m/compare/comparison.json` |
| 07 | `07_grpo.ipynb` | `[measured]` | GRPO reward walkthrough (CPU, no training run) | `src/llmpt/grpo.py`, `tests/test_grpo.py` |
| 08 | `08_distillation.ipynb` | `[measured]` | Distillation design: data flow, dedup, drop taxonomy | `outputs/smollm2_135m/distill/` (report absent — see below) |
| 09 | `09_serving_agent.ipynb` | `[measured]` | vLLM serve command, RAG agent JSON contract | `src/llmpt/serve.py`, `src/llmpt/agent.py` |
| 10 | `10_impact.ipynb` | `[measured]` | Baseline → final measured deltas with ±2·SE bands | `outputs/smollm2_135m/impact/impact_report.json` |
| 11 | `11_multimodal.ipynb` | `[documented]` | Multimodal design-only | design spec only |

Notebooks 01–10 are CPU-executed and measured. Notebook 11 is `DOCUMENTED`-class: it specifies the multimodal extension but produces no measured output, per its own §9 conclusion ("Do not market multimodal capability").

**Total visualisations: 53 figures across 10 measured notebooks.** Notebook 11 retains zero figures by design.

---

# 10. HONESTY INVARIANTS (ENFORCED)

1. **No fabricated values:** Every plotted number traces to an executed artifact, config, or function call the notebook itself performs.
2. **No duplicated visuals:** Each new plot answers a question the notebook's own conclusion raises but does not already visualise.
3. **Absence is first-class:** Three artifacts are deliberately absent; each absence is documented in the notebook's own conclusion.
4. **ARTIFACT cells degrade gracefully:** Print the exact produce-command when artifacts are missing — never fabricate.
5. **No cell may print/plot/assert a value it cannot back** with an executed cell or loaded artifact.

---

# 11. PIPELINE FLOW

```
data/seed/aviation_facts.jsonl  (50 facts, 5 domains)
        │
        ├──► 01_data.ipynb          build_all → sft_train.jsonl, dpo_train.jsonl,
│                                       eval/custom_eval.jsonl, robustness_*.jsonl, stats.json
│                                       (01_data: RUNNABLE NOW, CPU-only)
        │
        ├──► 02_sft_dpo.ipynb       sft.py (LoRA) → merge → dpo.py (LoRA) → merge
│                                       (02_sft_dpo: code paths implemented, blocked without GPU)
        │
        ├──► 03_evaluation.ipynb    evaluate.py → gate verdict (acc/refusal/hall)
│                                       (03_evaluation: RUNNABLE, gate blocks on accuracy)
        │
        ├──► 04_quantisation.ipynb  quantise.py → INT8 parity vs FP32
│                                       (04_quantisation: RUNNABLE, INT8 pass)
        │
        ├──► 05_release.ipynb       release.py → gate + licence rules + model card
│                                       (05_release: RUNNABLE, BLOCKED on accuracy gate)
        │
        ├──► 06_comparison.ipynb    compare.py → base/SFT/DPO on same eval + robustness
│                                       (06_comparison: RUNNABLE, SFT carried the gain)
        │
        ├──► 07_grpo.ipynb          grpo.py → deterministic reward (no training run)
│                                       (07_grpo: RUNNABLE, absent by design)
        │
        ├──► 08_distillation.ipynb  distill.py → teacher→judge→student design only
│                                       (08_distillation: RUNNABLE, absent by design)
        │
        ├──► 09_serving_agent.ipynb serve.py/agent.py → vLLM contract + retrieval + context
│                                       (09_serving_agent: RUNNABLE, precision 33%)
        │
        ├──► 10_impact.ipynb        impact.py → baseline→final deltas with ±2·SE
│                                       (10_impact: RUNNABLE, accuracy within noise)
        │
        └──► 11_multimodal.ipynb    DOCUMENTED-only; no data/loader/model/run
                                              (11_multimodal: DESIGN-ONLY, 0 figures)
```

---

# 12. NEXT STEPS (RECOMMENDED ORDER)

1. **Verify SFT/DPO weight divergence** (`sha256sum` + side-by-side inference) — determines whether "DPO contributes 0.00" is real or a data-integrity bug
2. **Grow eval set** from 53 → ~120–150 rows to cut accuracy noise band below observed +0.21 pp delta
3. **Fix GRPO reward defects** (exact-match tolerance, negative `hallucination_penalty`, pin `num_generations`/`max_new_tokens`) before any GRPO run
4. **Fix distillation config** (`prompts_file` → disjoint set, `output_dir` → explicit) before any teacher run
5. **Add retrieval score threshold** in notebook 09 (precision is 33%; 2/3 of retrieved docs are filler)
6. **Add scoring functions** (injection refusal, paraphrase consistency, judge win-rate) — these already exist in `evaluate.py` (Phase 2.13) but need notebook integration
7. **Add CI workflow** — already exists (`.github/workflows/ci.yml`); verify it passes
8. **Consider scale-up** to 0.5B+ model once accuracy delta is certifiable

---

# 12. FILES NOT TO TOUCH (BY DESIGN)

| File | Reason |
|---|---|
| `src/llmpt/models.py` preset definitions | Preset contract is stable; changes affect all stages |
| `src/llmpt/evaluate.py` gate thresholds | 0.6 / 0.5 / 0.3 calibrated; do not lower to pass |
| `notebooks/gen_notebooks.py` | Single source of truth; regenerate notebooks from it, don't hand-edit `.ipynb` |
| `configs/qwen25_0_5b/eval.yaml` gate values | Sync with `compare.yaml`; both must change together |
| `.env` / `.env.example` | Gitignored; contain HF_TOKEN; never commit |
