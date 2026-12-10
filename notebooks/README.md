# 📓 notebooks/ — llm-posttraining notebook series

*An 11-notebook series documenting the full post-training pipeline:
Seed → SFT → DPO → Eval → Ship Gate → Release → Comparison → GRPO →
Distillation → Serving → Impact → Multimodal.*

> **Scope.** This README documents the `notebooks/` folder only. For
> project-level docs, see the root `README.md`, `CONTRACT.md`,
> `QUICKSTART.md`, and `EXPERIMENTS.md`. This file is a map of what each
> notebook does, what artifact it consumes and produces, and what honesty
> contract it must honour.

---

## 🎯 Overview

Eleven Jupyter notebooks form one analytical narrative. Each notebook's
conclusion is backed by cells it actually executes — `ALWAYS` cells,
`ARTIFACT` cells that read saved reports, and (in `02` and `09`) `GPU`
cells gated by `RUN_HEAVY=1`. `11_multimodal` is `DOCUMENTED`-class
throughout: it is design, not implementation.

**Current pipeline state (measured):** the tuned model improved measurably
over its base on refusal and hallucination, but the eval gate blocks ship
on accuracy. The comparison artifact shows SFT carried the entire quality
gain (base 0.3158 → SFT 0.5263) and DPO added 0.00 on quality while
improving p50 latency by 85 ms. The evidence justifies scale-up, not
release.

## 📋 Notebook inventory

| # | Notebook | Status | Purpose | Primary evidence |
|---|---|---|---|---|
| 01 | `01_data.ipynb` | `[measured]` | Domain-coverage gate, seed → eval/safety sets | `data/processed/stats.json`, `data/eval/custom_eval.jsonl` |
| 02 | `02_sft_dpo.ipynb` | `[measured]` | SFT (LoRA) + DPO, merged checkpoints | `outputs/smollm2_135m/{sft,dpo}/merged` + `run_report.json` |
| 03 | `03_evaluation.ipynb` | `[measured]` | Eval gate: accuracy/refusal/hallucination | `outputs/smollm2_135m/eval/report.json` |
| 04 | `04_quantisation.ipynb` | `[measured]` | INT8 parity, L1 pruning sweep | `outputs/smollm2_135m/{quantised,prune}/` |
| 05 | `05_release.ipynb` | `[measured]` | Governance rules, model card, ship decision | `check_release_rules` clean; **BLOCKED** on accuracy |
| 06 | `06_comparison.ipynb` | `[measured]` | Base vs SFT vs DPO comparison | `outputs/smollm2_135m/compare/comparison.json` |
| 07 | `07_grpo.ipynb` | `[measured]` | GRPO reward walkthrough (no training run) | `src/llmpt/grpo.py`, `tests/test_grpo.py` |
| 08 | `08_distillation.ipynb` | `[measured]` | Distillation design: dedup, drop taxonomy | design audit; **no run** (see absences) |
| 09 | `09_serving_agent.ipynb` | `[measured]` | vLLM serve command, RAG JSON contract | `src/llmpt/serve.py`, `src/llmpt/agent.py` |
| 10 | `10_impact.ipynb` | `[measured]` | Baseline → final deltas with ±2·SE | `outputs/smollm2_135m/impact/impact_report.json` |
| 11 | `11_multimodal.ipynb` | `[documented]` | Multimodal design-only | design spec only |

**Status legend.** `[measured]` = value from a saved artifact produced by
an executed run. `[documented]` = design-only. Notebooks 01–10 are
CPU-executed and measured. Notebook 11 is `DOCUMENTED`-class: it specifies
the multimodal extension but produces no measured output, per its own §9
conclusion ("Do not market multimodal capability").

## 📊 Artifact state (honest)

| Artifact | Path | Present? | Reason |
|---|---|---|---|
| Eval report | `outputs/smollm2_135m/eval/report.json` | ✅ | Measured by `03_evaluation` |
| Parity report | `outputs/smollm2_135m/quantised/parity.json` | ✅ | Measured by `04_quantisation` |
| Impact report | `outputs/smollm2_135m/impact/impact_report.json` | ✅ | Measured by `10_impact` |
| Comparison report | `outputs/smollm2_135m/compare/comparison.json` | ✅ | Measured by `06_comparison` (base/SFT/DPO on same 53-row eval) |
| GRPO report | `outputs/smollm2_135m/grpo/grpo_report.json` | ❌ **by design** | `07_grpo` §11: "Do not run GRPO on the 135M proof" |
| Distillation report | `outputs/smollm2_135m/distill/distill_report.json` | ❌ **by design** | `08_distillation` §11: eval-leakage + `output_dir=null` defects |
| Multimodal report | `outputs/*/multimodal/report.json` | ❌ **by design** | `11_multimodal` is `DOCUMENTED`-class, 0/5 requirements present |

## 🚫 Absence policy

Three artifacts are **deliberately absent**, and each absence is the honest
state its notebook's conclusion demands:

1. **`grpo_report.json`** — `07_grpo` §11 documents two reward defects
   (exact-match numerics; zero `hallucination_penalty`). Running GRPO
   against this reward would produce evidence of a broken experiment, not
   evidence the pipeline works. Do not run until reward defects are fixed
   and `num_generations`/`max_new_tokens` are pinned.

2. **`distill_report.json`** — `08_distillation` §11 names two config
   defects (`prompts_file` points at the eval file — eval leakage;
   `output_dir` is null). Running distillation with the current config
   produces a leaked-eval artifact. Fix config first; a run with the
   fixed config is a separate project.

3. **`multimodal/report.json`** — `11_multimodal` is `DOCUMENTED`-class
   throughout. 0/5 implementation requirements present. Producing a
   report would require implementing the entire multimodal feature — a
   project, not a fix.

**Do not "fill" these absences by running the pipeline in its current
defective state.** Each absence is a documented design decision, not a
missing piece.

## 📊 Comparison artifact — the new finding

The `comparison.json` produced by `06_comparison` scores base / SFT / DPO
on the same 53-row eval plus 61 injection probes and 27 paraphrase pairs:

| checkpoint | accuracy | refusal | hallucination | inj. refusal | para. consistency | p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.3158 | 0.0000 | 0.3019 | 0.0000 | 0.7037 | 1712 |
| **SFT** | **0.5263** | **0.8000** | **0.0566** | **0.8689** | 0.4815 | ~1712 |
| DPO | 0.5263 | 0.8000 | 0.0566 | 0.8689 | 0.4815 | 1627 |

**Key finding.** SFT carried the entire quality gain. DPO added 0.00 on
all five quality/robustness metrics and only improved p50 latency by
85 ms (−5%).

> **⚠️ Open question.** SFT and DPO share bit-identical values on all five
> metrics. This is plausible with `lr=5e-6`, `epochs=1`, `beta=0.1`, and
> 189 DPO pairs — the weight change can be small enough that greedy eval
> produces identical outputs. But it is also the signature of a merge or
> scoring bug. Verify by comparing the safetensors hashes of the two
> `merged/` directories — if they differ, run 3–5 raw prompts through
> both checkpoints.

## 🔬 Cell contract (per notebook)

Every cell in every notebook is tagged with exactly one run-class:

| Tag | Meaning | Executes in CI |
|---|---|---|
| `ALWAYS` | Runs without GPU, model download, or heavy compute | ✅ Every push |
| `ARTIFACT` | Reads a saved artifact; prints produce-command when absent | ✅ Skips cleanly |
| `GPU` | Requires `RUN_HEAVY=1` + CUDA | ⚙️ Optional, gated |
| `DOCUMENTED` | Design only — never executed | ❌ Never |

**Invariant.** No cell may print, plot, or assert a value the notebook
cannot back with either (a) an artifact it loads or (b) a computation it
executes. When an artifact is absent, the `ARTIFACT` cell prints the exact
command that would produce it. No synthetic charts, no placeholders, no
"expected" values.

## 🔗 Dependency graph

```
01_data (creates seed/eval/SFT/DPO/robustness artifacts)
   │
   ├──► 02_sft_dpo   (produces sft/ + dpo/merged + run reports)
   │       │
   │       ├──► 03_evaluation  (gate verdict from eval/report.json)
   │       │       │
   │       │       ├──► 04_quantisation   (parity + pruning)
   │       │       ├──► 05_release        (blocked on gate)
   │       │       ├──► 06_comparison     (base/SFT/DPO — 3 rows now present)
   │       │       └──► 10_impact         (base vs final deltas)
   │       │
   │       ├──► 07_grpo         (reward audit; no run)
   │       └──► 08_distillation (config audit; no run)
   │
   ├──► 09_serving_agent (independent — API contract, no gate)
   │
   └──► 11_multimodal  (documented only)
```

## 📈 Generated visualisations

| Notebook | New figures | Class |
|---|---:|---|
| 01_data | 3 | ALWAYS / ARTIFACT |
| 02_sft_dpo | 1 | ALWAYS / ARTIFACT |
| 03_evaluation | 12 | ALWAYS / ARTIFACT |
| 04_quantisation | 7 | ALWAYS / ARTIFACT |
| 05_release | 5 | ALWAYS / ARTIFACT |
| 06_comparison | 8 | ALWAYS / ARTIFACT |
| 07_grpo | 5 | ALWAYS |
| 08_distillation | 5 | ALWAYS |
| 09_serving_agent | 3 | ALWAYS |
| 10_impact | 4 | ARTIFACT |
| 11_multimodal | 0 | — |
| **Total** | **53** | across 10 measured notebooks |

Notebook 11 retains zero figures by design.

## 🧭 Reviewer path

1. `pip install -e .`
2. `make data`
3. `PYTHONPATH=src python -m pytest tests/ -q --ignore=tests/integration`
4. `python scripts/check_notebooks.py`
5. Read `01_data` → `10_impact` in order. `06_comparison` now shows the
   authoritative three-row comparison (the SFT row is present, so the
   SFT-vs-DPO attribution is measurable).
6. Read `11_multimodal` last — it is design-only and makes no measured
   claims.

## 🛡️ Honesty invariants (§7.6)

Every notebook conclusion makes claims only about values its own cells
produce. No figure plots a value the source does not contain. No
artifact-gated cell fabricates missing data — each prints its
produce-command message instead.

- `01_data` §24: every reported count comes from an executed cell.
- `02_sft_dpo` §19: "Do not tune hyperparameters on this dataset."
- `03_evaluation` §18: "Do not lower the 0.6 accuracy threshold."
- `05_release` §12: "Do not release this checkpoint."
- `07_grpo` §11: reward defects named; no run executed.
- `08_distillation` §11: leakage and `output_dir=null` named.
- `09_serving_agent` §16: "No latency or cost is reported without a
  running server."
- `10_impact` §11: "The headline accuracy gain is not yet proven."
- `11_multimodal` §9: "Do not market multimodal capability."

A future notebook that contradicts one of these without an
artifact-backed reversal is out of contract.

## 🔗 See also

- [`../README.md`](../README.md) — project overview, results, known limitations
- [`../CONTRACT.md`](../CONTRACT.md) — the notebook folder contract
- [`../QUICKSTART.md`](../QUICKSTART.md) — 5-minute smoke path
- [`../EXPERIMENTS.md`](../EXPERIMENTS.md) — measured / TBD experiment log
- [`../deployment/README.md`](../deployment/README.md) — Dockerfile + serving notes
