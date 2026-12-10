# Design notes

Pipeline: seed facts → SFT (LoRA) → DPO → eval gate → INT8 + parity → versioned release → comparison → impact.

- **Reproducible:** every stage is a CLI driven by a YAML config with a fixed seed; the Makefile chains them.
- **Gate before ship:** `llmpt.evaluate` exits non-zero when the gate fails; `llmpt.release` re-checks the report.
- **Open weights only:** Qwen2.5-0.5B-Instruct base (Apache-2.0), optional Qwen2.5-7B judge. No paid APIs.
- **Testable core:** data building, scoring, gate logic, parity maths and release helpers are pure Python/NumPy with unit tests (`pytest`), so CI runs without a GPU.
- **Limits:** small synthetic data and keyword scoring. Extend the eval set to 50-100 rows and add LLM-as-judge before trusting numbers.

## Current measured state (smollm2_135m preset)

| Stage | Artifact | Key measured value | Verdict |
|---|---|---|---|
| data | `data/processed/stats.json` | 189 SFT train / 100 DPO train rows | ✅ |
| sft | `outputs/smollm2_135m/sft/merged/` | loss 1.364 → 0.874, 54.43s | ✅ |
| dpo | `outputs/smollm2_135m/dpo/merged/` | loss 0.684, 48.14s | ✅ |
| eval | `outputs/smollm2_135m/eval/report.json` | acc 0.5263 / refusal 0.8 / hall 0.0566 | ❌ blocked on accuracy |
| quantise | `outputs/smollm2_135m/quantised/parity.json` | overlap 0.6226, size 538→249 MB | ✅ pass |
| prune | `outputs/smollm2_135m/prune/quality_report.json` | a20 at 0.2 → 0.421 acc (0.8 retention) | ⚠️ partial |
| impact | `outputs/smollm2_135m/impact/impact_report.json` | acc +0.2105 (within noise) / refusal +0.8 / hall −0.2453 (measurable) | ✅ |
| compare | `outputs/smollm2_135m/compare/comparison.json` | base 0.3158 / SFT 0.5263 / DPO 0.5263 | ✅ SFT carried gain |
| release | — | all three checkpoints fail gate | ❌ blocked |

## Absences by design

- `grpo_report.json` — GRPO not run: reward defects documented (exact-match numerics, zero `hallucination_penalty`)
- `distill_report.json` — distillation not run: eval leakage (`prompts_file` = gate file) + `output_dir=null`
- `multimodal/report.json` — `DOCUMENTED`-class notebook; 0/5 implementation requirements

## Next steps (recommended order)

1. Verify SFT/DPO weight divergence (`sha256sum` + side-by-side inference) — highest priority
2. Grow eval set from 53 → ~120-150 rows to certify accuracy delta
3. Fix GRPO reward defects before any GRPO run
4. Fix distillation config before any teacher run
5. Add retrieval score threshold (precision is 33%; 2/3 of retrieved docs are filler)
