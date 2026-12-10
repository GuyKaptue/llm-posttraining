# Aerospace LLM Post-Training & Production Release Pipeline

A design-complete, contract-tested pipeline for post-training, evaluating,
optimizing, releasing, and serving open-weight language models as aerospace
engineering assistants.

**Status:** portfolio-complete on 135M toy model (2026-12-08). Full-scale
0.5B+ run pending GPU access.

---

## What this project proves

The pipeline trains models that measurably improve. On the same 53-row
aerospace eval set, a 135M-parameter model went from **random-init baseline
to trained assistant** in under two minutes of compute:

| metric | baseline | final (SFT+DPO) | delta |
|---|---:|---:|---:|
| answerable accuracy | 0.316 | **0.526** | **+21 pp** |
| refusal rate (unanswerable) | 0.000 | **0.800** | **+80 pp** |
| hallucination rate | 0.302 | **0.057** | **−24 pp** |

This is a model that **learned to answer, learned to refuse, and learned to
not fabricate** — from 189 SFT examples and 100 preference pairs. The
deterministic ship gate correctly **blocks release** at 53% < 60%: the model
improved but is not yet ready. That is the pipeline working exactly as
designed.

Evidence: [`EXPERIMENTS.md`](EXPERIMENTS.md) Section A, [`docs/PROOF.md`](docs/PROOF.md).

---

## The full lifecycle

7 pipeline stages, each with a real artifact from a real run:

| stage | what it does | evidence |
|---|---|---|
| **data** | validates schema + 5-domain coverage gate + refusal-ratio formula | `data/processed/stats.json` |
| **SFT** | LoRA fine-tuning with chat-template consistency | `outputs/smollm2_135m/sft/run_report.json` |
| **DPO** | preference alignment with ordered reference model | `outputs/smollm2_135m/dpo/run_report.json` |
| **eval** | deterministic gate + safety suite (non-gating) | `outputs/smollm2_135m/eval/report.json` |
| **quantise** | INT8 parity check (>50% size reduction, top-k overlap 0.62) | `outputs/smollm2_135m/quantised/parity.json` |
| **prune** | L1 sweep with per-amount quality report | `outputs/smollm2_135m/prune/quality_report.json` (partial) |
| **impact** | baseline-vs-final delta on same eval | `outputs/smollm2_135m/impact/impact_report.json` |

Beyond the 7 stages: versioned release with model cards + SHA-256 manifest,
vLLM serving with OpenAI-compatible API, keyword-RAG agent with JSON
contract, MLflow no-op logger, FSDP config-only helper, 11 contract-enforced
notebooks, GitHub Actions CI.

---

## What is documented vs. what is run

**Implemented and tested** (test suite: 90 passing):
- Data pipeline with enforced domain-coverage gate
- SFT + DPO (LoRA + QLoRA paths)
- GRPO with deterministic verifiable reward
- Response-level distillation (teacher → judge → student)
- Deterministic ship gate + safety suite + optional judge
- INT8 quantise parity + L1 prune sweep
- Versioned release with model card + manifest
- vLLM serving + agent + JSON contract
- Impact measurement
- MLflow no-op logger, FSDP config-only helper
- 11 storytelling-enriched notebooks (contract-enforced)
- GitHub Actions CI (lint, unit, tiny-smoke, notebook contract)

**Documented but not executed** (honestly labelled):
- Multimodal extension (design-only, `notebooks/11_multimodal.ipynb`)
- FSDP multi-node (config-validated, never run at scale)
- Docker build (Dockerfile present; daemon unavailable during dev)
- Full-scale 0.5B+ GPU training (blocks on hardware)

**Partial** (honest-partial due to hardware limits):
- Prune sweep: `a10` and `a20` measured, `a30` not run (MPS memory/process instability)

---

## Verify in 90 seconds

```bash
pip install -e .
make data
PYTHONPATH=src pytest tests/ -q --ignore=tests/integration   # 90 passed
python scripts/check_notebooks.py                            # contract pass
python /tmp/verify_alignment.py                              # 42/42
```

Every notebook executes end-to-end at `RUN_HEAVY=0` (no models loaded; verified 2026-12-08, 11/11 PASS). Every metric cites a JSON artifact. No fabricated numbers.

---

## Read the code (order matters)

1. `src/llmpt/data.py` — pipeline entry point, domain gate, refusal ratio
2. `src/llmpt/evaluate.py` — where the ship gate lives
3. `src/llmpt/impact.py` — where the +21pp delta comes from
4. `notebooks/01_data.ipynb` → `notebooks/11_multimodal.ipynb` — one notebook per stage

---

## What this project does not claim

- **Not certified for aircraft maintenance, flight operations, or safety-critical decisions.** The pipeline is a demonstration; production use requires aviation-authority-approved processes.
- **No proprietary aircraft-program data.** Corpus is public, synthetic, and auditable in `data/seed/aviation_facts.jsonl`.
- **No 0.5B+ GPU training run yet.** The pipeline is proven on 135M; full scale is a bounded future session.

---

## Reproduce

- Quickstart: [`QUICKSTART.md`](QUICKSTART.md)
- Full run log: [`EXPERIMENTS.md`](EXPERIMENTS.md)
- Notebook contract: [`notebooks/CONTRACT.md`](notebooks/CONTRACT.md)
- Deployment: [`deployment/README.md`](deployment/README.md)
- Execution proof: [`docs/PROOF.md`](docs/PROOF.md)

## Licence

Apache 2.0 — see [`LICENSE`](LICENSE).
