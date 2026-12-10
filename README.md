<h1 align="center">🛩️ llm-posttraining</h1>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11+-blue.svg" alt="Python Version"></a>
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-yellow.svg" alt="License: Apache-2.0"></a>
  <a href="https://jupyter.org/"><img src="https://img.shields.io/badge/notebooks-Jupyter-orange.svg" alt="Jupyter Notebooks"></a>
  <a href="https://www.gnu.org/software/make/"><img src="https://img.shields.io/badge/build-Makefile-lightgrey.svg" alt="Makefile"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.15-red.svg" alt="PyTorch"></a>
  <a href="https://mlflow.org/"><img src="https://img.shields.io/badge/MLflow-3.18-green.svg" alt="MLflow"></a>
  <a href="https://docs.pytest.org/"><img src="https://img.shields.io/badge/pytest-9.1-blueviolet.svg" alt="pytest"></a>
  <a href="https://huggingface.co/docs/transformers/"><img src="https://img.shields.io/badge/Transformers-5.3-yellow.svg" alt="Transformers"></a>
  <a href="https://github.com/huggingface/peft"><img src="https://img.shields.io/badge/PEFT-0.22-blue.svg" alt="PEFT"></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/NumPy-2.4-blue.svg" alt="NumPy"></a>
  <a href="https://matplotlib.org/"><img src="https://img.shields.io/badge/Matplotlib-3.11-orange.svg" alt="Matplotlib"></a>
  <a href="https://www.apple.com/macos/"><img src="https://img.shields.io/badge/macOS-Darwin-lightgrey.svg" alt="macOS"></a>
  <a href="https://pytest.org/"><img src="https://img.shields.io/badge/tests-pytest-green.svg" alt="Tests: pytest"></a>
</p>

<p align="center">
  <em>An auditable post-training pipeline for domain-specific aerospace QA.</em>
</p>

<p align="center">
  <code>v0.2.0</code> · <code>SmolLM2-135M</code> evidence · <code>Apache-2.0</code> · <code>53 measured plots</code> · <code>11 notebooks</code>
</p>

---

## 🎯 Overview

**llm-posttraining** is a reproducible post-training pipeline that takes a
small, auditable seed corpus of aerospace facts and produces every artifact
needed for a training / evaluation / release decision:

- SFT training data (189 rows) and DPO preference pairs
- Deterministic eval set (53 rows: 38 answerable, 15 unanswerable)
- Robustness probes (61 injection + 27 paraphrase)
- Training reports, INT8 parity reports, pruning sweeps
- Release manifests and gates
- Measured baseline-vs-final impact

The pipeline is **small-model first**: the primary evidence-producing run is
`SmolLM2-135M` (135M parameters) on a laptop GPU backend. The same code path
supports any preset (e.g. `Qwen2.5-0.5B`) and is designed for a clean
scale-up when the eval set grows large enough to certify accuracy deltas.

## ✨ What makes this different

1. **Every reported number comes from an artifact.** No cell in the 11
   notebooks prints or plots a value it did not itself generate or load.
2. **The gate is enforced, not advisory.** `03_evaluation` defines
   `accuracy ≥ 0.6 ∧ refusal ≥ 0.5 ∧ hallucination ≤ 0.3`; `05_release`
   cannot override it. All three checkpoints (base / SFT / DPO) fail the
   accuracy gate — the pipeline honestly refuses to ship.
3. **Absence is a first-class state.** Three artifacts (`grpo_report.json`,
   `distill_report.json`, `multimodal/report.json`) are deliberately absent
   because their notebooks' own conclusions forbid producing them without
   fixing documented defects first.
4. **Improvement and readiness are separated.** `10_impact` reports signed
   deltas with ±2·SE bands; `03_evaluation` applies absolute thresholds.
   A model can improve on every metric and still fail the gate — that is
   exactly what happened here.

## 📊 Measured results (this working tree)

| Stage | Metric | Value | Verdict |
|---|---|---:|---|
| **Data** | Seed facts / required domains | 50 / 5 | ✅ 6/domain, gate ≥ 5 |
| | Deterministic rebuild | 3/3 | ✅ SHA-256 match |
| **Training** | SFT runtime | 54.43 s | ✅ |
| | DPO runtime | 48.14 s | ✅ |
| **Eval** | answerable_accuracy | **0.5263** | ❌ gate ≥ 0.6 |
| | refusal_rate | 0.8000 | ✅ gate ≥ 0.5 |
| | hallucination_rate | 0.0566 | ✅ gate ≤ 0.3 |
| **Compression** | INT8 top-k overlap | 0.6226 | ✅ gate ≥ 0.6 |
| | INT8 size | 538 → 249 MB | ✅ −54% |
| | Pruning @ 20% | 0.421 (from 0.526) | ⚠️ −20% accuracy |
| **Release** | Ship verdict | **BLOCKED** | ❌ accuracy |
| **Comparison** | base → SFT accuracy | 0.3158 → **0.5263** | **SFT carried the gain** |
| | SFT → DPO accuracy | 0.5263 → 0.5263 | **DPO added 0.00** |
| | SFT → DPO p50 latency | 1712 → 1627 ms | −85 ms (−5%) |
| **Impact** | accuracy Δ (±2·SE) | +0.2105 (±0.2213) | **within noise** |
| | refusal Δ (±2·SE) | +0.8000 (±0.2066) | **measurable** |
| | hallucination Δ (±2·SE) | −0.2453 (±0.1412) | **measurable** |
| **Serving** | Retrieval precision | 3/9 = 33% | ⚠️ 2/3 filler per query |
| **Multimodal** | Implementation requirements | 0/5 | 🟡 `DOCUMENTED` only |

## 🔍 Key finding — SFT carried the entire quality gain

The comparison artifact (`outputs/smollm2_135m/compare/comparison.json`)
scores base / SFT / DPO on the same 53-row eval file plus 61 injection
probes and 27 paraphrase pairs:

| checkpoint | accuracy | refusal | hallucination | inj. refusal | para. consistency | p50 |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.3158 | 0.0000 | 0.3019 | 0.0000 | 0.7037 | 1712 ms |
| **SFT** | **0.5263** | **0.8000** | **0.0566** | **0.8689** | 0.4815 | ~1712 ms |
| DPO | 0.5263 | 0.8000 | 0.0566 | 0.8689 | 0.4815 | 1627 ms |

**SFT produced every quality and robustness improvement** (`+21 pp`
accuracy, `+80 pp` refusal, `−24.5 pp` hallucination, `+86.9 pp` injection
refusal). **DPO added 0.00 on quality**, only improving latency by 85 ms.

> **⚠️ Open question.** SFT and DPO share *bit-identical* values on all five
> quality/robustness metrics. This is plausible with `lr=5e-6`, `epochs=1`,
> and only 189 DPO pairs — the weight change can be small enough that greedy
> eval produces identical outputs. But it is also the signature of a merge
> or scoring bug. Verify by comparing the safetensors hashes of the two
> `merged/` directories — if they differ, run 3 raw prompts through both
> checkpoints.

## 📦 Repository structure

```
llm-posttraining/
├── README.md                    # ← this file
├── CONTRACT.md                  # notebook folder contract
├── QUICKSTART.md                # 5-minute smoke path
├── EXPERIMENTS.md               # measured / TBD experiment log
├── Makefile                     # data, sft, dpo, eval, impact, release
│
├── notebooks/                   # 11 notebooks — see notebooks/README.md
│   ├── README.md
│   ├── gen_notebooks.py         # source of truth — .ipynb are generated
│   ├── 01_data.ipynb
│   ├── 02_sft_dpo.ipynb
│   ├── 03_evaluation.ipynb
│   ├── 04_quantisation.ipynb
│   ├── 05_release.ipynb
│   ├── 06_comparison.ipynb
│   ├── 07_grpo.ipynb
│   ├── 08_distillation.ipynb
│   ├── 09_serving_agent.ipynb
│   ├── 10_impact.ipynb
│   └── 11_multimodal.ipynb
│
├── src/llmpt/                   # library
│   ├── data.py                  # seed loaders, prompt libs, builders
│   ├── models.py                # preset resolution, tokenizer, loaders
│   ├── config.py                # YAML loader, warmup kwargs shim
│   ├── sft.py / dpo.py          # training runners
│   ├── merge_adapter.py         # LoRA merge step
│   ├── evaluate.py              # is_refusal, score_row, aggregate, check_gate
│   ├── judge.py                 # LLM-as-judge template + parse_score
│   ├── quantise.py / prune.py   # INT8 and L1 pruning
│   ├── release.py               # rules, sha256, card template
│   ├── grpo.py / distill.py     # reward function, teacher→student
│   ├── serve.py / agent.py      # vLLM cmd, retrieve, ANSWER_SCHEMA
│   ├── impact.py / compare.py   # deltas and 3-checkpoint comparison
│   └── multimodal.py            # NOT IMPLEMENTED (11_multimodal is design-only)
│
├── configs/<preset>/            # 11 YAML files per preset
├── data/                        # seed, eval, agent, processed
├── outputs/<preset>/            # sft, dpo, eval, quantised, prune, impact, compare, …
├── releases/                    # empty until a checkpoint passes the gate
├── tests/                       # pytest suite (unit + integration)
└── scripts/
    ├── check_notebooks.py       # enforces CONTRACT.md in CI
    └── gen_notebooks.py         # → same as notebooks/gen_notebooks.py
```

## ⚡ Quick start

```bash
# 1. Install
pip install -e .

# 2. Build all data artifacts (from the 50-fact seed)
make data

# 3. Optional — run a fast smoke test with the shipped artifacts
pytest tests/ -q --ignore=tests/integration
python scripts/check_notebooks.py

# 4. Open the notebooks
jupyter lab notebooks/
```

For the full pipeline (needs GPU):

```bash
python -m llmpt.sft      --config configs/qwen25_0_5b/sft.yaml
python -m llmpt.merge_adapter --config configs/qwen25_0_5b/merge_sft.yaml
python -m llmpt.dpo      --config configs/qwen25_0_5b/dpo.yaml
python -m llmpt.merge_adapter --config configs/qwen25_0_5b/merge_dpo.yaml
python -m llmpt.evaluate --config configs/qwen25_0_5b/eval.yaml
python -m llmpt.compare  --config configs/qwen25_0_5b/compare.yaml
python -m llmpt.impact   --config configs/qwen25_0_5b/impact.yaml
python -m llmpt.release  --config configs/qwen25_0_5b/release.yaml
```

## 🔬 Pipeline stages

```
seed facts ──► 01_data ──► SFT/DPO/eval/robustness artifacts
                                    │
                                    ├──► 02_sft_dpo ──► merged checkpoints
                                    │                        │
                                    │                        ├──► 03_evaluation ──► gate verdict
                                    │                        │                        │
                                    │                        │                        ├──► 04_quantisation
                                    │                        │                        ├──► 05_release
                                    │                        │                        ├──► 06_comparison
                                    │                        │                        └──► 10_impact
                                    │                        │
                                    │                        └──► 09_serving_agent
                                    │
                                    ├──► 07_grpo         (reward audit — no run)
                                    ├──► 08_distillation (config audit — no run)
                                    └──► 11_multimodal   (design only)
```

Each stage reads saved artifacts through a `find_artifact()` resolver that
prefers `PRESET` then falls back to any preset. This is why evidence produced
on `SmolLM2-135M` still renders cleanly when `PRESET=Qwen2.5-0.5B`.

## ⚠️ Known limitations & open questions

**Accuracy is not certifiable at the current eval size.** `n=38` answerable
rows gives `±2·SE = ±22.1 pp`; the observed `+21.1 pp` accuracy delta does
not exceed that band. The refusal and hallucination deltas do — they are
measurable, and they carry the pipeline's business case.

**SFT / DPO identical quality metrics — needs spot-check.** All five
quality/robustness metrics are bit-identical between SFT and DPO. This can
be legitimate (small DPO weight change with `lr=5e-6`, `epochs=1`), but is
also the signature of a merge or scoring bug. See the note under "Key
finding" above for the recommended verification.

**DPO hyperparameters are aggressive.** `beta=0.1`, `lr=5e-6`, `epochs=1`,
and 189 preference pairs produce almost no quality change. Either DPO
needs more data, more epochs, or a higher learning rate — or the SFT
baseline already captures the available signal.

**Cost per 1,000 requests is null.** `cost_price_per_hour` was not
configured for the run that produced the impact report. Any cost figure
must be recomputed after a real deployment.

**Three artifacts are absent by design** — `grpo_report.json` (reward
defects), `distill_report.json` (eval-leakage config defect),
`multimodal/report.json` (0/5 implementation requirements). Each absence is
the honest state its notebook's conclusion demands. Do not "fill" them by
running the pipeline in its current defective state — fix the defects first.

**Retrieval precision is 33%.** `09_serving_agent` §8.2 measures 3/9
retrieved docs as top-1. Two-thirds of every prompt is filler. Add a
score threshold or a top-1 policy before exposing the endpoint.

## 📓 Notebooks

See [`notebooks/README.md`](notebooks/README.md) for the full inventory,
artifact state table, and per-notebook contract. Quick reference:

| # | Notebook | Status |
|---|---|---|
| 01 | `01_data.ipynb` | ✅ measured |
| 02 | `02_sft_dpo.ipynb` | ✅ measured |
| 03 | `03_evaluation.ipynb` | ✅ measured |
| 04 | `04_quantisation.ipynb` | ✅ measured |
| 05 | `05_release.ipynb` | ✅ measured |
| 06 | `06_comparison.ipynb` | ✅ measured (SFT carries the gain) |
| 07 | `07_grpo.ipynb` | 🟡 absent by design |
| 08 | `08_distillation.ipynb` | 🟡 absent by design |
| 09 | `09_serving_agent.ipynb` | ✅ measured |
| 10 | `10_impact.ipynb` | ✅ measured |
| 11 | `11_multimodal.ipynb` | 🟡 `DOCUMENTED` only |

## 🔒 License & access

**Code** — Apache-2.0 (compatible with the default `Qwen/Qwen2.5-0.5B-Instruct`
preset). See `LICENSE` for the full text.

**Data** — All seed, eval, and corpus files are self-authored. No proprietary
documentation, no real aircraft tail numbers, no operational or personnel
data.

**Checkpoints** — Not committed. Reproducible from `src/` + seed via the
commands in "Quick start".

**Releases** — `releases/` remains empty until a checkpoint passes the eval
gate. None has passed in this working tree.

**Live serving** — `09_serving_agent` requires a running vLLM instance; none
is deployed.

## 📚 How to cite

If you use this pipeline in a publication or a derivative project:

> *llm-posttraining: an auditable post-training pipeline for aerospace
> QA. Notebooks 01–11, 2026-12 working tree. Base model:
> Qwen2.5-0.5B-Instruct (Apache-2.0). Evidence produced on SmolLM2-135M.*

A `CITATION.cff` is not yet present; add it before public release.

## 🙏 Acknowledgements

- **Qwen2.5-0.5B-Instruct** (Alibaba) — Apache-2.0, default preset.
- **SmolLM2-135M** (HuggingFace) — Apache-2.0, evidence preset.
- **Qwen2.5-7B-Instruct** — planned teacher for distillation.
- **transformers**, **trl**, **peft** — training stack.
- **vLLM** — serving stack.
- **numpy**, **matplotlib** — figure stack.

## 🤝 Contributing

1. Follow the notebook contract in [`CONTRACT.md`](CONTRACT.md). Every cell
   needs a `RUN CLASS:` tag; every code cell needs a preceding markdown cell.
2. `notebooks/*.ipynb` are **generated** from `notebooks/gen_notebooks.py`.
   Edit the generator, re-run it, and commit both.
3. Every conclusion must cite an executed cell or a loaded artifact — see
   the honesty invariants in [`notebooks/README.md`](notebooks/README.md)
   §7.6.
4. PRs must pass `pytest`, `python scripts/check_notebooks.py`, and the CI
   notebook execution.

## 🔗 See also

- [`notebooks/README.md`](notebooks/README.md) — notebook inventory & artifact contract
- [`CONTRACT.md`](CONTRACT.md) — the notebook folder contract
- [`QUICKSTART.md`](QUICKSTART.md) — 5-minute smoke path
- [`EXPERIMENTS.md`](EXPERIMENTS.md) — measured / TBD experiment log
- [`deployment/README.md`](deployment/README.md) — Dockerfile + serving notes
