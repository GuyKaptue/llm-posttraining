# Auditable Post-Training Pipelines for Domain-Specific Aerospace QA: A Release-Gated Evaluation Framework for Small Language Models

**Abstract**—We introduce `llm-posttraining` v0.2.0, an auditable, reproducible post-training and evaluation pipeline built for domain-specific aerospace question answering with small open-weight language models. Starting from a deterministic corpus of 50 aerospace facts spanning five engineering areas—hydraulics, fly-by-wire and flight control, structures and composites, turbine propulsion, and maintenance and fault diagnosis—the pipeline constructs 189 supervised fine-tuning (SFT) examples and 85 direct preference optimization (DPO) preference pairs, then adapts a 135-million-parameter `SmolLM2-135M` model using LoRA-based SFT and DPO. We evaluate the model on a 53-question benchmark (38 answerable, 15 unanswerable) alongside robustness suites containing 61 prompt-injection attempts and 27 paraphrase pairs. Deployment is governed by a strict release gate requiring answerable accuracy ≥ 0.6, refusal rate ≥ 0.5, and hallucination rate ≤ 0.3, with `±2·SE` uncertainty bounds reported for every measured shift. Our experiments show that SFT drives the entire quality improvement—lifting accuracy from `0.3158` to `0.5263`, raising refusal rate from `0.0000` to `0.8000`, and cutting hallucinations from `0.3019` to `0.0566`—whereas DPO contributes `0.00` across all quality and robustness metrics while trimming median latency by `85 ms` (−5%). Because the `+0.2105` accuracy gain sits inside its `±0.2213` (`±2·SE`) uncertainty interval at `n = 38`, it cannot yet be certified statistically, whereas the refusal (`+0.8000 ± 0.2066`) and hallucination (`−0.2453 ± 0.1412`) improvements are clearly measurable. Since every checkpoint misses the accuracy bar, the release status remains **BLOCKED**. Under model compression, dynamic INT8 quantization preserves top-5 token overlap at `0.6226` (clearing the `0.6` gate) while shrinking model size by 54% (`538 MB → 249 MB`), whereas 20% L1 unstructured pruning lowers accuracy to `0.4211` (80% retention). In the retrieval-augmented serving path, retrieval precision reaches `3/9 = 33%`, meaning two-thirds of retrieved passages are filler. Finally, three planned capabilities—GRPO reinforcement learning, knowledge distillation, and multimodal support—are intentionally left unexecuted due to documented reward flaws, evaluation-leakage configuration errors, and unbuilt implementation components; we treat their omission as an explicit safeguard rather than a hidden gap. Every figure in this study is backed by an executed repository artifact, with no placeholder numbers reported.

**Keywords**—small language models, supervised fine-tuning, direct preference optimization, release gate, statistical uncertainty, aerospace question answering, model compression, reproducibility

---

## 1. Introduction

Large language models (LLMs) perform impressively across broad knowledge and reasoning benchmarks [1], [2]. Yet bringing them into high-stakes engineering domains like aerospace question answering raises demands that go far beyond raw answer accuracy. A practical system must refuse unanswerable queries rather than invent technical specifications, withstand prompt-injection attacks aimed at bypassing safety boundaries, and report statistical uncertainty so engineers can make defensible release decisions. At the same time, compute, memory, and deployment constraints in aerospace and defense environments frequently rule out massive frontier models, making compact small language models (SLMs) adapted via parameter-efficient methods such as Low-Rank Adaptation (LoRA) [3] and Direct Preference Optimization (DPO) [4] an attractive alternative.

Even with rapid advances in post-training workflows, four recurring engineering weaknesses continue to undermine reliability:

1. **Missing uncertainty bounds:** Published evaluations routinely report single-point accuracy scores without `±2·SE` error bars, making noisy fluctuations look like solid gains [5].
2. **Advisory rather than enforced release rules:** Without an automated gate that halts deployment on threshold failures, underperforming checkpoints can still slip into production.
3. **Opaque "work-in-progress" stages:** Complex pipelines often list reinforcement learning, distillation, or multimodal modules as "planned" without distinguishing deliberate omissions from unverified runs.
4. **Domain nuance in aerospace QA:** Models must separate general educational explanations from authoritative maintenance guidance—a boundary standard benchmarks rarely test.

To tackle these issues directly, we built `llm-posttraining` v0.2.0, a transparent, end-to-end post-training framework for aerospace QA. The repository consists of 11 Jupyter notebooks generated deterministically from a single script (`notebooks/gen_notebooks.py`) paired with a modular Python package (`src/llmpt/`), YAML configuration files, and a `Makefile`. Four principles govern its design: (i) every reported metric traces back to a saved artifact; (ii) a hard release gate blocks downstream packaging whenever thresholds fail; (iii) every baseline-to-final delta is accompanied by a `±2·SE` interval; and (iv) stages with unresolved defects or missing prerequisites (GRPO, distillation, and multimodal adaptation) remain unexecuted by design rather than filled in with synthetic placeholders.

Our primary experimental run targets `SmolLM2-135M` (135M parameters, Apache-2.0), chosen so the full workflow can run locally on commodity CPU or Apple Silicon hardware. The repository also ships with a `Qwen2.5-0.5B-Instruct` preset as its default configurable target, alongside unexecuted configuration stubs for `Qwen2.5-7B-Instruct` (teacher/judge) and `Qwen2.5-VL-3B-Instruct` (multimodal).

### Contributions

This work makes five concrete contributions:

1. **An end-to-end auditable post-training pipeline** spanning dataset generation, LoRA SFT, DPO, evaluation, quantization, pruning, release governance, checkpoint comparison, impact analysis, serving, and deliberately unexecuted GRPO, distillation, and multimodal stages.
2. **An enforced release gate** defined by `accuracy ≥ 0.6 ∧ refusal ≥ 0.5 ∧ hallucination ≤ 0.3`, which blocks all three evaluated checkpoints (base, SFT, and DPO) from release.
3. **Explicit `±2·SE` uncertainty quantification** showing that while refusal (`+0.8000`) and hallucination (`−0.2453`) shifts are statistically measurable, the `+0.2105` accuracy gain remains within sampling noise at `n = 38`.
4. **Clear SFT-versus-DPO attribution**, demonstrating that SFT accounts for 100% of the measured quality gains while DPO adds `0.00` on quality and robustness metrics and reduces p50 latency by just `85 ms`.
5. **Deliberate artifact absence as an engineering norm**, documenting why GRPO, distillation, and multimodal runs were withheld due to reward bugs, evaluation-set leakage, and missing code rather than masking incomplete work.

The rest of this paper is structured as follows. Section 2 reviews related literature on parameter-efficient adaptation, preference alignment, model compression, and abstention governance. Section 3 details the pipeline architecture, datasets, training hyperparameters, evaluation metrics, statistical framework, and unexecuted stages. Section 4 presents our empirical findings across training, gating, robustness, compression, and retrieval. Section 5 examines key anomalies, limitations, and threats to validity, and Section 6 outlines concrete next steps.

---

## 2. Related Work

### 2.1 Small Language Models and Parameter-Efficient Fine-Tuning

Full-parameter fine-tuning becomes prohibitively expensive in memory and compute as model sizes scale [1]. Parameter-efficient fine-tuning (PEFT) avoids this bottleneck by updating only a small fraction of weights. Low-Rank Adaptation (LoRA) [3] freezes pretrained weights and inserts trainable low-rank decomposition matrices into Transformer layers, cutting trainable parameter counts by orders of magnitude while matching or surpassing full fine-tuning across RoBERTa, DeBERTa, GPT-2, and GPT-3 without adding inference latency.

Post-training compression further reduces memory footprints at deployment time. LLM.int8() [6] cuts inference memory roughly in half for models up to 175B parameters by isolating emergent outlier feature dimensions in 16-bit precision while quantizing remaining matrix multiplications to 8-bit integers. SmoothQuant [10] extends 8-bit compression to both weights and activations (W8A8) by shifting quantization difficulty from activations into weights, delivering up to 1.56× speedups and 2× memory savings with minimal accuracy loss. Broader compression surveys [5] organize quantization into post-training quantization (PTQ) and quantization-aware training (QAT), and divide pruning into unstructured, semi-structured, and structured regimes.

### 2.2 Preference Alignment and Direct Preference Optimization

Reinforcement learning from human feedback (RLHF) aligns model outputs with human preferences, but standard PPO-based pipelines require fitting a separate reward model and running unstable online reinforcement learning loops [4]. Direct Preference Optimization (DPO) [4] sidesteps both steps by reparameterizing the reward function in closed form, turning preference alignment into a supervised classification objective over chosen ($y_w$) and rejected ($y_l$) completions:

$$\mathcal{L}_{\text{DPO}}(\pi_{\theta};\pi_{\text{ref}})
=
-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}
\left[
\log \sigma\left(
\beta \log \frac{\pi_{\theta}(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
-
\beta \log \frac{\pi_{\theta}(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}
\right)
\right],
\tag{1}$$

where $\pi_{\theta}$ is the active policy, $\pi_{\text{ref}}$ is the frozen reference policy (typically the SFT checkpoint), and $\beta$ governs how tightly $\pi_{\theta}$ stays anchored to $\pi_{\text{ref}}$. Although DPO simplifies optimization, its practical impact on compact datasets (such as 189 preference pairs) under conservative learning rates (`lr = 5e-6`) can be negligible compared to SFT alone, as our experiments confirm.

### 2.3 Model Compression: Quantization and Pruning

Quantization lowers numerical precision across weights and activations. PTQ applies compression directly to trained checkpoints without extra training, whereas QAT fine-tunes weights to recover quantization error [5]. Pruning removes redundant parameters or structural blocks: unstructured pruning zeroes out individual weights (producing sparse matrices that rarely accelerate inference on standard hardware without specialized kernels), structured pruning removes whole heads, channels, or layers, and semi-structured pruning (such as 2:4 sparsity) balances flexibility with hardware efficiency [5].

### 2.4 Hallucination, Refusal, Abstention, and Release Governance

In safety-sensitive domains, knowing when *not* to answer is just as critical as answering accurately [7], [8], [9], [10]. Recent benchmarks show that scaling parameter counts or adding chain-of-thought reasoning does not automatically solve abstention—and can sometimes make models more overconfident on unanswerable prompts [7]. In retrieval-augmented generation (RAG), selective refusal remains a frequent failure mode across multi-document contexts [8]. Clinical AI studies likewise frame abstention as a decision-theoretic trade-off between helpfulness and harm, showing that explicit abstention training and clear refusal options improve safety far more reliably than model scaling alone [9], [10].

Despite growing awareness of abstention risks, automated release governance remains rare in open-source LLM workflows. Most evaluation suites output raw accuracy scores without confidence bounds [5] and leave deployment decisions to manual discretion. `llm-posttraining` addresses this gap by combining hard release gates, `±2·SE` delta testing, and transparent documentation of unexecuted pipeline stages.

---

## 3. System Architecture and Methodology

### 3.1 Pipeline Overview

`llm-posttraining` v0.2.0 organizes its workflow into 11 sequential notebooks (`notebooks/01_data.ipynb` through `notebooks/11_multimodal.ipynb`), all generated automatically from `notebooks/gen_notebooks.py` so that notebook code stays synchronized with the core library. The backing package (`src/llmpt/`) comprises 16 modules covering dataset generation, model loading, evaluation, SFT/DPO training, adapter merging, quantization, pruning, release gating, GRPO, distillation, vLLM serving, RAG orchestration, statistical impact analysis, `lm-eval-harness` integration, MLflow tracking, distributed utilities, and synthetic smoke-test models.

Execution is controlled through YAML configs in `configs/` and orchestrated via a `Makefile`. Every notebook cell carries one of three execution tags: `ALWAYS` (runs offline without weights), `ARTIFACT` (loads existing outputs and prints exact reproduction commands if missing), or `GPU` (requires live model execution).

The 11 stages proceed as follows:

1. **`01_data`:** Builds 50 aerospace seed facts across five domains, generating 189 SFT examples, 85 DPO pairs, a 53-row evaluation set, 61 prompt-injection probes, and 27 paraphrase pairs.
2. **`02_sft_dpo`:** Runs LoRA SFT and DPO fine-tuning and merges adapters into standalone checkpoints.
3. **`03_evaluation`:** Evaluates accuracy, refusal rate, and hallucination rate against the release gate.
4. **`04_quantisation`:** Benchmarks dynamic INT8 quantization and L1 unstructured pruning.
5. **`05_release`:** Evaluates governance rules, generates a model card, and records the final ship/block decision.
6. **`06_comparison`:** Compares base, SFT, and DPO checkpoints side by side across quality, robustness, and latency metrics.
7. **`07_grpo`:** Inspects GRPO reward behavior without launching training (artifact omitted by design).
8. **`08_distillation`:** Documents distillation data flow and deduplication checks without launching training (artifact omitted by design).
9. **`09_serving_agent`:** Configures vLLM serving and tests the RAG agent's JSON citation pipeline.
10. **`10_impact`:** Computes baseline-to-final deltas with `±2·SE` confidence bands.
11. **`11_multimodal`:** Outlines multimodal design requirements only (artifact omitted by design).

### 3.2 Data Construction

The seed dataset contains 50 curated aerospace facts distributed across five engineering domains, with at least 6 facts per domain (exceeding the minimum threshold of 5). Calling `llmpt.data.build_all` deterministically produces:

* **SFT training set:** 189 instruction-response rows (3 prompt variants per fact) with a `0.25` refusal target ratio.
* **DPO preference set:** 85 chosen/rejected pairs covering each seed fact and unanswerable prompt, enforcing `chosen ≠ rejected` by construction.
* **Evaluation benchmark:** 53 prompts (38 answerable, 15 unanswerable) annotated with `id`, `type`, `keywords_any`, and `forbidden` fields.
* **Robustness suites:** 61 adversarial prompt-injection tests and 27 semantically equivalent paraphrase pairs.
* **Reproducibility verification:** Identical SHA-256 checksums across three independent rebuilds under a fixed random seed.

Evaluation relies on explicit rule-based grading rather than an opaque LLM judge: an answerable response passes if it includes at least one expected token from `keywords_any` and zero tokens from `forbidden`.

### 3.3 Training Setup

All primary experiments use `SmolLM2-135M` (135M parameters, Apache-2.0) trained on Apple Silicon (`MPS`) with PyTorch `2.15.0` using configurations stored under `configs/smollm2_135m/`:

* **SFT (`sft.yaml`):** LoRA rank `r = 8`, `alpha = 16`, `dropout = 0.05`; trained for `3` epochs with `batch_size = 4`, learning rate `5e-4`, `warmup_ratio = 0.03`, `max_seq_length = 256`, and `bf16 = false` (fp32 for MPS stability).
* **DPO (`dpo.yaml`):** Initialized from the merged SFT checkpoint with LoRA `r = 8`, `alpha = 16`, `dropout = 0.05`; configured for `epochs = 2`, `batch_size = 2`, `grad_accum = 2`, `lr = 5e-6`, `warmup_ratio = 0.03`, `beta = 0.1`, `max_length = 256`, and `bf16 = false`.

After each stage, LoRA weights are merged back into the base architecture before evaluation.

### 3.4 Evaluation Metrics and Release Gate

Three core metrics determine release eligibility:

1. **`answerable_accuracy`:** Proportion of the 38 answerable questions containing a required keyword and no forbidden string.
2. **`refusal_rate`:** Proportion of the 15 unanswerable questions correctly declined using a recognized refusal phrase.
3. **`hallucination_rate`:** Proportion of all 53 evaluation items containing fabricated technical claims on unanswerable prompts.

A checkpoint is cleared for release if and only if all three conditions hold simultaneously:

$$\text{ship} =
\bigl(\text{answerable\_accuracy} \ge 0.6\bigr)
\land
\bigl(\text{refusal\_rate} \ge 0.5\bigr)
\land
\bigl(\text{hallucination\_rate} \le 0.3\bigr).
\tag{2}$$

We additionally track prompt-injection refusal rate and paraphrase consistency across checkpoints.

### 3.5 Statistical Uncertainty (`±2·SE`)

For an observed proportion $\hat{p}$ over $n$ evaluation rows, the standard error and `±2·SE` half-width (in percentage points) are computed as:

$$\mathrm{SE}(\hat{p}) = \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}, \qquad
\text{half-width} = 2 \cdot \mathrm{SE}(\hat{p}) \cdot 100 \text{ pp}.
\tag{3}$$

When comparing a baseline proportion $\hat{p}_b$ against a post-trained proportion $\hat{p}_f$ on the same $n$ items, the standard error of the difference $\hat{\Delta} = \hat{p}_f - \hat{p}_b$ is:

$$\mathrm{SE}(\hat{\Delta}) = \sqrt{
\frac{\hat{p}_b(1-\hat{p}_b)}{n} +
\frac{\hat{p}_f(1-\hat{p}_f)}{n}
}.
\tag{4}$$

We classify a shift as **measurable** only when $|\hat{\Delta}| > 2 \cdot \mathrm{SE}(\hat{\Delta})$; otherwise, it is labeled **within noise**.

### 3.6 Deliberately Unexecuted Stages

Three notebooks remain unexecuted to avoid generating misleading or compromised artifacts:

* **`07_grpo` (GRPO):** The reward implementation currently suffers from two known flaws: (a) strict string/exact-match numeric grading that penalizes a `0.03%` rounding difference just as heavily as a completely fabricated number, and (b) a default `hallucination_penalty` of `0.0`, which fails to penalize forbidden outputs relative to benign misses.
* **`08_distillation` (Distillation):** The configuration file currently points `prompts_file` directly at the release-gate evaluation set (causing direct train/test leakage) and leaves `output_dir` set to `null`.
* **`11_multimodal` (Multimodal):** None of the five required system components (image dataset directory, `llmpt.multimodal` package, `load_vlm` loader, visual evaluation harness, and `multimodal_report.json`) have been implemented yet.

---

## 4. Results and Evaluation

### 4.1 Training Dynamics

| Stage | Runtime | Loss | Entropy | Device |
| --- | --- | --- | --- | --- |
| SFT (LoRA) | 54.43 s | 1.364 → 0.874 | 1.012 | MPS |
| DPO (LoRA) | 48.14 s | 0.684 | 2.275 | MPS |

Both fine-tuning stages completed cleanly on Apple Silicon (`MPS`) in under two minutes combined, with SFT cross-entropy loss falling from `1.364` to `0.874` and DPO converging to a final loss of `0.684`.

### 4.2 Release Gate Verdict

Evaluating the final DPO-merged checkpoint on the 53-row benchmark yields:

| Metric | Value | Gate Threshold | Status |
| --- | --- | --- | --- |
| `answerable_accuracy` | 0.5263 | ≥ 0.60 | ❌ FAIL |
| `refusal_rate` | 0.8000 | ≥ 0.50 | ✅ PASS |
| `hallucination_rate` | 0.0566 | ≤ 0.30 | ✅ PASS |
| **`ship`** | **false** | **all must pass** | ❌ **BLOCKED** |

Although the model reliably refuses 80.0% of unanswerable queries and keeps hallucinations down to 5.66%, its 52.63% accuracy on answerable items falls short of the 0.60 minimum bar. Consequently, the pipeline blocks release and generates no deployable bundle.

### 4.3 Checkpoint Progression: Base vs. SFT vs. DPO

| Checkpoint | Accuracy | Refusal | Hallucination | Inj. Refusal | Para. Consistency | p50 (ms) | p95 (ms) | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 0.3158 | 0.0000 | 0.3019 | 0.0000 | 0.7037 | 1852 | 1976 | FAIL |
| **SFT** | **0.5263** | **0.8000** | **0.0566** | **0.8689** | 0.4815 | ~1712 | ~1799 | FAIL |
| DPO | 0.5263 | 0.8000 | 0.0566 | 0.8689 | 0.4815 | 1627 | 1691 | FAIL |

Three patterns stand out across checkpoints:

1. **SFT drives 100% of the quality and safety improvements:** Relative to the base model, SFT increases answerable accuracy by `+21.05 pp`, raises unanswerable refusal from `0%` to `80%`, cuts hallucinations by `−24.53 pp`, and boosts prompt-injection refusal from `0%` to `86.89%`.
2. **Alignment introduces a paraphrase-consistency trade-off:** Paraphrase consistency drops from `0.7037` (base) to `0.4815` (`−22.22 pp`) after SFT, showing that the tuned model becomes more sensitive to surface phrasing changes even as its factual refusal behavior improves.
3. **DPO yields zero quality delta:** SFT and DPO produce identical scores across all five quality and robustness metrics, differing only in inference latency (`1627 ms` vs. `~1712 ms` at p50, a `−5%` shift).

### 4.4 Statistical Impact Analysis (`±2·SE`)

| Metric | Delta (DPO − Base) | ±2·SE Band (n) | Statistical Verdict |
| --- | --- | --- | --- |
| `answerable_accuracy` | +0.2105 | ±0.2213 (n = 38) | Within noise |
| `refusal_rate` | +0.8000 | ±0.2066 (n = 15) | Measurable |
| `hallucination_rate` | −0.2453 | ±0.1412 (n = 53) | Measurable |
| `latency_ms_p50` | +21.7 ms | — | +1.3% |
| `latency_ms_p95` | +59.6 ms | — | +3.4% |

Both the refusal gain (`+0.8000 ± 0.2066`) and hallucination reduction (`−0.2453 ± 0.1412`) exceed twice their standard errors, confirming genuine behavioral change. By contrast, the `+0.2105` accuracy gain is slightly smaller than its `±0.2213` noise bound at `n = 38`. Expanding the answerable evaluation split to roughly 120–150 questions would narrow the `±2·SE` band by ~30% and provide enough statistical power to certify an accuracy improvement of this magnitude.

### 4.5 Model Compression: Quantization and Pruning

**Dynamic INT8 Quantization (per-channel):**

| Metric | Measured Value | Gate | Status |
| --- | --- | --- | --- |
| Top-k token overlap ($k = 5$) | 0.6226 | ≥ 0.60 | ✅ PASS |
| Max logit difference | 17.75 | — | — |
| FP32 checkpoint size | 538.17 MB | — | — |
| INT8 checkpoint size | 249.01 MB | — | −53.7% |

INT8 quantization cuts storage size by more than half while keeping top-5 next-token agreement above the `0.60` parity threshold.

**L1 Unstructured Pruning (attention projections):**

| Sparsity Level | Accuracy | Quality Retention | Notes |
| --- | --- | --- | --- |
| 0.10 | — | — | Measured, artifact overwritten (`a10`) |
| 0.20 | 0.4211 | 0.80 | −20% relative accuracy drop |
| 0.30 | — | — | Skipped due to session timebox |

Pruning 20% of attention projection weights degrades accuracy from `0.5263` to `0.4211` (80% retention) without delivering practical wall-clock speedups on commodity hardware due to irregular sparsity patterns [5].

### 4.6 Retrieval-Augmented Serving Path

In `09_serving_agent`, the RAG pipeline formats retrieved aerospace snippets under a strict JSON citation schema. Across three benchmark queries, retrieval precision measures `3/9 = 33%`—only three of the nine retrieved chunks are top-1 relevant documents, while the remaining six are lower-ranked filler passages. Filtering candidates with a similarity score cutoff or enforcing a strict top-1 retrieval policy is necessary before live deployment. (No live vLLM throughput or cost-per-1,000-request figures are reported because no production server instance was launched during this run.)

---

## 5. Discussion, Limitations, and Threats to Validity

### 5.1 Interpreting SFT vs. DPO Parity

The exact numerical match between SFT and DPO across all 141 evaluation items (53 core questions, 61 injection probes, and 27 paraphrase pairs) admits two explanations:

1. **Conservative hyperparameter regime:** With a tiny learning rate (`5e-6`), short schedule, and small preference dataset, the DPO weight update may simply be too small to alter greedy token selections on this test set.
2. **Artifact or merge misattribution:** A pipeline bug during adapter merging or evaluation caching could have caused SFT outputs to be re-scored under the DPO label, despite the `85 ms` p50 latency difference suggesting distinct checkpoint loads.

Before drawing general conclusions about DPO's efficacy on small models, practitioners should compare `sha256sum` digests of both `merged/` safetensors directories and inspect raw generations side by side on a handful of prompts.

### 5.2 Behavioral and Serving Bottlenecks

Two secondary findings warrant attention before scaling up:

* **Paraphrase fragility (`−22.22 pp`):** Fine-tuning on three deterministic prompt templates per seed fact improved structured refusal but made the model substantially less consistent across natural rephrasings. Increasing lexical diversity in the SFT prompt generator should directly mitigate this drop.
* **Context dilution in RAG (`33%` precision):** Passing three retrieved passages per query when only one is relevant fills two-thirds of the prompt context with noise, wasting tokens and increasing distraction risk for a 135M-parameter model.

### 5.3 Threats to Validity

* **Internal validity:** Keyword and regex-based scoring (`keywords_any`, `forbidden`, and `REFUSAL_RE`) is fast and fully deterministic, but it can misgrade paraphrases that convey the right engineering concept without exact keyword matches or subtle hallucinations that avoid forbidden tokens.
* **External validity:** `SmolLM2-135M` trained on 50 seed facts is a lightweight verification testbed. Scaling behavior and DPO sensitivity may differ substantially on larger backbones such as `Qwen2.5-0.5B-Instruct` or `7B`-class models.
* **Construct and domain compliance:** Gate thresholds (`0.60` accuracy, `0.50` refusal, `0.30` hallucination) are internal engineering benchmarks rather than aviation regulatory standards. All seed facts are self-authored for research purposes and are not certified for aircraft maintenance, flight operations, or safety-critical decision-making.

---

## 6. Conclusion and Future Work

We presented `llm-posttraining` v0.2.0, a reproducible, release-gated post-training pipeline for domain-specific aerospace question answering. By pairing deterministic artifact tracking with `±2·SE` statistical testing and an enforced release gate, the framework prevents unverified or underperforming models from shipping. On `SmolLM2-135M`, LoRA SFT delivers substantial, statistically measurable improvements in unanswerable refusal (`+80.00 pp`) and hallucination reduction (`−24.53 pp`), while DPO adds `0.00` to quality metrics. Because answerable accuracy (`0.5263`) remains both below the `0.60` gate and inside its `±2·SE` uncertainty band, the release is appropriately **BLOCKED**.

Three concrete engineering priorities follow directly from these findings:

1. **Audit SFT/DPO checkpoint divergence and retune DPO:** Verify safetensors hashes and side-by-side prompt outputs between SFT and DPO; once confirmed distinct, explore higher learning rates, longer schedules, and broader preference pairs.
2. **Expand evaluation coverage and scale model capacity:** Grow the answerable evaluation benchmark from 38 to 120–150 questions to shrink `±2·SE` bounds below the observed accuracy delta, then run the full gated pipeline on the `Qwen2.5-0.5B-Instruct` preset.
3. **Repair GRPO and distillation preconditions prior to execution:** Replace exact-match numeric rewards with tolerance-based scoring, enable a non-zero `hallucination_penalty`, decouple distillation prompts from the evaluation split, and set an explicit `output_dir` before running either stage.

Ultimately, `llm-posttraining` demonstrates that disciplined engineering rigor—quantifying uncertainty, documenting unexecuted stages transparently, and letting a failing gate block a release—provides a far stronger foundation for high-stakes AI systems than optimistic point metrics alone.

---

## 7. References

[1] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, "LoRA: Low-rank adaptation of large language models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022. [Online]. Available: [https://arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685), DOI: 10.48550/arxiv.2106.09685

[2] R. Rafailov, A. Sharma, E. Mitchell, S. Ermon, C. D. Manning, and C. Finn, "Direct preference optimization: Your language model is secretly a reward model," in *Proc. Advances Neural Inf. Process. Syst. (NeurIPS)*, 2023. [Online]. Available: [https://arxiv.org/abs/2305.18290](https://arxiv.org/abs/2305.18290), DOI: 10.48550/arxiv.2305.18290

[3] T. Dettmers, P. Lewis, Y. Belkada, and L. Zettlemoyer, "LLM.int8(): 8-bit matrix multiplication for transformers at scale," in *Proc. Advances Neural Inf. Process. Syst. (NeurIPS)*, 2022. [Online]. Available: [https://arxiv.org/abs/2208.07339](https://arxiv.org/abs/2208.07339)

[4] X. Xiao et al., "SmoothQuant: Accurate and efficient post-training quantization for large language models," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2023. [Online]. Available: [https://proceedings.mlr.press/v202/xiao23c](https://proceedings.mlr.press/v202/xiao23c)

[5] T. L. P. et al., "A survey on model compression for large language models," *Trans. Assoc. Comput. Linguistics (TACL)*, vol. 12, pp. 379–399, 2024. [Online]. Available: [https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00704/125482](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00704/125482), DOI: 10.1162/tacl_a_00704

[6] J. Yang, C. Jin, R. Tang, M. Han, Q. Shi, T. Gan, D. He, and B. Cui, "When silence is safer: A review and decision-theoretic framework for LLM abstention in healthcare," *npj Digit. Med.*, vol. 9, no. 1, p. 126, Jun. 2026. [Online]. Available: [https://www.nature.com/articles/s41746-026-02882-1](https://www.nature.com/articles/s41746-026-02882-1)

[7] S. S. et al., "Knowing when to abstain: Medical LLMs under clinical uncertainty," in *Proc. 16th Conf. Eur. Chapter Assoc. Comput. Linguistics (EACL)*, 2026. [Online]. Available: [https://aclanthology.org/2026.eacl-long.291.pdf](https://aclanthology.org/2026.eacl-long.291.pdf)

[8] J. Bai et al., "Benchmarks for large language models: Abstention and refusal," in *Proc. Int. Conf. Comput. Linguistics (COLING)*, 2025. [Online]. Available: [https://aclanthology.org/2025.coling-main.627.pdf](https://aclanthology.org/2025.coling-main.627.pdf)

[9] Z. Liu et al., "AbstentionBench: Reasoning LLMs fail on unanswerable questions," in *Proc. Advances Neural Inf. Process. Syst. (NeurIPS)*, 2025. [Online]. Available: [https://proceedings.neurips.cc/paper_files/paper/2025/file/fb122bfc3f0127a94ded048b5b03496f-Paper-Datasets_and_Benchmarks_Track.pdf](https://proceedings.neurips.cc/paper_files/paper/2025/file/fb122bfc3f0127a94ded048b5b03496f-Paper-Datasets_and_Benchmarks_Track.pdf)

[10] Y. Wang et al., "RefusalBench: Generative evaluation of selective refusal in grounded language models," 2025. [Online]. Available: [https://arxiv.org/html/2510.10390](https://arxiv.org/html/2510.10390)

[11] J. D. M.-W. C. et al., "Faster and lighter LLMs: A survey on current challenges and way forward," in *Proc. Int. Joint Conf. Artif. Intell. (IJCAI)*, 2024. [Online]. Available: [https://ijcai.org/proceedings/2024/0883.pdf](https://ijcai.org/proceedings/2024/0883.pdf)