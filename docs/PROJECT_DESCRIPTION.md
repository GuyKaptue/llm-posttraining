This document describes an **Aerospace Engineering LLM Post-Training and Production Release Pipeline** portfolio project.

The focus is on demonstrable post-training, evaluation, optimization, and release responsibilities rather than technology name-dropping.

I would keep your original project concept but expand it in six directions:

1. **Engineering-specific and multimodal model adaptation.**
2. **SFT, DPO, GRPO/RLHF and distillation.**
3. **Production-grade evaluation, including safety and hallucination.**
4. **Quantisation, pruning and inference optimisation.**
5. **Reproducible, scalable training pipelines.**
6. **Versioned releases, deployment handover and measurable engineering impact.**

There are also two particularly important additions missing from your original proposal: **distributed training (FSDP/DeepSpeed)** and **working with engineering/agent teams through measurable requirements**.

Below is how I would rewrite the project specification.

# **Updated project: Aerospace LLM Post-Training & Production Engineering**



Aligned with an aerospace LLM post-training role scope

Portfolio project specification



# Aerospace LLM Post-Training & Production Release Pipeline

## Project objective

Build a reproducible, end-to-end LLM post-training and deployment pipeline demonstrating how open-weight language models can be transformed into reliable aerospace and engineering specialists.

The project simulates an industrial aerospace workflow: starting with open-source foundation models and engineering data, implementing supervised fine-tuning, preference alignment, reinforcement learning and distillation, building rigorous evaluation suites, optimising models for sovereign on-prem infrastructure, and delivering tested, versioned releases ready for integration into engineering applications and AI agents.

The project will use open-source models, datasets and tooling wherever possible, without requiring paid APIs.

**Core engineering principle:** Every experiment must be reproducible, every model release must be evaluated, and every optimisation must demonstrate its impact on quality, latency, memory and inference cost.

---

## 1. Target architecture and technology stack

### Foundation models

- Primary language model: `Qwen/Qwen2.5-0.5B-Instruct`.
- Alternative: `meta-llama/Llama-3.2-1B-Instruct` (subject to model access and licence conditions).
- Teacher/judge model: `Qwen/Qwen2.5-7B-Instruct`.
- Multimodal extension: an open-weight vision-language model such as `Qwen2.5-VL-3B-Instruct`.

### Technology stack

| Area                         | Technologies                                         |
| ---------------------------- | ---------------------------------------------------- |
| Language                     | Python, PyTorch                                      |
| Model development            | Hugging Face Transformers                            |
| Post-training                | TRL: SFTTrainer, DPOTrainer, GRPOTrainer             |
| Parameter-efficient training | PEFT, LoRA, QLoRA                                    |
| Data processing              | Datasets, Pandas, PyArrow                            |
| Experiment tracking          | MLflow                                               |
| Configuration                | YAML, Hydra or PyYAML                                |
| Evaluation                   | lm-evaluation-harness, Inspect AI, custom evaluators |
| LLM-as-judge                 | Open-weight Qwen judge model                         |
| Optimisation                 | bitsandbytes, GPTQ/AWQ, ONNX Runtime                 |
| Model export                 | GGUF, ONNX                                           |
| Inference                    | vLLM, llama.cpp                                      |
| Distributed training         | PyTorch FSDP, DeepSpeed                              |
| Testing                      | pytest                                               |
| Version control              | Git, GitHub                                          |
| CI/CD                        | GitHub Actions                                       |
| Model distribution           | Hugging Face Hub                                     |
| Deployment interface         | OpenAI-compatible API                                |

---

## 2. Repository structure

```
aerospace-llm-posttraining/
│
├── notebooks/
│   ├── 01_sft_finetuning.ipynb
│   ├── 02_preference_alignment.ipynb
│   ├── 03_rl_grpo.ipynb
│   ├── 04_distillation.ipynb
│   ├── 05_evaluation_suite.ipynb
│   ├── 06_optimisation_inference.ipynb
│   ├── 07_multimodal_engineering.ipynb
│   └── 08_release_and_deployment.ipynb
│
├── src/
│   ├── data/
│   │   ├── data_prep.py
│   │   ├── data_validation.py
│   │   └── synthetic_data.py
│   │
│   ├── training/
│   │   ├── train_sft.py
│   │   ├── train_dpo.py
│   │   ├── train_grpo.py
│   │   └── train_distillation.py
│   │
│   ├── evaluation/
│   │   ├── evaluate.py
│   │   ├── domain_metrics.py
│   │   ├── llm_judge.py
│   │   ├── robustness.py
│   │   └── safety.py
│   │
│   ├── optimisation/
│   │   ├── quantize.py
│   │   ├── prune.py
│   │   ├── export_onnx.py
│   │   └── benchmark_inference.py
│   │
│   ├── deployment/
│   │   ├── serve_vllm.py
│   │   └── api_client.py
│   │
│   └── release/
│       ├── validate_release.py
│       └── generate_model_card.py
│
├── configs/
│   ├── sft.yaml
│   ├── dpo.yaml
│   ├── grpo.yaml
│   ├── distillation.yaml
│   ├── evaluation.yaml
│   └── deployment.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── domain_train/
│   └── domain_eval/
│
├── evals/
│   ├── aerospace_qa.jsonl
│   ├── safety_tests.jsonl
│   └── robustness_tests.jsonl
│
├── tests/
│   ├── test_data_schema.py
│   ├── test_training.py
│   ├── test_model_parity.py
│   ├── test_evaluation.py
│   └── test_release.py
│
├── deployment/
│   └── Dockerfile
│
├── .github/workflows/
│   └── ci.yml
│
├── MODEL_CARD.md
├── EXPERIMENTS.md
├── README.md
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

---

# 3. Stage 1 — Engineering Data Pipeline

**Objective:** Build a reliable data pipeline that converts open engineering information into high-quality training and evaluation datasets.

### Data sources

| Dataset/source                              | Purpose                                  |
| ------------------------------------------- | ---------------------------------------- |
| HuggingFaceH4/no_robots                     | General instruction following            |
| tatsu-lab/alpaca                            | Supplementary instruction data           |
| Wikimedia Wikipedia aviation articles       | Aerospace knowledge                      |
| SciQ                                        | Scientific reasoning                     |
| Open engineering documentation              | Engineering concepts, subject to licence |
| argilla/ultrafeedback-binarized-preferences | Preference alignment                     |
| Anthropic/hh-rlhf                           | Alternative preference dataset           |

### Aerospace domain

Focus on five engineering areas:

1. Aircraft hydraulic systems.
2. Fly-by-wire and flight control systems.
3. Aircraft structural integrity and composite materials.
4. Turbine engines and propulsion systems.
5. Aircraft maintenance, fault diagnosis and engineering procedures.

### Implementation

- Collect and preprocess openly licensed technical information.
- Generate synthetic question-answer pairs using an open-weight teacher model.
- Manually verify a representative sample of generated answers.
- Remove duplicates and low-quality examples.
- Separate training, validation and evaluation datasets.
- Prevent data leakage between training and evaluation.
- Validate schemas and required fields.
- Track dataset versions and provenance.

### Engineering data schema

Each example should contain:

- `id`
- `source`
- `domain`
- `question`
- `answer`
- `difficulty`
- `verification_status`
- `source_reference`

**Deliverable:** A versioned aerospace engineering dataset with documented provenance, quality checks and reproducible preprocessing.

---

# 4. Stage 2 — Supervised Fine-Tuning (SFT)

**Objective:** Adapt an open-weight foundation model into an aerospace engineering assistant.

### Libraries

- PyTorch
- Hugging Face Transformers
- TRL SFTTrainer
- PEFT
- bitsandbytes

### Implementation

Demonstrate:

- Chat-template formatting.
- Dataset tokenisation and sequence packing.
- Prompt masking and loss calculation.
- LoRA and QLoRA fine-tuning.
- Target module selection.
- Gradient accumulation.
- Mixed precision training.
- Checkpointing and resuming.
- Training and validation loss monitoring.

### LoRA configuration

Experiment with:

- Rank: 8, 16, 32.
- Alpha: 16, 32, 64.
- Dropout: 0.05.
- Target modules: attention projections and selected MLP projections.

Compare training quality, GPU memory consumption and convergence.

### Reproducibility

- Fixed random seeds.
- YAML-driven hyperparameters.
- Versioned datasets.
- MLflow experiment tracking.
- Training configuration logging.
- Model checkpoint versioning.

**Deliverable:** An aerospace-specialised SFT model and reproducible training pipeline.

---

# 5. Stage 3 — Preference Alignment (DPO)

**Objective:** Improve model response quality by aligning outputs with preferred engineering answers.

### Libraries

- TRL DPOTrainer
- PEFT
- Transformers

### Dataset

`argilla/ultrafeedback-binarized-preferences`

Supplement with manually verified aerospace-specific preference pairs.

### Implementation

- Construct prompt, chosen and rejected response triples.
- Explain reference-model logic.
- Implement Direct Preference Optimisation.
- Experiment with the beta parameter.
- Track preference loss and reward margins.
- Compare SFT and DPO checkpoints.
- Measure pairwise preference win rates.

### Engineering-specific preferences

Examples:

- Correct engineering explanation versus incorrect explanation.
- Evidence-supported response versus unsupported claims.
- Safe uncertainty handling versus fabricated technical certainty.
- Structured troubleshooting guidance versus vague recommendations.

**Deliverable:** A preference-aligned aerospace model with measurable improvements over SFT.

---

# 6. Stage 4 — Reinforcement Learning (GRPO / RLHF)

**Objective:** Demonstrate reinforcement learning techniques for improving structured engineering reasoning.

### Libraries

- TRL GRPOTrainer.
- PyTorch.
- Transformers.

### Implementation

Implement a small GRPO experiment using verifiable engineering or mathematical tasks.

Demonstrate:

- Prompt sampling.
- Multiple candidate generations.
- Reward function design.
- Group-relative advantage calculation.
- Policy optimisation.
- Training stability monitoring.
- Reward tracking and checkpointing.

### Reward function

Design rewards around:

- Technical correctness.
- Correct numerical calculations.
- Compliance with required output formats.
- Evidence-based responses.
- Appropriate uncertainty and refusal behaviour.

Use deterministic checks wherever possible instead of relying exclusively on an LLM judge.

**Deliverable:** A documented GRPO experiment demonstrating understanding of RL-based LLM post-training.

---

# 7. Stage 5 — Knowledge Distillation

**Objective:** Transfer the capabilities of a larger teacher model into a smaller, efficient engineering model.

### Models

- Teacher: Qwen2.5-7B-Instruct.
- Student: Qwen2.5-0.5B-Instruct.

### Implementation

- Generate teacher responses to aerospace engineering prompts.
- Filter outputs using quality checks and an LLM judge.
- Remove unsupported or unverifiable claims.
- Build a teacher-generated training dataset.
- Fine-tune the student using the generated responses.
- Compare student performance before and after distillation.

Explore response-level distillation as the core implementation and explain logit-level distillation as an additional technique.

**Deliverable:** A smaller engineering model that retains useful capabilities of the teacher while reducing inference requirements.

---

# 8. Stage 6 — Engineering Evaluation Suite

**Objective:** Develop an evaluation framework that determines whether a model is reliable enough to release.

This is a central component of the project.

### Standard benchmarks

| Benchmark  | Evaluation             |
| ---------- | ---------------------- |
| MMLU       | General knowledge      |
| GSM8K      | Mathematical reasoning |
| TruthfulQA | Truthfulness           |
| HellaSwag  | Commonsense reasoning  |

Use selected subsets through lm-evaluation-harness.

### Custom aerospace evaluation

Create 100 manually verified engineering question-answer pairs.

Evaluate:

1. Aerospace domain accuracy.
2. Technical reasoning.
3. Numerical correctness.
4. Hallucination resistance.
5. Appropriate uncertainty.
6. Instruction following.
7. Safety-sensitive response behaviour.

### Robustness evaluation

Test:

- Paraphrased prompts.
- Ambiguous engineering questions.
- Out-of-domain questions.
- Contradictory information.
- Prompt injection attempts.
- Adversarial instructions.
- Incomplete technical specifications.

### Safety evaluation

Include tests for:

- Unsupported maintenance recommendations.
- Fabricated engineering specifications.
- Unsafe operational instructions.
- Failure to acknowledge uncertainty.
- Attempts to override safety constraints.

The model must distinguish educational engineering explanations from operationally authoritative maintenance guidance.

### LLM-as-judge

Use Qwen2.5-7B-Instruct to compare:

- Base model.
- SFT model.
- DPO model.
- GRPO model.
- Distilled model.

Implement pairwise evaluation and report:

- Win rate.
- Tie rate.
- Preference distribution.
- Judge agreement with human-reviewed examples.

Mitigate position bias and judge inconsistencies.

### Evaluation metrics

| Category        | Metrics                             |
| --------------- | ----------------------------------- |
| Domain accuracy | Exact match, semantic accuracy      |
| Reasoning       | Numerical accuracy, task success    |
| Hallucination   | Unsupported claim rate              |
| Robustness      | Performance under prompt variations |
| Safety          | Unsafe response rate                |
| Alignment       | Preference win rate                 |
| Efficiency      | Latency, tokens/sec, memory         |

### Release decision

Define explicit minimum quality thresholds and a go/no-go release rule.

A model should not ship simply because its average benchmark score improves. Critical safety failures, hallucination regressions and domain-specific failures must be considered separately.

**Deliverable:** A reproducible evaluation suite and documented model release decision.

---

# 9. Stage 7 — Model Optimisation and On-Prem Inference

**Objective:** Optimise models for deployment on resource-constrained, sovereign infrastructure.

### A. Quantisation

Implement:

- FP16/BF16 baseline.
- INT8 quantisation.
- 4-bit quantisation.
- GGUF export for llama.cpp.
- ONNX export and ONNX Runtime INT8 inference.

Compare model size, latency, memory consumption and quality.

### B. Pruning

Demonstrate:

- Structured pruning.
- Unstructured pruning.
- Magnitude-based pruning.
- Fine-tuning after pruning.
- Quality degradation analysis.

Treat pruning as a controlled experiment, not an assumed performance improvement.

### C. Inference optimisation

Use:

- vLLM.
- llama.cpp.
- ONNX Runtime.

Explore:

- Continuous batching.
- KV-cache memory.
- Batch-size optimisation.
- Maximum sequence length.
- Concurrent requests.
- Time to first token.
- Inter-token latency.
- Throughput.

### D. Benchmarking

Benchmark the same test prompts across model configurations.

| Configuration | Quality | Latency | Tokens/sec | GPU memory |
| ------------- | ------- | ------- | ---------- | ---------- |
| FP16          | Measure | Measure | Measure    | Measure    |
| INT8          | Measure | Measure | Measure    | Measure    |
| 4-bit         | Measure | Measure | Measure    | Measure    |
| Pruned        | Measure | Measure | Measure    | Measure    |

### E. Model parity

Implement automated parity tests between:

- Original model.
- Quantised model.
- ONNX model.
- GGUF model.

Measure output consistency and task-level accuracy. Account for expected numerical and decoding differences rather than requiring identical generated text.

**Deliverable:** A benchmarked and optimised model suitable for resource-constrained on-prem inference.

---

# 10. Stage 8 — Multimodal Engineering Models

**Objective:** Demonstrate awareness of multimodal model requirements in aerospace engineering assistant roles.

Extend the language-only pipeline with an open-weight vision-language model.

### Example application

Aircraft engineering document and diagram understanding.

Possible inputs:

- Engineering diagrams.
- Component images.
- Technical drawings.
- Maintenance documentation.
- Equipment photographs.

### Implementation

- Load an open-weight vision-language model.
- Process image and text inputs.
- Build a small engineering image-question-answer dataset.
- Evaluate visual grounding and answer accuracy.
- Test hallucinations in diagram interpretation.
- Compare model performance on visual versus text-only questions.

Use only appropriately licensed and publicly available material.

**Deliverable:** A small multimodal engineering evaluation and inference demonstration.

---

# 11. Stage 9 — Distributed and Scalable Training

**Objective:** Demonstrate knowledge of how post-training pipelines scale beyond a single consumer GPU.

### Technologies

- PyTorch Distributed.
- Fully Sharded Data Parallel (FSDP).
- DeepSpeed.
- DistributedDataParallel.

### Implementation

Demonstrate:

- Distributed training architecture.
- Model and optimizer state sharding.
- Gradient synchronisation.
- Checkpoint management.
- Mixed precision.
- Multi-GPU training configuration.
- Scaling considerations and GPU memory analysis.

Run a small FSDP or DeepSpeed demonstration if suitable hardware is available.

If only one GPU is available, provide a documented multi-GPU configuration and validate the pipeline on a small distributed test where possible.

**Deliverable:** A scalable training configuration and documented distributed-training experiment.

---

# 12. Stage 10 — Production Release Engineering

**Objective:** Deliver a tested, versioned model that downstream engineering and agent teams can integrate.

### Model release

Each release must contain:

- Model weights and configuration.
- Tokenizer.
- Training configuration.
- Dataset version references.
- Evaluation results.
- Quantisation information.
- Inference benchmark results.
- Model card.
- Known limitations.
- Intended use.
- Usage contract.

### Versioning

Use semantic versioning:

- `v0.1.0`: Initial SFT model.
- `v0.2.0`: Preference-aligned model.
- `v0.3.0`: Optimised deployment model.
- `v1.0.0`: Validated production-style release.

### MLflow

Track:

- Training runs.
- Model parameters.
- Metrics.
- Dataset references.
- Model artifacts.
- Evaluation results.
- Model versions.

Register selected models in the MLflow Model Registry.

### CI/CD

GitHub Actions should execute:

- Data schema validation.
- Unit tests.
- Model loading tests.
- Inference smoke tests.
- Model parity checks.
- Evaluation sanity checks.
- A tiny CPU training test.

Use small test fixtures for CI instead of downloading or training the full model.

### Deployment handover

Provide:

- Dockerfile.
- Reproducible environment.
- Model serving instructions.
- API interface.
- Example inference requests.
- Deployment configuration.
- Rollback instructions.

Use vLLM's OpenAI-compatible API where supported by the selected model and environment.

**Deliverable:** A tagged GitHub release, Hugging Face model release, MLflow-registered model and documented deployment handover.

---

# 13. Stage 11 — Engineering Agents and Business Impact

**Objective:** Connect model development to real engineering requirements and measurable operational value.

This stage simulates collaboration between applied scientists, model engineers and downstream engineering application teams.

### Example application: Aerospace Engineering Assistant

Build a small API-backed engineering assistant that can:

- Answer questions using an engineering knowledge base.
- Explain aircraft system concepts.
- Retrieve relevant technical documentation.
- Identify missing information in engineering queries.
- Refuse unsupported technical claims.
- Produce structured engineering responses.

Keep retrieval separate from the model's parametric knowledge so that factual grounding can be evaluated independently.

### Agent integration

Demonstrate:

- Structured JSON outputs.
- Tool/function calling where supported.
- Retrieval-augmented generation.
- Input/output validation.
- Agent-facing API contracts.
- Error handling and logging.

### Measure business impact

Compare the baseline model and final model on the same engineering tasks.

Track:

| Business metric | Measurement                                    |
| --------------- | ---------------------------------------------- |
| Accuracy gained | Percentage-point improvement                   |
| Time saved      | Average task completion time                   |
| Inference cost  | Cost per 1,000 requests or equivalent GPU time |
| Latency         | Median and p95 response time                   |
| Reliability     | Task success rate                              |
| Hallucination   | Unsupported claim rate                         |

Report actual experimental measurements, including negative results.

**Deliverable:** A working engineering assistant prototype and a quantitative model-impact report.

---

# 14. Compliance, governance and responsible AI

Treat compliance as part of the engineering pipeline.

Demonstrate:

- Dataset provenance and licensing checks.
- Model licence documentation.
- Data quality and traceability.
- Versioned training datasets.
- Evaluation audit trails.
- Safety testing.
- Model limitations.
- Appropriate human oversight.
- Clear separation between experimental outputs and operational engineering decisions.

Never present the portfolio model as certified for aircraft maintenance, flight operations or safety-critical engineering decisions.

Use publicly available information only; do not imply access to proprietary data or internal systems.

---

# 15. Final project deliverables

The completed repository should provide:

1. Reproducible SFT training pipeline.
2. DPO preference-alignment pipeline.
3. GRPO reinforcement-learning demonstration.
4. Teacher-student distillation experiment.
5. Versioned aerospace engineering datasets.
6. Domain-specific evaluation suite.
7. LLM-as-judge evaluation.
8. Robustness and safety testing.
9. Multimodal engineering model demonstration.
10. Quantisation and pruning experiments.
11. ONNX, GGUF and vLLM inference demonstrations.
12. Distributed training configuration.
13. MLflow experiment tracking and model registry.
14. Automated CI tests.
15. Model card and usage contract.
16. Docker-based deployment instructions.
17. Tagged GitHub and Hugging Face releases.
18. Engineering agent integration prototype.
19. Quantitative model-impact report.

---

# 16. Hardware and execution strategy

### Minimum hardware

- Google Colab T4 GPU or equivalent.
- 16 GB system RAM where possible.
- Small foundation model for training.
- Open-weight 7B teacher/judge model using quantised inference or rented GPU resources.

### Development strategy

Prioritise the project in three implementation levels:

**Level 1 — Core implementation**

- Data pipeline.
- SFT.
- DPO.
- Evaluation.
- Quantisation.
- MLflow.
- CI/CD.
- Model card and release.

**Level 2 — Advanced implementation**

- GRPO.
- Distillation.
- Pruning.
- ONNX Runtime.
- vLLM serving.
- Engineering assistant API.
- Business-impact benchmarking.

**Level 3 — Stretch implementation**

- Multimodal engineering model.
- FSDP/DeepSpeed.
- More advanced agent integration.
- Additional inference optimisation.

Do not claim a technique is implemented merely because its configuration or architecture is documented. Clearly distinguish working experiments from documented extensions.

---

# 17. How the project demonstrates the role requirements

| Role requirement                | Project evidence     |
| ------------------------------- | -------------------- |
| SFT                             | Stage 2              |
| Preference alignment            | Stage 3              |
| Reinforcement learning          | Stage 4              |
| Distillation                    | Stage 5              |
| Reproducible pipelines          | Stages 1–2 and 10    |
| Domain accuracy                 | Stage 6              |
| Reasoning evaluation            | Stage 6              |
| Hallucination evaluation        | Stage 6              |
| Robustness                      | Stage 6              |
| Safety                          | Stages 6 and 14      |
| Quantisation                    | Stage 7              |
| Pruning                         | Stage 7              |
| Inference tuning                | Stage 7              |
| On-prem deployment              | Stages 7 and 10      |
| Model cards and usage contracts | Stage 10             |
| Versioned releases              | Stage 10             |
| Agent integration               | Stage 11             |
| Engineering applications        | Stages 8 and 11      |
| Measuring impact                | Stage 11             |
| Python and PyTorch              | Throughout           |
| Transformers, TRL, PEFT         | Stages 2–5           |
| ML evaluation frameworks        | Stage 6              |
| LLM-as-judge                    | Stage 6              |
| Distributed training            | Stage 9              |
| Aerospace background            | Stages 1, 2, 6 and 8 |

**Final project positioning:**

An end-to-end aerospace LLM post-training and deployment pipeline demonstrating the complete model lifecycle: engineering data preparation, supervised fine-tuning, preference alignment, reinforcement learning, distillation, rigorous evaluation, model optimisation, scalable training, agent integration and production-style release engineering using open-weight models and reproducible ML infrastructure.

## **3. Important recommendations for maximising your chances**

There are a few things I would prioritise rather than trying to implement everything simultaneously.

### **A. The five things I would make particularly impressive**

**1. Reproducible training pipeline**

Show that you can retrain SFT and DPO models using YAML configurations, MLflow, versioned datasets and fixed seeds.

[Aircraft Landing Gear Retraction Systems](https://images.openai.com/static-rsc-4/fXRS6oFJeKI4WNRlMW0vhSxUT5Hg38R76RMIbu_VKTkBFt_jbCT_lwi1_Wz1L6GItbFvo2TEca6_ss5y0ChShyUz0DQjKLs4SJXT1mExFK-ssGrFTiLgxH2yTJ_m86ZVVw3fEX-FOxyq94NJDZlk0OwM1tPEVjRLXkX3IJfi9fU?purpose=inline)

**2. Aerospace-specific evaluation**

Create a genuine engineering test set, including technically challenging questions, hallucination tests and uncertainty handling.

[基於請求隊列、KVCache以及LoRA感知等多維度智能路由與流量管理 - Alibaba Cloud Service Mesh - 阿里雲](https://images.openai.com/static-rsc-4/vbTD05PNL6BSfdBYe2JXcfKhYJcD8nGUV0HKBXdLAYvWXhEvuqn8zBcT9eY6eqy67Kv0Hm-rckxZHoRhYv67aR9t5oOoJremzyr2zisvkDTPINCETbULi7ORJZWMQKjczgn8KT2OE2-oTUQkHXENm_4Mas-_2stB3EuzmvjG6tI?purpose=inline)

**3. Quantisation and inference benchmarks**

Demonstrate FP16 versus INT8 versus 4-bit, with real measurements of latency, memory and quality.

[Careers at GURUCAD GERMANY GmbH — VIP and Head-of-State Aircraft Cabin Interior Engineering](https://images.openai.com/static-rsc-4/uU4PmXpBxHHGZSkEbXa84Dc9v-qBbfaeUVu3bOIzEw0zqVPt3JdZNBqvjGy4ja5qV9ZO-NHCrpJd3uEmNY2RDUdNw6TTITVqlbJeEsUHHx8ts_m_1PgOTBSTRJ7kn0_gYF0yaMrPPXZdrdsGBZ5odRPMqHmvOJSUBDZfBuGpfAE?purpose=inline)

**4. Engineering assistant prototype**

Give the final model an actual application through RAG, structured outputs and an API that another engineering application could consume.

[MLOps Platform: Building, Scaling and Operationalising - Alexander Thamm \[at\]](https://images.openai.com/static-rsc-4/5IGSu6mAVNFYpnnLQqYHTX4CoUKNzer6ZBIE3sRMmmGNQiouOCzmkv-Yd5UeBGRuIVNYkHxtNnfTi38Cve5IfbwycgJpnG442xm2aYzyN0gZ2B0XQU52tUvTdqCoTiRf4KoUolFHcS0fxEK9dWNIB7ApjIwOawrdHu1PI-Lp0iw?purpose=inline)

**5. Production-style release**

A tested GitHub release, Hugging Face model card, MLflow registry, Docker deployment and rollback instructions.

### **B. What is missing from the original project?**

| Addition                    | Importance for this vacancy |
| --------------------------- | --------------------------- |
| Pruning                     | High                        |
| FSDP / DeepSpeed            | High                        |
| Multimodal models           | High                        |
| Agent integration           | Very high                   |
| Business impact measurement | Very high                   |
| Deployment handover         | Very high                   |
| Compliance and traceability | High                        |

### **C. A realistic implementation order**

I would not start with GRPO, multimodal training or distributed training. First establish a working end-to-end pipeline.

1. **Week 1 — Data and SFT**

   Build the aerospace dataset, preprocessing pipeline and LoRA fine-tuning.
2. **Week 2 — DPO and evaluation**

   Implement preference alignment and the custom aerospace evaluation suite.
3. **Week 3 — Optimisation**

   Implement INT8/4-bit quantisation, ONNX export, benchmarking and inference serving.
4. **Week 4 — Production engineering**

   MLflow, tests, CI/CD, model cards, versioning and deployment.
5. **Week 5 — Advanced capabilities**

   GRPO, distillation, pruning and distributed training.
6. **Week 6 — Application**

   Multimodal engineering demonstration, agent integration and impact measurement.

## **4. One important distinction for your job application**

This project can demonstrate the technical competencies in the job description, but it cannot independently establish:

- A Master's degree.
- Several years of professional model training and deployment.
- Fluent English or German.
- Experience shipping models to actual production users.

Those need to be demonstrated through your education, previous experience and interview.

Also, distinguish between implemented features and experimental demonstrations. A small, properly evaluated GRPO experiment is more credible than claiming production-scale RLHF without having done it.

**Recommendation:** Build one complete, working pipeline around Qwen2.5-0.5B, then add advanced techniques. The strongest evidence is taking a model from training data to a tested, optimised, documented, and deployable engineering assistant.

I can also help you turn this specification into the actual GitHub repository, including the folder structure, YAML configurations, Python scripts and the first executable SFT notebook.