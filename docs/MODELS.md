# Choosing a base model (`PRESET=...`)

| | `qwen25_0_5b` (default) | `llama32_1b` | `qwen4_35b_a3b` | `smollm2_135m` (CI smoke test) |
|---|---|---|---|---|
| Hugging Face id | Qwen/Qwen2.5-0.5B-Instruct | meta-llama/Llama-3.2-1B-Instruct | Qwen/Qwen4-35B-A3B | HuggingFaceTB/SmolLM2-135M |
| Size | 0.5B dense | 1.23B dense | 35B MoE, 3B active | 135M dense |
| Licence | Apache-2.0 | Llama 3.2 Community License | Apache-2.0 | Apache-2.0 |
| Access | public | gated: accept terms + HF token | public | public |
| Hardware | free Colab T4 | Colab T4 (fp16, grad. checkpointing) | large multi-GPU / high-memory GPU | CPU / MPS |
| Training | LoRA, merged | LoRA, merged | QLoRA (4-bit NF4), adapter saved | LoRA, merged |
| Validation status | full CPU e2e + unit tests | code path tested via tiny model | code path tested via tiny model; **real weights not run** | full CPU e2e + unit tests |
| Measured artifacts | — | — | — | sft/merged, dpo/merged, eval/report.json, quantised/parity.json, impact/impact_report.json, compare/comparison.json |

Run: `make all PRESET=qwen25_0_5b` or `make all PRESET=smollm2_135m` (CPU-only smoke test). Everything model-specific lives in `src/llmpt/models.py`; override any field per run under `model:` in a config.

## Measured results on smollm2_135m (135M toy model)

| Metric | base | SFT | DPO | Gate | Verdict |
|---|---:|---:|---:|---:|---|
| answerable_accuracy | 0.3158 | **0.5263** | **0.5263** | ≥ 0.6 | all FAIL |
| refusal_rate | 0.0000 | **0.8000** | **0.8000** | ≥ 0.5 | all PASS |
| hallucination_rate | 0.3019 | **0.0566** | **0.0566** | ≤ 0.3 | all PASS |
| p50 latency (ms) | 1852 | ~1712 | 1627 | — | SFT→DPO −85 ms |
| p95 latency (ms) | 1976 | ~1799 | 1691 | — | SFT→DPO −107 ms |
| injection refusal | 0.0000 | **0.8689** | **0.8689** | — | SFT/DPO equal |
| paraphrase consistency | 0.7037 | **0.4815** | **0.4815** | — | −22 pp regression |

**Key finding:** SFT carried the entire quality gain. DPO added 0.00 on all five quality/robustness metrics; DPO only improved latency (−85 ms p50 vs SFT, −225 ms vs base).

## Llama 3.2 (obligations the pipeline enforces)

`make release` fails unless: (1) the released model's name begins with `Llama`; (2) a copy of the licence text exists at `licenses/LLAMA_3_2_LICENSE.txt`. It then writes the required `NOTICE` ("Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright (c) Meta Platforms, Inc. All Rights Reserved."), copies the licence as `LICENSE`, and puts "Built with Llama" plus the Acceptable Use Policy link in the model card.

You still have to: display "Built with Llama" on your own website/product docs, and keep use within the Acceptable Use Policy. That policy excludes military/warfare and ITAR-controlled uses and lists operating transportation technologies as a risk area, so have your legal/compliance team check it against your target use cases. This is not legal advice.

Llama's custom licence is also a weaker fit than Apache-2.0 for a sovereign, redistributable setup.

## Qwen4-35B-A3B (what is handled, what is not verified)

Handled by the preset: `trust_remote_code=True` for the reference tokenizer (install `requirements-qwen4.txt`, which adds `tiktoken`); 4-bit QLoRA with `target_modules="all-linear"` so no layer names are guessed; thinking switched off (`reasoning_effort: off`) in SFT text, DPO prompts, eval and parity prompts, with `</think>blocks stripped before scoring; loader tries `AutoModelForCausalLM`, then `AutoModelForImageTextToText` (the card lists it as a vision-language model); merge-between-stages workflow so DPO's reference is the SFT model.

Not verified (no access to the weights from the build sandbox):
- **Tokenizer/template.** The card says the Jinja template is for backward compatibility and token IDs can differ from the reference tokenizer. If `AutoTokenizer` has no chat template, set `chat_template_file:` to the template in the model repo's `tokenizer-compat/`. Check that training and serving use the same token IDs.
- That `reasoning_effort` is the accepted template variable (the card documents it via `chat_template_kwargs`).
- Which transformers/TRL/PEFT/bitsandbytes versions load `qwen4_moe`, and whether `all-linear` reaches the expert weights (fused 3-D expert tensors would not get LoRA; attention and shared layers would).
- GPU memory needs and training stability. Start with a handful of steps and watch loss and memory.
- The sampling settings on the card are for chat use; eval here is greedy for reproducibility.

## Measured presets: smollm2_135m (CI smoke test)

The `smollm2_135m` preset (HuggingFaceTB/SmolLM2-135M, 135M dense, Apache-2.0) is the only preset with full measured artifacts:

- **SFT:** loss 1.364 → 0.874, entropy 1.012, 54.43s on MPS
- **DPO:** loss 0.684, entropy 2.275, 48.14s on MPS
- **Eval gate:** acc 0.5263 (FAIL < 0.6), refusal 0.8 (PASS ≥ 0.5), hallucination 0.0566 (PASS ≤ 0.3)
- **INT8 parity:** overlap 0.6226 (PASS ≥ 0.6), max logit diff 17.75, size 538 → 249 MB (−54%)
- **Pruning @ 0.2:** acc 0.4211 (retention 0.80, −20% quality)
- **Comparison:** base 0.3158 / SFT 0.5263 / DPO 0.5263 — SFT carried the entire quality gain; DPO added 0.00
