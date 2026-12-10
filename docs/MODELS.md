# Choosing a base model (`PRESET=...`)

| | `qwen25_0_5b` (default) | `llama32_1b` | `qwen4_35b_a3b` |
|---|---|---|---|
| Hugging Face id | Qwen/Qwen2.5-0.5B-Instruct | meta-llama/Llama-3.2-1B-Instruct | Qwen/Qwen4-35B-A3B |
| Size | 0.5B dense | 1.23B dense | 35B MoE, 3B active (+ n-gram embeddings) |
| Licence | Apache-2.0 | Llama 3.2 Community License | Apache-2.0 |
| Access | public | gated: accept terms + HF token | public |
| Hardware | free Colab T4 | Colab T4 (fp16, grad. checkpointing) | large multi-GPU / high-memory GPU |
| Training | LoRA, merged | LoRA, merged | QLoRA (4-bit NF4), adapter saved, merged in a separate step |
| Validation status | full CPU e2e + unit tests | code path tested via tiny model; real weights not run | code path tested via tiny model; **real weights not run** |

Run: `make all PRESET=llama32_1b` or, for the adapter workflow, `make all-adapter PRESET=qwen4_35b_a3b`.
Everything model-specific lives in `src/llmpt/models.py`; override any field per run under `model:` in a config.

## Llama 3.2 (obligations the pipeline enforces)
`make release` fails unless: (1) the released model's name begins with `Llama`; (2) a copy of the licence text exists at
`licenses/LLAMA_3_2_LICENSE.txt`. It then writes the required `NOTICE` ("Llama 3.2 is licensed under the Llama 3.2
Community License, Copyright (c) Meta Platforms, Inc. All Rights Reserved."), copies the licence as `LICENSE`, and puts
"Built with Llama" plus the Acceptable Use Policy link in the model card.
You still have to: display "Built with Llama" on your own website/product docs, and keep use within the Acceptable Use
Policy. That policy excludes military/warfare and ITAR-controlled uses and lists operating transportation technologies
as a risk area, so have your legal/compliance team check it against your target use cases. This is not legal advice.
Llama's custom licence is also a weaker fit than Apache-2.0 for a sovereign, redistributable setup.

## Qwen4-35B-A3B (what is handled, what is not verified)
Handled by the preset: `trust_remote_code=True` for the reference tokenizer (install `requirements-qwen4.txt`,
which adds `tiktoken`); 4-bit QLoRA with `target_modules="all-linear"` so no layer names are guessed; thinking
switched off (`reasoning_effort: off`) in SFT text, DPO prompts, eval and parity prompts, with `<think>` blocks
stripped before scoring; loader tries `AutoModelForCausalLM`, then `AutoModelForImageTextToText` (the card lists it as
a vision-language model); merge-between-stages workflow so DPO's reference is the SFT model.

Not verified (no access to the weights from the build sandbox):
- **Tokenizer/template.** The card says the Jinja template is for backward compatibility and token IDs can differ from
  the reference tokenizer. If `AutoTokenizer` has no chat template, set `chat_template_file:` to the template in the
  model repo's `tokenizer-compat/`. Check that training and serving use the same token IDs.
- That `reasoning_effort` is the accepted template variable (the card documents it via `chat_template_kwargs`).
- Which transformers/TRL/PEFT/bitsandbytes versions load `qwen4_moe`, and whether `all-linear` reaches the expert
  weights (fused 3-D expert tensors would not get LoRA; attention and shared layers would).
- GPU memory needs and training stability. Start with a handful of steps and watch loss and memory.
- The sampling settings on the card are for chat use; eval here is greedy for reproducibility.
