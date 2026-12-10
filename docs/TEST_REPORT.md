# Test report (7 Dec 2026)

Environment: CPU sandbox, torch 2.15, transformers 5.26, TRL 1.19, PEFT 0.22. No Hugging Face access, so a
177k-parameter Qwen2-style model with a locally trained tokenizer stood in for Qwen2.5-0.5B.

| Stage | Result |
|---|---|
| Unit tests | 12/12 pass |
| data (`generate_qa.py`) | 87/9 SFT and 33/3 DPO train/val rows; deterministic for a fixed seed |
| SFT (LoRA, merge) | runs; loss decreases; merged weights saved |
| DPO (LoRA, merge) | runs on conversational pairs; merged weights saved |
| Evaluate + gate | runs; exits 1 on failure (untrained model: acc 0.00, refusal 0.00) |
| Learning check | overfit run (80 epochs): accuracy 0.00 -> 0.43, refusal 0.00 -> 0.67, i.e. training signal reaches eval |
| Quantise | INT8 0.35 MB vs FP32 0.72 MB; top-5 overlap 1.0; max logit diff 0.015 |
| Release | refuses on failed gate; succeeds on passing report; refuses duplicate version; manifest + model card written |

## Bugs found and fixed by this run
1. `warmup_ratio` removed in transformers 5 -> `config.warmup_kwargs` picks the right argument.
2. TRL defaults to bf16 and fails on CPU -> precision set explicitly, `use_cpu` when no GPU.
3. `apply_chat_template` returns a BatchEncoding in transformers 5 -> `data.encode_prompt` is version-proof.
4. DPO pairs were plain strings (no system prompt/chat template) -> now conversational, matching SFT/eval.
5. `torch_dtype` deprecated -> `dtype` (requires transformers >= 4.56); quantise uses `torch.ao.quantization`.

## Not tested
Qwen2.5-0.5B on a GPU, fp16 training, the LLM-as-judge (`judge.py`), the notebooks executed in Colab, bitsandbytes.


## Update: multi-model integration (7 Dec 2026)
Added presets `llama32_1b` and `qwen4_35b_a3b` (`src/llmpt/models.py`), `merge_adapter`, per-preset configs.
Tests grew from 12 to 22 (CPU, ~90 s): preset resolution and overrides; Llama naming/licence rules and release
artefacts (`NOTICE`, `LICENSE`, "Built with Llama"); `reasoning_effort` reaching eval/DPO/SFT text; `<think>`
stripping; merged workflow; adapter workflow (SFT adapter -> merge -> DPO adapter -> merge -> eval, and eval of an
un-merged adapter); 4-bit presets skipping INT8 parity.
The tiny model stands in for both new presets (with `hf_id`, `trust_remote_code`, `load_in_4bit` overridden), so the
4-bit loading, `trust_remote_code`, `AutoModelForImageTextToText` fallback and real tokenizers were NOT exercised.
