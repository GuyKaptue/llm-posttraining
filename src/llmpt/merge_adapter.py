"""Merge a LoRA adapter into its base in full precision (bf16/fp16/fp32), never into a 4-bit base.

QLoRA workflow for adapter presets (qwen4_35b_a3b):
  sft (adapter) -> merge_adapter -> dpo (adapter on merged SFT, so the DPO reference is the SFT model)
  -> merge_adapter -> eval/release on the merged model.
"""
from pathlib import Path

from .config import cli_config
from .models import get_preset, load_model, load_tokenizer


def merge(preset, adapter_dir, out_dir, chat_template_file=None):
    model = load_model(preset, adapter_dir, quantize=False, prefer_bf16=True)
    out = Path(out_dir)
    model.merge_and_unload().save_pretrained(out)
    load_tokenizer(preset, adapter_dir, chat_template_file).save_pretrained(out)
    return out


def main():
    cfg = cli_config("Merge LoRA adapter into full-precision base")
    out = merge(get_preset(cfg), cfg["adapter_path"], cfg["output_dir"], cfg.get("chat_template_file"))
    print(f"merged model saved to {out}")


if __name__ == "__main__":
    main()
