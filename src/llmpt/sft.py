"""Stage 2: supervised fine-tuning with LoRA / QLoRA (TRL + PEFT).

Exposes `run(cfg)` (returns the saved model path) and `main()` (CLI wrapper).
"""
from pathlib import Path

from .config import cli_config, warmup_kwargs
from .models import get_preset, load_model, load_tokenizer, render_sft, save_result

# Keys forwarded from the YAML into SFTConfig when present (multi-GPU / FSDP).
_FSDP_KEYS = ("fsdp", "fsdp_config", "deepspeed")


def run(cfg):
    """Run one SFT job from an already-loaded config dict. Returns model path."""
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    preset, t, l = get_preset(cfg), cfg["train"], cfg["lora"]
    set_seed(cfg["seed"])
    tok = load_tokenizer(preset, cfg.get("base_model"), cfg.get("chat_template_file"))
    model = load_model(preset, cfg.get("base_model"), prefer_bf16=t.get("bf16", False))
    ds = render_sft(load_dataset("json", data_files=cfg["train_file"], split="train"), tok, preset)
    peft_cfg = LoraConfig(
        r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"],
        target_modules=l.get("target_modules", preset.lora_targets),
        task_type="CAUSAL_LM",
    )
    from .models import device_kind
    kind = device_kind()
    cuda = kind == "cuda"
    extra = {k: cfg[k] for k in _FSDP_KEYS if k in cfg}
    args = SFTConfig(
        output_dir=cfg["output_dir"], num_train_epochs=t["epochs"],
        per_device_train_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        learning_rate=t["lr"], **warmup_kwargs(SFTConfig, t["warmup_ratio"]),
        fp16=t.get("fp16", False) and cuda, bf16=t.get("bf16", False) and cuda,
        use_cpu=(kind == "cpu"),
        gradient_checkpointing=t.get("gradient_checkpointing", False),
        logging_steps=t["logging_steps"], seed=cfg["seed"], save_strategy="no",
        max_length=cfg["max_seq_length"], report_to="none",
        **extra,
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds,
                         processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    out = save_result(trainer, tok, Path(cfg["output_dir"]), preset)
    try:
        from .mlflow_log import log_run
        log_run(cfg, "sft", {"train_loss": float(getattr(trainer.state, "log_history", [{}])[-1].get("loss", 0.0))}, [str(out)])
    except Exception:
        pass
    return out


def main():
    cfg = cli_config("LoRA SFT")
    run(cfg)


if __name__ == "__main__":
    main()
