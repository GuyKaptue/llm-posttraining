"""FSDP config helper (config-validated, not a multi-GPU execution claim)."""
from __future__ import annotations

import json
from pathlib import Path

from .config import cli_config


def fsdp_kwargs(sharding_strategy="FULL_SHARD", transformer_layer_cls=None,
                activation_checkpointing=True, min_num_params=1_000_000):
    if sharding_strategy not in {"FULL_SHARD", "SHARD_GRAD_OP", "HYBRID_SHARD", "NO_SHARD"}:
        raise ValueError(f"unknown sharding_strategy: {sharding_strategy}")
    return {
        "fsdp": "full_shard auto_wrap" if sharding_strategy == "FULL_SHARD"
        else "shard_grad_op auto_wrap" if sharding_strategy == "SHARD_GRAD_OP"
        else sharding_strategy.lower(),
        "fsdp_config": {
            "activation_checkpointing": bool(activation_checkpointing),
            "min_num_params": int(min_num_params),
            "transformer_layer_cls_to_wrap": list(transformer_layer_cls or []),
        },
    }


def torchrun_command(config_path, nproc_per_node):
    return f"torchrun --nproc_per_node={int(nproc_per_node)} -m llmpt.sft --config {config_path}"


def main():
    cfg = cli_config("FSDP config generator")
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    kwargs = fsdp_kwargs(
        sharding_strategy=cfg.get("sharding", "FULL_SHARD"),
        transformer_layer_cls=cfg.get("transformer_layer_cls", []),
        activation_checkpointing=cfg.get("activation_checkpointing", True),
    )
    (out / "fsdp_kwargs.json").write_text(json.dumps(kwargs, indent=2), encoding="utf-8")
    cmd = torchrun_command(cfg["sft_config"], cfg.get("nproc_per_node", 2))
    (out / "launch.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + cmd + "\n", encoding="utf-8")
    print(cmd)


if __name__ == "__main__":
    main()
