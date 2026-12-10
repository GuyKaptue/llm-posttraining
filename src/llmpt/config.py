"""Tiny YAML config loader with CLI helper."""
import argparse
from pathlib import Path
import yaml


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def cli_config(description=""):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, type=Path)
    return load_config(p.parse_args().config)


def warmup_kwargs(args_cls, ratio):
    """transformers>=5 replaced `warmup_ratio` with a float `warmup_steps` (<1 = ratio)."""
    import dataclasses
    names = {f.name for f in dataclasses.fields(args_cls)}
    return {"warmup_ratio": ratio} if "warmup_ratio" in names else {"warmup_steps": ratio}
