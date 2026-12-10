"""L1 unstructured pruning on attention projections.

Supports single-amount mode (backward compatible) and sweep mode.
"""
import json
from pathlib import Path

from .config import cli_config
from .models import get_preset, load_model, load_tokenizer


def _prune_utils():
    # torch.nn.utils.prune is a submodule; import explicitly for portability.
    from torch.nn.utils import prune as _p
    return _p


def apply_l1_prune(model, target_modules, amount):
    import torch
    p = _prune_utils()
    pruned = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and any(t in name for t in target_modules):
            p.l1_unstructured(module, name="weight", amount=amount)
            p.remove(module, "weight")
            pruned += 1
    return pruned


def measure_sparsity(model, target_modules):
    n_zero = n_total = 0
    for name, module in model.named_modules():
        if hasattr(module, "weight") and any(t in name for t in target_modules):
            try:
                w = module.weight
            except Exception:
                continue
            n_zero += int((w == 0).sum().item())
            n_total += w.numel()
    return n_zero / n_total if n_total else 0.0


def _save(model, tok, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return out


def run(config):
    """Prune and save. Returns output path (single mode) or report dict (sweep)."""
    preset = get_preset(config)
    base_path = config["model_path"]
    targets = config.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
    tok = load_tokenizer(preset, base_path)

    amounts = config.get("amounts")
    if amounts:
        from .impact import measure, _release_model
        ctf = config.get("chat_template_file")
        base = measure(base_path, None, config["eval_file"], preset=preset, chat_template_file=ctf)
        sweep = []
        for amt in amounts:
            if amt < 0 or amt >= 1:
                raise ValueError(f"amount must be in [0, 1): {amt}")
            model = load_model(preset, base_path, quantize=False)
            n_pruned = apply_l1_prune(model, targets, amt)
            achieved = measure_sparsity(model, targets)
            sub = Path(config["output_dir"]) / f"a{int(round(amt * 100)):02d}"
            _save(model, tok, sub)
            _release_model(model)
            m = measure(str(sub), None, config["eval_file"], preset=preset, chat_template_file=ctf)
            sweep.append({
                "amount_requested": amt,
                "amount_achieved": achieved,
                "n_layers_pruned": n_pruned,
                "model_path": str(sub),
                "metrics": m,
                "accuracy_retention": (m["answerable_accuracy"] / base["answerable_accuracy"]
                                       if base["answerable_accuracy"] else None),
            })
        report = {"base": base, "sweep": sweep,
                  "honest_scope_note": "L1 unstructured on attention projections; structured pruning is an extension."}
        out = Path(config["output_dir"]) / "quality_report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        try:
            from .mlflow_log import log_run
            log_run(config, "prune", {"n_sweep": len(sweep)}, [str(out)])
        except Exception:
            pass
        return {"report_path": str(out), **report}

    amount = config.get("amount", 0.1)
    if amount < 0 or amount >= 1:
        raise ValueError(f"amount must be in [0, 1): {amount}")
    model = load_model(preset, base_path, quantize=False)
    n_pruned = apply_l1_prune(model, targets, amount)
    if n_pruned == 0:
        raise ValueError(f"no Linear modules matched {targets}")
    out = _save(model, tok, config["output_dir"])
    print(f"pruned {n_pruned} Linear modules to {out}")
    return out


def main():
    cfg = cli_config("Prune (single or sweep)")
    run(cfg)


if __name__ == "__main__":
    main()
