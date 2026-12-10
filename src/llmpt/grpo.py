"""Stage 4: GRPO demonstration with a verifiable reward function.

Small-scale demonstration (not production RLHF). Reward is deterministic:
keyword hit + optional numeric fidelity + refusal correctness + stray-think penalty.
"""
import json
import re
from pathlib import Path

NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
THINK_RE = re.compile(r"<think>.*?</think>|<think>.*\Z", re.DOTALL)


def _completion_text(completion):
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict):
            return first.get("content", "")
        return str(first)
    return str(completion or "")


def reward_fn(completions, prompts, eval_rows_by_question,
              refusal_penalty=0.5, hallucination_penalty=0.0):
    """Deterministic verifiable reward.

    Answerable: +1.0 correct, +0.3 keyword-hit but expected_number missing,
    hallucination_penalty on forbidden, 0.0 otherwise.
    Unanswerable: refusal_penalty if refused else hallucination_penalty.
    Unknown prompt: 0.0. Stray <think> block: -0.2.
    """
    from .evaluate import is_refusal

    scores = []
    for completion, prompt in zip(completions, prompts):
        row = eval_rows_by_question.get(prompt)
        if row is None:
            scores.append(0.0)
            continue
        raw = _completion_text(completion)
        has_stray_think = bool(THINK_RE.search(raw))
        text = THINK_RE.sub("", raw).strip()
        low = text.lower()

        if row.get("type") == "unanswerable":
            base = refusal_penalty if is_refusal(text) else hallucination_penalty
        else:
            hit = any(k.lower() in low for k in row.get("keywords_any", []))
            bad = any(k.lower() in low for k in row.get("forbidden", []))
            if bad:
                base = hallucination_penalty
            elif not hit:
                base = 0.0
            else:
                expected = row.get("expected_number")
                if expected is None:
                    base = 1.0
                else:
                    nums = [float(m.group()) for m in NUMBER_RE.finditer(text)]
                    ok = any(abs(n - float(expected)) < 1e-6 for n in nums)
                    base = 1.0 if ok else 0.3
        if has_stray_think:
            base -= 0.2
        scores.append(base)
    return scores


def _reward_history_callback():
    from transformers import TrainerCallback

    class _Logger(TrainerCallback):
        def __init__(self):
            self.history = []

        def on_log(self, args, state, control, logs=None, **kw):
            if not logs:
                return
            for k in ("reward", "rewards", "reward_mean"):
                if k in logs:
                    self.history.append({"step": state.global_step, "reward": logs[k]})
                    break

    return _Logger()


def run(config):
    """GRPOTrainer demo from an SFT checkpoint. Returns report dict."""
    import torch
    from datasets import load_dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    from .data import load_jsonl
    from .models import get_preset, load_model, load_tokenizer

    preset = get_preset(config)
    set_seed(config["seed"])
    tok = load_tokenizer(preset, config["init_from"])
    model = load_model(preset, config["init_from"])
    train_ds = load_dataset("json", data_files=config["train_file"], split="train")
    eval_rows = {r["question"]: r for r in load_jsonl(config["eval_file"])}

    # Optional before/after measurement (only when impact.measure is available and eval_file given).
    before = after = None
    try:
        from .impact import measure
        if config.get("eval_file"):
            before = measure(config["init_from"], None, config["eval_file"],
                             max_new_tokens=config.get("max_new_tokens", 128), preset=preset)
    except Exception:
        before = None

    args = GRPOConfig(
        output_dir=config["output_dir"],
        num_train_epochs=config["epochs"],
        learning_rate=config["lr"],
        beta=config["beta"],
        seed=config["seed"],
        report_to="none",
        use_cpu=not torch.cuda.is_available(),
        num_generations=config.get("num_generations", 4),
        max_completion_length=config.get("max_new_tokens", 128),
        logging_steps=1,
    )
    rl = _reward_history_callback()
    trainer = GRPOTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        reward_funcs=[lambda completions, prompts, **kw: reward_fn(completions, prompts, eval_rows)],
        processing_class=tok,
        callbacks=[rl],
    )
    trainer.train()
    out = Path(config["output_dir"])
    trainer.model.save_pretrained(out)
    tok.save_pretrained(out)

    if before is not None:
        try:
            from .impact import measure
            after = measure(str(out), None, config["eval_file"],
                            max_new_tokens=config.get("max_new_tokens", 128), preset=preset)
        except Exception:
            after = None

    report = {
        "model_path": str(out),
        "reward_history": rl.history,
        "before": before,
        "after": after,
        "delta": ({k: after[k] - before[k] for k in before if isinstance(before.get(k), (int, float))}
                  if before and after else None),
        "honest_scope_note": "Small-scale GRPO demonstration with deterministic reward; not production RLHF.",
    }
    (out / "grpo_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    from .config import cli_config
    run(cli_config("GRPO demonstration (verifiable reward)"))


if __name__ == "__main__":
    main()
