"""Distillation demonstration: teacher generates, judge filters, student SFTs.

Writes distill_report.json with before/after metrics when eval_file is provided.
Not part of the production chain.
"""
import json
from pathlib import Path


# Module-level exposures for test monkeypatching
load_tokenizer = None
load_model = None
generate = None
judge_one = None
sft_run = None


def generate_teacher_data(teacher_path, prompts, out_file,
                          judge_model=None, judge_tok=None,
                          min_score=4, max_new_tokens=256,
                          preset=None):
    """Teacher generates an answer per prompt; when a judge is given,
    filter by judge_one >= min_score. Write {prompt, answer, score}
    rows to out_file and return it."""
    if load_tokenizer is None or load_model is None or generate is None:
        raise RuntimeError("Module-level load_tokenizer/load_model/generate not set")

    tok = load_tokenizer(preset, teacher_path)
    model = load_model(preset, teacher_path).eval()
    rows = []
    for p in prompts:
        answer = generate(model, tok, p, max_new_tokens,
                          preset.chat_template_kwargs if preset else None)
        score = judge_one(judge_model, judge_tok, p, "", answer) \
            if judge_model is not None else None
        if score is None or score >= min_score:
            rows.append({"prompt": p, "answer": answer, "score": score})
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out


def run(config):
    """teacher -> judge filter -> sft_distill.jsonl -> student SFT.

    When eval_file and output_dir are present, measures baseline/final with
    impact.measure and writes distill_report.json. Returns report dict or
    student path (legacy).
    """
    from .data import load_jsonl as _load_jsonl
    from .models import get_preset, load_model as _lm, load_tokenizer as _lt
    from . import sft as _sft

    prompts = [r["question"] for r in _load_jsonl(config["prompts_file"])]
    teacher_preset = get_preset({"preset": config["teacher_preset"]})
    judge_model = judge_tok = None
    if config.get("min_score", 0) > 0:
        judge_preset = get_preset({"preset": config.get("judge_preset", config["teacher_preset"])})
        judge_tok = _lt(judge_preset, config["teacher_path"])
        judge_model = _lm(judge_preset, config["teacher_path"]).eval()
    dist_path = generate_teacher_data(
        config["teacher_path"], prompts, config["distill_out"],
        judge_model, judge_tok, config.get("min_score", 4),
        preset=teacher_preset)

    # Count kept rows for report.
    n_kept = sum(1 for _ in open(dist_path, encoding="utf-8") if _.strip())

    before = after = None
    eval_file = config.get("eval_file")
    if eval_file:
        try:
            from .impact import measure
            student_preset = get_preset({"preset": config.get("student_preset", config["teacher_preset"])})
            before = measure(config["student_base"], None, eval_file,
                             max_new_tokens=config.get("eval_max_new_tokens", 128),
                             preset=student_preset)
        except Exception:
            before = None

    sft_cfg = dict(config["sft_config"])
    sft_cfg["train_file"] = str(dist_path)
    sft_cfg["preset"] = config["student_preset"]
    sft_cfg["base_model"] = config["student_base"]
    # Allow tests to monkeypatch distill.sft_run; otherwise use sft.run.
    run_sft = sft_run or _sft.run
    student_path = run_sft(sft_cfg)

    if eval_file and before is not None:
        try:
            from .impact import measure
            student_preset = get_preset({"preset": config.get("student_preset", config["teacher_preset"])})
            after = measure(str(student_path), None, eval_file,
                            max_new_tokens=config.get("eval_max_new_tokens", 128),
                            preset=student_preset)
        except Exception:
            after = None

    report = {
        "teacher_path": config.get("teacher_path"),
        "student_base": config.get("student_base"),
        "student_path": str(student_path),
        "distill_file": str(dist_path),
        "n_prompts": len(prompts),
        "n_kept": n_kept,
        "dropped": {"total": len(prompts) - n_kept},
        "before": before,
        "after": after,
        "delta": ({k: after[k] - before[k] for k in before
                   if isinstance(before.get(k), (int, float)) and isinstance(after.get(k), (int, float))}
                  if before and after else None),
        "honest_scope_note": "Response-level distillation demonstration; not logit-KL distillation.",
    }

    out_dir = config.get("output_dir")
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "distill_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["report_path"] = str(out / "distill_report.json")
    return report


def main():
    from .config import cli_config
    run(cli_config("Distillation demonstration"))


if __name__ == "__main__":
    main()
