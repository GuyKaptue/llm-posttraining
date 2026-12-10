import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from llmpt import distill


def test_generate_teacher_data_without_judge(monkeypatch, tmp_path):
    monkeypatch.setattr(distill, "load_tokenizer", lambda *a, **kw: object())
    monkeypatch.setattr(distill, "load_model", lambda *a, **kw: type("M", (), {"eval": lambda s: s})())
    monkeypatch.setattr(distill, "generate", lambda *a, **kw: "answer")
    out = distill.generate_teacher_data(
        "t", ["p1", "p2"], tmp_path / "x.jsonl")
    lines = out.read_text().strip().split("\n")
    assert len(lines) == 2


def test_generate_teacher_data_with_judge_filters(monkeypatch, tmp_path):
    monkeypatch.setattr(distill, "load_tokenizer", lambda *a, **kw: object())
    monkeypatch.setattr(distill, "load_model", lambda *a, **kw: type("M", (), {"eval": lambda s: s})())
    monkeypatch.setattr(distill, "generate", lambda *a, **kw: "answer")
    seq = iter([5, 2, 4])
    monkeypatch.setattr(distill, "judge_one", lambda *a, **kw: next(seq))
    out = distill.generate_teacher_data(
        "t", ["p1", "p2", "p3"], tmp_path / "x.jsonl",
        judge_model=object(), judge_tok=object(), min_score=4)
    lines = out.read_text().strip().split("\n")
    assert len(lines) == 2


def test_run_calls_sft_run(monkeypatch, tmp_path):
    dist_out = tmp_path / "x.jsonl"
    dist_out.write_text('{"prompt":"q","answer":"a","score":5}\n')
    monkeypatch.setattr(distill, "generate_teacher_data",
                        lambda *a, **kw: dist_out)
    called = {}
    def fake_sft(cfg):
        called["cfg"] = cfg
        return tmp_path / "ckpt"
    monkeypatch.setattr(distill, "sft_run", fake_sft)
    cfg = {
        "teacher_preset": "qwen25_7b", "teacher_path": "t",
        "student_preset": "qwen25_0_5b", "student_base": "s",
        "prompts_file": str(tmp_path / "p.jsonl"),
        "min_score": 0, "distill_out": str(tmp_path / "x.jsonl"),
        "sft_config": {"output_dir": str(tmp_path / "out"), "train": {}, "lora": {},
                       "max_seq_length": 1024, "seed": 42},
    }
    (tmp_path / "p.jsonl").write_text('{"question": "q"}\n')
    rep = distill.run(cfg)
    assert called["cfg"]["train_file"].endswith("x.jsonl")
    assert called["cfg"]["preset"] == "qwen25_0_5b"
    assert rep["student_path"].endswith("ckpt")


def test_run_writes_report_and_measures_before_after(monkeypatch, tmp_path):
    dist_out = tmp_path / "distill.jsonl"
    dist_out.write_text('{"prompt":"q","answer":"a","score":5}\n')

    monkeypatch.setattr(distill, "generate_teacher_data", lambda *a, **kw: dist_out)
    monkeypatch.setattr(distill, "sft_run", lambda cfg: tmp_path / "student_out")

    calls = []
    def fake_measure(model_path, tok_path, eval_file, **kw):
        calls.append({"model_path": model_path, "eval_file": eval_file})
        return {"model_path": model_path, "n": 1, "n_answerable": 1, "n_unanswerable": 0,
                "answerable_accuracy": 0.5, "refusal_rate": 0.5, "hallucination_rate": 0.1,
                "latency_ms_p50": 10.0, "latency_ms_p95": 20.0, "latency_ms_mean": 12.0}
    import llmpt.impact as imp
    monkeypatch.setattr(imp, "measure", fake_measure)

    eval_file = tmp_path / "eval.jsonl"
    eval_file.write_text('{"question":"q"}\n')
    prompts = tmp_path / "p.jsonl"
    prompts.write_text('{"question":"q"}\n')

    cfg = {
        "teacher_preset": "qwen25_7b", "teacher_path": "t",
        "student_preset": "qwen25_0_5b", "student_base": "base",
        "prompts_file": str(prompts), "eval_file": str(eval_file),
        "min_score": 0, "distill_out": str(dist_out),
        "output_dir": str(tmp_path / "out"),
        "sft_config": {"output_dir": str(tmp_path / "out"), "train": {}, "lora": {},
                       "max_seq_length": 128, "seed": 42},
    }
    rep = distill.run(cfg)
    assert len(calls) == 2
    assert calls[0]["model_path"] == "base"
    assert "student_out" in calls[1]["model_path"]
    rp = Path(rep["report_path"])
    assert rp.exists()
    data = json.loads(rp.read_text())
    assert data["before"]["answerable_accuracy"] == 0.5
    assert data["after"]["answerable_accuracy"] == 0.5
    assert "delta" in data