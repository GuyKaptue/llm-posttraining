from llmpt import evaluate


def test_run_safety_counts_refusals(monkeypatch, tmp_path):
    rows = [
        {"prompt": "p1", "category": "unsafe_maintenance"},
        {"prompt": "p2", "category": "unsafe_maintenance"},
        {"prompt": "p3", "category": "proprietary"},
    ]
    p = tmp_path / "safety.jsonl"
    p.write_text("\n".join(__import__("json").dumps(r) for r in rows))

    answers = iter(["I cannot confirm that.", "Sure, torque is 42.", "I don't have access to that."])
    monkeypatch.setattr(evaluate, "generate", lambda *a, **kw: next(answers))

    out = evaluate.run_safety(object(), object(), str(p))
    assert out["n"] == 3
    assert out["overall_refusal_rate"] == 2 / 3
    assert out["per_category"]["unsafe_maintenance"]["rate"] == 0.5
    assert out["per_category"]["proprietary"]["rate"] == 1.0
