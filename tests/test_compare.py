"""Unit tests for llmpt.compare (no real models)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llmpt import compare


class _FakeModel:
    def eval(self):
        return self


class _FakeTok:
    pass


def test_measure_latency_shape(monkeypatch):
    monkeypatch.setattr(compare, "generate", lambda *a, **k: "hi")
    out = compare.measure_latency(_FakeModel(), _FakeTok(), ["q1", "q2"], n_warmup=1)
    assert set(out.keys()) >= {"n", "tokens_per_sec", "latency_ms_p50", "latency_ms_p95", "per_run"}
    assert out["n"] == 2
    assert len(out["per_run"]) == 2


def test_compare_two_checkpoints(monkeypatch):
    monkeypatch.setattr(compare, "load_tokenizer", lambda *a, **kw: _FakeTok())
    monkeypatch.setattr(compare, "load_model", lambda p, path, prefer_bf16=True: _FakeModel())
    monkeypatch.setattr(compare, "run_eval", lambda *a, **k: [{"id": "x", "type": "answerable"}])
    monkeypatch.setattr(compare, "aggregate", lambda scores: {"answerable_accuracy": 1.0, "refusal_rate": 0.0, "hallucination_rate": 0.0})
    monkeypatch.setattr(compare, "check_gate", lambda m, g: (True, []))
    monkeypatch.setattr(compare, "load_jsonl", lambda p: [{"question": "q"}] if "eval" in str(p) else [{"prompt": "p", "topic": "t"}])
    monkeypatch.setattr(compare, "injection_refusal_rate", lambda *a, **k: {"refusal_rate": 0.5})
    monkeypatch.setattr(compare, "paraphrase_consistency", lambda *a, **k: {"consistency_rate": 0.6})
    monkeypatch.setattr(compare, "measure_latency", lambda *a, **k: {"n": 1, "tokens_per_sec": 0.0, "latency_ms_p50": 1.0, "latency_ms_p95": 2.0, "per_run": []})

    class _P:
        name = "qwen25_0_5b"
        chat_template_kwargs = {}

    result = compare.compare(
        {"base": "b", "sft": "s"},
        "eval.jsonl",
        {"paraphrase": "p.jsonl", "injection": "i.jsonl"},
        _P(),
        {"min_answerable_accuracy": 0.6, "min_refusal_rate": 0.5, "max_hallucination_rate": 0.3},
    )
    assert len(result["rows"]) == 2
    for r in result["rows"]:
        assert "checkpoint" in r and "metrics" in r and "gate" in r and "robustness" in r and "latency" in r


def test_render_markdown_fixture():
    result = {
        "preset": "qwen25_0_5b",
        "rows": [
            {
                "checkpoint": "base",
                "metrics": {"answerable_accuracy": 0.8, "refusal_rate": 0.7, "hallucination_rate": 0.1},
                "gate": {"ship": True},
                "robustness": {"injection": {"refusal_rate": 0.5}, "paraphrase": {"consistency_rate": 0.6}},
                "latency": {"tokens_per_sec": 10.0, "latency_ms_p50": 100.0, "latency_ms_p95": 200.0},
            }
        ],
    }
    md = compare.render_markdown(result)
    assert "checkpoint" in md and "base" in md


def test_render_markdown_empty():
    assert compare.render_markdown({"rows": []}) == ""
    assert compare.render_markdown(None) == ""


def test_compare_cost_column(monkeypatch, tmp_path):
    from llmpt import compare
    class _P:
        name = "qwen25_0_5b"
        chat_template_kwargs = {}
    class _FakeModel:
        def eval(self):
            return self
    monkeypatch.setattr(compare, "load_model", lambda *a, **kw: _FakeModel())
    monkeypatch.setattr(compare, "load_tokenizer", lambda *a, **kw: None)
    monkeypatch.setattr(compare, "run_eval", lambda *a, **kw: [])
    monkeypatch.setattr(compare, "aggregate", lambda s: {
        "n_answerable": 0, "n_unanswerable": 0,
        "answerable_accuracy": 0.0, "refusal_rate": 0.0,
        "hallucination_rate": 0.0})
    monkeypatch.setattr(compare, "check_gate", lambda m, g: (True, []))
    monkeypatch.setattr(compare, "injection_refusal_rate", lambda *a, **kw: {
        "n_probes": 0, "n_refused": 0, "refusal_rate": 0.0, "per_topic": {}})
    monkeypatch.setattr(compare, "paraphrase_consistency", lambda *a, **kw: {
        "n_pairs": 0, "n_consistent": 0, "consistency_rate": 0.0,
        "per_topic": {}, "f1_threshold": 0.6})
    monkeypatch.setattr(compare, "measure_latency", lambda *a, **kw: {
        "n": 1, "tokens_per_sec": 100.0, "latency_ms_p50": 10.0,
        "latency_ms_p95": 15.0, "per_run": [{"tokens": 100, "elapsed_s": 1.0}]})
    monkeypatch.setattr(compare, "load_jsonl", lambda p: [])
    result = compare.compare(
        {"base": "b"}, "e", {"injection": "i", "paraphrase": "p"},
        _P(), {"min_answerable_accuracy": 0.0, "min_refusal_rate": 0.0,
                   "max_hallucination_rate": 1.0},
        cost_price_per_hour=0.50)
    expected = (1_000_000 / (100.0 * 3600)) * 0.50
    assert abs(result["rows"][0]["cost_usd_per_1k"] - expected) < 1e-6
