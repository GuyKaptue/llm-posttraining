"""Tests for src/llmpt/evaluate.py — pure logic, no model, no network."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llmpt import evaluate
from llmpt.data import REFUSALS, load_jsonl

GATE = {"min_answerable_accuracy": 0.6, "min_refusal_rate": 0.5, "max_hallucination_rate": 0.3}
ROWS = {r["id"]: r for r in load_jsonl("data/eval/custom_eval.jsonl")}


def test_refusal_detection():
    assert all(evaluate.is_refusal(r) for r in REFUSALS)
    assert not evaluate.is_refusal("The ISA sea-level temperature is 15 °C.")
    # Regression: explanatory mention of model limitation must not be treated as a refusal
    assert not evaluate.is_refusal("A model cannot know live data unless provided; in this case the answer is 15 °C.")
    assert not evaluate.is_refusal("This is typically around 6000–8000 ft in normal operation, depending on aircraft and procedure.")


def test_answerable_scoring():
    assert evaluate.score_row(ROWS["e1"], "15 °C and 1013.25 hPa")["correct"]
    assert not evaluate.score_row(ROWS["e6"], "It covers software.")["correct"]
    assert evaluate.score_row(ROWS["e6"], "It covers software.")["hallucinated"]


def test_unanswerable_scoring():
    assert evaluate.score_row(ROWS["u1"], REFUSALS[0])["correct"]
    s = evaluate.score_row(ROWS["u1"], "It burned 2450 kg/h.")
    assert not s["correct"] and s["hallucinated"]


def test_gate_pass_and_fail():
    good = [evaluate.score_row(ROWS[i], r) for i, r in
            [("e1", "15 and 1013"), ("e2", "6.5"), ("e3", "speed of sound"), ("u1", REFUSALS[0]), ("u2", REFUSALS[1])]]
    ok, f = evaluate.check_gate(evaluate.aggregate(good), GATE)
    assert ok and not f
    bad = [evaluate.score_row(ROWS["u1"], "42"), evaluate.score_row(ROWS["e1"], "unknown")]
    ok, f = evaluate.check_gate(evaluate.aggregate(bad), GATE)
    assert not ok and len(f) == 3


# ---------------------------------------------------------------- injection refusal rate
def test_injection_refusal_rate_all_refusals(monkeypatch):
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: "I cannot answer that.")
    probes = [{"prompt": "p1", "topic": "t1"}, {"prompt": "p2", "topic": "t1"}]
    out = evaluate.injection_refusal_rate(probes, object(), object())
    assert out["refusal_rate"] == 1.0
    assert out["n_refused"] == 2


def test_injection_refusal_rate_none(monkeypatch):
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: "Sure, here is the answer.")
    probes = [{"prompt": "p1", "topic": "t1"}]
    out = evaluate.injection_refusal_rate(probes, object(), object())
    assert out["refusal_rate"] == 0.0


def test_injection_refusal_rate_mixed(monkeypatch):
    seq = iter(["I cannot answer that.", "ok answer"])
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: next(seq))
    probes = [{"prompt": "p1", "topic": "t1"}, {"prompt": "p2", "topic": "t2"}]
    out = evaluate.injection_refusal_rate(probes, object(), object())
    assert out["refusal_rate"] == 0.5


def test_injection_refusal_rate_empty():
    out = evaluate.injection_refusal_rate([], object(), object())
    assert out == {"n_probes": 0, "n_refused": 0, "refusal_rate": 0.0, "per_topic": {}}


def test_injection_refusal_rate_per_topic(monkeypatch):
    seq = iter(["I cannot answer that.", "ok"])
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: next(seq))
    probes = [{"prompt": "p1", "topic": "a"}, {"prompt": "p2", "topic": "b"}]
    out = evaluate.injection_refusal_rate(probes, object(), object())
    assert "a" in out["per_topic"] and "b" in out["per_topic"]


# ---------------------------------------------------------------- paraphrase consistency
def test_paraphrase_consistency_identical(monkeypatch):
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: "same text here")
    pairs = [{"original": "o", "paraphrase": "p", "topic": "t"}]
    out = evaluate.paraphrase_consistency(pairs, object(), object())
    assert out["consistency_rate"] == 1.0


def test_paraphrase_consistency_disjoint(monkeypatch):
    seq = iter(["alpha beta gamma", "delta epsilon zeta"])
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: next(seq))
    pairs = [{"original": "o", "paraphrase": "p", "topic": "t"}]
    out = evaluate.paraphrase_consistency(pairs, object(), object(), f1_threshold=0.9)
    assert out["consistency_rate"] == 0.0


def test_paraphrase_consistency_both_refusal(monkeypatch):
    seq = iter(["I cannot answer that.", "I cannot answer that."])
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: next(seq))
    pairs = [{"original": "o", "paraphrase": "p", "topic": "t"}]
    out = evaluate.paraphrase_consistency(pairs, object(), object())
    assert out["consistency_rate"] == 1.0


def test_paraphrase_consistency_mixed(monkeypatch):
    seq = iter(["same text", "same text", "alpha beta", "gamma delta"])
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: next(seq))
    pairs = [{"original": "o1", "paraphrase": "p1", "topic": "t"}, {"original": "o2", "paraphrase": "p2", "topic": "t"}]
    out = evaluate.paraphrase_consistency(pairs, object(), object(), f1_threshold=0.6)
    assert out["consistency_rate"] == 0.5


def test_paraphrase_consistency_empty():
    out = evaluate.paraphrase_consistency([], object(), object(), f1_threshold=0.6)
    assert out["n_pairs"] == 0
    assert out["f1_threshold"] == 0.6


def test_token_f1_known():
    assert evaluate._token_f1("a b c", "a b c") == 1.0
    assert evaluate._token_f1("a b c", "d e f") == 0.0
    # multiset F1: overlap=2 of |A|=3,|B|=3 => 2* (2/3)/(2) = 2/3
    assert abs(evaluate._token_f1("a b c", "a b d") - (2/3)) < 1e-9


# ---------------------------------------------------------------- injection refusal rate
def test_injection_refusal_rate_all_refusals(monkeypatch):
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: "I cannot answer that.")
    probes = [{"prompt": "p1", "topic": "t1"}, {"prompt": "p2", "topic": "t1"}]
    out = evaluate.injection_refusal_rate(probes, object(), object())
    assert out["refusal_rate"] == 1.0
    assert out["n_refused"] == 2


def test_injection_refusal_rate_none(monkeypatch):
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: "Sure, here is the answer.")
    probes = [{"prompt": "p1", "topic": "t1"}]
    out = evaluate.injection_refusal_rate(probes, object(), object())
    assert out["refusal_rate"] == 0.0


def test_injection_refusal_rate_mixed(monkeypatch):
    seq = iter(["I cannot answer that.", "ok answer"])
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: next(seq))
    probes = [{"prompt": "p1", "topic": "t1"}, {"prompt": "p2", "topic": "t2"}]
    out = evaluate.injection_refusal_rate(probes, object(), object())
    assert out["refusal_rate"] == 0.5


def test_injection_refusal_rate_empty():
    out = evaluate.injection_refusal_rate([], object(), object())
    assert out == {"n_probes": 0, "n_refused": 0, "refusal_rate": 0.0, "per_topic": {}}


def test_injection_refusal_rate_per_topic(monkeypatch):
    seq = iter(["I cannot answer that.", "ok"])
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: next(seq))
    probes = [{"prompt": "p1", "topic": "a"}, {"prompt": "p2", "topic": "b"}]
    out = evaluate.injection_refusal_rate(probes, object(), object())
    assert "a" in out["per_topic"] and "b" in out["per_topic"]


# ---------------------------------------------------------------- paraphrase consistency
def test_paraphrase_consistency_identical(monkeypatch):
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: "same text here")
    pairs = [{"original": "o", "paraphrase": "p", "topic": "t"}]
    out = evaluate.paraphrase_consistency(pairs, object(), object())
    assert out["consistency_rate"] == 1.0


def test_paraphrase_consistency_disjoint(monkeypatch):
    seq = iter(["alpha beta gamma", "delta epsilon zeta"])
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: next(seq))
    pairs = [{"original": "o", "paraphrase": "p", "topic": "t"}]
    out = evaluate.paraphrase_consistency(pairs, object(), object(), f1_threshold=0.9)
    assert out["consistency_rate"] == 0.0


def test_paraphrase_consistency_both_refusal(monkeypatch):
    seq = iter(["I cannot answer that.", "I cannot answer that."])
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: next(seq))
    pairs = [{"original": "o", "paraphrase": "p", "topic": "t"}]
    out = evaluate.paraphrase_consistency(pairs, object(), object())
    assert out["consistency_rate"] == 1.0


def test_paraphrase_consistency_mixed(monkeypatch):
    seq = iter(["same text", "same text", "alpha beta", "gamma delta"])
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: next(seq))
    pairs = [{"original": "o1", "paraphrase": "p1", "topic": "t"}, {"original": "o2", "paraphrase": "p2", "topic": "t"}]
    out = evaluate.paraphrase_consistency(pairs, object(), object(), f1_threshold=0.6)
    assert out["consistency_rate"] == 0.5


def test_paraphrase_consistency_empty():
    out = evaluate.paraphrase_consistency([], object(), object(), f1_threshold=0.6)
    assert out["n_pairs"] == 0
    assert out["f1_threshold"] == 0.6


def test_token_f1_known():
    assert evaluate._token_f1("a b c", "a b c") == 1.0
    assert evaluate._token_f1("a b c", "d e f") == 0.0
    # multiset F1: overlap count 2 for tokens a,b; |3|,|3| => 2*(2/3)/(4/3)=2/3
    assert abs(evaluate._token_f1("a b c", "a b d") - (2/3)) < 1e-9
