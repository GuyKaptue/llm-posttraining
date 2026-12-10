import json
import pytest
from llmpt import agent


@pytest.fixture
def corpus(tmp_path):
    rows = [
        {"id": "c-1", "topic": "hydraulics", "text": "Hydraulic systems on transport aircraft typically operate at 3000 psi."},
        {"id": "c-2", "topic": "propulsion", "text": "Turbofan bypass ratio measures bypass flow versus core flow."},
        {"id": "c-3", "topic": "maintenance", "text": "A-checks are light maintenance checks every 500-800 flight hours."},
    ]
    p = tmp_path / "corpus.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return agent.load_corpus(p)


def test_retrieve_returns_relevant_first(corpus):
    hits = agent.retrieve(corpus, "what pressure do hydraulic systems run at?")
    assert hits and hits[0][0] == "c-1"


def test_retrieve_returns_empty_on_no_overlap(corpus):
    assert agent.retrieve(corpus, "zzz qqq xxx") == []


def test_answer_builds_request_without_network(corpus, monkeypatch):
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["json"] = json

        class R:
            def raise_for_status(self): pass
            def json(self):
                return {"choices": [{"message": {"content": '{"answer":"ok","citations":[],"confidence":"low"}'}}]}
        return R()

    monkeypatch.setattr(agent.requests, "post", fake_post)
    out = agent.answer("hydraulic pressure?", corpus, api_base="http://x/v1")
    assert out["answer"] == "ok"
    assert "_retrieved" in out and out["_retrieved"][0] == "c-1"
    assert captured["json"]["response_format"]["type"] == "json_object"
