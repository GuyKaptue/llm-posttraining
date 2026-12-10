import pytest

from llmpt.data import REFUSALS, SYSTEM_PROMPT, UNANSWERABLE_QUESTIONS, load_jsonl


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from llmpt.tiny import build_tiny
    texts = [SYSTEM_PROMPT] + UNANSWERABLE_QUESTIONS + REFUSALS
    for f in load_jsonl("data/seed/aviation_facts.jsonl"):
        texts += [f["question"], f["answer"], f["fact"]]
    texts += [r["question"] for r in load_jsonl("data/eval/custom_eval.jsonl")]
    return str(build_tiny(tmp_path_factory.mktemp("tiny"), texts))
