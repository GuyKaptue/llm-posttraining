import random
import pytest
from llmpt.data import (REFUSALS, build_dpo, build_sft, build_all, load_jsonl, split, UNANSWERABLE_QUESTIONS,
                        check_domain_coverage, REQUIRED_DOMAINS)

FACTS = load_jsonl("data/seed/aviation_facts.jsonl")


def test_sft_has_refusals_and_roles():
    rows = build_sft(FACTS, random.Random(0))
    assert all([m["role"] for m in r["messages"]] == ["system", "user", "assistant"] for r in rows)
    ref = sum(r["messages"][-1]["content"] in REFUSALS for r in rows)
    assert 0.15 < ref / len(rows) < 0.35


def test_dpo_chosen_differs_from_rejected():
    pairs = build_dpo(FACTS, random.Random(0))
    assert len(pairs) == len(FACTS) + len(UNANSWERABLE_QUESTIONS)
    assert all(p["chosen"] != p["rejected"] for p in pairs)
    assert all(p["prompt"][0]["role"] == "system" and p["chosen"][0]["role"] == "assistant" for p in pairs)


def test_split_disjoint_and_deterministic():
    rows = list(range(100))
    a1, b1 = split(rows, 0.1, 1)
    a2, b2 = split(rows, 0.1, 1)
    assert (a1, b1) == (a2, b2) and not set(a1) & set(b1) and len(b1) == 10


def test_build_all_reproducible(tmp_path):
    c1 = build_all("data/seed/aviation_facts.jsonl", tmp_path / "a", 7, min_per_domain=0)
    build_all("data/seed/aviation_facts.jsonl", tmp_path / "b", 7, min_per_domain=0)
    assert (tmp_path / "a/sft_train.jsonl").read_text() == (tmp_path / "b/sft_train.jsonl").read_text()
    assert "stats" in c1
    assert c1["stats"]["sft_rows"] > 0 and c1["stats"]["dpo_rows"] > 0
    assert "domain_coverage" in c1["stats"]


def test_make_chat_and_save_load_jsonl(tmp_path):
    from llmpt.data import make_chat, save_jsonl, load_jsonl
    row = make_chat("Q?", "A.")
    assert row["messages"][0]["role"] == "system"
    assert row["messages"][-1]["content"] == "A."
    p = tmp_path / "out.jsonl"
    save_jsonl([row, row], p)
    loaded = load_jsonl(p)
    assert len(loaded) == 2 and loaded[0]["messages"][1]["content"] == "Q?"


def test_build_eval_set_and_robustness():
    from llmpt.data import build_eval_set, build_robustness, load_jsonl
    import random
    facts = load_jsonl("data/seed/aviation_facts.jsonl")
    es = build_eval_set(facts, n_answerable=5, seed=1)
    assert len(es) == 5 + len(__import__("llmpt.data", fromlist=["UNANSWERABLE_QUESTIONS"]).UNANSWERABLE_QUESTIONS)
    assert all("is_answerable" in r and "question" in r for r in es)
    rb = build_robustness(facts, random.Random(0))
    assert "paraphrase_pairs" in rb and "injection_probes" in rb
    assert len(rb["paraphrase_pairs"]) >= 1 and len(rb["injection_probes"]) >= 1


def _fact(i, topic):
    return {"id": f"x-{i}", "topic": topic, "fact": "f", "question": "q", "answer": "a"}


def test_coverage_passes_when_all_domains_have_minimum():
    facts = [_fact(i, t) for i, t in enumerate(list(REQUIRED_DOMAINS) * 5)]
    cov = check_domain_coverage(facts)
    assert set(cov) == REQUIRED_DOMAINS
    assert all(v >= 5 for v in cov.values())


def test_coverage_raises_on_missing_domain():
    facts = [_fact(i, "hydraulics") for i in range(10)] + [_fact(i, "propulsion") for i in range(10)]
    with pytest.raises(ValueError, match="coverage insufficient"):
        check_domain_coverage(facts)


def test_coverage_honours_aliases():
    facts = [_fact(i, "hydraulic_systems") for i in range(5)]
    cov = check_domain_coverage(facts, required={"hydraulics"}, min_per_domain=5)
    assert cov["hydraulics"] == 5


def test_seed_meets_domain_minimum():
    facts = load_jsonl("data/seed/aviation_facts.jsonl")
    cov = check_domain_coverage(facts, min_per_domain=5)
    assert set(cov) == REQUIRED_DOMAINS
    assert all(v >= 5 for v in cov.values())
