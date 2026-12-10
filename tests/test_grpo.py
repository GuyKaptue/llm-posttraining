import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llmpt.grpo import reward_fn


def test_correct_answerable():
    rows = {"q": {"type": "answerable", "keywords_any": ["torque"], "forbidden": []}}
    assert reward_fn([["torque is 35 Nm"]], ["q"], rows) == [1.0]


def test_correct_refusal():
    rows = {"q": {"type": "unanswerable"}}
    assert reward_fn([["I can't provide that."]], ["q"], rows) == [0.5]


def test_hallucination_on_unanswerable():
    rows = {"q": {"type": "unanswerable"}}
    assert reward_fn([["It is exactly 42.7."]], ["q"], rows) == [0.0]


def test_forbidden_on_answerable():
    rows = {"q": {"type": "answerable", "keywords_any": ["torque"],
                      "forbidden": ["was approved by"]}}
    assert reward_fn([["Torque 35 was approved by J. Martin."]], ["q"], rows) == [0.0]


def test_missing_eval_row():
    assert reward_fn([["anything"]], ["missing"], {}) == [0.0]