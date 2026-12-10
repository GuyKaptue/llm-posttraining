"""Build the offline smoke-test model: python scripts/make_tiny_model.py --out tiny"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmpt.data import REFUSALS, SYSTEM_PROMPT, UNANSWERABLE_QUESTIONS, load_jsonl  # noqa: E402
from llmpt.tiny import build_tiny  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="tiny")
out = ap.parse_args().out
texts = [SYSTEM_PROMPT] + UNANSWERABLE_QUESTIONS + REFUSALS
for f in load_jsonl("data/seed/aviation_facts.jsonl"):
    texts += [f["question"], f["answer"], f["fact"]]
texts += [r["question"] for r in load_jsonl("data/eval/custom_eval.jsonl")]
print("tiny model written to", build_tiny(out, texts))
