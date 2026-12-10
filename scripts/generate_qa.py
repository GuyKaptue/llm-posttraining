"""Stage 1: build SFT / DPO datasets from the seed fact file."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmpt.data import build_all  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="data/seed/aviation_facts.jsonl")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--random-seed", type=int, default=42)
    a = ap.parse_args()
    print(json.dumps(build_all(a.seed, a.out, a.random_seed), indent=2))
