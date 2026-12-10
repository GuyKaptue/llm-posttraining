"""Inference latency/throughput benchmark for a saved HF model.

Example:
  PYTHONPATH=src python scripts/benchmark_infer.py --model-path outputs/qwen25_0_5b/dpo/merged --preset qwen25_0_5b
"""
import argparse
import json
import time
from pathlib import Path

from llmpt.data import load_jsonl


def percentile(vals, p):
    if not vals:
        return 0.0
    vals = sorted(vals)
    k = (len(vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    if f == c:
        return float(vals[f])
    return float(vals[f] + (vals[c] - vals[f]) * (k - f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--preset", default="qwen25_0_5b")
    ap.add_argument("--prompts", default="data/eval/custom_eval.jsonl")
    ap.add_argument("--n-warmup", type=int, default=3)
    ap.add_argument("--n-measure", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    mp = Path(args.model_path)
    if not mp.exists():
        raise SystemExit(f"model path does not exist: {mp}")

    # Lazy imports to keep module import light and match repo pattern.
    from llmpt.models import get_preset, load_model, load_tokenizer
    from llmpt.data import encode_prompt
    import torch

    preset = get_preset({"preset": args.preset})
    tok = load_tokenizer(preset, str(mp))
    model = load_model(preset, str(mp)).eval()
    rows = load_jsonl(args.prompts)
    questions = [r["question"] for r in rows if "question" in r]
    if not questions:
        raise SystemExit("no questions found in prompts file")

    device = str(next(model.parameters()).device)

    def run_one(q):
        ids = encode_prompt(tok, q, preset.chat_template_kwargs).to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        dt = time.perf_counter() - t0
        n_new = max(int(out.shape[1] - ids.shape[1]), 0)
        return n_new, dt

    for i in range(args.n_warmup):
        run_one(questions[i % len(questions)])

    per_run = []
    for i in range(args.n_measure):
        q = questions[i % len(questions)]
        n_new, dt = run_one(q)
        per_run.append({"tokens": n_new, "elapsed_s": dt})

    total_tokens = sum(r["tokens"] for r in per_run)
    total_elapsed = sum(r["elapsed_s"] for r in per_run) or 1e-9
    latencies_ms = [r["elapsed_s"] * 1000.0 for r in per_run]
    result = {
        "preset": args.preset,
        "model_path": str(mp),
        "device": device,
        "n_warmup": args.n_warmup,
        "n_measure": args.n_measure,
        "max_new_tokens": args.max_new_tokens,
        "tokens_per_sec": total_tokens / total_elapsed if total_tokens > 0 else 0.0,
        "latency_ms_p50": percentile(latencies_ms, 50),
        "latency_ms_p95": percentile(latencies_ms, 95),
        "per_run": per_run,
    }

    out_path = Path(args.out) if args.out else Path("outputs") / args.preset / "bench" / "benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["tokens_per_sec", "latency_ms_p50", "latency_ms_p95", "device"]}, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
