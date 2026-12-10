"""Quantitative impact report: baseline vs final on the same eval set."""
import json
import statistics
import time
from pathlib import Path

from .config import cli_config
from .data import load_jsonl
from .evaluate import generate, is_refusal, score_row, strip_thinking
from .models import get_preset, load_model, load_tokenizer


def _release_model(*objs):
    import gc
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    try:
        import torch
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def measure(model_path, tok_path, eval_file, max_new_tokens=128, preset=None,
            template_kwargs=None, chat_template_file=None):
    preset = preset or get_preset({})
    tok = load_tokenizer(preset, tok_path or model_path, chat_template_file)
    model = load_model(preset, model_path).eval()
    tk = template_kwargs if template_kwargs is not None else preset.chat_template_kwargs

    rows = load_jsonl(eval_file)
    latencies, scores = [], []
    for r in rows:
        t0 = time.perf_counter()
        resp = generate(model, tok, r["question"], max_new_tokens, tk)
        latencies.append((time.perf_counter() - t0) * 1000)
        s = score_row(r, resp)
        s["refused"] = is_refusal(strip_thinking(resp))
        s["response"] = resp
        scores.append(s)

    n_ans = sum(1 for s in scores if s["type"] == "answerable")
    n_una = sum(1 for s in scores if s["type"] == "unanswerable")
    n = max(len(scores), 1)

    def pct(v, p):
        if not v:
            return 0.0
        v = sorted(v)
        k = (len(v) - 1) * p / 100
        f = int(k)
        c = min(f + 1, len(v) - 1)
        return v[f] if f == c else v[f] + (v[c] - v[f]) * (k - f)

    report = {
        "model_path": model_path,
        "n": n,
        "n_answerable": n_ans,
        "n_unanswerable": n_una,
        "answerable_accuracy": sum(s["correct"] for s in scores if s["type"] == "answerable") / max(n_ans, 1),
        "refusal_rate": sum(s["refused"] for s in scores if s["type"] == "unanswerable") / max(n_una, 1),
        "hallucination_rate": sum(s["hallucinated"] for s in scores) / n,
        "latency_ms_p50": pct(latencies, 50),
        "latency_ms_p95": pct(latencies, 95),
        "latency_ms_mean": statistics.mean(latencies) if latencies else 0.0,
    }
    _release_model(model, tok)
    return report


def cost_per_1k(report, price_per_hour):
    if not price_per_hour or not report.get("latency_ms_p50"):
        return None
    return (1000 * (report["latency_ms_p50"] / 1000)) * (price_per_hour / 3600)


def main():
    cfg = cli_config("Impact report: baseline vs final")
    preset = get_preset({"preset": cfg["preset"]})
    ctf = cfg.get("chat_template_file")
    base = measure(cfg["baseline_path"], cfg.get("baseline_tok_path"),
                   cfg["eval_file"], cfg.get("max_new_tokens", 128), preset=preset,
                   chat_template_file=ctf)
    final = measure(cfg["final_path"], cfg.get("final_tok_path"),
                    cfg["eval_file"], cfg.get("max_new_tokens", 128), preset=preset,
                    chat_template_file=ctf)
    delta = {k: final[k] - base[k] for k in base
             if isinstance(base[k], (int, float)) and k not in ("n",)}
    price = cfg.get("cost_price_per_hour")
    report = {
        "preset": cfg["preset"],
        "eval_file": cfg["eval_file"],
        "baseline": base,
        "final": final,
        "delta": delta,
        "cost_per_1k_usd": {
            "baseline": cost_per_1k(base, price),
            "final": cost_per_1k(final, price),
        },
        "assumptions": {
            "cost_price_per_hour": price,
            "concurrency": 1.0,
            "note": "Single-request concurrency; real serving batches and yields lower $/1k.",
        },
    }
    out = Path(cfg["output_dir"]) / "impact_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
