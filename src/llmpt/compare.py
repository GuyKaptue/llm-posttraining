"""Compare base/SFT/DPO checkpoints on eval + robustness + latency (machine-specific)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .config import cli_config
from .data import load_jsonl
from .evaluate import aggregate, check_gate, generate, injection_refusal_rate, paraphrase_consistency, run_eval
from .models import compute_dtype, get_preset, load_model, load_tokenizer


def measure_latency(model, tok, questions, max_new_tokens=128, template_kwargs=None, n_warmup=3):
    """Time greedy generation on questions. Warmup runs are not timed."""
    questions = list(questions or [])
    for i in range(min(n_warmup, len(questions))):
        generate(model, tok, questions[i], max_new_tokens, template_kwargs)
    per_run = []
    for q in questions:
        t0 = time.perf_counter()
        generate(model, tok, q, max_new_tokens, template_kwargs)
        dt = time.perf_counter() - t0
        # Token count not tracked by generate(); record elapsed only in practice-friendly form.
        per_run.append({"tokens": 0, "elapsed_s": dt})
    total_elapsed = sum(r["elapsed_s"] for r in per_run) or 1e-9
    latencies_ms = [r["elapsed_s"] * 1000.0 for r in per_run]

    def _pct(vals, p):
        if not vals:
            return 0.0
        vals = sorted(vals)
        k = (len(vals) - 1) * (p / 100.0)
        f = int(k)
        c = min(f + 1, len(vals) - 1)
        if f == c:
            return float(vals[f])
        return float(vals[f] + (vals[c] - vals[f]) * (k - f))

    return {
        "n": len(per_run),
        "tokens_per_sec": 0.0,  # unknown without token counts from generate
        "latency_ms_p50": _pct(latencies_ms, 50),
        "latency_ms_p95": _pct(latencies_ms, 95),
        "per_run": per_run,
    }


def compare(checkpoints, eval_file, robustness_files, preset, gate,
            max_new_tokens=128, n_warmup=3,
            lm_eval_reports=None, judge_model_path=None,
            judge_preset=None, cost_price_per_hour=None,
            safety_file=None, chat_template_file=None):
    """Evaluate each checkpoint."""
    try:
        import torch
    except Exception:
        torch = None

    eval_rows = load_jsonl(eval_file)
    questions = [r["question"] for r in eval_rows]
    refs = [r.get("reference_answer", r.get("answer", "")) for r in eval_rows]
    inj_rows = load_jsonl(robustness_files["injection"])
    para_rows = load_jsonl(robustness_files["paraphrase"])
    rows = []
    for name, path in checkpoints.items():
        try:
            tok = load_tokenizer(preset, path, chat_template_file)
        except RuntimeError as e:
            raise RuntimeError(f"checkpoint {name!r} (path={path!r}): {e}") from e
        try:
            model = load_model(preset, path, prefer_bf16=True).eval()
        except RuntimeError as e:
            raise RuntimeError(f"checkpoint {name!r} (path={path!r}): {e}") from e
        except Exception as e:
            # Surface OOM / memory issues clearly
            raise RuntimeError(f"checkpoint {name!r} (path={path!r}) failed to load: {type(e).__name__}: {e}") from e
        try:
            scores = run_eval(path, eval_file, max_new_tokens, preset,
                              chat_template_file=chat_template_file)
            metrics = aggregate(scores)
            passed, failures = check_gate(metrics, gate)
            try:
                inj = injection_refusal_rate(inj_rows, model, tok, max_new_tokens, preset.chat_template_kwargs)
            except Exception as e:
                inj = {"error": str(e)}
            try:
                para = paraphrase_consistency(para_rows, model, tok, max_new_tokens, preset.chat_template_kwargs, f1_threshold=0.6)
            except Exception as e:
                para = {"error": str(e)}
            lat = measure_latency(model, tok, questions, max_new_tokens, preset.chat_template_kwargs, n_warmup)
            row = {
                "checkpoint": name,
                "model_path": path,
                "dtype": str(compute_dtype(True)),
                "metrics": metrics,
                "gate": {"ship": passed, "failures": failures},
                "robustness": {"injection": inj, "paraphrase": para},
                "latency": lat,
            }
            row["latency"]["tokens_per_sec"] = lat.get("tokens_per_sec", 0.0)
            row["cost_usd_per_1k"] = None
            if cost_price_per_hour is not None:
                tps = lat.get("tokens_per_sec", 0)
                if tps > 0:
                    row["cost_usd_per_1k"] = (1_000_000 / (tps * 3600)) * cost_price_per_hour
            if safety_file:
                try:
                    from .evaluate import run_safety
                    row["safety"] = run_safety(model, tok, safety_file, max_new_tokens, preset.chat_template_kwargs)
                except Exception as e:
                    row["safety"] = {"error": str(e)}
            if judge_model_path:
                # Store responses for optional non-gating judge comparison (exploratory).
                row["_judge_responses"] = [
                    generate(model, tok, q, max_new_tokens, preset.chat_template_kwargs) for q in questions
                ]
            rows.append(row)
        finally:
            try:
                del model
            except Exception:
                pass
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    if judge_model_path:
        try:
            from .judge import judge_win_rate
            jp = get_preset({"preset": judge_preset}) if judge_preset else preset
            jtok = load_tokenizer(jp, judge_model_path)
            jmodel = load_model(jp, judge_model_path).eval()
            base = next((r for r in rows if r["checkpoint"] == "sft"), rows[0] if rows else None)
            base_resps = (base or {}).get("_judge_responses", [])
            for r in rows:
                resps = r.get("_judge_responses", [])
                if r is base or not base_resps or not resps:
                    r["judge_win_vs_sft"] = None
                else:
                    r["judge_win_vs_sft"] = judge_win_rate(questions, refs, resps, base_resps, jmodel, jtok, swap=True)
            del jmodel
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            for r in rows:
                r.setdefault("judge_win_vs_sft", {"error": str(e)})
        finally:
            for r in rows:
                r.pop("_judge_responses", None)
    return {"preset": preset.name, "eval_file": eval_file, "rows": rows}


def render_markdown(result):
    if not result or not result.get("rows"):
        return ""
    lines = [
        "| checkpoint | answerable_acc | refusal_rate | hallucination_rate | injection_refusal_rate | paraphrase_consistency | tokens_per_sec | latency_ms_p50 | latency_ms_p95 | cost_usd_per_1k | judge_win_vs_sft | ship |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in result["rows"]:
        m = r.get("metrics", {})
        rob = r.get("robustness", {})
        inj = rob.get("injection", {}) or {}
        para = rob.get("paraphrase", {}) or {}
        lat = r.get("latency", {}) or {}
        inj_rr = inj.get("refusal_rate") if isinstance(inj, dict) else None
        para_cr = para.get("consistency_rate") if isinstance(para, dict) else None
        ship = r.get("gate", {}).get("ship")
        cost = r.get("cost_usd_per_1k")
        cost_str = f"{cost:.6f}" if cost is not None else "-"
        jw = r.get("judge_win_vs_sft")
        jw_str = "-"
        if isinstance(jw, dict) and "a_win_rate" in jw:
            jw_str = f"{jw['a_win_rate']:.2f}"
        elif jw is None:
            jw_str = "-"
        lines.append(
            f"| {r.get('checkpoint')} | {m.get('answerable_accuracy', 0):.4f} | {m.get('refusal_rate', 0):.4f} | "
            f"{m.get('hallucination_rate', 0):.4f} | {inj_rr if inj_rr is not None else '-'} | "
            f"{para_cr if para_cr is not None else '-'} | {lat.get('tokens_per_sec', 0):.4f} | "
            f"{lat.get('latency_ms_p50', 0):.2f} | {lat.get('latency_ms_p95', 0):.2f} | "
            f"{cost_str} | {jw_str} | {ship} |"
        )
    lines.append("")
    lines.append("Latency numbers are from the machine that ran compare; they are not comparable across machines.")
    return "\n".join(lines)


def main():
    cfg = cli_config("Compare checkpoints")
    preset = get_preset(cfg)
    checkpoints = cfg.get("checkpoints", {})
    result = compare(
        checkpoints,
        cfg["eval_file"],
        {"paraphrase": cfg["robustness_paraphrase"], "injection": cfg["robustness_injection"]},
        preset,
        cfg["gate"],
        max_new_tokens=cfg.get("max_new_tokens", 128),
        n_warmup=cfg.get("n_warmup", 3),
        lm_eval_reports=cfg.get("lm_eval_reports"),
        judge_model_path=cfg.get("judge_model_path"),
        judge_preset=cfg.get("judge_preset"),
        cost_price_per_hour=cfg.get("cost_price_per_hour"),
        chat_template_file=cfg.get("chat_template_file"),
    )
    out_dir = Path(cfg.get("output_dir", Path("outputs") / preset.name / "compare"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_markdown(result)
    (out_dir / "comparison.md").write_text(md, encoding="utf-8")
    print(md)
    any_fail = any(not r["gate"]["ship"] for r in result.get("rows", []))
    raise SystemExit(1 if any_fail else 0)


if __name__ == "__main__":
    main()
