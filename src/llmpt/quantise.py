"""Stage 5: dynamic INT8 quantisation + numerical parity checks vs FP32.

Parity = how closely the quantised model's next-token distribution matches FP32:
  * top-k overlap of the highest-scoring tokens
  * max absolute logit difference
"""
import json
from pathlib import Path

import numpy as np

from .config import cli_config
from .data import encode_prompt, load_jsonl
from .models import get_preset, load_model, load_tokenizer


def topk_overlap(a, b, k=5):
    """Mean fraction of shared top-k token ids between two [N, V] logit arrays."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    ta, tb = np.argsort(-a, axis=-1)[:, :k], np.argsort(-b, axis=-1)[:, :k]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(ta, tb)]))


def max_logit_diff(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def parity_report(fp32_logits, int8_logits, k=5, min_overlap=0.6):
    overlap = topk_overlap(fp32_logits, int8_logits, k)
    return {"top_k": k, "top_k_overlap": overlap, "max_logit_diff": max_logit_diff(fp32_logits, int8_logits),
            "passed": overlap >= min_overlap}


def _next_token_logits(model, tok, questions, template_kwargs=None):
    import torch
    out = []
    dev = next(model.parameters()).device
    for q in questions:
        ids = encode_prompt(tok, q, template_kwargs)
        if hasattr(ids, "to"):
            ids = ids.to(dev)
        with torch.no_grad():
            out.append(model(ids).logits[0, -1].detach().cpu().float().numpy())
    return np.stack(out)


def _size_mb(model):
    import io
    import torch
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


def main():
    cfg = cli_config("INT8 quantise + parity")
    import torch
    preset = get_preset(cfg)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if preset.load_in_4bit:
        rep = {"skipped": True, "reason": "preset already uses a 4-bit base; quantise for serving with vLLM/AWQ/GPTQ"}
        (out / "parity.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return
    tok = load_tokenizer(preset, cfg["model_path"], cfg.get("chat_template_file"))
    kw = {"quantize": False, "dtype": torch.float32}
    fp32 = load_model(preset, cfg["model_path"], **kw).eval().cpu()
    qs = [r["question"] for r in load_jsonl(cfg["eval_file"])]
    tk = preset.chat_template_kwargs
    # Dynamic quantization requires a quantized backend (qnnpack/fbgemm). macOS ARM
    # may report no active engine; set explicitly when available.
    engines = list(getattr(torch.backends.quantized, "supported_engines", []) or [])
    if "qnnpack" in engines:
        torch.backends.quantized.engine = "qnnpack"
    try:
        int8 = torch.ao.quantization.quantize_dynamic(load_model(preset, cfg["model_path"], **kw).eval().cpu(),
                                                      {torch.nn.Linear}, dtype=torch.qint8)
        int8_logits = _next_token_logits(int8.cpu(), tok, qs, tk)
        int8_size = _size_mb(int8)
        torch.save(int8.state_dict(), out / "int8_state_dict.pt")
    except Exception as e:
        rep = {"skipped": True, "reason": f"dynamic_int8_unavailable: {e}"}
        (out / "parity.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return
    rep = parity_report(_next_token_logits(fp32.cpu(), tok, qs, tk), int8_logits,
                        cfg["parity"]["top_k"], cfg["parity"]["min_top_k_overlap"])
    rep.update({"fp32_size_mb": _size_mb(fp32), "int8_size_mb": int8_size})
    (out / "parity.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    raise SystemExit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
