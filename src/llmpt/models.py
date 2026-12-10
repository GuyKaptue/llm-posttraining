"""Model presets: everything that differs between base models lives here, not scattered through the stages.

Presets
  qwen25_0_5b    Apache-2.0, 0.5B dense, free Colab T4. Default; the tested path.
  qwen25_1_5b    Apache-2.0, 1.5B dense. Middle ground; good for DPO experiments.
  qwen25_7b      Apache-2.0, 7B dense. QLoRA only; teacher for distillation / LLM-as-judge.
  llama32_1b     Llama 3.2 Community License (gated, attribution + naming duties enforced at release).
  phi35_mini     MIT, 3.8B dense. Strong reasoning per parameter; secondary eval model.
  smollm2_135m   Apache-2.0, 135M dense. CPU-only CI smoke test; not for real training.
  qwen4_35b_a3b  EXPERIMENTAL. Apache-2.0, 35B MoE (3B active). QLoRA + adapter workflow,
                 trust_remote_code, thinking off. NOT validated against real weights.

A config selects a preset with `preset:` and may override any Preset field under `model:`.

HF_TOKEN is loaded from .env (via python-dotenv) for gated models. Never commit .env.
"""
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

# Load .env once at import time. python-dotenv is a soft dependency:
# if it's missing, we fall back to the existing environment.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

DENSE_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass(frozen=True)
class Preset:
    name: str
    hf_id: str
    license: str
    lora_targets: object = field(default_factory=lambda: list(DENSE_TARGETS))
    trust_remote_code: bool = False
    load_in_4bit: bool = False
    merge: bool = True
    device_map: str = ""
    auto_classes: tuple = ("AutoModelForCausalLM",)
    chat_template_kwargs: dict = field(default_factory=dict)
    requires_token: bool = False
    name_prefix: str = ""
    requires_license_copy: bool = False
    built_with: str = ""
    attribution: str = ""
    aup_url: str = ""
    experimental: bool = False


PRESETS = {
    # ---------------------------------------------------------------- tested / default
    "qwen25_0_5b": Preset(
        name="qwen25_0_5b", hf_id="Qwen/Qwen2.5-0.5B-Instruct", license="Apache-2.0",
        attribution="This model is a derivative of Qwen/Qwen2.5-0.5B-Instruct (Apache License 2.0)."),

    "qwen25_1_5b": Preset(
        name="qwen25_1_5b", hf_id="Qwen/Qwen2.5-1.5B-Instruct", license="Apache-2.0",
        attribution="This model is a derivative of Qwen/Qwen2.5-1.5B-Instruct (Apache License 2.0)."),

    "qwen25_7b": Preset(
        name="qwen25_7b", hf_id="Qwen/Qwen2.5-7B-Instruct", license="Apache-2.0",
        load_in_4bit=True, merge=False, device_map="auto",
        attribution="This model is a derivative of Qwen/Qwen2.5-7B-Instruct (Apache License 2.0)."),

    # ---------------------------------------------------------------- gated (needs HF_TOKEN)
    "llama32_1b": Preset(
        name="llama32_1b", hf_id="meta-llama/Llama-3.2-1B-Instruct", license="Llama 3.2 Community License",
        requires_token=True, name_prefix="Llama", requires_license_copy=True, built_with="Built with Llama",
        attribution="Llama 3.2 is licensed under the Llama 3.2 Community License, "
                    "Copyright © Meta Platforms, Inc. All Rights Reserved.",
        aup_url="https://www.llama.com/llama3_2/use-policy"),

    # ---------------------------------------------------------------- small / CI
    "smollm2_135m": Preset(
        name="smollm2_135m", hf_id="HuggingFaceTB/SmolLM2-135M", license="Apache-2.0",
        attribution="This model is a derivative of HuggingFaceTB/SmolLM2-135M (Apache License 2.0)."),

    # ---------------------------------------------------------------- reasoning / eval
    "phi35_mini": Preset(
        name="phi35_mini", hf_id="microsoft/Phi-3.5-mini-instruct", license="MIT",
        attribution="This model is a derivative of microsoft/Phi-3.5-mini-instruct (MIT License)."),

    # ---------------------------------------------------------------- MoE (experimental)
    "qwen4_35b_a3b": Preset(
        name="qwen4_35b_a3b", hf_id="Qwen/Qwen4-35B-A3B", license="Apache-2.0",
        lora_targets="all-linear", trust_remote_code=True, load_in_4bit=True, merge=False, device_map="auto",
        auto_classes=("AutoModelForCausalLM", "AutoModelForImageTextToText"),
        chat_template_kwargs={"reasoning_effort": "off"}, experimental=True,
        attribution="This model is a derivative of Qwen/Qwen4-35B-A3B (Apache License 2.0)."),
}


def get_preset(cfg):
    """Resolve cfg['preset'] (default qwen25_0_5b) plus optional cfg['model'] field overrides."""
    name = cfg.get("preset", "qwen25_0_5b")
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    ov = dict(cfg.get("model") or {})
    if "auto_classes" in ov:
        ov["auto_classes"] = tuple(ov["auto_classes"])
    p = replace(PRESETS[name], **ov) if ov else PRESETS[name]
    if "/" not in p.hf_id:
        raise ValueError(f"preset {p.name!r} has invalid hf_id: {p.hf_id!r}")
    return p


def _auth_kwargs(preset):
    """Return token/auth kwargs for transformers loaders. Uses HF_TOKEN from .env or env."""
    kw = {}
    token = os.environ.get("HF_TOKEN")
    if token:
        kw["token"] = token
    elif preset.requires_token:
        raise RuntimeError(
            f"Preset {preset.name!r} requires HF_TOKEN. "
            "Set it in .env (HF_TOKEN=hf_...) or export it. "
            "Also ensure you have accepted the model license on Hugging Face.")
    return kw


def device_kind():
    """Return 'cuda', 'mps', or 'cpu' for the best available accelerator."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def use_cpu() -> bool:
    """True when neither CUDA nor MPS is available."""
    return device_kind() == "cpu"


def compute_dtype(prefer_bf16=False):
    import torch
    kind = device_kind()
    if kind == "cpu":
        return torch.float32
    if kind == "mps":
        # MPS is most stable in fp32 for small training/eval runs.
        return torch.float32
    return torch.bfloat16 if (prefer_bf16 and torch.cuda.is_bf16_supported()) else torch.float16


def load_tokenizer(preset, path=None, chat_template_file=None):
    from transformers import AutoTokenizer
    import os

    tok_path = str(path or preset.hf_id)
    # Local directories are resolved directly; hub ids go through the Hub.
    # `local_files_only=True` prevents transformers from treating a local
    # directory path (e.g. outputs/smollm2_135m/sft/merged) as a Hub repo id.
    local = os.path.isdir(tok_path)
    tok = AutoTokenizer.from_pretrained(
        tok_path,
        trust_remote_code=preset.trust_remote_code,
        local_files_only=local,
        **_auth_kwargs(preset),
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if chat_template_file:
        tok.chat_template = Path(chat_template_file).read_text(encoding="utf-8")
    if not getattr(tok, "chat_template", None):
        raise ValueError(
            "Tokenizer has no chat template. Set `chat_template_file:` in the config to a Jinja template "
            "(for Qwen4 see tokenizer-compat/ in the model repo and README-tokenizer.md).")
    return tok


def load_model(preset, path=None, trainable=False, prefer_bf16=False, quantize=None, dtype=None):
    """Load base weights from a hub id or directory. If `path` holds a PEFT adapter, load its base
    (recorded in adapter_config.json) and attach the adapter."""
    import transformers
    from peft import PeftModel
    import torch

    path = str(path or preset.hf_id)
    adapter_cfg = Path(path) / "adapter_config.json"
    if adapter_cfg.exists():
        base_id = json.loads(adapter_cfg.read_text())["base_model_name_or_path"]
        base = load_model(preset, base_id, False, prefer_bf16, quantize, dtype)
        return PeftModel.from_pretrained(base, path, is_trainable=trainable)

    kw = {"trust_remote_code": preset.trust_remote_code, "dtype": dtype or compute_dtype(prefer_bf16)}
    kw.update(_auth_kwargs(preset))
    if preset.load_in_4bit if quantize is None else quantize:
        kw["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype(True))
    if preset.device_map and torch.cuda.is_available():
        kw["device_map"] = preset.device_map
    last = None
    for cname in preset.auto_classes:
        try:
            return getattr(transformers, cname).from_pretrained(path, **kw)
        except (ValueError, KeyError) as e:
            last = e
    raise last


def render_sft(ds, tok, preset):
    """Presets with chat_template_kwargs (e.g. thinking off) get SFT text pre-rendered with those kwargs,
    because TRL cannot pass them to the template. Other presets keep the native `messages` path."""
    if not preset.chat_template_kwargs:
        return ds
    kw = preset.chat_template_kwargs
    return ds.map(lambda r: {"text": tok.apply_chat_template(r["messages"], tokenize=False, **kw)},
                  remove_columns=ds.column_names)


def render_dpo(ds, tok, preset):
    if not preset.chat_template_kwargs:
        return ds
    kw = preset.chat_template_kwargs
    return ds.map(lambda r: {
        "prompt": tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=False, **kw),
        "chosen": r["chosen"][0]["content"], "rejected": r["rejected"][0]["content"]},
        remove_columns=ds.column_names)


def _export_gguf(merged_dir: Path, out_dir: Path, gguf_quant: str = "q4_k_m",
                 llama_cpp_dir: str = "llama.cpp", run=None) -> Path:
    """Convert a merged HF checkpoint to GGUF and quantize.

    Requires llama.cpp cloned at `llama_cpp_dir` with convert_hf_to_gguf.py and the
    llama-quantize binary built. Uses the standard two-step path: f16 conversion then
    quantization [citation:3][citation:8]. Q4_K_M is the recommended default for Qwen2.5
    models, preserving ~97% schema validity in reported benchmarks [citation:10][citation:14].

    The `run` parameter overrides subprocess invocation (used by tests); when None the
    default ``subprocess.run`` with ``check=True`` is used.
    """
    if run is None:
        run = lambda *args, **kwargs: subprocess.run(*args, **kwargs, check=True)

    llama_dir = Path(llama_cpp_dir)
    convert = llama_dir / "convert_hf_to_gguf.py"
    if not convert.exists():
        raise FileNotFoundError(
            f"clone llama.cpp to {llama_dir} first: git clone https://github.com/ggerganov/llama.cpp {llama_dir}")

    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    if not quant_bin.exists():
        raise FileNotFoundError(
            f"build llama.cpp first: cd {llama_dir} && cmake -B build && cmake --build build -j")

    f16_path = out_dir / "model-f16.gguf"
    q_path = out_dir / f"model-{gguf_quant}.gguf"

    run(
        [sys.executable, str(convert), str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"],
        check=True,
    )
    run([str(quant_bin), str(f16_path), str(q_path), gguf_quant.upper()], check=True)
    print(f"exported GGUF: {q_path}")
    return q_path


def save_result(trainer, tok, out_dir, preset, export_gguf=False, gguf_quant="q4_k_m", run=None):
    """Merge LoRA into the base (small models) or keep adapter only (QLoRA); tokenizer saved alongside.

    If `export_gguf=True` and `preset.merge` is True, also produces a GGUF file via llama.cpp.
    """
    out = Path(out_dir)
    if preset.merge:
        path = out / "merged"
        trainer.model.merge_and_unload().save_pretrained(path)
    else:
        path = out / "adapter"
        trainer.model.save_pretrained(path)
    tok.save_pretrained(path)
    print(f"saved {'merged model' if preset.merge else 'LoRA adapter'} to {path}")

    if export_gguf:
        if not preset.merge:
            print("GGUF export requires preset.merge=True; skipping (adapter-only save).")
        else:
            _export_gguf(path, out, gguf_quant=gguf_quant, run=run)

    return path