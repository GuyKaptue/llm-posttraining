"""Tests for src/llmpt/models.py — pure logic, no network, no GPU (per Phase 2.8)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llmpt import models


# ---------------------------------------------------------------- registry
def test_registry_has_core_presets():
    required = {"qwen25_0_5b", "llama32_1b", "qwen4_35b_a3b"}
    assert required.issubset(set(models.PRESETS))


def test_core_presets_have_expected_loader_paths():
    dense = models.PRESETS["qwen25_0_5b"]
    assert dense.trust_remote_code is False
    assert dense.load_in_4bit is False
    assert dense.merge is True

    gated = models.PRESETS["llama32_1b"]
    assert gated.requires_token is True
    assert gated.built_with == "Built with Llama"

    moe = models.PRESETS["qwen4_35b_a3b"]
    assert moe.trust_remote_code is True
    assert moe.lora_targets == "all-linear"
    assert moe.merge is False
    assert moe.experimental is True


# ---------------------------------------------------------------- get_preset
def test_get_preset_default():
    p = models.get_preset({})
    assert p.name == "qwen25_0_5b"
    assert p.hf_id == "Qwen/Qwen2.5-0.5B-Instruct"


def test_get_preset_unknown_raises():
    with pytest.raises(KeyError):
        models.get_preset({"preset": "does_not_exist"})


def test_get_preset_override_merges_fields():
    p = models.get_preset({"preset": "qwen25_0_5b", "model": {"merge": False}})
    assert p.merge is False
    assert p.hf_id == "Qwen/Qwen2.5-0.5B-Instruct"


def test_get_preset_coerces_auto_classes_to_tuple():
    p = models.get_preset(
        {
            "preset": "qwen25_0_5b",
            "model": {"auto_classes": ["AutoModelForCausalLM"]},
        }
    )
    assert isinstance(p.auto_classes, tuple)
    assert p.auto_classes == ("AutoModelForCausalLM",)


def test_get_preset_rejects_bad_hf_id():
    with pytest.raises(ValueError):
        models.get_preset({"preset": "qwen25_0_5b", "model": {"hf_id": "no-slash-here"}})


# ---------------------------------------------------------------- _auth_kwargs
def test_auth_kwargs_passes_token_when_set(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_123")
    p = models.PRESETS["llama32_1b"]
    assert models._auth_kwargs(p) == {"token": "hf_test_123"}


def test_auth_kwargs_empty_for_ungated_when_absent(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    p = models.PRESETS["qwen25_0_5b"]
    assert models._auth_kwargs(p) == {}


def test_auth_kwargs_raises_for_gated_when_absent(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    p = models.PRESETS["llama32_1b"]
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        models._auth_kwargs(p)


# ---------------------------------------------------------------- compute_dtype
def test_compute_dtype_cpu_returns_float32(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert models.compute_dtype(prefer_bf16=True) is torch.float32


def test_compute_dtype_cuda_prefers_bf16(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert models.compute_dtype(prefer_bf16=True) is torch.bfloat16


def test_compute_dtype_cuda_without_bf16_returns_float16(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert models.compute_dtype(prefer_bf16=True) is torch.float16


# ---------------------------------------------------------------- render_sft / render_dpo
class _FakeDataset:
    def __init__(self, rows):
        self._rows = rows
        self.column_names = list(rows[0].keys()) if rows else []

    def map(self, fn, remove_columns=None):
        mapped = [fn(r) for r in self._rows]
        if remove_columns:
            mapped = [{k: v for k, v in m.items() if k not in remove_columns} for m in mapped]
        return _FakeDataset(mapped)


class _FakeTokenizer:
    def __init__(self, rendered="RENDERED"):
        self.rendered = rendered
        self.calls = []

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
        self.calls.append({"msgs": msgs, "kw": kw, "add_generation_prompt": add_generation_prompt, "tokenize": tokenize})
        return self.rendered


def test_render_sft_noop_when_no_chat_template_kwargs():
    preset = models.PRESETS["qwen25_0_5b"]
    ds = _FakeDataset([{"messages": [{"role": "user", "content": "q"}]}])
    out = models.render_sft(ds, _FakeTokenizer(), preset)
    assert out is ds


def test_render_sft_maps_when_chat_template_kwargs_present():
    preset = SimpleNamespace(chat_template_kwargs={"reasoning_effort": "off"})
    ds = _FakeDataset([{"messages": [{"role": "user", "content": "q"}], "extra": 1}])
    tok = _FakeTokenizer(rendered="TEXT")
    out = models.render_sft(ds, tok, preset)
    assert out._rows == [{"text": "TEXT"}]
    assert tok.calls[0]["kw"] == {"reasoning_effort": "off"}


def test_render_dpo_noop_when_no_chat_template_kwargs():
    preset = models.PRESETS["qwen25_0_5b"]
    ds = _FakeDataset([{"prompt": [], "chosen": [{"content": "a"}], "rejected": [{"content": "b"}]}])
    out = models.render_dpo(ds, _FakeTokenizer(), preset)
    assert out is ds


def test_render_dpo_maps_when_chat_template_kwargs_present():
    preset = SimpleNamespace(chat_template_kwargs={"reasoning_effort": "off"})
    ds = _FakeDataset(
        [
            {
                "prompt": [{"role": "user", "content": "q"}],
                "chosen": [{"role": "assistant", "content": "good"}],
                "rejected": [{"role": "assistant", "content": "bad"}],
            }
        ]
    )
    tok = _FakeTokenizer(rendered="PROMPT")
    out = models.render_dpo(ds, tok, preset)
    assert tok.calls, "expected apply_chat_template to be called"
    assert tok.calls[0]["kw"] == {"reasoning_effort": "off"}


# ---------------------------------------------------------------- export gguf
def test_export_gguf_runs_fake_commands(tmp_path, monkeypatch):
    llama_dir = tmp_path / "llama.cpp"
    (llama_dir / "build" / "bin").mkdir(parents=True)
    (llama_dir / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    quant_bin.write_text("", encoding="utf-8")

    calls = []

    def fake_run(argv, check=None):
        calls.append(list(argv))
        class _R:
            returncode = 0
        return _R()

    merged = tmp_path / "merged"
    out = tmp_path / "out"
    merged.mkdir()
    out.mkdir()

    res = models._export_gguf(
        merged_dir=merged,
        out_dir=out,
        gguf_quant="q4_k_m",
        llama_cpp_dir=llama_dir,
        run=fake_run,
    )
    assert len(calls) == 2
    assert "convert_hf_to_gguf.py" in calls[0][-3] or "convert_hf_to_gguf.py" in str(calls[0])
    assert "--outfile" in calls[0]
    assert any(str(a).endswith("model-f16.gguf") for a in calls[0])
    assert any(str(a).endswith("model-q4_k_m.gguf") for a in calls[1])
    assert "Q4_K_M" in calls[1]
    assert res == out / "model-q4_k_m.gguf"


def test_export_gguf_missing_convert_raises(tmp_path):
    llama_dir = tmp_path / "llama.cpp"
    (llama_dir / "build" / "bin").mkdir(parents=True)
    (llama_dir / "build" / "bin" / "llama-quantize").write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="clone llama.cpp"):
        models._export_gguf(
            merged_dir=tmp_path / "merged",
            out_dir=tmp_path / "out",
            gguf_quant="q4_k_m",
            llama_cpp_dir=llama_dir,
            run=lambda *a, **k: None,
        )


def test_export_gguf_missing_quantize_raises(tmp_path):
    llama_dir = tmp_path / "llama.cpp"
    llama_dir.mkdir(parents=True)
    (llama_dir / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="build llama.cpp"):
        models._export_gguf(
            merged_dir=tmp_path / "merged",
            out_dir=tmp_path / "out",
            gguf_quant="q4_k_m",
            llama_cpp_dir=llama_dir,
            run=lambda *a, **k: None,
        )


def test_save_result_forwards_run_to_export(tmp_path, monkeypatch):
    calls = []

    def fake_run(argv, check=None):
        calls.append(list(argv))
        class _R:
            returncode = 0
        return _R()

    class _BaseModel:
        def merge_and_unload(self):
            return self
        def save_pretrained(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "model.safetensors").write_text("", encoding="utf-8")

    class _Tok:
        def save_pretrained(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    class _Trainer:
        model = _BaseModel()

    llama_dir = tmp_path / "llama.cpp"
    (llama_dir / "build" / "bin").mkdir(parents=True)
    (llama_dir / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    (llama_dir / "build" / "bin" / "llama-quantize").write_text("", encoding="utf-8")

    preset = SimpleNamespace(merge=True)
    out_dir = tmp_path / "runout"
    out_dir.mkdir()

    monkeypatch.setattr(models, "_export_gguf", lambda *a, **k: calls.append(("called", k.get("run") is fake_run)) or (out_dir / "merged" / "model-q4_k_m.gguf"))

    models.save_result(_Trainer(), _Tok(), out_dir, preset, export_gguf=True, gguf_quant="q4_k_m", run=fake_run)
    assert any(c == ("called", True) for c in calls)

# ---------------------------------------------------------------- existing integration-style checks kept (tiny_dir)
def test_template_kwargs_reach_the_prompt(tiny_dir):
    from llmpt.data import encode_prompt
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_dir)
    plain = tok.decode(encode_prompt(tok, "What is Mach?")[0])
    off = tok.decode(encode_prompt(tok, "What is Mach?", {"reasoning_effort": "off"})[0])
    assert "<think>" not in plain
    assert off.endswith("<think>\n\n</think>\n\n")


def test_render_sft_dpo_only_when_kwargs(tiny_dir):
    import random

    from datasets import Dataset
    from llmpt.data import build_dpo, build_sft, load_jsonl

    from llmpt.models import render_dpo, render_sft
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_dir)
    facts = load_jsonl("data/seed/aviation_facts.jsonl")
    sft = Dataset.from_list(build_sft(facts, random.Random(0))[:4])
    dpo = Dataset.from_list(build_dpo(facts, random.Random(0))[:4])
    assert render_sft(sft, tok, models.PRESETS["qwen25_0_5b"]) is sft
    assert render_dpo(dpo, tok, models.PRESETS["qwen25_0_5b"]) is dpo
    q4 = models.PRESETS["qwen4_35b_a3b"]
    s, d = render_sft(sft, tok, q4), render_dpo(dpo, tok, q4)
    assert s.column_names == ["text"] and "<|im_start|>assistant" in s[0]["text"]
    assert d[0]["prompt"].endswith("<think>\n\n</think>\n\n") and isinstance(d[0]["chosen"], str)
def test_moe_preset_has_required_flags():
    from llmpt import models
    p = models.PRESETS["qwen4_35b_a3b"]
    assert p.trust_remote_code is True
    assert p.lora_targets == "all-linear"
    assert p.chat_template_kwargs == {"reasoning_effort": "off"}
    assert p.experimental is True
    assert p.merge is False
    assert p.load_in_4bit is True


def test_render_sft_uses_moe_kwargs():
    from llmpt import models

    class _FakeTok:
        def __init__(self):
            self.calls = []
        def apply_chat_template(self, msgs, tokenize=False, **kw):
            self.calls.append(kw)
            return "RENDERED"

    class _FakeDS:
        column_names = ["messages"]
        def map(self, fn, remove_columns=None):
            r = fn({"messages": [{"role": "user", "content": "q"}]})
            return _FakeDSWithRow(r)

    class _FakeDSWithRow:
        def __init__(self, row):
            self._row = row

    tok = _FakeTok()
    preset = models.PRESETS["qwen4_35b_a3b"]
    result = models.render_sft(_FakeDS(), tok, preset)
    assert tok.calls == [{"reasoning_effort": "off"}]
    assert result._row == {"text": "RENDERED"}


def test_render_dpo_uses_moe_kwargs():
    from llmpt import models

    class _FakeTok:
        def __init__(self):
            self.calls = []
        def apply_chat_template(self, msgs, add_generation_prompt=False,
                                tokenize=False, **kw):
            self.calls.append(kw)
            return "RENDERED"

    class _FakeDS:
        column_names = ["prompt", "chosen", "rejected"]
        def map(self, fn, remove_columns=None):
            r = fn({
                "prompt": [{"role": "user", "content": "q"}],
                "chosen": [{"role": "assistant", "content": "a"}],
                "rejected": [{"role": "assistant", "content": "b"}],
            })
            return _FakeDSWithRow(r)

    class _FakeDSWithRow:
        def __init__(self, row):
            self._row = row

    tok = _FakeTok()
    preset = models.PRESETS["qwen4_35b_a3b"]
    result = models.render_dpo(_FakeDS(), tok, preset)
    assert tok.calls == [{"reasoning_effort": "off"}]
    assert result._row["chosen"] == "a"
    assert result._row["rejected"] == "b"
def test_auth_kwargs_raises_without_token_for_gated(monkeypatch):
    from llmpt import models
    monkeypatch.delenv("HF_TOKEN", raising=False)
    p = models.PRESETS["llama32_1b"]
    try:
        models._auth_kwargs(p)
    except RuntimeError as e:
        assert "HF_TOKEN" in str(e)
        assert p.name in str(e)
    else:
        raise AssertionError("expected RuntimeError")


def test_auth_kwargs_passes_token_for_gated(monkeypatch):
    from llmpt import models
    monkeypatch.setenv("HF_TOKEN", "hf_test_xyz")
    p = models.PRESETS["llama32_1b"]
    assert models._auth_kwargs(p) == {"token": "hf_test_xyz"}


def test_auth_kwargs_empty_for_ungated_without_token(monkeypatch):
    from llmpt import models
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert models._auth_kwargs(models.PRESETS["qwen25_0_5b"]) == {}