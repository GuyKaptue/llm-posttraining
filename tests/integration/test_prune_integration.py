"""Integration tests for llmpt.prune that require torch."""
import pytest

pytest.importorskip("torch")

import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llmpt import prune


@pytest.fixture
def tiny_model(tmp_path, monkeypatch):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=100, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=64)
    m = Qwen2ForCausalLM(cfg)
    path = tmp_path / "tiny"
    m.save_pretrained(path)
    monkeypatch.setattr(prune, "load_model", lambda *a, **kw: Qwen2ForCausalLM.from_pretrained(path))
    monkeypatch.setattr(prune, "load_tokenizer", lambda *a, **kw: type("T", (), {"save_pretrained": lambda s, p: None})())
    monkeypatch.setattr(prune, "get_preset", lambda c: object())
    return path, tmp_path / "out"


def test_amount_zero_identity(tiny_model):
    import torch
    path, out = tiny_model
    m = __import__("transformers").Qwen2ForCausalLM.from_pretrained(path)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    prune.run({"model_path": str(path), "output_dir": str(out),
               "amount": 0.0, "target_modules": ["q_proj"]})
    m2 = __import__("transformers").Qwen2ForCausalLM.from_pretrained(out)
    for k in before:
        assert torch.equal(before[k], m2.state_dict()[k])


def test_amount_half_increases_zeros(tiny_model):
    path, out = tiny_model
    m = __import__("transformers").Qwen2ForCausalLM.from_pretrained(path)
    before = sum((m.state_dict()[k] == 0).sum().item() for k in m.state_dict() if "q_proj" in k)
    prune.run({"model_path": str(path), "output_dir": str(out),
               "amount": 0.5, "target_modules": ["q_proj"]})
    m2 = __import__("transformers").Qwen2ForCausalLM.from_pretrained(out)
    after = sum((m2.state_dict()[k] == 0).sum().item() for k in m2.state_dict() if "q_proj" in k)
    assert after > before


def test_unknown_module_raises(tiny_model):
    path, out = tiny_model
    with pytest.raises(ValueError, match="no Linear"):
        prune.run({"model_path": str(path), "output_dir": str(out),
                   "amount": 0.1, "target_modules": ["nonexistent"]})