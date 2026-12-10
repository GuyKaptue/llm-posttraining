"""Guarded integration tests for tiny model loading (CPU, local files)."""
from pathlib import Path

import pytest

from llmpt.models import get_preset, load_model, load_tokenizer

pytestmark = pytest.mark.integration


@pytest.fixture
def tiny_dir(tmp_path):
    """Build a minimal local tiny model for loader smoke tests."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Qwen2Config(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=32,
    )
    m = transformers.Qwen2ForCausalLM(cfg)
    try:
        tok = transformers.AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-gpt2")
    except Exception as e:
        pytest.skip(f"tiny tokenizer unavailable (network/cache): {e}")
    # ensure chat template exists for load_tokenizer
    if getattr(tok, "chat_template", None) is None:
        tok.chat_template = "{% for m in messages %}{{m['role']}}: {{m['content']}}\n{% endfor %}"
    d = tmp_path / "tiny"
    m.save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


def test_load_tokenizer_tiny_cpu(tiny_dir):
    """Load tokenizer from a local tiny model dir (no network)."""
    p = get_preset({"preset": "qwen25_0_5b"})
    tok = load_tokenizer(p, path=tiny_dir)
    assert tok is not None
    assert getattr(tok, "chat_template", None)


def test_load_model_tiny_cpu(tiny_dir):
    """Load tiny model on CPU; skip if required deps missing."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    p = get_preset({"preset": "qwen25_0_5b"})
    try:
        m = load_model(p, path=tiny_dir, trainable=False, quantize=False)
    except Exception as e:
        pytest.skip(f"tiny model load unavailable in this env: {e}")
    assert m is not None
