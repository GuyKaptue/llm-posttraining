"""Moved integration-only model tests (dependency/network/GPU/llama.cpp)."""
import pytest


def test_load_tokenizer_requires_network():
    pytest.skip("load_tokenizer requires Hugging Face network access (and optional HF_TOKEN for gated presets)")


def test_load_model_requires_network_and_gpu():
    pytest.skip("load_model requires Hugging Face network access and typically GPU/accelerator (4-bit path)")


def test_save_result_requires_trainer():
    pytest.skip("save_result requires a live TRL trainer instance (not available in unit tests)")


def test_export_gguf_requires_llama_cpp():
    pytest.skip("_export_gguf requires a cloned and built llama.cpp checkout (convert + quantize binaries)")
