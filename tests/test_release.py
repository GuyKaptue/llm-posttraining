"""Tests for llmpt.release.py — release rules checking (pure logic, no network)."""
from pathlib import Path

import pytest

from llmpt import release, models


def test_release_refuses_without_license_file(tmp_path):
    preset = models.PRESETS["llama32_1b"]
    problems = release.check_release_rules(preset, "some-model", None)
    assert any("licence text" in p for p in problems)


def test_release_accepts_with_license_file(tmp_path):
    preset = models.PRESETS["llama32_1b"]
    lf = tmp_path / "LICENSE"
    lf.write_text("Llama 3.2 Community License")
    problems = release.check_release_rules(preset, "Llama-SFT", str(lf))
    assert problems == []


def test_release_refuses_without_name_prefix(tmp_path):
    preset = models.PRESETS["llama32_1b"]
    lf = tmp_path / "LICENSE"
    lf.write_text("Llama 3.2 Community License")
    problems = release.check_release_rules(preset, "my-model", str(lf))
    assert any("Llama" in p for p in problems)