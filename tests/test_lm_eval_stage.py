"""Unit tests for llmpt.lm_eval_stage."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json, subprocess
import pytest
from llmpt import lm_eval_stage


def test_shells_out_correctly(monkeypatch):
    calls = {}
    def fake_subprocess(cmd):
        calls["cmd"] = cmd
        Path(calls["cmd"][-1]).parent.mkdir(parents=True, exist_ok=True)
        Path(calls["cmd"][-1]).write_text('{"results": {}}')
        return type("P", (), {"returncode": 0})()
    monkeypatch.setattr(subprocess, "run", fake_subprocess)
    lm_eval_stage.run({"model_path": "x", "tasks": ["gsm8k", "hellaswag"],
                       "batch_size": "auto", "dtype": "bfloat16",
                       "output_dir": "/tmp"})
    cmd = calls["cmd"]
    assert "--tasks" in cmd
    assert cmd[cmd.index("--tasks") + 1] == "gsm8k,hellaswag"
    assert "--output_path" in cmd


def test_raises_on_nonzero(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda cmd: type("P", (), {"returncode": 1})())
    try:
        lm_eval_stage.run({"model_path": "x", "tasks": ["gsm8k"],
                           "batch_size": "auto", "dtype": "bfloat16",
                           "output_dir": "/tmp/"})
        assert False, "should have raised"
    except RuntimeError as e:
        assert "1" in str(e)


def test_parse_prefers_acc(tmp_path):
    import json
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"results": {"gsm8k": {"acc,none": 0.3, "acc_norm,none": 0.2}}}))
    assert lm_eval_stage.parse_results(p, ["gsm8k"]) == {"gsm8k": 0.3}


def test_parse_falls_back_to_acc_norm(tmp_path):
    import json
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"results": {"gsm8k": {"acc_norm,none": 0.2}}}))
    assert lm_eval_stage.parse_results(p, ["gsm8k"]) == {"gsm8k": 0.2}


def test_parse_none_when_neither(tmp_path):
    import json
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"results": {"gsm8k": {}}}))
    assert lm_eval_stage.parse_results(p, ["gsm8k"]) == {"gsm8k": None}


def test_parse_none_for_missing_task(tmp_path):
    import json
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"results": {}}))
    assert lm_eval_stage.parse_results(p, ["gsm8k"]) == {"gsm8k": None}