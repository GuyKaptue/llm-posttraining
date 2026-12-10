"""End-to-end train/eval/quantise on the tiny local model (validates wiring, not quality)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("trl")
pytestmark = [pytest.mark.integration, pytest.mark.gpu]

ROOT = Path(__file__).resolve().parents[2]


def run(module, cfg_path, ok=(0,)):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "TOKENIZERS_PARALLELISM": "false"}
    r = subprocess.run([sys.executable, "-m", f"llmpt.{module}", "--config", str(cfg_path)],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode in ok, f"{module} exit {r.returncode}\n{r.stdout[-800:]}\n{r.stderr[-1500:]}"
    return r


def write(path, d):
    path.write_text(yaml.safe_dump(d))
    return path


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("proc")
    subprocess.run([sys.executable, "scripts/generate_qa.py", "--out", str(d)], cwd=ROOT, check=True, capture_output=True)
    return d


def train_cfgs(tmp, data, tiny, preset, model_over, init_dpo, sft_out="sft", dpo_out="dpo"):
    t = {"epochs": 1, "batch_size": 4, "grad_accum": 1, "lr": 1e-3, "warmup_ratio": 0.0, "logging_steps": 50}
    lora = {"r": 8, "alpha": 16, "dropout": 0.0}
    model = {"hf_id": tiny, **model_over}
    sft = write(tmp / "sft.yaml", {"preset": preset, "model": model, "train_file": str(data / "sft_train.jsonl"),
                                   "output_dir": str(tmp / sft_out), "seed": 1, "max_seq_length": 256,
                                   "lora": lora, "train": t})
    dpo = write(tmp / "dpo.yaml", {"preset": preset, "model": model, "init_from": init_dpo,
                                   "train_file": str(data / "dpo_train.jsonl"), "output_dir": str(tmp / dpo_out),
                                   "seed": 1, "max_length": 256, "beta": 0.1, "lora": lora, "train": t})
    return sft, dpo, model


def eval_cfg(tmp, preset, model, path):
    return write(tmp / "eval.yaml", {
        "preset": preset, "model": model, "model_path": str(path), "eval_file": str(ROOT / "data/eval/custom_eval.jsonl"),
        "output_file": str(tmp / "report.json"), "max_new_tokens": 8,
        "gate": {"min_answerable_accuracy": 0.6, "min_refusal_rate": 0.5, "max_hallucination_rate": 0.3}})


def test_merged_workflow(tmp_path, data_dir, tiny_dir):
    sft, dpo, model = train_cfgs(tmp_path, data_dir, tiny_dir, "qwen25_0_5b", {}, str(tmp_path / "sft/merged"))
    run("sft", sft)
    assert (tmp_path / "sft/merged/model.safetensors").exists()
    run("dpo", dpo)
    assert (tmp_path / "dpo/merged/model.safetensors").exists()
    run("evaluate", eval_cfg(tmp_path, "qwen25_0_5b", model, tmp_path / "dpo/merged"), ok=(0, 1))
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["preset"] == "qwen25_0_5b" and len(rep["scores"]) == 53
    q = write(tmp_path / "q.yaml", {"preset": "qwen25_0_5b", "model": model, "model_path": str(tmp_path / "dpo/merged"),
                                    "output_dir": str(tmp_path / "quant"), "eval_file": str(ROOT / "data/eval/custom_eval.jsonl"),
                                    "parity": {"top_k": 5, "min_top_k_overlap": 0.6}})
    run("quantise", q, ok=(0, 1))
    assert (tmp_path / "quant/parity.json").exists()


def test_adapter_workflow_with_thinking_off(tmp_path, data_dir, tiny_dir):
    over = {"merge": False, "chat_template_kwargs": {"reasoning_effort": "off"}, "lora_targets": "all-linear"}
    sft, dpo, model = train_cfgs(tmp_path, data_dir, tiny_dir, "qwen4_35b_a3b",
                                 {**over, "trust_remote_code": False, "load_in_4bit": False, "device_map": "",
                                  "auto_classes": ["AutoModelForCausalLM"]}, str(tmp_path / "sft_merged"))
    run("sft", sft)
    assert (tmp_path / "sft/adapter/adapter_config.json").exists()
    assert not (tmp_path / "sft/merged").exists()
    run("merge_adapter", write(tmp_path / "m1.yaml", {"preset": "qwen4_35b_a3b", "model": model,
                                                      "adapter_path": str(tmp_path / "sft/adapter"),
                                                      "output_dir": str(tmp_path / "sft_merged")}))
    run("dpo", dpo)
    assert (tmp_path / "dpo/adapter/adapter_config.json").exists()
    run("merge_adapter", write(tmp_path / "m2.yaml", {"preset": "qwen4_35b_a3b", "model": model,
                                                      "adapter_path": str(tmp_path / "dpo/adapter"),
                                                      "output_dir": str(tmp_path / "dpo_merged")}))
    run("evaluate", eval_cfg(tmp_path, "qwen4_35b_a3b", model, tmp_path / "dpo_merged"), ok=(0, 1))
    run("evaluate", eval_cfg(tmp_path, "qwen4_35b_a3b", model, tmp_path / "dpo/adapter"), ok=(0, 1))


def test_4bit_preset_skips_quantise(tmp_path):
    out = tmp_path / "quant"
    run("quantise", write(tmp_path / "q.yaml", {"preset": "qwen4_35b_a3b", "model_path": "unused", "output_dir": str(out),
                                                "eval_file": "unused", "parity": {"top_k": 5, "min_top_k_overlap": 0.6}}))
    assert json.loads((out / "parity.json").read_text())["skipped"] is True


def test_llama_release_enforces_licence(tmp_path, tiny_dir):
    rep = {"ship": True, "failures": [], "metrics": {"answerable_accuracy": 1.0, "refusal_rate": 1.0,
                                                     "hallucination_rate": 0.0}}
    (tmp_path / "report.json").write_text(json.dumps(rep))
    lic = tmp_path / "LICENSE.txt"
    lic.write_text("Llama 3.2 COMMUNITY LICENSE AGREEMENT (test copy)")

    def rel(name, lic_file, rd):
        c = {"preset": "llama32_1b", "model_path": tiny_dir, "eval_report": str(tmp_path / "report.json"),
             "quant_report": str(tmp_path / "none.json"), "release_dir": str(rd), "model_name": name, "version": "0.1.0"}
        if lic_file:
            c["license_file"] = str(lic_file)
        return write(tmp_path / "rel.yaml", c)

    run("release", rel("aviation-qa-1b", lic, tmp_path / "r1"), ok=(1,))
    run("release", rel("Llama-aviation-qa-1b", None, tmp_path / "r2"), ok=(1,))
    run("release", rel("Llama-aviation-qa-1b", lic, tmp_path / "r3"))
    d = tmp_path / "r3/Llama-aviation-qa-1b-0.1.0"
    assert "Built with Llama" in (d / "MODEL_CARD.md").read_text()
    assert "Llama 3.2 Community License" in (d / "NOTICE").read_text() and (d / "LICENSE").exists()
    assert "Acceptable Use Policy" in (d / "MODEL_CARD.md").read_text()
