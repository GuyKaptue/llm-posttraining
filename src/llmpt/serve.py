"""vLLM OpenAI-compatible server for a merged HF checkpoint.

Dry-run prints the command without launching (CI/docs safe).
"""
import subprocess
import sys
from pathlib import Path

from .config import cli_config


def build_cmd(cfg):
    model_path = Path(cfg["model_path"])
    if not cfg.get("dry_run") and not model_path.exists():
        raise SystemExit(f"model_path does not exist: {model_path}")
    if not cfg.get("dry_run") and (model_path / "adapter_config.json").exists() \
            and not (model_path / "config.json").exists():
        raise SystemExit(f"{model_path} is an adapter-only directory; merge it first.")
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model_path),
        "--served-model-name", cfg.get("served_name", "aerospace-llm"),
        "--dtype", cfg.get("dtype", "bfloat16"),
        "--max-model-len", str(cfg.get("max_model_len", 2048)),
        "--host", cfg.get("host", "0.0.0.0"),
        "--port", str(cfg.get("port", 8000)),
    ]
    if cfg.get("quantization"):
        cmd += ["--quantization", cfg["quantization"]]
    if int(cfg.get("tensor_parallel_size", 1)) > 1:
        cmd += ["--tensor-parallel-size", str(cfg["tensor_parallel_size"])]
    if cfg.get("gpu_memory_utilization") is not None:
        cmd += ["--gpu-memory-utilization", str(cfg["gpu_memory_utilization"])]
    if cfg.get("trust_remote_code"):
        cmd += ["--trust-remote-code"]
    return cmd


def main():
    cfg = cli_config("Serve merged model with vLLM (OpenAI-compatible API)")
    cmd = build_cmd(cfg)
    print("launching:", " ".join(cmd), flush=True)
    if cfg.get("dry_run"):
        return
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
