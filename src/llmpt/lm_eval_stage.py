"""Evaluation stage via lm-eval harness."""
from pathlib import Path
import json


def run(config):
    """Run lm-eval on a checkpoint.

    Config keys: model_path, tasks, batch_size, dtype, output_dir.
    Raises RuntimeError naming the command and exit code on non-zero.
    """
    import subprocess
    import sys

    model_path = config["model_path"]
    tasks = ",".join(config["tasks"])
    out_dir = Path(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(model_path).name or "model"
    out_path = out_dir / f"{name}.json"

    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={model_path},dtype={config['dtype']}",
        "--tasks", tasks,
        "--batch_size", str(config["batch_size"]),
        "--output_path", str(out_path),
    ]

    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"lm_eval failed ({proc.returncode}): {' '.join(cmd)}")

    return out_path


def parse_results(report_path, tasks):
    """Prefer results[task]['acc,none'], then ['acc_norm,none'], else None."""
    import json

    report = json.loads(Path(report_path).read_text())
    results = report.get("results", {})
    out = {}
    for t in tasks:
        row = results.get(t, {})
        if "acc,none" in row:
            out[t] = row["acc,none"]
        elif "acc_norm,none" in row:
            out[t] = row["acc_norm,none"]
        else:
            out[t] = None
    return out


def main():
    from .config import cli_config
    cfg = cli_config("lm-evaluation-harness")
    report = run(cfg)
    summary = parse_results(report, cfg["tasks"])
    Path(cfg["output_dir"], "summary.json").write_text(
        __import__("json").dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()