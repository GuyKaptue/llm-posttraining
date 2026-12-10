"""Optional MLflow logging wrapper (no hard dependency)."""
from __future__ import annotations

from pathlib import Path


def log_run(cfg, stage, metrics=None, artifacts=None):
    """Log params/metrics/artifacts to MLflow when enabled.

    No-op when cfg['mlflow']['enable'] is false/missing or mlflow is unavailable.
    """
    mlcfg = (cfg or {}).get("mlflow") or {}
    if not mlcfg.get("enable"):
        return {"logged": False, "reason": "disabled"}
    try:
        import mlflow
    except Exception as e:
        return {"logged": False, "reason": f"mlflow unavailable: {e}"}

    tracking_uri = mlcfg.get("tracking_uri")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    experiment = mlcfg.get("experiment", "llm-posttraining")
    mlflow.set_experiment(experiment)
    run_name = mlcfg.get("run_name") or stage
    with mlflow.start_run(run_name=run_name):
        params = {
            "stage": stage,
            "preset": (cfg or {}).get("preset"),
            "seed": (cfg or {}).get("seed"),
        }
        # Flatten selected scalar config values.
        for k in ("base_model", "init_from", "train_file", "eval_file", "output_dir"):
            if cfg and k in cfg:
                params[k] = cfg[k]
        mlflow.log_params({k: v for k, v in params.items() if v is not None})
        for k, v in (metrics or {}).items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, float(v))
        for a in (artifacts or []):
            p = Path(a)
            if p.exists():
                mlflow.log_artifact(str(p))
    return {"logged": True, "experiment": experiment, "run_name": run_name}
