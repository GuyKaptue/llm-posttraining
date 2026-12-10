from llmpt.mlflow_log import log_run


def test_mlflow_disabled_noop():
    out = log_run({"mlflow": {"enable": False}}, "sft", {"loss": 1.0})
    assert out["logged"] is False


def test_mlflow_enabled_monkeypatched(monkeypatch, tmp_path):
    calls = {"params": None, "metrics": [], "artifacts": [], "run": None}

    class FakeMLflow:
        def set_tracking_uri(self, uri): calls["uri"] = uri
        def set_experiment(self, name): calls["exp"] = name
        def start_run(self, run_name=None):
            calls["run"] = run_name
            class Ctx:
                def __enter__(self): return self
                def __exit__(self, *a): return False
            return Ctx()
        def log_params(self, p): calls["params"] = p
        def log_metric(self, k, v): calls["metrics"].append((k, v))
        def log_artifact(self, p): calls["artifacts"].append(p)

    import sys, types
    fake = FakeMLflow()
    mod = types.ModuleType("mlflow")
    for name in ["set_tracking_uri","set_experiment","start_run","log_params","log_metric","log_artifact"]:
        setattr(mod, name, getattr(fake, name))
    monkeypatch.setitem(sys.modules, "mlflow", mod)

    art = tmp_path / "a.json"
    art.write_text("{}")
    cfg = {"preset":"qwen25_0_5b","seed":42,"mlflow":{"enable":True,"experiment":"x","run_name":"r"}}
    out = log_run(cfg, "sft", {"loss": 1.23, "note":"x"}, [str(art)])
    assert out["logged"] is True
    assert calls["params"]["stage"] == "sft"
    assert ("loss", 1.23) in calls["metrics"]
    assert calls["artifacts"] == [str(art)]
