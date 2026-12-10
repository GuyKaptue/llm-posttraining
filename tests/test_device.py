def test_device_kind_mps_when_cuda_absent(monkeypatch):
    import torch
    from llmpt.models import device_kind, use_cpu

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class _MPS:
        @staticmethod
        def is_available():
            return True

    monkeypatch.setattr(torch.backends, "mps", _MPS, raising=False)
    assert device_kind() == "mps"
    assert use_cpu() is False


def test_device_kind_cpu_when_none(monkeypatch):
    import torch
    from llmpt.models import device_kind, use_cpu

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class _MPS:
        @staticmethod
        def is_available():
            return False

    monkeypatch.setattr(torch.backends, "mps", _MPS, raising=False)
    assert device_kind() == "cpu"
    assert use_cpu() is True
