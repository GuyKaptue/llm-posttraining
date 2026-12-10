import numpy as np
from llmpt.quantise import max_logit_diff, parity_report, topk_overlap


def test_identical_logits_full_overlap():
    a = np.random.RandomState(0).randn(4, 50)
    assert topk_overlap(a, a, 5) == 1.0 and max_logit_diff(a, a) == 0.0


def test_perturbation_reduces_overlap():
    rs = np.random.RandomState(1)
    a = rs.randn(8, 100)
    b = rs.randn(8, 100)
    assert topk_overlap(a, b, 5) < 0.5
    assert not parity_report(a, b, 5, 0.6)["passed"]
    assert parity_report(a, a + 1e-4, 5, 0.6)["passed"]
