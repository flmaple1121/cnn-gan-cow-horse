import math

import pytest
import torch

from cowhorse.duration import NAMES, STEPS
from cowhorse.duration_report import choose_steps, measure, observations
from cowhorse.run import config
from cowhorse.train_classifier import fit_classifier


def test_capture_does_not_change_fit(tmp_path):
    torch.set_num_threads(2)
    xs = [torch.randn(4, 3, 16, 16) for _ in range(2)]
    cfg = {"amp": False, "checkpoint": 250, "classifier": 3}
    snapshots = {1: None, 3: None}
    a = fit_classifier(xs, "standard", tmp_path / "a.pt", cfg, 11)
    b = fit_classifier(xs, "standard", tmp_path / "b.pt", cfg, 11, snapshots=snapshots)
    assert snapshots[3][0] == 3
    assert not torch.equal(snapshots[1][1]["0.weight"], snapshots[3][1]["0.weight"])
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k]) and torch.equal(v, snapshots[3][1][k])


def test_schedule():
    assert STEPS == (5, 10, 25, 50, 100, 250, config("full")["classifier"])
    assert len(NAMES) == 5


def test_pooled_metrics_and_selection():
    rows = [{"path": str(y), "angle": "a", "label": y} for y in (0, 1)]
    metrics = measure(list(observations(rows, [[0, 0], [1, -1]])))
    assert metrics["accuracy"] == 0.5 and metrics["horse_recall"] == 0
    assert metrics["ce"] == pytest.approx((math.log(2) + math.log(1 + math.exp(2))) / 2)
    validation = [
        {"split": "validation", "condition": name, "step": step, "ce": ce}
        for name in NAMES
        for step, ce in [(5, 0.5), (25, 0.1), (10, 0.1)]
    ]
    assert set(choose_steps(validation).values()) == {10}
    with pytest.raises(AssertionError):
        choose_steps(validation + [{"split": "test"}])
