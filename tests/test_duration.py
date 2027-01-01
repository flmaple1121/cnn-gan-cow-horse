import torch

from cowhorse.duration import NAMES, STEPS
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
