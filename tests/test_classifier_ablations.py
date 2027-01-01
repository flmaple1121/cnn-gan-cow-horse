import pytest
import torch

from cowhorse.duration import WIDTHS
from cowhorse.models.resnet import resnet
from cowhorse.train_classifier import fit_classifier, grayscale, jitter


def test_color_and_grayscale():
    x = torch.tensor([1.0, -1.0, -1.0]).view(1, 3, 1, 1).expand(8, 3, 2, 2)
    assert torch.allclose(grayscale(x), torch.full_like(x, 2 * 0.299 - 1))
    state = torch.get_rng_state()
    a = jitter(x, torch.Generator().manual_seed(7))
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(a, jitter(x, torch.Generator().manual_seed(7)))
    assert a.abs().max() <= 1 and not torch.equal(a[0], a[1])


@pytest.mark.parametrize("variant", WIDTHS)
def test_ablated_training(tmp_path, variant):
    torch.set_num_threads(2)
    width = WIDTHS[variant]
    classes = [torch.randn(5, 3, 16, 16).clamp(-1, 1) for _ in range(2)]
    if variant == "grayscale":
        classes = list(map(grayscale, classes))
    snapshots = {2: None}
    model = fit_classifier(
        classes,
        "standard",
        tmp_path / "test.pt",
        {"amp": False, "checkpoint": 250, "classifier": 2},
        11,
        width=width,
        snapshots=snapshots,
        strong_color=variant == "strong_color",
    )
    assert snapshots[2][0] == 2
    counts = {8: 175882, 16: 700434, 32: 2795554}
    assert sum(p.numel() for p in model.parameters()) == counts[width]
    restored = resnet(width)
    restored.load_state_dict(snapshots[2][1])
    assert torch.isfinite(restored.eval()(classes[0])).all()
