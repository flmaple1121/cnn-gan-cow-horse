import pytest
import torch

from cowhorse.ablation import draw, noise_bank
from cowhorse.models.diffusion import UNet
from cowhorse.models.vae import VAE
from cowhorse.runtime import seed
from cowhorse.train_generators import generate


def test_paired_latents():
    device = torch.device("cpu")
    vae = VAE().eval()
    z = noise_bank("vae", 11, 0, device)
    seed(11150, device)
    original = generate(vae, "vae", 0, 16, device, {"amp": False})
    assert torch.equal(original, draw(vae, "vae", 0, z[:16], 0, 1))
    assert not torch.equal(z, noise_bank("vae", 11, 1, device))


def test_attention_and_guidance():
    model = UNet(guided=True)
    y = torch.arange(2)
    x = torch.randn(2, 3, 128, 128)
    model.loss(x, y).backward()
    assert model.middle.attn.in_proj_weight.grad.abs().sum() > 0
    out = model.eval().sample(y, 3, initial=x, guidance=2)
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert not torch.equal(out, model.sample(y, 3, initial=x))
    with pytest.raises(ValueError):
        UNet().sample(y, 3, guidance=2)


def test_ddim_replay():
    net = UNet().eval()
    device = torch.device("cpu")
    z = noise_bank("diffusion", 11, 1, device)
    seed(11251, device)
    assert torch.equal(torch.randn(16, 3, 128, 128), z[:16])
    y = torch.ones(2, dtype=torch.long)
    assert torch.equal(net.sample(y, 2, initial=z[:2]), net.sample(y, 2, initial=z[:2]))
