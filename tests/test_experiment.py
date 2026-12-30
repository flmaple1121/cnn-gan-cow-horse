from concurrent.futures import ThreadPoolExecutor

import torch

from cowhorse.data import augment, manifest, split, tensors
from cowhorse.metrics import kid
from cowhorse.models.diffusion import UNet
from cowhorse.models.gan import discriminator, generator
from cowhorse.models.resnet import resnet
from cowhorse.models.vae import VAE
from cowhorse.report import choose, scores
from cowhorse.run import schedule
from cowhorse.runtime import Fit, load, seed
from cowhorse.selection import count, rank
from cowhorse.train_classifier import conditions

torch.set_num_threads(2)
cpu = torch.device("cpu")


def test_split():
    rows = manifest()
    held = []
    for f in range(5):
        a, b = split(rows, f)
        assert not {r["angle"] for r in a} & {r["angle"] for r in b}
        assert len(a) in (64, 66)
        assert len(b) + len(a) == 82
        held.extend(r["path"] for r in b)
    assert sorted(held) == sorted(r["path"] for r in split(rows, "final")[0])
    x, y = tensors(b, cpu)
    assert x.shape == (len(b), 3, 128, 128) and len(y) == len(b)


def test_models():
    g, d = generator(), discriminator()
    assert sum(p.numel() for p in g[0].parameters()) == 206848
    x = g(torch.randn(2, 100))
    assert x.shape == (2, 3, 128, 128)
    loss = -d(augment(x, True)).mean()
    loss.backward()
    assert torch.isfinite(loss) and g[0].weight.grad.abs().sum() > 0
    y = torch.arange(2)
    x = x.detach()
    rec, kl = VAE()(x, y)
    assert rec.shape == x.shape and kl.isfinite()
    model = UNet()
    assert model.loss(x, y).isfinite()
    assert model.sample(y, 2).abs().max() <= 1
    assert resnet()(x).shape == (2, 2)


def test_rank():
    assert [count(33, r) for r in (25, 50, 100, 200)] == [8, 17, 33, 66]
    real = torch.eye(4)
    fake = torch.cat([real, -real, -real])
    a = rank(real, fake, 8)
    assert len(a["filtered"]) == 4 and min(a["filtered"]) >= 4
    assert a == rank(real, fake, 8)
    assert abs(kid(real, fake) - kid(fake, real)) < 1e-8


def test_schedule(monkeypatch):
    done = []

    def record(action, name, names):
        if action == "metrics":
            assert ("classify", "real") in done
        if action == "classify" and "_" in name:
            assert ("generate", name.split("_")[0]) in done
        done.append((action, name))

    monkeypatch.setattr("cowhorse.run.task", record)
    with ThreadPoolExecutor(1) as a, ThreadPoolExecutor(1) as b:
        schedule([a, b], conditions())
    assert len(set(done)) == len(done) == 32
    assert len(conditions()) == 26


def test_resume(tmp_path):
    def train(path, total):
        seed(11, cpu)
        net = torch.nn.Linear(2, 2)
        opt = torch.optim.Adam(net.parameters())
        run = Fit(
            path, {"model": net}, {"opt": opt}, cpu, {"amp": False, "checkpoint": 2}
        )

        def step(i):
            loss = net(torch.randn(2, 2)).square().mean()
            run.update(loss, opt)
            return {"loss": loss}

        run.run(total, 2, step)
        return load(path)["model"]["weight"]

    expected = train(tmp_path / "a.pt", 4)
    train(tmp_path / "b.pt", 2)
    assert torch.equal(expected, train(tmp_path / "b.pt", 4))


def test_results():
    assert scores([{"label": 0, "pred": 0}, {"label": 1, "pred": 0}])["accuracy"] == 0.5
    rows = [{"condition": c, "accuracy": 0.5, "macro_f1": 0.4} for c in conditions()]
    assert choose(rows)["gan"] == "gan_raw_25"
