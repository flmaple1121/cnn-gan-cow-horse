import copy

import torch
from torch.optim import Adam, AdamW

from .data import augment
from .models.diffusion import UNet
from .models.gan import discriminator, generator
from .models.vae import VAE
from .runtime import Fit, seed


def fit(kind, x, y, root, cfg, n, *, perceptual=None, guided=False):
    device = x.device
    seed(n, device)
    if kind.startswith("gan"):
        x = x[y == int(kind[-1])]
        g, d = generator().to(device), discriminator().to(device)
        og, od = [Adam(m.parameters(), lr=0.0002, betas=(0.0, 0.9)) for m in (g, d)]
        run = Fit(
            root / (kind + ".pt"), {"g": g, "d": d}, {"og": og, "od": od}, device, cfg
        )

        def step(i):
            real = x[torch.randint(len(x), (8,), device=device)]
            with run.autocast():
                fake = g(torch.randn(8, 100, device=device))
                scores = d(
                    augment(torch.cat([real, fake.detach().float()]), True)
                ).float()
                r, f = scores.chunk(2)
                dl = (1 - r).relu().mean() + (1 + f).relu().mean()
            run.update(dl, od)
            d.requires_grad_(False)
            with run.autocast():
                gl = -d(augment(fake.float(), True)).float().mean()
            run.update(gl, og)
            d.requires_grad_(True)
            return {
                "generator": gl,
                "discriminator": dl,
                "real": r.mean(),
                "fake": f.mean(),
            }

        run.run(cfg["gan"], 8, step)
        return g.eval()
    vae = kind == "vae"
    model = (VAE() if vae else UNet(guided=guided)).to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    models = {"model": model}
    if not vae:
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        models["ema"] = ema
    opt = AdamW(model.parameters(), lr=0.0003 if vae else 0.0002)
    run = Fit(root / (kind + ".pt"), models, {"opt": opt}, device, cfg)

    def step(i):
        idx = torch.randint(len(x), (16,), device=device)
        with run.autocast():
            if vae:
                rec, kl = model(x[idx], y[idx])
                loss = (x[idx] - rec.float()).abs().mean() + 0.01 * min(1, i / 500) * kl
                if perceptual is not None:
                    loss = loss + 0.01 * perceptual(rec.float(), x[idx])
            else:
                loss = model.loss(x[idx], y[idx])
        run.update(loss, opt)
        if not vae:
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), list(model.parameters()), max(0.001, 1 / i)
                )
        return {"loss": loss}

    run.run(cfg[kind], 16, step)
    return model.eval() if vae else ema


@torch.inference_mode()
def generate(model, kind, c, count, device, cfg):
    images = []
    for start in range(0, count, 16):
        k = min(count - start, 16)
        y = torch.full((k,), c, device=device, dtype=torch.long)
        with torch.autocast(device.type, enabled=cfg["amp"] and device.type == "cuda"):
            if kind == "gan":
                out = model(torch.randn(k, 100, device=device))
            elif kind == "vae":
                out = model.decode(torch.randn(k, 64, device=device), y)
            else:
                out = model.sample(y, cfg["ddim"])
        images.append(out.float())
    return ((torch.cat(images).clamp(-1, 1) + 1) * 127.5).round().byte()
