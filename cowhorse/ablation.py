"""Paired, generation-only ablations on fold 0."""

import shutil
import time
from pathlib import Path

import torch
from torch import nn
from torchvision.models import VGG16_Weights, vgg16
from torchvision.utils import save_image

from .data import manifest, split, tensors
from .metrics import evaluate, networks
from .models.diffusion import UNet
from .run import config
from .runtime import load, read, save, seed
from .selection import embed, encoder, normalized, rank
from .train_generators import fit

SOURCE = "a3441b4970ba9d56acda194b1b8192ca6eccc805"
SEEDS = (11, 21, 31)
JOBS = ("attention", "long_diffusion", "perceptual", "long_vae", "ddim100", "ddim200")


class Perceptual(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = (
            vgg16(weights=VGG16_Weights.DEFAULT)
            .features[:16]
            .requires_grad_(False)
            .eval()
        )

    def forward(self, predicted, target):
        h = normalized(torch.cat([predicted, target]), 128)
        distances = []
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i in (3, 8, 15):
                a, b = h.float().chunk(2)
                distances.append((a - b).abs().mean())
        return torch.stack(distances).mean()


def noise_bank(kind, n, c, device):
    # Reconstruct the old RNG stream in its original batch shape before subsetting.
    offset, shape = (100, (64,)) if kind == "vae" else (200, (3, 128, 128))
    seed(n * 1000 + offset + c + 50, device)
    return torch.cat([torch.randn(16, *shape, device=device) for _ in range(16)])


@torch.inference_mode()
def draw(model, kind, c, noise, steps, scale):
    images = []
    for z in noise.split(16):
        y = torch.full((len(z),), c, device=z.device, dtype=torch.long)
        with torch.autocast(z.device.type, enabled=z.is_cuda):
            out = (
                model.decode(z, y)
                if kind == "vae"
                else model.sample(y, steps, initial=z, guidance=scale)
            )
        images.append(out.float())
    images = torch.cat(images)
    if not torch.isfinite(images).all():
        raise ValueError("Nonfinite generator output")
    return ((images.clamp(-1, 1) + 1) * 127.5).round().byte()


def prepare(job, source, root, train, cfg, n):
    x, y = train
    kind = "vae" if job in ("long_vae", "perceptual") else "diffusion"
    if job.startswith("ddim"):
        model = UNet().to(x.device, memory_format=torch.channels_last)
        model.load_state_dict(load(source / "diffusion.pt")["ema"])
        return kind, model.eval()
    if job != "attention":
        path = root / f"{kind}.pt"
        if not path.exists():
            tmp = path.with_suffix(".partial")
            shutil.copyfile(source / path.name, tmp)
            tmp.replace(path)
        cfg[kind] *= 2
    loss = Perceptual().to(x.device) if job == "perceptual" else None
    model = fit(
        kind,
        x,
        y,
        root,
        cfg,
        n * 1000 + (100 if kind == "vae" else 200),
        perceptual=loss,
        guided=job == "attention",
    )
    return kind, model


def run(root: Path, source: Path, job: str, n: int):
    start = time.monotonic()
    if job not in JOBS or n not in SEEDS:
        raise ValueError((job, n))
    root.mkdir(exist_ok=True, parents=True)
    if (root / "done.json").exists():
        return read(root / "done.json")
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    cfg = config("full")
    meta = read(source / "run.json")
    assert (meta["sha"], meta["fold"], meta["seed"], meta["config"]) == (
        SOURCE,
        0,
        n,
        cfg,
    )
    tr, va = split(manifest(), 0)
    train, val = tensors(tr, device), tensors(va, device)
    assert len(tr) == 64 and len(va) == 18
    print(job, n, torch.cuda.get_device_name(), flush=True)
    kind, model = prepare(job, source, root, train, cfg, n)
    steps = {"ddim100": 100, "ddim200": 200}.get(job, 50)
    dino = encoder(device)
    nets = networks(device)
    for scale in [1, 2] if job == "attention" else [1]:
        dest = root / f"scale{scale}"
        dest.mkdir(exist_ok=True)
        for c in range(2):
            orig = read(source / f"{kind}-{c}.json")
            assert orig["size"] == 256
            ids = orig["raw"][:64]
            bank = noise_bank(kind, n, c, device)
            noise = bank[ids]
            if job == "ddim100":
                # Regenerate one original batch at 50 steps to check pairing.
                replay = draw(model, kind, c, bank[:16], 50, 1).float().cpu()
                ref = load(source / f"{kind}-{c}.pt")["images"][:16].float()
                save(
                    dest / f"replay-{c}.json",
                    {"mae_rgb8": float((replay - ref).abs().mean())},
                )
            images = draw(model, kind, c, noise, steps, scale)
            features = embed(dino, images.float() / 127.5 - 1).cpu()
            stats = rank(load(source / f"real-{c}.pt"), features, 0)
            stats.update(raw=list(range(64)), source_ids=ids)
            save(
                dest / f"{kind}-{c}.pt", {"images": images.cpu(), "features": features}
            )
            save(dest / f"{kind}-{c}.json", stats)
            save_image(images[:8].float() / 255, dest / f"{kind}-{c}.png", nrow=8)
        evaluate(
            dest, kind, [kind + "_raw_200"], train, val, nets, reference_root=source
        )
    duration = time.monotonic() - start
    result = {
        "job": job,
        "seed": n,
        "source": SOURCE,
        "gpu": torch.cuda.get_device_name(),
        "seconds": duration,
        "steps": cfg[kind],
        "ddim": steps if kind == "diffusion" else None,
        "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
    }
    save(root / "done.json", result)
    print(result, flush=True)
    return result
