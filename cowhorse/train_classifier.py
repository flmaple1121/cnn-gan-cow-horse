import torch
from torch.nn import functional as F

from .data import augment
from .models.resnet import resnet
from .runtime import Fit, load, read, save, seed
from .selection import count

KINDS = ("gan", "vae", "diffusion")
RATIOS = (25, 50, 100, 200)


def conditions():
    return ["real", "standard"] + [
        f"{kind}_{mode}_{ratio}"
        for kind in KINDS
        for mode in ("raw", "filtered")
        for ratio in RATIOS
    ]


def selected(root, name, c, n):
    kind, mode, r = name.split("_")
    return read(root / f"{kind}-{c}.json")[mode][: count(n, int(r))]


def dataset(root, name, x, y):
    classes = [x[y == c] for c in range(2)]
    if name not in ("real", "standard"):
        kind = name.split("_")[0]
        for c, real in enumerate(classes):
            ids = selected(root, name, c, len(real))
            fake = (
                load(root / f"{kind}-{c}.pt")["images"][ids].to(x.device).float()
                / 127.5
                - 1
            )
            classes[c] = torch.cat([real, fake])
    return classes


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(b).float() for b in x.split(32)])


def fit_classifier(classes, name, checkpoint, cfg, n, *, snapshots=None):
    device = classes[0].device
    seed(n, device)
    model = resnet().to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["classifier"])
    run = Fit(checkpoint, {"model": model}, {"opt": opt, "lr": lr}, device, cfg)
    labels = torch.arange(2, device=device).repeat_interleave(16)
    if snapshots is not None:
        # Count successful steps separately because AMP can skip an update.
        completed = 0

        def count_step(*_):
            nonlocal completed
            completed += 1

        opt.register_step_post_hook(count_step)

    def step(i):
        batch = torch.cat(
            [v[torch.randint(len(v), (16,), device=device)] for v in classes]
        )
        if name != "real":
            batch = augment(batch)
        with run.autocast():
            loss = F.cross_entropy(model(batch), labels)
        run.update(loss, opt)
        lr.step()
        if snapshots is not None and i in snapshots:
            snapshots[i] = (
                completed,
                {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()},
            )
        return {"loss": loss}

    run.run(
        cfg["classifier"], 32, step, keep_final=name == "real" and snapshots is None
    )
    return model


def classify(root, name, train, val, rows, cfg, n):
    out = root / (name + ".pred.json")
    if out.exists():
        return
    classes = dataset(root, name, *train)
    checkpoint = root / (name + ".weights.pt")
    model = fit_classifier(classes, name, checkpoint, cfg, n)
    logits = predict(model, val[0]).tolist()
    save(
        out,
        [
            {
                "path": r["path"],
                "angle": r["angle"],
                "label": r["label"],
                "logits": l,
                "pred": int(l[1] > l[0]),
            }
            for r, l in zip(rows, logits)
        ],
    )
    if name != "real":
        checkpoint.unlink(missing_ok=True)
