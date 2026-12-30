import torch
from torch.nn import functional as F

from .runtime import Timer, load, save, seed
from .train_generators import generate

DINO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"


def encoder(device):
    return (
        torch.hub.load(DINO, "dinov2_vits14", trust_repo=True, skip_validation=True)
        .eval()
        .to(device)
    )


def normalized(x, size):
    x = F.interpolate(
        x, size=size, mode="bilinear", align_corners=False, antialias=True
    )
    return (
        (x + 1) * 0.5 - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


@torch.no_grad()
def embed(net, x):
    return F.normalize(torch.cat([net(normalized(b, 224)) for b in x.split(32)]))


def count(n, ratio):
    return (n * ratio + 50) // 100


def rank(real, fake, k):
    ref = (1 - real @ real.T).fill_diagonal_(torch.inf).amin(1)
    threshold = max(1e-6, float(torch.quantile(ref, 0.05)))
    dist = (1 - fake @ real.T).topk(3, largest=False).values
    near = dist[:, 0]
    valid = near >= threshold
    quality = dist.mean(1)
    order = []
    diversity = torch.full_like(near, torch.inf)

    # Stable sorting resolves remaining ties in candidate order.
    def percentile(score):
        return score.masked_fill(~valid, torch.inf).argsort(stable=True).argsort()

    for _ in range(k):
        costs = percentile(quality)
        if order:
            costs += percentile(-diversity)
        idx = int(costs.masked_fill(~valid, 10**8).argmin())
        if not valid[idx]:
            break
        order.append(idx)
        diversity = torch.minimum(diversity, 1 - fake @ fake[idx])
        valid &= diversity > 1e-6
    return {
        "filtered": order,
        "threshold": threshold,
        "reference": ref.tolist(),
        "nearest": near.tolist(),
        "quality": quality.tolist(),
    }


def pool(model, kind, c, x, net, root, cfg, n):
    device = x.device
    path = root / f"{kind}-{c}"
    ref = root / f"real-{c}.pt"
    if not ref.exists():
        save(ref, embed(net, x).cpu())
    real = load(ref)
    seed(n, device)
    images = []
    features = []
    total = 0
    while total < 1024:
        size = min(1024 - total, 128 if total else cfg["pool"])
        with Timer(root / f"{kind}-{c}-{total}.sample.json", device):
            batch = generate(model, kind, c, size, device, cfg)
        with Timer(root / f"{kind}-{c}-{total}.select.json", device):
            images.append(batch.cpu())
            features.append(embed(net, batch.float() / 127.5 - 1).cpu())
            total += size
            stats = rank(real, torch.cat(features), 2 * len(x))
        if len(stats["filtered"]) == 2 * len(x):
            break
    else:
        raise RuntimeError(f"{path}: insufficient distinct candidates after {total}")
    stats["raw"] = torch.randperm(
        total, generator=torch.Generator().manual_seed(n)
    ).tolist()
    stats["size"] = total
    save(
        path.with_suffix(".pt"),
        {"images": torch.cat(images), "features": torch.cat(features)},
    )
    save(path.with_suffix(".json"), stats)
