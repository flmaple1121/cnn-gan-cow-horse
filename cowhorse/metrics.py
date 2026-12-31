import itertools

import torch
from torch import nn
from torchvision.models import Inception_V3_Weights, inception_v3

from .models.resnet import resnet
from .runtime import Timer, load, read, save
from .selection import normalized
from .train_classifier import predict, selected


def kid(x, y):
    def kernel(a, b):
        return (1 + a.double() @ b.double().T / a.shape[1]) ** 3

    def within(a):
        k = kernel(a, a)
        return (k.sum() - k.trace()) / (len(a) * (len(a) - 1))

    return float(within(x) + within(y) - 2 * kernel(x, y).mean())


def networks(device):
    import lpips

    inc = inception_v3(weights=Inception_V3_Weights.DEFAULT)
    inc.fc = nn.Identity()
    return inc.to(device).eval(), lpips.LPIPS(net="alex", verbose=False).to(
        device
    ).eval()


@torch.inference_mode()
def evaluate(root, kind, names, train, val, nets, *, reference_root=None):
    inc, percept = nets
    x, y = train
    vx, vy = val
    device = x.device
    baseline = resnet().to(device)
    baseline.load_state_dict(
        load((reference_root or root) / "real.weights.pt")["model"]
    )

    def features(imgs):
        return torch.cat([inc(normalized(b, 299)) for b in imgs.split(16)])

    results = []
    with Timer(root / f"{kind}.metrics.time.json", device):
        for c in range(2):
            ref = features(vx[vy == c])
            n = int((y == c).sum())
            stats = read(root / f"{kind}-{c}.json")
            ids = {name: selected(root, name, c, n) for name in names}
            union = sorted(set(itertools.chain.from_iterable(ids.values())))
            positions = {v: i for i, v in enumerate(union)}
            fake = (
                load(root / f"{kind}-{c}.pt")["images"][union].to(device).float()
                / 127.5
                - 1
            )
            feats = features(fake)
            pred = predict(baseline, fake).argmax(1)
            for mode in ("raw", "filtered"):
                group = [name for name in names if f"_{mode}_" in name]
                if not group:
                    continue
                largest = max(group, key=lambda name: len(ids[name]))
                subset = fake[[positions[i] for i in ids[largest]]]
                pairs = torch.triu_indices(len(subset), len(subset), 1, device=device)
                values = torch.cat(
                    [
                        percept(subset[a], subset[b]).flatten()
                        for a, b in pairs.split(32, dim=1)
                    ]
                )
                for name in group:
                    idx = [positions[i] for i in ids[name]]
                    near = torch.tensor([stats["nearest"][i] for i in ids[name]])
                    results.append(
                        {
                            "condition": name,
                            "label": c,
                            "n": len(idx),
                            "reference_n": len(ref),
                            "kid": kid(ref, feats[idx]),
                            "lpips": float(values[pairs[1] < len(idx)].mean()),
                            "class_agreement": float((pred[idx] == c).float().mean()),
                            "mean_nearest": float(near.mean()),
                            "minimum_distance": float(near.min()),
                            "near_copy_rate": float(
                                (near < stats["threshold"]).float().mean()
                            ),
                            "real_nearest_mean": sum(stats["reference"]) / n,
                        }
                    )
    save(root / f"{kind}.metrics.json", results)
