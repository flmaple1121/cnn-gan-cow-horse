import csv
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def manifest(root=ROOT):
    with (root / "Newdata/manifest.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len({r["path"] for r in rows}) == len(rows) == 164
    for r in rows:
        path = root / r["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Checksum failed: {path}")
        identity, r["angle"] = path.stem.split("-", 1)
        r["label"] = int(r["label"])
        assert (
            identity
            == {"Train": ["cow3", "horse5"], "Test": ["cow8", "horse3"]}[r["split"]][
                r["label"]
            ]
        )
    return rows


def folds(rows):
    train = [r for r in rows if r["split"] == "Train"]
    angles = sorted({r["angle"] for r in train})
    assert len(angles) == 41
    for a in angles:
        assert sorted(r["label"] for r in train if r["angle"] == a) == [0, 1]
    random.Random(2026).shuffle(angles)
    return {a: i % 5 for i, a in enumerate(angles)}


def split(rows, fold):
    mapping = folds(rows)
    train = [r for r in rows if r["split"] == "Train"]
    if fold == "final":
        return train, [r for r in rows if r["split"] == "Test"]
    assert fold in range(5)
    return [r for r in train if mapping[r["angle"]] != fold], [
        r for r in train if mapping[r["angle"]] == fold
    ]


def tensors(rows, device):
    def read(r):
        with Image.open(ROOT / r["path"]) as im:
            return np.array(
                im.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
            )

    x = torch.tensor(np.stack(list(map(read, rows))), device=device)
    return x.permute(0, 3, 1, 2).float() / 127.5 - 1, torch.tensor(
        [r["label"] for r in rows], device=device
    )


def augment(x, gan=False):
    # A separate affine transform per example, also differentiable for fake images.
    rand = lambda: torch.rand(len(x), device=x.device)
    a = (rand() - 0.5) * (0 if gan else 0.279253)
    flip = torch.where(rand() < 0.5, -1.0, 1.0)
    shift = lambda: (rand() - 0.5) * (0.16 if gan else 0)
    theta = torch.stack(
        [flip * a.cos(), -a.sin(), shift(), flip * a.sin(), a.cos(), shift()], 1
    )
    f = torch.nn.functional
    return f.grid_sample(
        x,
        f.affine_grid(theta.view(-1, 2, 3), x.shape, align_corners=False),
        padding_mode="border",
        align_corners=False,
    )
