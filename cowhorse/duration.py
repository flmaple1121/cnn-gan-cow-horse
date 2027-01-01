"""Paired classifier trajectories using the original raw synthetic images.

For duration runs, choose one duration per condition only from the
mean pooled out-of-fold cross-entropy over seeds, breaking ties by earlier
step. Final models use all training images. Test scores never enter selection.
Capacity and color runs use only the previously selected endpoint, step 500.
"""

import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .data import folds, manifest, split, tensors
from .run import config, revision
from .runtime import read, save
from .train_classifier import dataset, fit_classifier, grayscale, predict, selected

SOURCE = "a3441b4970ba9d56acda194b1b8192ca6eccc805"
STEPS = (5, 10, 25, 50, 100, 250, 500)
NAMES = ("real", "standard", "gan_raw_25", "vae_raw_25", "diffusion_raw_25")
WIDTHS = {"quarter": 8, "half": 16, "grayscale": 32, "strong_color": 32}


def run(volume_root, fold, n, variant=None):
    start = time.monotonic()
    key = f"fold-{fold}_seed-{n}"
    src = volume_root / SOURCE / key
    root = volume_root / revision()
    if variant is None:
        root /= "duration"
        steps, width = STEPS, 32
    else:
        root /= "classifier_ablations"
        key = f"{variant}_{key}"
        steps, width = (STEPS[-1],), WIDTHS[variant]
    dest = root / "records" / f"{key}.json"
    if dest.exists():
        return key
    cfg = config("full")
    meta = read(src / "run.json")
    rows = manifest()
    assert (
        meta["sha"],
        meta["fold"],
        meta["seed"],
        meta["config"],
        meta["angles"],
    ) == (SOURCE, fold, n, cfg, folds(rows))
    assert set(NAMES) <= set(meta["conditions"]) and cfg["classifier"] == STEPS[-1]
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    train, held = split(rows, fold)
    x, y = tensors(train, device)
    vx, _ = tensors(held, device)
    if variant == "grayscale":
        vx = grayscale(vx)
    train_eval = grayscale(x) if variant == "grayscale" else x
    weights = root / "weights" / key
    weights.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for name in NAMES:
        print(key, name, torch.cuda.get_device_name(), flush=True)
        classes = dataset(src, name, x, y)
        if variant == "grayscale":
            classes = [grayscale(v) for v in classes]
        ids = (
            []
            if name in ("real", "standard")
            else [selected(src, name, c, len(train) // 2) for c in (0, 1)]
        )
        snapshots = dict.fromkeys(steps)
        with TemporaryDirectory() as tmp:
            model = fit_classifier(
                classes,
                name,
                Path(tmp) / "fit.pt",
                cfg,
                n,
                snapshots=snapshots,
                width=width,
                strong_color=variant == "strong_color",
            )
        # All optimization is complete before any evaluation of this trajectory.
        for i, (completed, state) in snapshots.items():
            model.load_state_dict(state)
            train_logits = predict(model, train_eval)
            logits = predict(model, vx)
            assert torch.isfinite(logits).all() and torch.isfinite(train_logits).all()
            results.append(
                {
                    "condition": name,
                    "step": i,
                    "completed": completed,
                    "ids": ids,
                    "train_ce": float(
                        torch.nn.functional.cross_entropy(train_logits, y)
                    ),
                    "train_acc": float((train_logits.argmax(1) == y).float().mean()),
                    "logits": logits.tolist(),
                }
            )
        save(weights / f"{name}.pt", {i: state for i, (_, state) in snapshots.items()})
    save(
        dest,
        {
            "source": SOURCE,
            "variant": variant,
            "parameters": sum(p.numel() for p in model.parameters()),
            "sha": revision(),
            "fold": fold,
            "seed": n,
            "gpu": torch.cuda.get_device_name(),
            "seconds": time.monotonic() - start,
            "paths": [r["path"] for r in held],
            "results": results,
        },
    )
    return key
