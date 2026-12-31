"""Audit fold 0, pair raw sample IDs, and summarize the three training seeds."""

import argparse
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from .ablation import JOBS, SEEDS, SOURCE
from .data import manifest, split, tensors
from .models.diffusion import UNet
from .models.vae import VAE
from .report import table
from .runtime import load, read
from .selection import embed, encoder

# Name, generator, new job (None for the original bank), guidance, label.
ARMS = [
    ("gan", "gan", None, 1, "GAN · 4k per class"),
    ("vae", "vae", None, 1, "VAE · 3k"),
    ("long_vae", "vae", "long_vae", 1, "VAE · 6k"),
    ("perceptual", "vae", "perceptual", 1, "VAE · 6k + VGG"),
    ("diffusion", "diffusion", None, 1, "Diffusion · 8k / 50"),
    ("long_diffusion", "diffusion", "long_diffusion", 1, "Diffusion · 16k / 50"),
    ("ddim100", "diffusion", "ddim100", 1, "Diffusion · 8k / 100"),
    ("ddim200", "diffusion", "ddim200", 1, "Diffusion · 8k / 200"),
    ("attention", "diffusion", "attention", 1, "Attention · scale 1"),
    ("guided", "diffusion", "attention", 2, "Attention · scale 2"),
]
PAIRS = [
    ("long_vae", "vae"),
    ("perceptual", "long_vae"),
    ("long_diffusion", "diffusion"),
    ("ddim100", "diffusion"),
    ("ddim200", "diffusion"),
    ("attention", "diffusion"),
    ("guided", "attention"),
    ("guided", "diffusion"),
]
MEASURES = (
    "kid",
    "lpips",
    "class_agreement",
    "mean_nearest",
    "near_copy_rate",
    "heldout_distance",
)


def means(rows):
    return {k: st.mean(row[k] for row in rows) for k in MEASURES}


def compare(rows):
    by_seed = []
    for arm, *_ in ARMS:
        for seed in SEEDS:
            group = [r for r in rows if r["arm"] == arm and r["seed"] == seed]
            assert sorted(r["label"] for r in group) == [0, 1]
            by_seed.append({"arm": arm, "seed": seed, **means(group)})
    summary = []
    for arm, *_ in ARMS:
        group = [r for r in by_seed if r["arm"] == arm]
        sd = {k + "_sd": st.stdev(r[k] for r in group) for k in MEASURES}
        summary.append({"arm": arm, **means(group), **sd})
    index = {(r["arm"], r["seed"]): r for r in by_seed}
    differences = []
    for treatment, control in PAIRS:
        for k in MEASURES:
            d = {str(n): index[treatment, n][k] - index[control, n][k] for n in SEEDS}
            differences.append(
                {
                    "arm": treatment,
                    "control": control,
                    "metric": k,
                    **d,
                    "mean": st.mean(d.values()),
                    "sd": st.stdev(d.values()),
                }
            )
    return by_seed, summary, differences


def plot_scores(per_seed, dest):
    """Keep the three seeds visible, especially when they disagree."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.7))
    fig.subplots_adjust(left=0.20, right=0.975, bottom=0.14, top=0.78, wspace=0.13)
    fig.text(
        0.028,
        0.925,
        "Image similarity and class agreement",
        size=18,
        color="#16344a",
        weight="bold",
    )
    fig.text(
        0.028,
        0.864,
        "Fold 0    /    Each point averages two classes. Lines span the three seeds.",
        color="#344c5f",
        size=11,
    )
    scores = {(r["arm"], r["seed"]): r for r in per_seed}
    panels = [
        ("kid", "KID ↓"),
        ("heldout_distance", "DINOv2 distance ↓"),
        ("class_agreement", "Class agreement (%) ↑"),
    ]
    for ax, (metric, title) in zip(axes, panels):
        ax.set_title(title, fontsize=11, weight="bold", color="#16344a")
        for i, (name, *_) in enumerate(ARMS):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f0f5f8", zorder=0)
            values = [
                scores[name, n][metric] * (100 if metric == "class_agreement" else 1)
                for n in SEEDS
            ]
            ax.hlines(i, min(values), max(values), color="#617582", lw=1.5)
            for j, (n, v, color) in enumerate(
                zip(SEEDS, values, ("#006896", "#d05814", "#288463"))
            ):
                ax.scatter(
                    v,
                    i + (j - 1) * 0.13,
                    s=35,
                    c=color,
                    edgecolor="white",
                    lw=0.6,
                    zorder=3,
                    label=f"Seed {n}" if i == 0 else None,
                )
        ax.set_ylim(len(ARMS) - 0.5, -0.5)
        ax.margins(x=0.08)
        ax.set_yticks(range(len(ARMS)), [a[-1] for a in ARMS] if ax is axes[0] else [])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor="#16344a", labelsize=10, pad=6)
        ax.grid(axis="x", color="#dce4e8", lw=0.6)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    fig.savefig(dest / "scores.png", dpi=150)
    plt.close(fig)


def plot(images, seed, dest):
    labels = [("real", "Real validation views")] + [(a[0], a[-1]) for a in ARMS]
    fig, axes = plt.subplots(len(labels), 6, figsize=(10, 16))
    fig.subplots_adjust(
        left=0.22, right=0.985, bottom=0.035, top=0.91, wspace=0.025, hspace=0.045
    )
    fig.text(
        0.028, 0.968, "Generator ablations", weight="bold", size=18, color="#16344a"
    )
    fig.text(
        0.028,
        0.946,
        f"Fold 0   /   Seed {seed}   /   First three raw samples per class, paired within generator family",
        size=11,
        color="#344c5f",
    )
    for column, title in ((1, "Cow"), (4, "Horse")):
        axes[0, column].set_title(title, weight="bold", color="#16344a", size=12)
    for row, (name, label) in enumerate(labels):
        for col, ax in enumerate(axes[row]):
            ax.imshow(
                images[name, col // 3][col % 3].permute(1, 2, 0),
                interpolation="nearest",
            )
            ax.set_axis_off()
            if col == 0:
                ax.text(
                    -0.09,
                    0.5,
                    label,
                    transform=ax.transAxes,
                    va="center",
                    ha="right",
                    size=10,
                    weight="bold",
                    color="#14354b",
                )
    fig.text(
        0.03,
        0.012,
        "Diffusion rows show training updates / DDIM steps. Attention rows use 8k updates, label dropout and 50 DDIM steps.",
        size=9,
    )
    fig.savefig(dest / f"seed-{seed}.png", dpi=125)
    plt.close(fig)


@torch.inference_mode()
def diagnostics(original, run):
    """Evaluate every real fold-0 image without augmentation or test data."""
    tr, va = split(manifest(), 0)
    x, y = tensors(tr + va, "cpu")
    rows = []

    def record(seed, arm, metric, errors, timestep=None):
        assert len(errors) == len(x) and torch.isfinite(errors).all()
        rows.append(
            {
                "seed": seed,
                "arm": arm,
                "metric": metric,
                "timestep": timestep,
                "train": float(errors[: len(tr)].mean()),
                "validation": float(errors[len(tr) :].mean()),
            }
        )

    for n in SEEDS:
        base = original / f"fold-0_seed-{n}"
        for arm in ("vae", "long_vae", "perceptual"):
            path = base if arm == "vae" else run / f"{arm}-{n}"
            model = VAE().eval()
            model.load_state_dict(load(path / "vae.pt")["model"])
            labels = model.label(y)[:, :, None, None].expand(-1, -1, 128, 128)
            inputs = torch.cat([x, labels], 1)
            mu = torch.cat([model.enc(b) for b in inputs.split(16)]).chunk(2, 1)[0]
            rec = torch.cat(
                [model.decode(b, c) for b, c in zip(mu.split(16), y.split(16))]
            )
            record(n, arm, "posterior_mean_mae", (rec - x).abs().mean((1, 2, 3)))
        # Noise is identical across arms and timesteps within each seed.
        eps = torch.randn(x.shape, generator=torch.Generator().manual_seed(n))
        for arm in ("diffusion", "long_diffusion", "attention"):
            path = base if arm == "diffusion" else run / f"{arm}-{n}"
            model = UNet(guided=arm == "attention").eval()
            model.load_state_dict(load(path / "diffusion.pt")["ema"])
            for t in (100, 500, 900):
                a = model.alpha[t]
                xt = a.sqrt() * x + (1 - a).sqrt() * eps
                pred = torch.cat(
                    [
                        model(b, torch.full_like(c, t), c)
                        for b, c in zip(xt.split(12), y.split(12))
                    ]
                )
                record(n, arm, "noise_mse", (pred - eps).square().mean((1, 2, 3)), t)
        print(f"Checked train and validation errors for seed {n}", flush=True)
    return rows


def report(original, run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    val = split(manifest(), 0)[1]
    x, y = tensors(val, "cpu")
    features = embed(encoder("cpu"), x)
    jobs, rows, ids, replays, curves = [], [], [], [], []
    for n in SEEDS:
        base = original / f"fold-0_seed-{n}"
        assert read(base / "run.json")["sha"] == SOURCE
        for job in JOBS:
            path = run / f"{job}-{n}"
            meta = read(path / "done.json")
            assert (meta["source"], meta["seed"], meta["job"]) == (SOURCE, n, job)
            jobs.append(meta)
            if job.startswith("ddim"):
                continue
            kind = "vae" if job in ("long_vae", "perceptual") else "diffusion"
            history = read(path / f"{kind}.curve.json")
            if job != "attention":
                before = read(base / f"{kind}.curve.json")
                assert history[: len(before)] == before
            assert history[-1]["step"] == meta["steps"]
            curves.extend({"seed": n, "job": job, **row} for row in history)
        images = {
            ("real", c): ((x[y == c][:3] + 1) * 127.5).round().byte() for c in (0, 1)
        }
        for arm, kind, job, scale, _ in ARMS:
            path = base if not job else run / f"{job}-{n}" / f"scale{scale}"
            for row in read(path / f"{kind}.metrics.json"):
                if row["condition"] != kind + "_raw_200":
                    continue
                c = row["label"]
                assert row["n"] == 64 and row["reference_n"] == 9
                selected = read(base / f"{kind}-{c}.json")["raw"][:64]
                if job:
                    assert selected == read(path / f"{kind}-{c}.json")["source_ids"]
                else:
                    ids.extend(
                        {
                            "generator": kind,
                            "seed": n,
                            "label": c,
                            "position": i,
                            "id": v,
                        }
                        for i, v in enumerate(selected)
                    )
                if arm == "ddim100":
                    replays.append(
                        {"seed": n, "label": c, **read(path / f"replay-{c}.json")}
                    )
                bank = load(path / f"{kind}-{c}.pt")
                take = slice(None) if job else selected
                f = bank["features"][take]
                assert len(f) == 64 and torch.isfinite(f).all()
                distance = float((1 - f @ features[y == c].T).amin(1).mean())
                images[arm, c] = bank["images"][take][:3].clone()
                rows.append(
                    {"arm": arm, "seed": n, "heldout_distance": distance, **row}
                )
        plot(images, n, dest)
    by_seed, summary, diff = compare(rows)
    plot_scores(by_seed, dest)
    for name, data in {
        "jobs": jobs,
        "metrics": rows,
        "per_seed": by_seed,
        "summary": summary,
        "paired_deltas": diff,
        "sample_ids": ids,
        "ddim_replay": replays,
        "training": curves,
    }.items():
        table(dest / f"{name}.csv", data)
    table(dest / "diagnostics.csv", diagnostics(original, run))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("results/ablations"))
    args = parser.parse_args()
    report(args.original, args.run, args.dest)
