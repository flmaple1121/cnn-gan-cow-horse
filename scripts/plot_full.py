"""Visualize the archived final predictions, preserving seed and class differences."""

import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parents[1] / "results/full"
with (root / "test/per_seed.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

groups = list(dict.fromkeys(r["condition"] for r in rows))
labels = {
    "real": "Real only",
    "standard": "Standard augmentation",
    "gan": "GAN",
    "vae": "VAE",
    "diffusion": "Diffusion",
}
names = []
for group in groups:
    kind, *params = group.split("_")
    suffix = f" · {params[1]}% {params[0]}" if params else ""
    names.append(labels[kind] + suffix)

ink, blue, amber = "#172D40", "#086F80", "#A74C16"
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
fig.subplots_adjust(left=0.225, right=0.97, top=0.75, bottom=0.18, wspace=0.15)
fig.text(
    0.035,
    0.91,
    "Generalization to two different animals",
    size=17,
    weight="bold",
    color=ink,
)
fig.text(
    0.035,
    0.84,
    "41 views per animal   /   Three independent training seeds   /   All five conditions use the same test images",
    size=10,
    color=ink,
)
for ax, title in [(a, "Overall accuracy"), (b, "Mean accuracy by animal")]:
    ax.set_title(title, loc="left", color=ink, size=11, weight="bold", pad=10)
    ax.set_xlim(-4, 104)
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.set_xticks(range(0, 101, 25))
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E0E7EA")
    ax.tick_params(length=0, colors=ink, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
a.set_yticks(range(len(names)), names)
for i, g in enumerate(groups):
    group = [r for r in rows if r["condition"] == g]
    assert len(group) == 3
    vals = [float(r["accuracy"]) * 100 for r in group]
    avg = mean(vals)
    a.plot([min(vals), max(vals)], [i, i], color=blue, lw=2)
    a.scatter(avg, i, color=blue, zorder=3, s=48)
    left = max(vals) > 83 and min(vals) > 17
    a.text(
        min(vals) - 3 if left else max(vals) + 3,
        i,
        f"{avg:.1f}%",
        va="center",
        ha="right" if left else "left",
        color=ink,
        weight="bold",
        size=9,
    )
    for key, offset, color in [("cow", -0.14, blue), ("horse", 0.14, amber)]:
        correct = mean(int(r[key + "_correct"]) for r in group)
        b.barh(
            i + offset,
            100 * correct / 41,
            height=0.20,
            color=color,
            label=key.capitalize() if i == 0 else None,
        )
b.legend(frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0, -0.12), fontsize=9)
fig.text(
    0.225, 0.048, "Dot = seed mean     Line = minimum to maximum", size=9, color=ink
)
fig.savefig(root / "test_accuracy.png", dpi=180, facecolor="white")
