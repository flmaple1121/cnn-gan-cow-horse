"""Audit classifier ablations against the archived 500-step duration study."""

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from .data import ROOT, manifest, split
from .duration import NAMES, SOURCE, STEPS, WIDTHS
from .duration_report import METRICS, measure, observations
from .models.resnet import resnet
from .report import table
from .run import config
from .runtime import read
from .selection import count

BASELINE = ROOT / "results/duration"
VARIANTS = {"rgb": 32, **WIDTHS}


def baseline():
    """Reconstruct the archived endpoint in the same format as a new fit."""
    rows = defaultdict(list)
    with (BASELINE / "predictions.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["step"]) == STEPS[-1]:
                rows[r["fold"], int(r["seed"]), r["condition"]].append(r)
    fits = {}
    with (BASELINE / "per_run.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["step"]) != STEPS[-1]:
                continue
            key = r["fold"], int(r["seed"]), r["condition"]
            group = rows.pop(key)
            fits[key] = {
                "condition": r["condition"],
                "step": int(r["step"]),
                "ids": json.loads(r["ids"]),
                "completed": int(r["completed"]),
                "train_ce": float(r["train_ce"]),
                "train_acc": float(r["train_acc"]),
                "paths": [v["path"] for v in group],
                "logits": [
                    [float(v["cow_logit"]), float(v["horse_logit"])] for v in group
                ],
            }
    assert not rows
    return fits


def paired(rows, reference):
    assert [r["path"] for r in rows] == [r["path"] for r in reference]
    fixed = lost = 0
    for new, old in zip(rows, reference, strict=True):
        if new["pred"] != old["pred"]:
            if new["pred"] == new["label"]:
                fixed += 1
            else:
                lost += 1
    return {"fixed": fixed, "lost": lost, "delta_pp": 100 * (fixed - lost) / len(rows)}


def collect(records):
    cfg = config("full")
    archive = baseline()
    data = manifest()
    counts = {
        w: sum(p.numel() for p in resnet(w).parameters())
        for w in set(VARIANTS.values())
    }
    jobs, runs, predictions = [], [], []
    pooled = defaultdict(list)
    for fold in [*cfg["folds"], "final"]:
        stage = "test" if fold == "final" else "validation"
        train, held = split(data, fold)
        paths = [r["path"] for r in held]
        for n in cfg["seeds"]:
            original = [archive[str(fold), n, name] for name in NAMES]
            assert all(r["paths"] == paths for r in original)
            for variant, width in VARIANTS.items():
                if variant == "rgb":
                    results = original
                else:
                    job = read(records / f"{variant}_fold-{fold}_seed-{n}.json")
                    assert (
                        job["source"],
                        job["fold"],
                        job["seed"],
                        job["variant"],
                    ) == (SOURCE, fold, n, variant)
                    assert job["parameters"] == counts[width]
                    assert job.pop("paths") == paths
                    results = job.pop("results")
                    jobs.append(job)
                for fit, old in zip(results, original, strict=True):
                    name = fit["condition"]
                    assert name == old["condition"] and fit["step"] == STEPS[-1]
                    assert 0 < fit["completed"] <= STEPS[-1]
                    ids = fit["ids"]
                    assert ids == old["ids"], (variant, fold, n, name)
                    if name in NAMES[2:]:
                        assert len(ids) == 2 and all(
                            len(set(v)) == len(v) == count(len(train) // 2, 25)
                            for v in ids
                        )
                    else:
                        assert not ids
                    key = {
                        "split": stage,
                        "variant": variant,
                        "condition": name,
                        "seed": n,
                        "fold": fold,
                    }
                    group = list(observations(held, fit["logits"]))
                    runs.append(
                        {
                            **key,
                            "parameters": counts[width],
                            "step": fit["step"],
                            "completed": fit["completed"],
                            "ids": ids,
                            "train_ce": fit["train_ce"],
                            "train_acc": fit["train_acc"],
                            **measure(group),
                        }
                    )
                    predictions.extend({**key, **r} for r in group)
                    pooled[stage, variant, name, n].extend(group)
    assert len({j["sha"] for j in jobs}) == 1
    assert len(jobs) == len(list(records.glob("*.json")))
    return jobs, runs, predictions, pooled


def summarize(pooled):
    by_seed, summary = [], []
    seeds = config("full")["seeds"]
    for stage in ("validation", "test"):
        for variant in VARIANTS:
            for name in NAMES:
                key = {"split": stage, "variant": variant, "condition": name}
                group = []
                for n in seeds:
                    rows = pooled[stage, variant, name, n]
                    assert len(rows) == len({r["path"] for r in rows}) == 82
                    rgb = paired(rows, pooled[stage, "rgb", name, n])
                    standard = paired(rows, pooled[stage, variant, "standard", n])
                    group.append(
                        {
                            **key,
                            "seed": n,
                            **measure(rows),
                            **{"vs_rgb_" + k: v for k, v in rgb.items()},
                            **{"vs_standard_" + k: v for k, v in standard.items()},
                        }
                    )
                by_seed.extend(group)
                stats = {}
                for metric in (*METRICS, "vs_rgb_delta_pp", "vs_standard_delta_pp"):
                    values = [r[metric] for r in group]
                    stats[metric] = st.mean(values)
                    stats[metric + "_sd"] = st.stdev(values)
                summary.append({**key, **stats})
    return by_seed, summary


def plot(summary, by_seed, dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    lookup = {(r["split"], r["variant"], r["condition"]): r for r in summary}
    fig, axes = plt.subplots(
        1, 5, figsize=(12, 10), gridspec_kw={"width_ratios": [1.1, 3.2, 1, 1.8, 1.8]}
    )
    fig.subplots_adjust(left=0.195, right=0.95, top=0.85, bottom=0.1, wspace=0.28)
    dark, muted, line = "#163851", "#526778", "#dce5eb"
    fig.text(
        0.037,
        0.942,
        "Viewpoint validation and transfer to different animals",
        fontsize=20,
        weight="bold",
        color=dark,
    )
    fig.text(
        0.038,
        0.906,
        "Five folds on cow3 and horse5     /     Full-data refits tested on cow8 and horse3     /     41 views per animal",
        fontsize=11,
        color=muted,
    )
    for ax, title in zip(
        axes,
        [
            "Validation",
            "Test accuracy by seed",
            "Test mean",
            "Cow recall",
            "Horse recall",
        ],
    ):
        ax.set_title(title, fontsize=11, color=dark, weight="bold", pad=12)
        ax.set_ylim(28.7, -0.7)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.tick_params(length=0, labelcolor=muted, labelsize=9)
        for y in (5, 11, 17, 23):
            ax.axhline(y, color=line, lw=0.9)
        ax.set_xticks([])
        ax.set_xlim(0, 1)
    dot = axes[1]
    for ax in axes[3:]:
        ax.set_xlim(0, 1.24)
    dot.set_xticks([0.48, 0.50, 0.52, 0.54, 0.56, 0.58])
    dot.set_xlim(0.47, 0.59)
    dot.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    dot.grid(axis="x", color=line, linewidth=0.7)
    dot.axvline(0.5, ls="--", color=muted, lw=1)
    conditions = ["No geometry", "Standard", "+ GAN", "+ VAE", "+ Diffusion"]
    variants = {
        "rgb": "RGB baseline",
        "half": "Half width",
        "quarter": "Quarter width",
        "grayscale": "Grayscale",
        "strong_color": "Strong color",
    }
    for i, (var, label) in enumerate(variants.items()):
        for j, name in enumerate(NAMES):
            y = 6 * i + j
            test = lookup["test", var, name]
            val = lookup["validation", var, name]
            axes[0].text(
                -0.15,
                y,
                conditions[j],
                ha="right",
                va="center",
                color=dark,
                fontsize=10,
            )
            if j == 0:
                axes[0].text(
                    -0.15,
                    y - 0.79,
                    label,
                    ha="right",
                    va="center",
                    color=dark,
                    weight="bold",
                    fontsize=11,
                )
            for ax, row in [(axes[0], val), (axes[2], test)]:
                ax.text(
                    0.5,
                    y,
                    f"{row['accuracy']:.1%}",
                    ha="center",
                    va="center",
                    color=dark,
                    fontsize=10,
                    weight="bold" if ax is axes[2] else "normal",
                )
            values = [
                (r["seed"], r["accuracy"])
                for r in by_seed
                if (r["split"], r["variant"], r["condition"]) == ("test", var, name)
            ]
            scores = [v for _, v in values]
            dot.plot([min(scores), max(scores)], [y, y], color=muted, lw=1.5)
            for k, ((seed, v), color) in enumerate(
                zip(values, ["#127e81", "#d16a1d", "#684b99"])
            ):
                dot.scatter(
                    v,
                    y + (k - 1) * 0.21,
                    s=24,
                    color=color,
                    edgecolor="white",
                    lw=0.4,
                    zorder=3,
                    label=f"Seed {seed}" if i + j == 0 else None,
                )
            for ax, key, color in [
                (axes[3], "cow_recall", "#28708c"),
                (axes[4], "horse_recall", "#147d72"),
            ]:
                ax.barh(y, 1, height=0.49, color="#edf2f5")
                ax.barh(y, test[key], height=0.49, color=color)
                ax.text(
                    1.05, y, f"{test[key]:.1%}", color=dark, va="center", fontsize=9
                )
    dot.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.035),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.95,
        0.04,
        "Synthetic groups add 25% raw images to standard geometry.",
        ha="right",
        fontsize=10,
        color=muted,
    )
    fig.savefig(dest / "transfer.png", dpi=150)
    plt.close(fig)


def report(records, dest):
    jobs, runs, predictions, pooled = collect(records)
    by_seed, summary = summarize(pooled)
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("jobs", jobs),
        ("per_run", runs),
        ("predictions", predictions),
        ("per_seed", by_seed),
        ("summary", summary),
    ]:
        table(dest / f"{name}.csv", rows)
    plot(summary, by_seed, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument(
        "--dest", type=Path, default=ROOT / "results/classifier_ablations"
    )
    args = parser.parse_args()
    report(args.records, args.dest)
