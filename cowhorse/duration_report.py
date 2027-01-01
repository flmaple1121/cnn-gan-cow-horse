"""Audit classifier trajectories, pool held-out views per seed and compare durations."""

import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from .data import ROOT, manifest, split
from .duration import NAMES, SOURCE, STEPS
from .report import scores, table
from .run import config
from .runtime import read

METRICS = ("accuracy", "macro_f1", "ce", "confidence", "cow_recall", "horse_recall")


def measure(rows):
    out = scores(rows)
    for c in ("cow", "horse"):
        out[c + "_recall"] = out[c + "_correct"] / sum(
            r["label"] == int(c == "horse") for r in rows
        )
    out["ce"] = st.mean(r["ce"] for r in rows)
    out["confidence"] = st.mean(r["confidence"] for r in rows)
    return out


def choose_steps(validation):
    assert all(r["split"] == "validation" for r in validation)
    return {
        name: min(
            (r for r in validation if r["condition"] == name),
            key=lambda r: (r["ce"], r["step"]),
        )["step"]
        for name in NAMES
    }


def observations(rows, logits):
    for r, (a, b) in zip(rows, logits, strict=True):
        assert math.isfinite(a) and math.isfinite(b)
        margin = abs(a - b)
        pred = int(b > a)
        yield {
            "path": r["path"],
            "angle": r["angle"],
            "label": r["label"],
            "pred": pred,
            "cow_logit": a,
            "horse_logit": b,
            "confidence": 1 / (1 + math.exp(-margin)),
            "ce": math.log1p(math.exp(-margin)) + (margin if pred != r["label"] else 0),
        }


def collect(records, final):
    # Compare every 500-step prediction with the archived full study.
    stage = "test" if final else "validation"
    cfg = config("full")
    with (ROOT / "results" / "full" / stage / "predictions.csv").open(
        encoding="utf-8-sig"
    ) as f:
        archive = {
            (r["fold"], int(r["seed"]), r["condition"], r["path"]): r
            for r in csv.DictReader(f)
        }
    data = manifest()
    jobs, runs, predictions, audit = [], [], [], []
    pooled = defaultdict(list)
    for fold in ["final"] if final else cfg["folds"]:
        train, held = split(data, fold)
        for n in cfg["seeds"]:
            job = read(records / f"fold-{fold}_seed-{n}.json")
            assert (job["source"], job["fold"], job["seed"]) == (SOURCE, fold, n)
            assert job.pop("paths") == [r["path"] for r in held]
            results = job.pop("results")
            assert [(r["condition"], r["step"]) for r in results] == [
                (k, i) for k in NAMES for i in STEPS
            ]
            jobs.append(job)
            for r in results:
                name, i = r["condition"], r["step"]
                assert 0 <= r["completed"] <= i
                key = {
                    "split": stage,
                    "fold": fold,
                    "seed": n,
                    "condition": name,
                    "step": i,
                }
                group = list(observations(held, r.pop("logits")))
                ids = r.pop("ids")
                size = (len(train) // 2 * 25 + 50) // 100
                if name in NAMES[2:]:
                    assert len(ids) == 2 and all(
                        len(set(v)) == len(v) == size for v in ids
                    )
                else:
                    assert ids == []
                runs.append({**key, **r, "ids": ids, **measure(group)})
                predictions.extend({**key, **row} for row in group)
                pooled[n, name, i].extend(group)
                if i == 500:
                    old = [archive[str(fold), n, name, row["path"]] for row in group]
                    audit.append(
                        {
                            **key,
                            "n": len(group),
                            "changed_predictions": sum(
                                x["pred"] != int(y["pred"]) for x, y in zip(group, old)
                            ),
                            "max_logit_diff": max(
                                abs(x[c] - z)
                                for x, y in zip(group, old)
                                for c, z in zip(
                                    ("cow_logit", "horse_logit"),
                                    json.loads(y["logits"]),
                                )
                            ),
                        }
                    )
    seeds, summary = [], []
    for name in NAMES:
        for i in STEPS:
            key = {"split": stage, "condition": name, "step": i}
            scores_by_seed = []
            for n in cfg["seeds"]:
                group = pooled[n, name, i]
                assert len(group) == len({r["path"] for r in group}) == 82
                row = {**key, "seed": n, **measure(group)}
                seeds.append(row)
                scores_by_seed.append(row)
            stats = {}
            for metric in METRICS:
                values = [s[metric] for s in scores_by_seed]
                stats[metric] = st.mean(values)
                stats[metric + "_sd"] = st.stdev(values)
            summary.append({**key, **stats})
    return {
        "jobs": jobs,
        "per_run": runs,
        "predictions": predictions,
        "replay": audit,
        "per_seed": seeds,
        "summary": summary,
    }


def report(records, dest):
    dest.mkdir(parents=True, exist_ok=True)
    validation = collect(records, False)
    chosen = choose_steps(validation["summary"])
    test = collect(records, True)
    assert len({j["sha"] for j in validation["jobs"] + test["jobs"]}) == 1
    for name in validation:
        table(dest / f"{name}.csv", validation[name] + test[name])
    table(
        dest / "selected.csv",
        [
            r
            for r in validation["summary"] + test["summary"]
            if r["step"] == chosen[r["condition"]]
        ],
    )
    plot(validation["summary"], test["summary"], dest)


def plot(validation, test, dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(
        left=0.085, right=0.97, bottom=0.10, top=0.775, hspace=0.37, wspace=0.21
    )
    fig.text(
        0.035,
        0.937,
        "How long should the classifier train?",
        fontsize=20,
        weight="bold",
        color="#14354b",
    )
    fig.text(
        0.035,
        0.893,
        "Five viewpoint folds  /  Three seeds  /  Test models trained on all 82 training views  /  Synthetic groups add 25% raw samples",
        fontsize=11,
        color="#344c5f",
    )
    panels = [
        (validation, "accuracy", "Held-out views · accuracy"),
        (test, "accuracy", "Different animals · accuracy"),
        (validation, "ce", "Held-out views · cross-entropy (log scale)"),
        (test, "ce", "Different animals · cross-entropy"),
    ]
    for ax, (rows, k, title) in zip(axes.flat, panels):
        for name, label, color, marker in zip(
            NAMES,
            ["Real only", "Standard", "GAN", "VAE", "Diffusion"],
            ["#263754", "#bf5516", "#017b7d", "#814fb0", "#b32960"],
            "os^Dv",
        ):
            ys = [r[k] for r in rows if r["condition"] == name]
            ax.plot(
                STEPS,
                ys,
                color=color,
                label=label,
                lw=1.8,
                marker=marker,
                ms=5,
                alpha=0.9,
            )
        ax.set_xscale("log")
        ax.set_xticks(STEPS, labels=STEPS)
        ax.minorticks_off()
        if k == "accuracy":
            ax.set_ylim(0.35, 1.05)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        elif rows is validation:
            ax.set_yscale("log")
        ax.set_title(title, loc="left", weight="bold", color="#14354b", size=12)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce4e8")
        ax.tick_params(length=0, pad=6)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.025, 0.853),
        ncol=5,
        frameon=False,
    )
    fig.text(
        0.5,
        0.025,
        "Training iterations on the same 500-step cosine schedule",
        ha="center",
        color="#344c5f",
    )
    fig.savefig(dest / "duration.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("results/duration"))
    args = parser.parse_args()
    report(args.records, args.dest)
