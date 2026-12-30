"""Audit completed fold jobs and export only compact evidence."""

import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.utils import save_image

from .data import manifest, split
from .run import config
from .runtime import load, read, save
from .train_classifier import KINDS, RATIOS, conditions


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def scores(rows):
    a, b, c, d = [
        sum(r["label"] == i and r["pred"] == j for r in rows)
        for i in range(2)
        for j in range(2)
    ]

    def f1(n):
        return 2 * n / max(2 * n + b + c, 1)

    return {
        "accuracy": (a + d) / len(rows),
        "macro_f1": (f1(a) + f1(d)) / 2,
        "cow_correct": a,
        "cow_as_horse": b,
        "horse_as_cow": c,
        "horse_correct": d,
    }


def choose(summary):
    def key(r):
        _, mode, ratio = r["condition"].split("_")
        return (-r["accuracy"], -r["macro_f1"], int(ratio), mode != "raw")

    return {
        k: min((r for r in summary if r["condition"].startswith(k + "_")), key=key)[
            "condition"
        ]
        for k in KINDS
    }


def summarize(output, profile, final=False):
    output = Path(output)
    cfg = config(profile)
    out = output / ("test" if final else "summary")
    out.mkdir(exist_ok=True, parents=True)
    names = (
        conditions()
        if not final
        else ["real", "standard", *read(output / "summary/choices.json").values()]
    )
    records = manifest()
    preds, metrics, folds, times, candidates, curves = [], [], [], [], [], []
    shas = set()
    for fold in ["final"] if final else cfg["folds"]:
        _train, val = split(records, fold)
        for seed in cfg["seeds"]:
            root = output / f"fold-{fold}_seed-{seed}"
            keys = {"fold": fold, "seed": seed}
            meta = read(root / "run.json")
            shas.add(meta["sha"])
            assert meta["conditions"] == names and meta["config"] == cfg
            times.append(dict(**keys, stage="wall", **read(root / "done.json")))
            for f in root.glob("*.json"):
                if f.name.endswith((".time.json", ".sample.json", ".select.json")):
                    times.append(dict(**keys, stage=f.stem, **read(f)))
                if f.name.endswith(".curve.json"):
                    curves.extend(dict(**keys, model=f.stem, **row) for row in read(f))
            for name in names:
                rows = read(root / f"{name}.pred.json")
                assert [(r["path"], r["label"]) for r in rows] == [
                    (r["path"], r["label"]) for r in val
                ]
                preds.extend(dict(**keys, condition=name, **r) for r in rows)
                folds.append(dict(**keys, condition=name, **scores(rows)))
            for kind in KINDS:
                stats = read(root / f"{kind}.metrics.json")
                expected = {
                    (v, c) for v in names if v.startswith(kind + "_") for c in (0, 1)
                }
                assert (
                    len(stats) == len(expected)
                    and {(r["condition"], r["label"]) for r in stats} == expected
                )
                metrics.extend(dict(**keys, **r) for r in stats)
                for c in range(2):
                    bank = read(root / f"{kind}-{c}.json")
                    ranks = {
                        m: {v: i + 1 for i, v in enumerate(bank[m])}
                        for m in ["raw", "filtered"]
                    }
                    for i in range(bank["size"]):
                        candidates.append(
                            dict(
                                **keys,
                                generator=kind,
                                label=c,
                                id=i,
                                nearest=bank["nearest"][i],
                                quality=bank["quality"][i],
                                threshold=bank["threshold"],
                                raw_rank=ranks["raw"][i],
                                filtered_rank=ranks["filtered"].get(i),
                            )
                        )
                    if seed == cfg["seeds"][0] and fold == (
                        "final" if final else cfg["folds"][0]
                    ):
                        images = load(root / f"{kind}-{c}.pt")["images"]
                        save_image(
                            images[bank["raw"][:8] + bank["filtered"][:8]].float()
                            / 255,
                            out / f"{kind}-{c}.png",
                            nrow=8,
                        )
    if len(shas) != 1:
        raise ValueError("Mixed Git revisions")
    summary = []
    per_seed = []
    for n in cfg["seeds"]:
        group = {
            name: scores(
                [r for r in preds if r["seed"] == n and r["condition"] == name]
            )
            for name in names
        }
        for name, row in group.items():
            raw = name.replace("_filtered_", "_raw_")
            row["vs_standard_pp"] = 100 * (
                row["accuracy"] - group["standard"]["accuracy"]
            )
            if raw != name and raw in group:
                row["vs_raw_pp"] = 100 * (row["accuracy"] - group[raw]["accuracy"])
            per_seed.append(dict(seed=n, condition=name, **row))
    for name in names:
        rows = [r for r in per_seed if r["condition"] == name]
        entry = {"condition": name}
        for key in ("accuracy", "macro_f1", "vs_standard_pp", "vs_raw_pp"):
            if key not in rows[0]:
                continue
            vals = [r[key] for r in rows]
            entry[key] = statistics.mean(vals)
            if len(vals) > 1:
                entry[key + "_sd"] = statistics.stdev(vals)
        summary.append(entry)
    for name, rows in {
        "summary": summary,
        "per_seed": per_seed,
        "per_fold": folds,
        "predictions": preds,
        "image_metrics": metrics,
        "candidates": candidates,
        "timings": times,
        "training": curves,
    }.items():
        table(out / f"{name}.csv", rows)
    if not final:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
        lookup = {r["condition"]: r["accuracy"] for r in summary}
        for kind, ax in zip(KINDS, axes):
            for mode in ("raw", "filtered"):
                ax.plot(
                    RATIOS,
                    [lookup[f"{kind}_{mode}_{r}"] for r in RATIOS],
                    "o-",
                    label=mode,
                )
            ax.axhline(lookup["standard"], ls="--", color="gray", label="standard")
            ax.set(
                title=kind.upper(),
                xticks=RATIOS,
                xlabel="Synthetic / real (%)",
                ylim=(0, 1),
            )
        axes[0].set_ylabel("Held-out accuracy")
        axes[-1].legend()
        fig.suptitle(
            "Pilot only — shortened training"
            if profile == "pilot"
            else "Mean out-of-fold accuracy across seeds"
        )
        fig.tight_layout()
        fig.savefig(out / "ratios.png", dpi=150)
        plt.close(fig)
        if profile == "full":
            save(out / "choices.json", choose(summary))
    print("Audited", len(folds), "classifier runs. Results:", out, flush=True)
    return summary
