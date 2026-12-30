"""Exercise the audit and output formats with a synthetic prediction fixture."""

import torch

from cowhorse.data import manifest, split
from cowhorse.report import summarize
from cowhorse.run import config
from cowhorse.runtime import save
from cowhorse.train_classifier import KINDS, conditions


def test_pilot_report(tmp_path):
    root = tmp_path / "fold-0_seed-11"
    root.mkdir()
    names = conditions()
    save(
        root / "run.json",
        {"config": config("pilot"), "sha": "test", "conditions": names},
    )
    save(root / "done.json", {"seconds": 1})
    save(root / "real.weights.curve.json", [{"step": 1, "loss": 0.1}])
    rows = [dict(**r, pred=r["label"]) for r in split(manifest(), 0)[1]]
    for name in names:
        save(root / f"{name}.pred.json", rows)
    for k in KINDS:
        save(
            root / f"{k}.metrics.json",
            [
                {"condition": v, "label": c}
                for v in names
                if v.startswith(k + "_")
                for c in range(2)
            ],
        )
        for c in range(2):
            save(
                root / f"{k}-{c}.pt",
                {"images": torch.zeros(8, 3, 8, 8, dtype=torch.uint8)},
            )
            save(
                root / f"{k}-{c}.json",
                {
                    "size": 8,
                    "filtered": list(range(8)),
                    "raw": list(range(8)),
                    "nearest": [0.1] * 8,
                    "quality": [0.1] * 8,
                    "threshold": 0.01,
                },
            )
    result = summarize(tmp_path, "pilot")
    assert len(result) == 26 and all(r["accuracy"] == 1 for r in result)
    assert (tmp_path / "summary/ratios.png").is_file()
    assert not (tmp_path / "summary/choices.json").exists()
