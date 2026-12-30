"""Full experiment only. Launch after reviewing pilot timings and approving costs."""

import os
import subprocess
from pathlib import Path

import modal

app = modal.App("cowhorse-augmentation")
volume = modal.Volume.from_name("cowhorse-experiments", create_if_missing=True)
gpu = os.environ.get("COWHORSE_GPU", "L4")
if gpu not in ("L4", "A10G"):
    raise ValueError("Select L4 or A10G")
base = Path(__file__).resolve().parent
sha = (
    os.environ.get("COWHORSE_SHA")
    if not modal.is_local()
    else subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=base, text=True
    ).strip()
)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgomp1")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "numpy==1.26.4",
        "pillow",
        "pyyaml",
        "matplotlib",
        "lpips==0.1.4",
        "scipy",
    )
    .env({"COWHORSE_SHA": sha, "PYTHONPATH": "/project", "TORCH_HOME": "/tmp/weights"})
    .add_local_dir(base / "Newdata", "/project/Newdata")
    .add_local_dir(base / "configs", "/project/configs")
    .add_local_dir(base / "cowhorse", "/project/cowhorse", ignore=["**/__pycache__/**"])
)
output = Path("/runs") / sha


@app.function(
    image=image, gpu=gpu, volumes={"/runs": volume}, timeout=21600, max_containers=2
)
def train(fold: int, n: int, choices: dict):
    from cowhorse.run import run_job

    volume.reload()
    try:
        run_job(output, "full", fold, n, choices)
    finally:
        volume.commit()


@app.function(image=image, volumes={"/runs": volume}, timeout=1800)
def report(final: bool):
    from cowhorse.report import summarize
    from cowhorse.runtime import read

    volume.reload()
    summarize(output, "full", final)
    volume.commit()
    return read(output / "summary/choices.json")


@app.local_entrypoint()
def main(approved: bool = False):
    if not approved:
        raise ValueError("Review the cost estimate before passing --approved")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=base).strip():
        raise ValueError("Run from a clean, committed checkout")
    from cowhorse.run import config

    cfg = config("full")
    list(train.starmap([(f, n, {}) for f in cfg["folds"] for n in cfg["seeds"]]))
    choices = report.remote(False)
    print("Locked conditions", choices)
    list(train.starmap([("final", n, choices) for n in cfg["seeds"]]))
    report.remote(True)
    print("Download with modal volume get cowhorse-experiments", sha)
