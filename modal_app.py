"""Full experiment only. Launch after reviewing pilot timings and approving costs."""

import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("cowhorse-augmentation")
volume = modal.Volume.from_name("cowhorse-experiments", create_if_missing=True)
gpu = os.environ.get("COWHORSE_GPU", "L4")
if gpu != "L4":
    raise ValueError("The resource budget is for L4 only")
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
    .env({"TORCH_HOME": "/opt/weights", "OMP_NUM_THREADS": "2"})
    .run_commands(
        'python -c "import torch, torchvision, lpips; '
        "torch.hub.load('facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8', 'dinov2_vits14', trust_repo=True, skip_validation=True); "
        "torchvision.models.inception_v3(weights='DEFAULT'); lpips.LPIPS(net='alex')\""
    )
    .env({"COWHORSE_SHA": sha, "PYTHONPATH": "/project"})
    .add_local_dir(base / "Newdata", "/project/Newdata")
    .add_local_dir(base / "configs", "/project/configs")
    .add_local_dir(base / "cowhorse", "/project/cowhorse", ignore=["**/__pycache__/**"])
)
output = Path("/runs") / sha


@app.function(
    image=image,
    gpu=gpu,
    volumes={"/runs": volume},
    timeout=2500,
    max_containers=2,
    cpu=(1, 1.5),
    memory=(4096, 8192),
    scaledown_window=5,
    retries=0,
)
def train(fold: int | str, n: int, choices: dict):
    start = time.monotonic()
    from cowhorse.run import run_job

    volume.reload()
    try:
        run_job(output, "full", fold, n, choices)
    finally:
        volume.commit()
    return time.monotonic() - start


@app.function(image=image, volumes={"/runs": volume}, timeout=1800)
def report(final: bool):
    from cowhorse.report import summarize
    from cowhorse.runtime import read

    volume.reload()
    summarize(output, "full", final)
    volume.commit()
    return read(output / "summary/choices.json")


@app.function(image=image, timeout=64800, retries=0, nonpreemptible=True)
def experiment():
    """Keep the job graph on Modal even if the submitting PC disconnects."""
    import yaml

    cfg = yaml.safe_load(Path("/project/configs/full.yaml").read_text())
    jobs = [(f, n, {}) for f in cfg["folds"] for n in cfg["seeds"]]
    print("Submitting first L4 job", jobs[0], flush=True)
    duration = train.remote(*jobs[0])
    total = len(jobs) + len(cfg["seeds"])
    estimate = duration * total * (0.74 + 1.5 * 0.0473 + 8 * 0.008) / 3600
    print(
        f"First job {duration:.1f}s. Projected compute cost USD {estimate:.2f}",
        flush=True,
    )
    if estimate > 10.75:
        raise RuntimeError("Projected compute cost exceeds USD 10.75 before overhead")
    list(train.starmap(jobs[1:]))
    choices = report.remote(False)
    print("Locked conditions", choices)
    list(train.starmap([("final", n, choices) for n in cfg["seeds"]]))
    report.remote(True)
    print("Download with modal volume get cowhorse-experiments", sha)


@app.local_entrypoint()
def main(approved: bool = False):
    if not approved:
        raise ValueError("Review the cost estimate before passing --approved")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=base).strip():
        raise ValueError("Run from a clean, committed checkout")
    experiment.remote()
