"""Modal entry points for the full experiment and paired generator ablations."""

import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("cowhorse-augmentation")
volume = modal.Volume.from_name("cowhorse-experiments", create_if_missing=True)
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
    .run_commands(
        """python -c "import torchvision; torchvision.models.vgg16(weights='DEFAULT')" """
    )
    .env({"COWHORSE_SHA": sha, "PYTHONPATH": "/project"})
    .add_local_dir(base / "Newdata", "/project/Newdata")
    .add_local_dir(base / "configs", "/project/configs")
    .add_local_dir(base / "cowhorse", "/project/cowhorse", ignore=["**/__pycache__/**"])
)
output = Path("/runs") / sha


@app.function(
    image=image,
    gpu=["L4", "A10G"],
    volumes={"/runs": volume},
    timeout=2000,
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
    print("Submitting first job, L4 preferred with A10 fallback", jobs[0], flush=True)
    duration = train.remote(*jobs[0])
    total = len(jobs) + len(cfg["seeds"])
    # Use the higher rate because later calls may land on either accelerator.
    estimate = duration * total * (0.99 + 1.5 * 0.0473 + 8 * 0.008) / 3600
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


def run_ablation(job, n):
    from cowhorse.ablation import SOURCE, run

    volume.reload()
    try:
        return run(
            output / "ablations" / f"{job}-{n}",
            Path("/runs") / SOURCE / f"fold-0_seed-{n}",
            job,
            n,
        )
    finally:
        volume.commit()


resources = {
    "image": image,
    "gpu": ["L4", "A10G"],
    "volumes": {"/runs": volume},
    "cpu": (1, 1.5),
    "memory": (4096, 8192),
    "scaledown_window": 5,
    "retries": 0,
}


@app.function(**resources, timeout=1200, max_containers=6)
def diffusion_job(job: str, n: int):
    return run_ablation(job, n)


@app.function(**resources, timeout=450, max_containers=12)
def short_job(job: str, n: int):
    return run_ablation(job, n)


@app.function(image=image, timeout=7200, retries=0, nonpreemptible=True)
def ablation_group():
    from cowhorse.ablation import JOBS, SEEDS

    calls = [
        (diffusion_job if job in ("attention", "long_diffusion") else short_job).spawn(
            job, n
        )
        for job in JOBS
        for n in SEEDS
    ]
    results = []
    failures = []
    for call in calls:
        try:
            results.append(call.get())
        except Exception as exc:  # noqa: BLE001 - collect every remote failure before exiting
            failures.append(str(exc))
    print("Completed jobs", len(results), flush=True)
    if failures:
        raise RuntimeError(failures)
    return results


@app.local_entrypoint()
def ablations(approved: bool = False):
    if (
        not approved
        or subprocess.check_output(["git", "status", "--porcelain"], cwd=base).strip()
    ):
        raise ValueError("Run from a clean checkout after approving the compute budget")
    print("Results:", output / "ablations")
    ablation_group.remote()
