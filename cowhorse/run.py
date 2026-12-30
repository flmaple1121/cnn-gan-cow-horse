"""One fold and seed per job. Only the coordinator writes the run manifest."""

import argparse
import os
import platform
import subprocess
import time
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from multiprocessing import get_context
from pathlib import Path

import torch
import torchvision
import yaml

from .data import ROOT, folds, manifest, split, tensors
from .metrics import evaluate, networks
from .runtime import read, save
from .selection import embed, encoder, pool
from .train_classifier import KINDS, classify, conditions
from .train_generators import fit


def revision():
    return (
        os.environ.get("COWHORSE_SHA")
        or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    )


def config(name):
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())


def init_worker(index, root, cfg, fold, n):
    global state
    torch.set_num_threads(2)
    device = torch.device("cuda", index)
    torch.cuda.set_device(device)
    train, val = split(manifest(), fold)
    state = {
        "root": root,
        "cfg": cfg,
        "n": n,
        "device": device,
        "train": tensors(train, device),
        "val": tensors(val, device),
        "rows": val,
    }


def task(action, name, names):
    s = state
    root, cfg, n, device = [s[k] for k in ("root", "cfg", "n", "device")]
    train = s["train"]
    x, y = train
    print(device, action, name, flush=True)
    if action == "generate":
        if all((root / f"{name}-{c}.json").exists() for c in range(2)):
            return
        if "dino" not in s:
            s["dino"] = encoder(device)
        model = None
        for c in range(2):
            if (root / f"{name}-{c}.json").exists():
                continue
            base = n * 1000 + 100 * KINDS.index(name) + c
            if name == "gan" or model is None:
                model = fit(
                    f"gan{c}" if name == "gan" else name,
                    x,
                    y,
                    root,
                    cfg,
                    base if name == "gan" else base - c,
                )
            pool(model, name, c, x[y == c], s["dino"], root, cfg, base + 50)
    elif action == "classify":
        classify(root, name, train, s["val"], s["rows"], cfg, n)
    elif action == "metrics":
        if (root / f"{name}.metrics.json").exists():
            return
        if "nets" not in s:
            s["nets"] = networks(device)
        evaluate(
            root,
            name,
            [v for v in names if v.startswith(name + "_")],
            train,
            s["val"],
            s["nets"],
        )


def schedule(workers, names):
    # First two assignments place diffusion on T4 0 and GAN on T4 1.
    pending = [("generate", k) for k in ("diffusion", "gan", "vae")]
    pending += [("classify", name) for name in names] + [("metrics", k) for k in KINDS]
    done = set()
    active = {}

    def ready(action, name, i):
        if action == "generate":
            return len(workers) == 1 or i == int(name != "diffusion")
        kind = name.split("_")[0]
        if kind in KINDS and ("generate", kind) not in done:
            return False
        return action != "metrics" or ("classify", "real") in done

    while pending or active:
        for i, w in enumerate(workers):
            if i in (v[0] for v in active.values()):
                continue
            job = next((p for p in pending if ready(*p, i)), None)
            if job:
                pending.remove(job)
                active[w.submit(task, *job, names)] = (i, job)
        if not active:
            raise RuntimeError("No runnable job")
        for f in wait(active, return_when=FIRST_COMPLETED).done:
            f.result()
            done.add(active.pop(f)[1])


def run_job(output, profile, fold, n, choices=None):
    cfg = config(profile)
    gpu_count = 2 if profile == "pilot" else 1
    if torch.cuda.device_count() < gpu_count:
        raise RuntimeError(f"{profile} needs {gpu_count} visible CUDA GPUs")
    assert n in cfg["seeds"] and (
        fold in cfg["folds"] or (fold == "final" and profile == "full" and choices)
    )
    names = (
        conditions()
        if fold != "final"
        else ["real", "standard", *[choices[k] for k in KINDS]]
    )
    root = Path(output) / f"fold-{fold}_seed-{n}"
    root.mkdir(exist_ok=True, parents=True)
    rows = manifest()
    meta = {
        "config": cfg,
        "profile": profile,
        "seed": n,
        "fold": fold,
        "sha": revision(),
        "conditions": names,
        "angles": folds(rows),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda": torch.version.cuda,
        "gpus": [torch.cuda.get_device_name(i) for i in range(gpu_count)],
    }
    if (root / "run.json").exists() and read(root / "run.json") != meta:
        raise ValueError("Run metadata changed. Select a fresh output directory.")
    save(root / "run.json", meta)
    if (root / "done.json").exists():
        return
    print(meta, flush=True)
    if gpu_count == 2:
        # Populate the shared weight cache before either CUDA process imports Hub.
        print("Checking DINOv2, Inception and LPIPS weights", flush=True)
        networks(torch.device("cpu"))
        with torch.no_grad():
            net = encoder(torch.device("cuda:0"))
            x, y = tensors(split(rows, fold)[0], torch.device("cuda:0"))
            for c in range(2):
                save(root / f"real-{c}.pt", embed(net, x[y == c]).cpu())
            del net, x, y
            torch.cuda.empty_cache()
    monitor = None
    start = time.monotonic()
    with (root / "gpu.csv").open("a") as log:
        try:
            monitor = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total",
                    "--format=csv,nounits",
                    "-l",
                    "2",
                ],
                stdout=log,
            )
            # A single GPU needs no child interpreter inside the Modal container.
            executor = ThreadPoolExecutor if gpu_count == 1 else ProcessPoolExecutor
            workers = [
                executor(
                    1,
                    **({"mp_context": get_context("spawn")} if gpu_count > 1 else {}),
                    initializer=init_worker,
                    initargs=(i, root, cfg, fold, n),
                )
                for i in range(gpu_count)
            ]
            try:
                schedule(workers, names)
            finally:
                for w in workers:
                    w.shutdown(cancel_futures=True)
        finally:
            if monitor is not None:
                monitor.terminate()
                monitor.wait()
    save(root / "done.json", {"seconds": time.monotonic() - start})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = config(args.profile)
    for fold in cfg["folds"]:
        for n in cfg["seeds"]:
            run_job(args.output, args.profile, fold, n)
    from .report import summarize

    summarize(args.output, args.profile)


if __name__ == "__main__":
    main()
