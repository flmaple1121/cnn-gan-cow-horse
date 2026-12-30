import json
import time

import torch


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    else:
        torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def read(path):
    return json.loads(path.read_text())


def seed(n, device):
    torch.random.default_generator.manual_seed(n)
    if device.type == "cuda":
        torch.cuda.manual_seed(n)


class Timer:
    def __init__(self, path, device):
        self.path, self.device = path, device

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.start = self.sync()
        self.warm = None
        return self

    def mark(self, step):
        self.warm = self.sync(), step

    def __exit__(self, typ, *args):
        if typ:
            return
        end = self.sync()
        info = {"seconds": end - self.start, "device": str(self.device)}
        if self.device.type == "cuda":
            info["peak_MiB"] = torch.cuda.max_memory_allocated(self.device) / 2**20
        if self.warm:
            t, k = self.warm
            info["warm_step_seconds"] = (end - t) / (self.steps - k)
            info["warm_images_per_second"] = self.batch / info["warm_step_seconds"]
        print(self.path.parent.name, self.path.stem, info, flush=True)
        save(self.path, info)


class Fit:
    """Checkpoint all state between update pairs, including CUDA randomness."""

    def __init__(self, path, models, opts, device, cfg):
        self.path, self.device, self.cfg = path, device, cfg
        self.amp = cfg["amp"] and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.items = dict(**models, **opts, scaler=self.scaler)
        self.start = 0
        self.history = []
        if path.exists():
            state = load(path)
            for k, v in self.items.items():
                v.load_state_dict(state[k])
            self.start, self.history = state["step"], state["history"]
            torch.set_rng_state(state["rng"])
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(state["gpu"], device)

    def autocast(self):
        return torch.autocast(self.device.type, enabled=self.amp)

    def update(self, loss, opt):
        opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(opt)

    def run(self, total, batch, step, keep_final=True):
        if self.start >= total:
            return
        with Timer(self.path.with_suffix(".time.json"), self.device) as timer:
            timer.steps, timer.batch = total, batch
            for i in range(self.start + 1, total + 1):
                losses = step(i)
                self.scaler.update()
                if i == self.start + 5 and total > i:
                    timer.mark(i)
                if i == 1 or i % 25 == 0 or i == total:
                    row = dict(
                        step=i, **{k: float(v.detach()) for k, v in losses.items()}
                    )
                    print(self.path.stem, row, flush=True)
                    self.history.append(row)
                    save(self.path.with_suffix(".curve.json"), self.history)
                if (i < total and i % self.cfg["checkpoint"] == 0) or (
                    i == total and keep_final
                ):
                    state = {k: v.state_dict() for k, v in self.items.items()}
                    state.update(
                        step=i, history=self.history, rng=torch.get_rng_state()
                    )
                    if self.device.type == "cuda":
                        state["gpu"] = torch.cuda.get_rng_state(self.device)
                    save(self.path, state)
