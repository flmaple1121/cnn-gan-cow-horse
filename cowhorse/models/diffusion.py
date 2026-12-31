import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.inp = nn.Sequential(
            nn.GroupNorm(8, a), nn.SiLU(), nn.Conv2d(a, b, 3, padding=1)
        )
        self.cond = nn.Linear(128, b)
        self.out = nn.Sequential(
            nn.GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1)
        )
        self.short = nn.Identity() if a == b else nn.Conv2d(a, b, 1)

    def forward(self, x, c):
        return self.short(x) + self.out(self.inp(x) + self.cond(c)[:, :, None, None])


class SpatialAttention(nn.Module):
    """Self-attention at 16x16, where each token can see the full image."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.attn = nn.MultiheadAttention(128, 4, batch_first=True)

    def forward(self, x):
        tokens = self.norm(x.flatten(2).transpose(1, 2))
        update, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        return x + update.transpose(1, 2).reshape_as(x)


class UNet(nn.Module):
    def __init__(self, guided=False):
        super().__init__()
        t = torch.arange(1001, dtype=torch.float64) / 1000
        alpha = (((t + 0.008) / 1.008) * (math.pi / 2)).cos().square()
        beta = (1 - alpha[1:] / alpha[:-1]).clamp(max=0.999)
        self.register_buffer(
            "alpha", torch.cat([torch.ones(1), (1 - beta).cumprod(0)]).float()
        )
        self.register_buffer(
            "freq", torch.exp(-math.log(10000) * torch.arange(64) / 64)
        )
        self.time = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
        self.label = nn.Embedding(3 if guided else 2, 128)
        self.guided = guided
        self.middle = SpatialAttention() if guided else nn.Identity()
        self.stem = nn.Conv2d(3, 32, 3, padding=1)
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        a = 32
        for b in (32, 64, 128, 128):
            self.down.append(nn.ModuleList([Residual(a, b), Residual(b, b)]))
            a = b
        for b in (128, 64, 32):
            self.up.append(nn.ModuleList([Residual(a + b, b), Residual(b, b)]))
            a = b
        self.out = nn.Sequential(
            nn.GroupNorm(8, a), nn.SiLU(), nn.Conv2d(a, 3, 3, padding=1)
        )

    def forward(self, x, t, y):
        angle = t[:, None] * self.freq
        c = self.time(torch.cat([angle.sin(), angle.cos()], 1)) + self.label(y)
        skips = []
        h = self.stem(x)
        for i, (first, second) in enumerate(self.down):
            if i:
                skips.append(h)
                h = F.avg_pool2d(h, 2)
            h = second(first(h, c), c)
        h = self.middle(h)
        for first, second in self.up:
            h = torch.cat([F.interpolate(h, scale_factor=2), skips.pop()], 1)
            h = second(first(h, c), c)
        return self.out(h)

    def loss(self, x, y):
        t = torch.randint(1, 1001, (len(x),), device=x.device)
        a = self.alpha[t, None, None, None]
        noise = torch.randn_like(x)
        if self.guided:
            y = y.masked_fill(torch.rand(len(y), device=y.device) < 0.1, 2)
        return F.mse_loss(self(a.sqrt() * x + (1 - a).sqrt() * noise, t, y), noise)

    @torch.no_grad()
    def sample(self, y, steps, *, guidance=1.0, initial=None):
        if guidance != 1 and not self.guided:
            raise ValueError("Guidance requires null-label training")
        x = (
            torch.randn(len(y), 3, 128, 128, device=y.device)
            if initial is None
            else initial
        )
        grid = torch.linspace(1000, 0, steps + 1).round().long().tolist()
        for i, j in itertools.pairwise(grid):
            a, b = self.alpha[i], self.alpha[j]
            eps = self(x, torch.full_like(y, i), y).float()
            if guidance != 1:
                null = self(x, torch.full_like(y, i), torch.full_like(y, 2)).float()
                eps = null + guidance * (eps - null)
            clean = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
            x = b.sqrt() * clean + (1 - b).sqrt() * eps
        return x
