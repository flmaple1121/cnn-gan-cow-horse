import torch
from torch import nn


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.label = nn.Embedding(2, 8)
        enc = []
        a = 11
        for b in (32, 64, 128, 256):
            enc.extend([nn.Conv2d(a, b, 4, 2, 1), nn.GroupNorm(8, b), nn.SiLU()])
            a = b
        self.enc = nn.Sequential(*enc, nn.Flatten(), nn.Linear(256 * 8 * 8, 128))
        dec = [nn.Linear(72, 256 * 8 * 8), nn.Unflatten(1, (256, 8, 8))]
        for b in (128, 64, 32, 16):
            dec.extend(
                [
                    nn.Upsample(scale_factor=2),
                    nn.Conv2d(a, b, 3, padding=1),
                    nn.GroupNorm(8, b),
                    nn.SiLU(),
                ]
            )
            a = b
        self.dec = nn.Sequential(*dec, nn.Conv2d(16, 3, 3, padding=1), nn.Tanh())

    def decode(self, z, y):
        return self.dec(torch.cat([z, self.label(y)], 1))

    def forward(self, x, y):
        c = self.label(y)[:, :, None, None].expand(-1, -1, 128, 128)
        mu, lv = self.enc(torch.cat([x, c], 1)).float().chunk(2, 1)
        lv = lv.clamp(-15, 10)
        z = mu + torch.randn_like(mu) * (lv * 0.5).exp()
        return self.decode(z, y), 0.5 * (mu.square() + lv.exp() - 1 - lv).mean()
