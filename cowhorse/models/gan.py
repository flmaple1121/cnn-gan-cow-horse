from torch import nn
from torch.nn.utils.parametrizations import spectral_norm


def generator():
    layers = [nn.Linear(100, 128 * 4 * 4), nn.Unflatten(1, (128, 4, 4))]
    a = 128
    for b in (128, 96, 64, 32, 16):
        layers.extend(
            [
                nn.Upsample(scale_factor=2),
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(),
            ]
        )
        a = b
    return nn.Sequential(*layers, nn.Conv2d(a, 3, 3, padding=1), nn.Tanh())


def discriminator():
    layers = []
    a = 3
    for b in (16, 32, 64, 96, 128):
        layers.extend([spectral_norm(nn.Conv2d(a, b, 4, 2, 1)), nn.LeakyReLU(0.2)])
        a = b
    return nn.Sequential(*layers, spectral_norm(nn.Conv2d(a, 1, 4)), nn.Flatten())
