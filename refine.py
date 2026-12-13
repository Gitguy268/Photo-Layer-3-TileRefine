"""Coarse photo pass and boundary patch features in RGB float32."""

import torch
from torch import nn
from torch.nn import functional as F

from model import LayerModel


class TileRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(16, 16, 3, padding=1)
        self.down1 = nn.Conv2d(16, 24, 3, 2, 1)
        self.down2 = nn.Conv2d(24, 48, 3, 2, 1)
        self.down3 = nn.Conv2d(48, 80, 3, 2, 1)
        self.context = nn.Conv2d(80, 80, 3, padding=1)
        self.up2 = nn.Conv2d(128, 48, 3, padding=1)
        self.up1 = nn.Conv2d(72, 24, 3, padding=1)
        self.up0 = nn.Conv2d(40, 16, 3, padding=1)
        self.head = nn.Conv2d(16, 5, 1)

    def forward(self, x):
        def join(y, skip):
            return torch.cat([F.interpolate(y, scale_factor=2), skip], 1)

        a = F.silu(self.stem(x))
        b = F.silu(self.down1(a))
        c = F.silu(self.down2(b))
        d = F.silu(self.context(F.silu(self.down3(c))))
        y = F.silu(self.up2(join(d, c)))
        y = F.silu(self.up1(join(y, b)))
        out = self.head(F.silu(self.up0(join(y, a))))
        logits = out[:, :1] + 4 * x[:, :1]
        fill = torch.lerp(x[:, 4:7], x[:, 7:10], out[:, 1:2].sigmoid())
        return logits, (fill + 0.2 * out[:, 2:].tanh()).clamp(0, 1)


class TileModel(LayerModel):
    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        self.tile = TileRefiner()

    @torch.no_grad()
    def coarse(self, rgb):
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None]
        z, _, bg = self(x)
        return z.sigmoid()[0, 0].numpy(), bg[0].permute(1, 2, 0).numpy()

    @torch.no_grad()
    def patch(self, x):
        z, fill = self.tile(torch.from_numpy(x).permute(2, 0, 1)[None])
        return z.sigmoid()[0, 0].numpy(), fill[0].permute(1, 2, 0).numpy()

    @torch.no_grad()
    def graphic(self, rgb, plate):
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None]
        bg = torch.from_numpy(plate).view(1, 3, 1, 1)
        alpha, _ = self.graphics.estimate(x, bg, (x - bg).abs().amax(1, keepdim=True))
        return alpha[0, 0].numpy()
