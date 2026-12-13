# Adapted from Photo-Layer-2. The model loads directly from a full checkpoint.
"""One shared subject-extraction and background-completion network."""

import torch
from torch import nn
from torch.nn import functional as F


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class PatchBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(384, eps=1e-6)
        self.norm2 = nn.LayerNorm(384, eps=1e-6)
        self.qkv = nn.Linear(384, 1152)
        self.proj = nn.Linear(384, 384)
        self.fc1 = nn.Linear(384, 1536)
        self.fc2 = nn.Linear(1536, 384)
        self.scale1 = nn.Parameter(torch.ones(384))
        self.scale2 = nn.Parameter(torch.ones(384))

    def forward(self, tokens):
        batch, length, width = tokens.shape
        q, k, v = (
            self.qkv(self.norm1(tokens)).reshape(batch, length, 3, 6, 64).permute(2, 0, 3, 1, 4)
        )
        attended = (
            F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, length, width)
        )
        tokens = tokens + self.scale1 * self.proj(attended)
        return tokens + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(tokens))))


class PatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, 384, 14, stride=14)
        self.cls = nn.Parameter(torch.zeros(1, 1, 384))
        self.positions = nn.Parameter(torch.zeros(1, 1370, 384))
        self.blocks = nn.Sequential(*(PatchBlock() for _ in range(4)))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, image):
        h, w = image.shape[-2:]
        grid = (max(2, round(h / 14)), max(2, round(w / 14)))
        image = resize(image, (14 * grid[0], 14 * grid[1]))
        features = self.patch((image - self.mean) / self.std)
        pos = self.positions[:, 1:].transpose(1, 2).reshape(1, 384, 37, 37)
        features = features + F.interpolate(pos, grid, mode="bicubic", align_corners=False)
        patches = features.flatten(2).transpose(1, 2)
        cls = (self.cls + self.positions[:, :1]).expand(len(image), -1, -1)
        features = self.blocks(torch.cat([cls, patches], dim=1))[:, 1:]
        return F.layer_norm(features, (384,)).transpose(1, 2).reshape(len(image), 384, *grid)


def conv(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1), nn.GroupNorm(4, outputs), nn.SiLU()
    )


def fill_from_context(image, alpha):
    # Propagate visible colors inward. Coarser levels supply larger holes.
    weight = (1 - alpha).pow(6)
    colors = image * weight
    pyramid = [(colors, weight)]
    while min(weight.shape[-2:]) > 1:
        colors = F.avg_pool2d(colors, 2, ceil_mode=True)
        weight = F.avg_pool2d(weight, 2, ceil_mode=True)
        pyramid.append((colors, weight))
    fill = torch.where(weight > 1e-6, colors / weight.clamp_min(1e-6), 0.5)
    for colors, weight in reversed(pyramid[:-1]):
        mix = (weight * 2).clamp(max=1)
        fill = mix * (colors / weight.clamp_min(1e-6)) + (1 - mix) * resize(fill, weight.shape[-2:])
    return fill


class MatteRefiner(nn.Module):
    """Learn a residual matte from border color, spatial position and the main decoder."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(11, 16), conv(16, 16), nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, image, logits):
        b, _, h, w = image.shape
        small = resize(image, (24, 24))
        border = torch.cat(
            [small[:, :, 0, :], small[:, :, -1, :], small[:, :, :, 0], small[:, :, :, -1]], 2
        )
        median = border.median(2).values[:, :, None, None]
        distance = (image - median).square().mean(1, keepdim=True).clamp_min(1e-8).sqrt()
        scatter = (border - median.flatten(2)).abs().mean((1, 2))[:, None, None, None]
        novelty = (distance / (scatter + 0.06)).clamp(max=5)
        x = torch.linspace(-1, 1, w, device=image.device)[None, None, None, :].expand(b, 1, h, w)
        y = torch.linspace(-1, 1, h, device=image.device)[None, None, :, None].expand(b, 1, h, w)
        inputs = torch.cat(
            [
                image,
                (image - median).abs(),
                novelty,
                x.square(),
                y.square(),
                logits.sigmoid(),
                scatter.expand_as(logits),
            ],
            1,
        )
        return logits + self.net(inputs)


class LayerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = PatchEncoder()
        self.semantic = nn.Sequential(nn.Conv2d(384, 48, 1), nn.GroupNorm(4, 48), nn.SiLU())
        self.detail = conv(3, 16, 2)
        self.mid = conv(16, 24, 2)
        self.low = nn.Sequential(conv(24, 32, 2), conv(32, 32))
        self.merge = nn.Sequential(conv(80, 48), conv(48, 48))
        self.up = conv(72, 32)
        self.refine = conv(48, 24)
        self.output = nn.Sequential(conv(27, 16), nn.Conv2d(16, 7, 1))

        self.matte_refiner = MatteRefiner()

    def forward(self, image):
        detail = self.detail(image)
        mid = self.mid(detail)
        low = self.low(mid)
        semantic = self.semantic(self.encoder(image))
        merged = self.merge(torch.cat([resize(semantic, low.shape[-2:]), low], 1))
        up = self.up(torch.cat([resize(merged, mid.shape[-2:]), mid], 1))
        features = self.refine(torch.cat([resize(up, detail.shape[-2:]), detail], 1))
        out = self.output(torch.cat([resize(features, image.shape[-2:]), image], 1))
        logits = self.matte_refiner(image, out[:, :1])
        alpha = logits.sigmoid()
        context = fill_from_context(image, alpha)
        background = image.lerp((context + 0.25 * out[:, 1:4].tanh()).clamp(0, 1), alpha)
        foreground = (image + (1 - alpha) * 0.5 * out[:, 4:].tanh()).clamp(0, 1)
        return logits, foreground, background
