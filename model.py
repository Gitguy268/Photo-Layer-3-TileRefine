"""Photo separation with a learned straight-alpha estimator for flat backdrops."""

import torch
from torch import nn
from torch.nn import functional as F

from base_model import LayerModel as PhotoModel


class GraphicMatte(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(11, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(24, 1, 1),
        )

    @staticmethod
    def backdrop(image):
        # Sample the original perimeter. The median tolerates isolated border artwork.
        border = torch.cat(
            (image[:, :, 0], image[:, :, -1], image[:, :, :, 0], image[:, :, :, -1]), dim=2
        )
        color = border.median(dim=2).values[:, :, None, None]
        delta = (image - color).abs().amax(dim=1, keepdim=True)
        border_delta = (border - color.squeeze(-1)).abs().amax(dim=1)
        inliers = (border_delta < 0.025).float().mean(dim=1)[:, None, None, None]
        area = (delta < 0.025).float().mean(dim=(2, 3), keepdim=True)
        gate = ((inliers - 0.82) / 0.16).clamp(0, 1) * ((area - 0.25) / 0.30).clamp(0, 1)
        return color, delta, gate

    def estimate(self, image, plate, delta):
        # A channel can move by at most alpha times its distance to black or white.
        change = image - plate
        bound = (
            torch.maximum(change / (1 - plate).clamp_min(0.001), -change / plate.clamp_min(0.001))
            .amax(1, keepdim=True)
            .clamp(0, 1)
        )
        peak = F.max_pool2d(delta, 7, 1, 3)
        features = torch.cat((image, plate.expand_as(image), change, bound, peak), 1)
        extra = self.net(features).sigmoid()
        support = (delta / 0.045).clamp(max=1)
        alpha = bound + (1 - bound) * extra * support
        color = (plate + change / alpha.clamp_min(1e-5)).clamp(0, 1)
        return alpha, color

    def forward(self, image):
        plate, delta, gate = self.backdrop(image)
        alpha, color = self.estimate(image, plate, delta)
        return alpha, color, plate.expand_as(image), gate


class LayerModel(PhotoModel):
    def __init__(self):
        super().__init__()
        self.graphics = GraphicMatte()

    def forward(self, image):
        logits, foreground, background = super().forward(image)
        alpha, color, plate, gate = self.graphics(image)
        photo_alpha = logits.sigmoid()
        mixed = photo_alpha.lerp(alpha, gate)
        premultiplied = (photo_alpha * foreground).lerp(alpha * color, gate)
        rgb = premultiplied / mixed.clamp_min(1e-8)
        return (
            torch.where(gate == 0, logits, torch.logit(mixed.clamp(1e-6, 1 - 1e-6))),
            torch.where(gate == 0, foreground, rgb.clamp(0, 1)),
            background.lerp(plate, gate),
        )
