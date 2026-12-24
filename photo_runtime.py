"""Photo-Layer-2 MLX runtime extended for Photo-Layer-3-TileRefine."""

import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn


def resize(x, size, cubic=False):
    for axis, target in enumerate(size, 1):
        src = x.shape[axis]
        if src == target:
            continue
        coords = (mx.arange(target, dtype=mx.float32) + 0.5) * (src / target) - 0.5
        base = mx.floor(coords).astype(mx.int32)
        frac = coords - base
        result = 0
        for offset in (-1, 0, 1, 2) if cubic else (0, 1):
            dist = mx.abs(frac - offset)
            weight = (
                mx.where(
                    dist <= 1,
                    1.25 * dist**3 - 2.25 * dist**2 + 1,
                    -0.75 * dist**3 + 3.75 * dist**2 - 6 * dist + 3,
                )
                if cubic
                else 1 - dist
            )
            dims = [1] * x.ndim
            dims[axis] = target
            result = result + mx.take(
                x, mx.clip(base + offset, 0, src - 1), axis=axis
            ) * weight.reshape(dims)
        x = result
    return x


def canonical(k, x):
    if k in ("encoder.mean", "encoder.std"):
        return x.transpose(0, 2, 3, 1)
    if k.endswith("weight") and x.ndim == 4:
        return x.transpose(0, 2, 3, 1)
    return x


class PhotoLayers:
    def __init__(self, path):
        path = Path(path)
        if path.suffix == ".gguf":
            import gguf

            self.w = {
                t.name: canonical(t.name, mx.array(t.data.copy()))
                for t in gguf.GGUFReader(path).tensors
            }
        else:
            self.w = mx.load(str(path))

    def conv(self, x, key, stride=1, dilation=1, pad=None):
        w = self.w[key + ".weight"]
        if pad is None:
            pad = (w.shape[1] // 2) * dilation
        return (
            mx.conv2d(x, w, stride=stride, padding=pad, dilation=dilation) + self.w[key + ".bias"]
        )

    def block(self, x, key, stride=1):
        x = self.conv(x, key + ".0", stride)
        shape = x.shape
        y = x.reshape(*shape[:-1], 4, shape[-1] // 4)
        axes = (1, 2, 4)
        y = (y - mx.mean(y, axes, keepdims=True)) * mx.rsqrt(mx.var(y, axes, keepdims=True) + 1e-5)
        return nn.silu(y.reshape(shape) * self.w[key + ".1.weight"] + self.w[key + ".1.bias"])

    def encoder(self, x):
        w = self.w
        b, h, width, _ = x.shape
        grid = (max(2, round(h / 14)), max(2, round(width / 14)))
        x = (resize(x, tuple(14 * g for g in grid)) - w["encoder.mean"]) / w["encoder.std"]
        x = self.conv(x, "encoder.patch", 14, pad=0)
        positions = w["encoder.positions"]
        x = x + resize(positions[:, 1:].reshape(1, 37, 37, 384), grid, True)
        cls = mx.broadcast_to(w["encoder.cls"] + positions[:, :1], (b, 1, 384))
        tokens = mx.concatenate([cls, x.reshape(b, -1, 384)], axis=1)
        for i in range(4):
            prefix = f"encoder.blocks.{i}."

            def linear(a, name, prefix=prefix):
                return a @ w[prefix + name + ".weight"].T + w[prefix + name + ".bias"]

            def norm(a, name, prefix=prefix):
                return mx.fast.layer_norm(
                    a, w[prefix + name + ".weight"], w[prefix + name + ".bias"], 1e-6
                )

            q, k, v = (
                linear(norm(tokens, "norm1"), "qkv")
                .reshape(b, -1, 3, 6, 64)
                .transpose(2, 0, 3, 1, 4)
            )
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(64))
            tokens = tokens + w[prefix + "scale1"] * linear(
                attn.transpose(0, 2, 1, 3).reshape(b, -1, 384), "proj"
            )
            tokens = tokens + w[prefix + "scale2"] * linear(
                nn.gelu(linear(norm(tokens, "norm2"), "fc1")), "fc2"
            )
        return mx.fast.layer_norm(tokens[:, 1:], None, None, 1e-5).reshape(b, *grid, 384)

    @staticmethod
    def border(x):
        edges = mx.concatenate([x[:, 0], x[:, -1], x[:, :, 0], x[:, :, -1]], axis=1)
        median = mx.sort(edges, axis=1)[:, (edges.shape[1] - 1) // 2][:, None, None]
        return edges, median

    def matte(self, x, z):
        b, h, w, _ = x.shape
        border, med = self.border(resize(x, (24, 24)))
        delta = x - med
        distance = mx.sqrt(mx.maximum(mx.mean(delta**2, axis=-1, keepdims=True), 1e-8))
        scatter = mx.mean(mx.abs(border - med[:, 0]), axis=(1, 2)).reshape(b, 1, 1, 1)

        def spread(a):
            return mx.broadcast_to(a, z.shape)

        parts = [
            x,
            mx.abs(delta),
            mx.minimum(distance / (scatter + 0.06), 5),
            spread(mx.linspace(-1, 1, w).reshape(1, 1, w, 1) ** 2),
            spread(mx.linspace(-1, 1, h).reshape(1, h, 1, 1) ** 2),
            mx.sigmoid(z),
            spread(scatter),
        ]
        y = self.block(mx.concatenate(parts, axis=-1), "matte_refiner.net.0")
        return z + self.conv(self.block(y, "matte_refiner.net.1"), "matte_refiner.net.2")

    @staticmethod
    def fill(x, alpha):
        weight = (1 - alpha) ** 6
        colors = x * weight
        levels = []
        while min(weight.shape[1:3]) > 1:
            levels.append((colors, weight))

            def down(a):
                # Repeating the final edge implements count_include_pad=False for the partial window.
                if a.shape[1] % 2:
                    a = mx.concatenate([a, a[:, -1:]], axis=1)
                if a.shape[2] % 2:
                    a = mx.concatenate([a, a[:, :, -1:]], axis=2)
                return (
                    a[:, ::2, ::2] + a[:, 1::2, ::2] + a[:, ::2, 1::2] + a[:, 1::2, 1::2]
                ) * 0.25

            colors, weight = down(colors), down(weight)
        fill = mx.where(weight > 1e-6, colors / mx.maximum(weight, 1e-6), 0.5)
        for colors, weight in reversed(levels):
            mix = mx.minimum(2 * weight, 1)
            fill = mix * colors / mx.maximum(weight, 1e-6) + (1 - mix) * resize(
                fill, weight.shape[1:3]
            )
        return fill

    def __call__(self, x):
        def join(y, skip):
            return mx.concatenate([resize(y, skip.shape[1:3]), skip], axis=-1)

        detail = self.block(x, "detail", 2)
        mid = self.block(detail, "mid", 2)
        low = self.block(self.block(mid, "low.0", 2), "low.1")
        sem = self.block(self.encoder(x), "semantic")
        merge = self.block(self.block(join(sem, low), "merge.0"), "merge.1")
        up = self.block(join(merge, mid), "up")
        ref = self.block(join(up, detail), "refine")
        out = self.conv(self.block(join(ref, x), "output.0"), "output.1")
        logits = self.matte(x, out[..., :1])
        a = mx.sigmoid(logits)
        bg = x + a * (mx.clip(self.fill(x, a) + 0.25 * mx.tanh(out[..., 1:4]), 0, 1) - x)
        fg = mx.clip(x + (1 - a) * 0.5 * mx.tanh(out[..., 4:]), 0, 1)
        if "graphics.net.0.weight" not in self.w:
            return logits, fg, bg
        border, plate = self.border(x)
        change = x - plate
        delta = mx.max(mx.abs(change), axis=-1, keepdims=True)
        inliers = mx.mean(
            (mx.max(mx.abs(border - plate[:, 0]), axis=-1) < 0.025).astype(mx.float32), axis=1
        )[:, None, None, None]
        area = mx.mean((delta < 0.025).astype(mx.float32), axis=(1, 2), keepdims=True)
        gate = mx.clip((inliers - 0.82) / 0.16, 0, 1) * mx.clip((area - 0.25) / 0.30, 0, 1)
        alpha = self.estimate(x, plate, change, delta)
        col = mx.clip(plate + change / mx.maximum(alpha, 1e-5), 0, 1)
        mixed = a + (alpha - a) * gate
        rgb = (a * fg + (alpha * col - a * fg) * gate) / mx.maximum(mixed, 1e-8)
        m = mx.clip(mixed, 1e-6, 1 - 1e-6)
        return (
            mx.where(gate == 0, logits, mx.log(m / (1 - m))),
            mx.where(gate == 0, fg, mx.clip(rgb, 0, 1)),
            bg + (plate - bg) * gate,
        )

    def estimate(self, x, plate, change, delta):
        bound = mx.clip(
            mx.max(
                mx.maximum(
                    change / mx.maximum(1 - plate, 0.001), -change / mx.maximum(plate, 0.001)
                ),
                axis=-1,
                keepdims=True,
            ),
            0,
            1,
        )
        peak = nn.MaxPool2d(7, stride=1, padding=3)(delta)
        inp = mx.concatenate([x, mx.broadcast_to(plate, x.shape), change, bound, peak], axis=-1)
        y = nn.silu(self.conv(inp, "graphics.net.0"))
        extra = mx.sigmoid(
            self.conv(nn.silu(self.conv(y, "graphics.net.2", dilation=2)), "graphics.net.4")
        )
        alpha = bound + (1 - bound) * extra * mx.minimum(delta / 0.045, 1)
        return alpha

    def coarse(self, rgb):
        z, _, bg = self(mx.array(rgb)[None])
        return np.array(mx.sigmoid(z)[0, ..., 0]), np.array(bg[0])

    def graphic(self, rgb, plate):
        x, color = mx.array(rgb)[None], mx.array(plate)
        change = x - color
        delta = mx.max(mx.abs(change), axis=-1, keepdims=True)
        return np.array(self.estimate(x, color, change, delta)[0, ..., 0])

    def correct(self, features):
        def join(y, skip):
            y = mx.repeat(mx.repeat(y, 2, axis=1), 2, axis=2)
            return mx.concatenate([y, skip], axis=-1)

        skips = [self.block(mx.array(features)[None], "guide.stem")]
        for i in range(1, 6):
            skips.append(self.block(skips[-1], f"guide.down{i}", 2))
        y = self.block(skips.pop(), "guide.context")
        for i in range(4, -1, -1):
            y = self.block(join(y, skips.pop()), f"guide.up{i}")
        out = self.conv(y, "guide.head")
        return np.array(out[0, ..., 0]), np.array(0.5 * mx.tanh(out[0, ..., 1:]))

    def patch(self, features):
        def conv(x, name, stride=1):
            return nn.silu(self.conv(x, "tile." + name, stride))

        def join(y, skip):
            y = mx.repeat(mx.repeat(y, 2, axis=1), 2, axis=2)
            return mx.concatenate([y, skip], axis=-1)

        x = mx.array(features)[None]
        a = conv(x, "stem")
        b = conv(a, "down1", 2)
        c = conv(b, "down2", 2)
        d = conv(conv(c, "down3", 2), "context")
        y = conv(join(d, c), "up2")
        y = conv(join(y, b), "up1")
        out = self.conv(conv(join(y, a), "up0"), "tile.head")
        alpha = mx.sigmoid(out[..., 0] + 4 * x[..., 0])
        fill = x[..., 4:7] + (x[..., 7:10] - x[..., 4:7]) * mx.sigmoid(out[..., 1:2])
        bg = mx.clip(fill + 0.2 * mx.tanh(out[..., 2:]), 0, 1)
        return np.array(alpha[0]), np.array(bg[0])
