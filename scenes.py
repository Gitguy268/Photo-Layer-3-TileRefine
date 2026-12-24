"""Deterministic composites with known straight alpha and hidden plate."""

import random
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TRAIN = ("grass", "gravel", "camera", "coffee", "astronaut")
HELD = ("brick", "chelsea", "text")


@lru_cache(None)
def source(folder, name):
    with Image.open(folder / (name + ".png")) as im:
        return np.asarray(im.convert("RGB"))


def scene(folder, seed, held=False, side=512, group=None):
    rng = random.Random(seed)
    rand, integer = rng.uniform, rng.randint

    def texture():
        base = np.array([rand(0.05, 0.95) for _ in range(3)], np.float32)
        if rng.random() < 0.72:
            im = source(folder, rng.choice(HELD if held else TRAIN))
            s = integer(100, min(im.shape[:2]))
            x, y = integer(0, im.shape[1] - s), integer(0, im.shape[0] - s)
            tile = np.rot90(im[y : y + s, x : x + s], integer(0, 3))
            field = cv2.resize(tile, (side, side)).astype(np.float32) / 255
        else:
            n = integer(2, 10)
            field = cv2.resize(
                np.random.default_rng(rng.getrandbits(32)).random((n, n, 3), dtype=np.float32),
                (side, side),
                interpolation=cv2.INTER_CUBIC,
            )
        return (base + rand(0.15, 0.95) * (field - 0.5)).clip(0, 1)

    bg, fg = texture(), texture()
    mask = Image.new("L", (side * 2, side * 2))
    draw = ImageDraw.Draw(mask)
    cx, cy = integer(390, 630), integer(390, 630)
    r = integer(135, 340)
    group = seed % 3 if group is None else group
    box = (cx - r, cy - r, cx + r, cy + r)
    if group == 0:
        draw.ellipse(box, fill=255)
        for _ in range(integer(90, 280)):
            angle, length, curl = rand(0, 6.28), rand(20, 125), rand(-0.45, 0.45)
            t = np.linspace(0, 1, 12)
            radius = r - 6 + length * t
            points = np.stack(
                (
                    cx + radius * np.cos(angle + curl * t * t),
                    cy + radius * np.sin(angle + curl * t * t),
                ),
                axis=1,
            )
            draw.line(
                list(map(tuple, points.astype(int).tolist())), integer(150, 255), integer(1, 5)
            )
    elif group == 1:
        draw.rounded_rectangle(box, radius=integer(5, 85), fill=255)
        for i in range(1, 4):
            font = ImageFont.load_default(size=integer(18, 46))
            draw.text(
                (cx, cy + r + 42 * i),
                rng.choice(["TILE 27", "River & Field", "Photo 2026"]),
                fill=255,
                anchor="mm",
                font=font,
            )
    else:
        horse = 255 - source(folder, "horse")[..., 0]
        mask.paste(Image.fromarray(horse).resize((2 * r, 2 * r)), box)
    a = np.asarray(mask.resize((side, side), Image.Resampling.LANCZOS), np.float32) / 255
    rgb = np.rint((bg + a[..., None] * (fg - bg)) * 255) / 255
    return rgb, a, bg
