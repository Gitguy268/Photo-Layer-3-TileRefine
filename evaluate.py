"""One-pass evaluation on held-out textures and the PyMatting lemur."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from base_model import LayerModel, resize
from scenes import scene
from separate import load, separate
from tiles import guides


@torch.no_grad()
def previous(model, image, size):
    # Reproduce the original first-pass photo path, including the empty-mask check.
    scale = size / max(image.size)
    small = image.resize(tuple(round(d * scale) for d in image.size), Image.Resampling.LANCZOS)
    x = torch.from_numpy(np.asarray(small, np.float32) / 255).permute(2, 0, 1)[None]
    logits, _, bg = model(x)
    a = logits.sigmoid()
    rgb = np.asarray(image, np.float32) / 255
    if (a > 0.65).float().mean() < 0.008:
        return np.zeros(rgb.shape[:2], np.float32), rgb
    fill = ((bg - x * (1 - a)) / a.clamp_min(0.001)).clamp(0, 1)
    alpha = resize(a, rgb.shape[:2])[0, 0].numpy()
    plate = resize(fill, rgb.shape[:2])[0].permute(1, 2, 0).numpy()
    return np.rint(255 * alpha) / 255, np.rint(255 * (rgb + alpha[..., None] * (plate - rgb))) / 255


def score(a, bg, truth, plate):
    edge = cv2.morphologyEx(truth, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8)) > 0.1
    error = np.abs(a - truth)
    result = {"alpha_mae": float(error.mean()), "edge_mae": float(error[edge].mean())}
    if plate is not None:
        # Edges of details too narrow to survive a 9x9 opening.
        fine = truth - cv2.morphologyEx(truth, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        detail = cv2.dilate(fine, np.ones((5, 5), np.uint8)) > 0.2
        if detail.any():
            result["detail_mae"] = float(error[detail].mean())
        result["hidden_mae"] = float(np.abs(bg - plate)[truth > 0.95].mean())
    return result


def evaluate(model, v1, folder, count):
    results = defaultdict(list)
    for i in range(count + 1):
        if i == count:
            image = Image.open(folder / "lemur.png").convert("RGB")
            truth = np.asarray(Image.open(folder / "lemur_alpha.png"), np.float32) / 255
            group, plate = "lemur", None
        else:
            rgb, truth, plate = scene(folder, 150000 + i, held=True)
            image = Image.fromarray(np.rint(rgb * 255).astype("uint8"))
            group = ("strands", "type", "silhouette")[i % 3]
        rgb = np.asarray(image, np.float32) / 255
        a, fill = guides(model, rgb, 224)
        layers = separate(model, image, 1)
        alpha = (
            np.asarray(layers[-1].getchannel("A"), np.float32) / 255
            if len(layers) > 1
            else np.zeros_like(truth)
        )
        bg = np.asarray(layers[0].convert("RGB"), np.float32) / 255
        item = {
            "v1_168": score(*previous(v1, image, 168), truth, plate),
            "v2_224": score(*previous(model, image, 224), truth, plate),
            "guide_224": score(a, rgb + a[..., None] * (fill - rgb), truth, plate),
            "tile": score(alpha, bg, truth, plate),
        }
        results[group].append(item)
        if i != count:
            results["all_synthetic"].append(item)
    return {
        group: {
            "count": len(rows),
            "means": {
                name: {
                    metric: float(np.mean([row[name][metric] for row in rows]))
                    for metric in fields
                    if all(metric in row[name] for row in rows)
                }
                for name, fields in rows[0].items()
            },
        }
        for group, rows in results.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("v1", type=Path)
    parser.add_argument("textures", type=Path)
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()
    v1 = LayerModel().eval()
    v1.load_state_dict(load_file(args.v1))
    print(json.dumps(evaluate(load(args.weights), v1, args.textures, args.count), indent=2))
