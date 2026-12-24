"""Train the guide correction and the boundary refiner on photos, composites and drawn scenes.

Photo-Layer-2 and Depth Anything V2 Small stay frozen. Composites are made on the fly, so the
guide and the depth map always come from the picture the network sees.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from depth import MEAN, STD
from refine import CHANNELS, TileModel
from scenes import scene
from tiles import GUIDE

DEPTH_REPO = "depth-anything/Depth-Anything-V2-Small-hf"
COMPOSITES, PHOTOS, SCENES = 3, 2, 3  # pictures of each kind in one step
CROP = 384


def upgrade(state):
    """Version 1.0 weights with two extra input channels that start at zero."""
    key = "tile.stem.weight"
    old = state[key]
    state = dict(state)
    state[key] = F.pad(old, (0, 0, 0, 0, 0, CHANNELS - old.shape[1]))
    return state


def read(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flags)
    assert image is not None, path
    return image[..., ::-1].copy() if image.ndim == 3 else image


def tint(rng, image):
    gain = np.array([rng.uniform(0.75, 1.25) for _ in range(3)], np.float32) * rng.uniform(0.7, 1.3)
    return (image**rng.uniform(0.75, 1.35) * gain).clip(0, 1)


class Pictures(Dataset):
    """One item is a whole step: three batches of RGB, alpha, plate, foreground and a plate flag."""

    def __init__(self, data, textures, steps, seed=0):
        self.photos = {k: sorted((data / k).glob("*.a.png")) for k in ("am2k", "humans")}
        self.plates = sorted((data / "backgrounds").glob("*.jpg"))
        self.textures, self.steps, self.seed = textures, steps, seed
        assert all(self.photos.values()) and self.plates

    def __len__(self):
        return self.steps

    def plate(self, rng, side):
        image = read(rng.choice(self.plates))
        n = rng.randint(min(480, *image.shape[:2]), min(image.shape[:2]))
        y, x = (rng.randint(0, d - n) for d in image.shape[:2])
        image = cv2.resize(image[y : y + n, x : x + n], (side, side), interpolation=cv2.INTER_AREA if n > side else cv2.INTER_LINEAR)
        image = image[:, :: rng.choice((1, -1))].astype(np.float32) / 255
        if rng.random() < 0.35:
            image = cv2.GaussianBlur(image, (0, 0), rng.uniform(1, side / 100))
        return tint(rng, image)

    def cutout(self, rng):
        kind = "am2k" if rng.random() < 0.55 else "humans"
        alpha = rng.choice(self.photos[kind])
        base = str(alpha)[: -len(".a.png")]
        return base, read(alpha, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255

    def composite(self, rng, side):
        base, alpha = self.cutout(rng)
        fg = read(base + ".fg.jpg").astype(np.float32) / 255
        ys, xs = np.where(alpha > 0.1)
        top, bottom, left, right = ys.min(), ys.max(), xs.min(), xs.max()
        scale = side * rng.uniform(0.35, 1.15) / max(bottom - top, right - left, 1)
        matrix = cv2.getRotationMatrix2D(((left + right) / 2, (top + bottom) / 2), rng.uniform(-18, 18), min(scale, 2.2))
        matrix[:, 2] += [side * rng.uniform(0.3, 0.7) - (left + right) / 2, side * rng.uniform(0.35, 0.75) - (top + bottom) / 2]
        flip = rng.choice((1, -1))

        def warp(image, border):
            return cv2.warpAffine(image, matrix, (side, side), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR, borderMode=border)[:, ::flip]

        a, fg = warp(alpha, cv2.BORDER_CONSTANT), tint(rng, warp(fg, cv2.BORDER_REPLICATE))
        plate = self.plate(rng, side)
        rgb = plate + a[..., None] * (fg - plate)
        if rng.random() < 0.4:  # sensor noise hides the paste
            noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0.004, 0.02), rgb.shape)
            rgb = rgb + noise.astype(np.float32)
        rgb = rgb.clip(0, 1)
        if rng.random() < 0.4:
            code = cv2.imencode(".jpg", np.rint(rgb[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, rng.randint(55, 95)])[1]
            rgb = cv2.imdecode(code, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
        return rgb, a, plate, fg

    def photo(self, rng, side):
        base, alpha = self.cutout(rng)
        rgb, fg = (read(base + end).astype(np.float32) / 255 for end in (".jpg", ".fg.jpg"))
        h, w = alpha.shape
        # Keep most of the frame, so the subject stays recognizable. The square squeezes it a little.
        ch, cw = (round(d * rng.uniform(0.75, 1)) for d in (h, w))
        y, x = rng.randint(0, h - ch), rng.randint(0, w - cw)
        out = [cv2.resize(i[y : y + ch, x : x + cw], (side, side), interpolation=cv2.INTER_AREA) for i in (rgb, alpha, fg)]
        out = [i[:, ::-1] for i in out] if rng.random() < 0.5 else out
        return out[0], out[1], out[0], out[2]

    def drawn(self, rng):
        seed = 1_000_000 + rng.getrandbits(30)
        group = rng.choice((0, 1, 1, 2))
        rgb, a, plate = scene(self.textures, seed, group=group)
        fg = np.where(a[..., None] > 0.02, plate + (rgb - plate) / np.maximum(a[..., None], 0.02), rgb)
        if rng.random() < 0.6:  # the same shape in photographed surfaces instead of the five samples
            fg, plate = self.plate(rng, 512), self.plate(rng, 512)
            rgb = plate + a[..., None] * (fg - plate)
        return rgb.astype(np.float32), a, plate, fg.clip(0, 1)

    def __getitem__(self, step):
        cv2.setNumThreads(1)
        rng = random.Random(self.seed * 10_000_019 + step)
        side = rng.choice((512, 768, 1024))
        kinds = (
            ([self.composite(rng, side) for _ in range(COMPOSITES)], 1),
            ([self.photo(rng, side) for _ in range(PHOTOS)], 0),
            ([self.drawn(rng) for _ in range(SCENES)], 1),
        )
        batches = []
        for items, known in kinds:
            maps = [np.dstack(item) for item in items]  # rgb 3, alpha 1, plate 3, foreground 3
            x = torch.from_numpy(np.stack(maps).astype(np.float32)).permute(0, 3, 1, 2)
            batches.append(((x * 255).round().byte(), known))
        return batches


def box(x, k=97):
    r = k // 2
    x = F.pad(x, (r, r, r, r), mode="reflect")
    return F.avg_pool2d(F.avg_pool2d(x, (k, 1), 1), (1, k), 1)


def features(rgb, alpha, fill, depth):
    """tiles.features for a batch on the training device."""

    def endpoint(weight, values, fallback):
        return (box(values * weight) + 0.003 * fallback) / (box(weight) + 0.003)

    behind = endpoint((1 - alpha) ** 6, torch.cat((rgb, depth), 1), torch.cat((fill, depth), 1))
    bg, far = behind[:, :3], behind[:, 3:]
    fg = endpoint(alpha**6, rgb, rgb)
    db, df = ((rgb - e).abs().mean(1, True) for e in (bg, fg))
    way = fg - bg
    along = ((rgb - bg) * way).sum(1, True) / ((way**2).sum(1, True) + 0.005)
    return torch.cat((alpha - 0.5, rgb, fill, bg, fg, db, df, along.clamp(-1, 2), depth, depth - far), 1)


def up(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class Teacher:
    """The frozen networks: Photo-Layer-2 at 224 or 168 px, and depth at 518 px."""

    def __init__(self, model, device, use_depth):
        from transformers import AutoModelForDepthEstimation

        self.model, self.device, self.use_depth = model, device, use_depth
        self.net = AutoModelForDepthEstimation.from_pretrained(DEPTH_REPO).to(device).eval() if use_depth else None
        self.mean, self.std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))

    @torch.no_grad()
    def depth(self, rgb):
        if not self.use_depth:
            return torch.zeros_like(rgb[:, :1])
        shrink = rgb.shape[-1] > 518
        small = F.interpolate(rgb, (518, 518), mode="area" if shrink else "bicubic").clamp(0, 1)
        with torch.autocast(self.device, torch.float16, enabled=self.device == "cuda"):
            d = self.net((small - self.mean) / self.std).predicted_depth.float()
        flat = d.flatten(1)
        low, high = (torch.quantile(flat, q, dim=1)[:, None, None] for q in (0.02, 0.98))
        d = ((d - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)
        return up(d[:, None], rgb.shape[-2:])

    @torch.no_grad()
    def coarse(self, rgb, size):
        small = F.interpolate(rgb, (size, size), mode="area")
        logits, _, bg = super(TileModel, self.model).forward(small)
        alpha = logits.sigmoid()
        return alpha, (small + (bg - small) / alpha.clamp_min(0.001)).clamp(0, 1)


def edges(a, k=7):
    r = k // 2
    return F.max_pool2d(a, k, 1, r) + F.max_pool2d(-a, k, 1, r)


def matte_loss(logits, a, edge):
    error = logits.sigmoid() - a
    gradient = sum(error.diff(dim=i).abs().mean() for i in (2, 3))
    entropy = F.binary_cross_entropy_with_logits(logits, a, reduction="none")
    return ((1 + 8 * edge) * entropy).mean() + 2 * gradient + error.abs().mean()


def render_loss(alpha, plate, rgb, a, fg):
    """Judge the layers by the picture they make on a new background, at three scales.

    The idea of supervising a decomposition through its renders follows FLiTo (arXiv 2612.29504).
    """
    color = torch.rand(len(rgb), 3, 4, 4, device=rgb.device)
    new = up(color, rgb.shape[-2:])
    ours = (rgb - (1 - alpha) * plate).clamp(0, 1) + (1 - alpha) * new
    truth = a * fg + (1 - a) * new
    total = 0
    for _ in range(3):
        total = total + (ours - truth).abs().mean()
        ours, truth = F.avg_pool2d(ours, 2), F.avg_pool2d(truth, 2)
    return total


def losses(model, teacher, batch, known, rng):
    """Guide loss on the whole picture and refiner loss on a crop around an edge."""
    batch = batch.to(teacher.device, non_blocking=True).float() / 255
    rgb, a, plate, fg = batch.split((3, 1, 3, 3), 1)
    side = rgb.shape[-1]
    depth = teacher.depth(rgb)
    if rng.random() < 0.15:
        depth = torch.zeros_like(depth)
    alpha0, fill0 = teacher.coarse(rgb, 224 if rng.random() < 0.8 else 168)

    def small(x):
        return F.interpolate(x, (GUIDE, GUIDE), mode="area")

    ga, gf, gt, gp = up(alpha0, GUIDE), up(fill0, GUIDE), small(a), small(plate)
    shift, delta = model.guide(features(small(rgb), ga, gf, small(depth)))
    logits = torch.logit(ga.clamp(0.001, 0.999)) + shift
    edge = edges(gt, 3)
    guide = matte_loss(logits, gt, 0.25 * edge)
    if known:
        guide = guide + 3 * (((gf + delta).clamp(0, 1) - gp).abs() * (0.1 + gt)).mean()

    # The refiner sees the corrected guide as fixed input, or a blurred copy of the truth.
    with torch.no_grad():
        if rng.random() < 0.25:
            sigma = rng.uniform(3, 16)
            n = max(8, round(side / sigma))
            blurred = up(F.interpolate(torch.cat((a, plate), 1), (n, n), mode="area"), (side, side))
            noise = (torch.rand(len(rgb), 4, 1, 1, device=rgb.device) - 0.5) * 0.24
            blurred = (blurred + noise).clamp(0, 1)
            ca, cf = blurred[:, :1], blurred[:, 1:]
        else:
            size = (side, side)
            ca = (torch.logit(up(alpha0, size).clamp(0.001, 0.999)) + up(shift, size)).sigmoid()
            cf = (up(fill0, size) + up(delta, size)).clamp(0, 1)
        line = edges(a)
        crops = []
        for i in range(len(rgb)):
            spots = (line[i, 0] > 0.25).nonzero()
            y, x = spots[rng.randrange(len(spots))].tolist() if len(spots) else (side // 2, side // 2)
            y, x = (min(max(v - rng.randint(CROP // 4, 3 * CROP // 4), 0), side - CROP) for v in (y, x))
            stack = torch.cat((rgb, ca, cf, depth, a, plate, fg, line), 1)[i]
            crops.append(stack[:, y : y + CROP, x : x + CROP])
        rgb, ca, cf, depth, a, plate, fg, line = torch.stack(crops).split((3, 1, 3, 1, 1, 3, 3, 1), 1)
        x = features(rgb, ca, cf, depth)
    logits, fill = model.tile(x)
    fine = matte_loss(logits, a, line)
    if known:
        fine = fine + 3 * ((fill - plate).abs() * (0.1 + a + 2 * line)).mean()
    # On photos the hidden background is unknown, but the picture on a new one still is.
    fine = fine + 2 * render_loss(logits.sigmoid(), fill, rgb, a, fg)
    return guide, fine


def rate(progress):
    """Learning rate factor: 5% warm-up, then a cosine down to zero at the end of the run."""
    return min(1, progress / 0.05) * (0.5 + 0.5 * math.cos(math.pi * max(0, progress - 0.05) / 0.95))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=Path, help="version 1.0 model.safetensors")
    parser.add_argument("data", type=Path, help="folder from prepare.py")
    parser.add_argument("textures", type=Path, help="folder from data.sh")
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--minutes", type=float, default=1e9, help="time limit, the learning rate still reaches zero")
    parser.add_argument("--no-depth", action="store_true", help="the ablation without depth")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(47)
    model = TileModel()
    missing = model.load_state_dict(upgrade(load_file(args.start)), strict=False)
    assert not missing.unexpected_keys and all(k.startswith("guide.") for k in missing.missing_keys)
    model = model.to(device).eval()
    frozen = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith(("tile.", "guide."))}
    teacher = Teacher(model, device, not args.no_depth)
    groups = [
        {"params": list(model.guide.parameters()), "peak": args.lr},
        {"params": list(model.tile.parameters()), "peak": args.lr / 2},
    ]
    weights = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)
    average = [p.detach().clone() for p in weights]
    loader = DataLoader(
        Pictures(args.data, args.textures, args.steps), batch_size=None, num_workers=args.workers,
        prefetch_factor=4 if args.workers else None, pin_memory=device == "cuda",
    )
    stats = {
        "device": device, "torch": str(torch.__version__), "steps": args.steps, "lr": args.lr,
        "depth": not args.no_depth, "pictures_per_step": COMPOSITES + PHOTOS + SCENES,
        "params": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in weights), "history": [],
    }
    print(stats, flush=True)

    def save(step):
        state = {k: v.cpu().contiguous().clone() for k, v in model.state_dict().items()}
        assert all(torch.equal(state[k], v.cpu()) for k, v in frozen.items()), "frozen weights moved"
        names = {id(p): n for n, p in model.named_parameters()}
        for p, mean in zip(weights, average):
            state[names[id(p)]] = mean.cpu().contiguous().clone()
        assert all(v.isfinite().all() for v in state.values())
        save_file(state, args.out / "model.tmp")
        (args.out / "model.tmp").replace(args.out / "model.safetensors")
        stats["saved_step"] = step
        (args.out / "training.json").write_text(json.dumps(stats, indent=2) + "\n")

    start, sums, rng = time.monotonic(), np.zeros(2 * 3), random.Random(5)
    for step, batches in enumerate(loader, 1):
        progress = min(1, max(step / args.steps, (time.monotonic() - start) / 60 / args.minutes))
        for group in opt.param_groups:
            group["lr"] = group["peak"] * rate(progress)
        opt.zero_grad(set_to_none=True)
        parts = [losses(model, teacher, batch, known, rng) for batch, known in batches]
        sum(g + f for g, f in parts).backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0, error_if_nonfinite=True)
        opt.step()
        decay = min(0.999, step / (step + 20))
        with torch.no_grad():
            torch._foreach_lerp_(average, [p.detach() for p in weights], 1 - decay)
        sums += [v.item() for pair in parts for v in pair]
        window = 200 if args.steps >= 1000 else 10
        if step % window == 0:
            names = [f"{kind}_{part}" for kind in ("composite", "photo", "scene") for part in ("guide", "fine")]
            row = {"step": step, "seconds": round(time.monotonic() - start, 1)}
            row |= {n: round(float(v) / window, 4) for n, v in zip(names, sums)}
            sums[:] = 0
            stats["history"].append(row)
            print(row, flush=True)
        late = (time.monotonic() - start) / 60 > args.minutes
        if step % 1000 == 0 or step == args.steps or late:
            save(step)
        if late:
            break


if __name__ == "__main__":
    main()
