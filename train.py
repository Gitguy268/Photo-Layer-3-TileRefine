"""Train only the boundary refiner, saving the best full checkpoint."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from refine import TileModel
from scenes import scene
from tiles import features, guides

BASE_HASH = "18c2586c1eb3e0b9d840ede3889998634efcfad6b74067d9f2ee0736caaa7c6c"


def sample(model, folder, seed, size, synthetic):
    rgb, target, plate = scene(folder, seed)
    if synthetic:
        rng = np.random.default_rng(seed)
        sigma = rng.uniform(3, 16)
        a = cv2.GaussianBlur(target, (0, 0), sigma)
        a = (a + rng.uniform(-0.12, 0.12)).clip(0, 1)
        fill = cv2.GaussianBlur(plate, (0, 0), sigma)
        fill = (fill + rng.uniform(-0.12, 0.12, 3).astype(np.float32)).clip(0, 1)
    else:
        a, fill = guides(model, rgb, 224 if seed % 4 else 168)
    edge = cv2.morphologyEx(target, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
    data = np.dstack((features(rgb, a, fill), target, plate, edge))
    if size < 512:
        iy, ix = np.where(edge > 0.25)
        i = seed % len(iy)
        y, x = np.clip([iy[i] - size // 2, ix[i] - size // 2], 0, 512 - size)
        data = data[y : y + size, x : x + size]
    return torch.from_numpy(data).permute(2, 0, 1)


def loss(net, batch):
    x, a, bg, edge = batch.split([16, 1, 3, 1], 1)
    logits, fill = net(x)
    weight = 1 + 8 * edge
    matte = F.binary_cross_entropy_with_logits(logits, a, reduction="none")
    error = logits.sigmoid() - a
    gradient = sum(error.diff(dim=i).abs().mean() for i in (2, 3))
    hidden = (fill - bg).abs() * (0.1 + a + 2 * edge)
    return (weight * matte).mean() + 2 * gradient + 3 * hidden.mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("textures", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()
    if args.steps < 2 or sha256(args.base.read_bytes()).hexdigest() != BASE_HASH:
        parser.error("Need at least two steps and the Photo-Layer-2 modal checkpoint")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(47)
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = TileModel().eval()
    base = load_file(args.base)
    model.load_state_dict({**model.state_dict(), **base})
    assert set(base) == {k for k in model.state_dict() if not k.startswith("tile.")}
    net = model.tile.to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00012)
    valid = [
        sample(model, args.textures, 50000 + i, 512, False)[None].to(device) for i in range(12)
    ]
    stats = {
        "device": device,
        "torch": str(torch.__version__),
        "base_sha256": BASE_HASH,
        "steps": args.steps,
        "params": sum(p.numel() for p in model.parameters()),
        "batch_size": 2,
        "trainable": sum(p.numel() for p in net.parameters()),
        "history": [],
    }
    print(stats, flush=True)
    best = float("inf")
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        size = 256 if step <= args.steps // 2 else 512
        batch = torch.stack(
            [
                sample(model, args.textures, 2 * step + i, size, (2 * step + i) % 5 < 2)
                for i in range(2)
            ]
        ).to(device, memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        objective = loss(net, batch)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step in (1, 20, args.steps) or step % 100 == 0:
            with torch.no_grad():
                score = sum(loss(net, b).item() for b in valid) / len(valid)
            row = {
                "step": step,
                "size": size,
                "train": objective.item(),
                "validation": score,
                "seconds": round(time.monotonic() - start, 1),
            }
            print(row, flush=True)
            stats["history"].append(row)
            if score < best:
                stats["selected_step"] = step
                state = {k: v.cpu().contiguous() for k, v in model.state_dict().items()}
                assert all(torch.equal(state[k], v) for k, v in base.items())
                save_file(state, args.out / "best.tmp")
                (args.out / "best.tmp").replace(args.out / "model.safetensors")
                best = score
            (args.out / "training.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
