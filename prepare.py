"""Build the training folder: photos with mattes, clean foreground colors and CC0 backgrounds.

python prepare.py data                  # everything, about 1.5 GB written and 28 GB streamed
python prepare.py data --limit 8        # a small sample for a smoke test
"""

import argparse
import io
import json
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

AM2K = ("nobg/am2k-rgba", "ffffc53e399b42cd84e6d0998254c976d050f8ee")
HUMANS = ("nobg/humans-rgba", "6724ee5a8ec0ae57bfe7cc8671f36d6d6737ec62")
HAVEN = "https://dl.polyhaven.org/file/ph-assets/"
SIDE = 1024
HELD = 200  # AM-2K photos kept out of training, chosen by the hash of their ID


def fetch(url):
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "photo-layer-train"})
            with urllib.request.urlopen(request, timeout=90) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def write_jpg(path, rgb):
    assert cv2.imwrite(str(path), rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]), path


def photo(job):
    folder, name, image, mask = job
    from pymatting import estimate_foreground_ml

    cv2.setNumThreads(1)
    rgb = np.asarray(Image.open(io.BytesIO(image)).convert("RGB"))
    alpha = np.asarray(Image.open(io.BytesIO(mask)).convert("L"))
    h, w = alpha.shape
    scale = min(1, SIDE / max(h, w))
    size = (round(w * scale), round(h * scale))
    rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    # The photo mixes background into soft edges. Estimate the pure foreground color there.
    fg = estimate_foreground_ml(rgb / 255.0, alpha / 255.0)
    write_jpg(folder / f"{name}.jpg", rgb)
    write_jpg(folder / f"{name}.fg.jpg", np.rint(fg.clip(0, 1) * 255).astype(np.uint8))
    assert cv2.imwrite(str(folder / f"{name}.a.png"), alpha)


def rows(repo, split, limit, held=frozenset(), only_held=False, shards=None):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    paths = sorted(p for p in fs.ls(f"datasets/{repo[0]}@{repo[1]}/data", detail=False) if f"/{split}-" in p)
    if shards:
        paths = paths[:: max(1, len(paths) // shards)]
    count = 0
    for path in paths:
        with fs.open(path, block_size=2**25) as f:
            for batch in pq.ParquetFile(f).iter_batches(8, columns=["id", "image", "mask"]):
                for row in batch.to_pylist():
                    if (row["id"] in held) == only_held:
                        yield row["id"], row["image"]["bytes"], row["mask"]["bytes"]
                        count += 1
                        if count == limit:
                            return


def held_ids():
    """All AM-2K IDs, and the ones reserved for testing."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    paths = sorted(p for p in fs.ls(f"datasets/{AM2K[0]}@{AM2K[1]}/data", detail=False) if "/train-" in p)

    def ids(path):
        with fs.open(path) as f:
            return pq.read_table(f, columns=["id"])["id"].to_pylist()

    with ThreadPoolExecutor(6) as pool:
        names = sorted(n for part in pool.map(ids, paths) for n in part)
    return names, sorted(sorted(names, key=lambda n: sha256(n.encode()).hexdigest())[:HELD])


def convert(pool, folder, stream):
    folder.mkdir(parents=True, exist_ok=True)
    pending, total = [], 0
    for row in stream:
        pending.append(pool.submit(photo, (folder, *row)))
        total += 1
        if len(pending) >= 24:  # bound the memory held by undecoded pictures
            pending.pop(0).result()
        if total % 200 == 0:
            print(folder.name, total, "read", flush=True)
    for job in pending:
        job.result()
    print(folder.name, total, flush=True)


def views(job):
    folder, name = job
    raw = np.frombuffer(fetch(f"{HAVEN}HDRIs/hdr/4k/{name}_4k.hdr"), np.uint8)
    pano = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)
    rng = np.random.default_rng(int(sha256(name.encode()).hexdigest()[:8], 16))
    h, w = pano.shape[:2]
    for i in range(4):
        yaw, pitch, fov = rng.uniform(0, 2 * np.pi), rng.uniform(-0.35, 0.25), rng.uniform(1.0, 1.6)
        t = np.linspace(-1, 1, SIDE, dtype=np.float32) * np.tan(fov / 2)
        x, y = np.meshgrid(t, t)
        y, z = y * np.cos(pitch) - np.sin(pitch), y * np.sin(pitch) + np.cos(pitch)
        u = (np.arctan2(x, z) + yaw) / (2 * np.pi) % 1 * w
        v = (np.arctan2(y, np.hypot(x, z)) / np.pi + 0.5) * h
        view = cv2.remap(pano, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        view = view * rng.uniform(0.35, 0.6) / max(np.median(view), 1e-4)
        view = (view * (1 + view / 9) / (1 + view)).clip(0, 1) ** (1 / 2.2)
        write_jpg(folder / f"{name}.{i}.jpg", np.rint(view * 255).astype(np.uint8))


def texture(job):
    folder, name = job
    raw = np.frombuffer(fetch(f"{HAVEN}Textures/jpg/1k/{name}/{name}_diff_1k.jpg"), np.uint8)
    write_jpg(folder / f"{name}.jpg", cv2.imdecode(raw, cv2.IMREAD_COLOR)[..., ::-1])


def attempt(task, jobs, workers):
    # A few assets use other file names. Skip those, but never a large share.
    def one(job):
        try:
            task(job)
            return True
        except OSError as error:
            print("skipped", job[1], error, flush=True)
            return False

    with ThreadPoolExecutor(workers) as pool:
        done = sum(pool.map(one, jobs))
    print(task.__name__, done, "of", len(jobs), flush=True)
    assert done >= 0.8 * len(jobs)


def backgrounds(out, limit):
    folder = out / "backgrounds"
    folder.mkdir(parents=True, exist_ok=True)
    for kind, task, count, workers in (("hdris", views, 240, 3), ("textures", texture, 240, 4)):
        names = sorted(json.loads(fetch(f"https://api.polyhaven.com/assets?t={kind}")))
        names.sort(key=lambda n: sha256(n.encode()).hexdigest())
        attempt(task, [(folder, n) for n in names[: min(count, limit or count)]], workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    out, limit = args.out, args.limit
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    names, held = held_ids()
    (out / "split.json").write_text(json.dumps({"am2k": len(names), "held": held}, indent=1))
    print("AM-2K", len(names), "held out", len(held), flush=True)
    held = frozenset(held)
    streams = {
        "am2k": rows(AM2K, "train", limit or None, held),
        "am2k-held": rows(AM2K, "train", limit or None, held, True),
        "humans": rows(HUMANS, "train", limit or 1000, shards=20),
        "humans-held": rows(HUMANS, "validation", limit or 40, shards=1),
    }
    # Forked workers hang on Linux once OpenCV has started its threads, so start clean ones.
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool, ThreadPoolExecutor() as threads:
        jobs = [threads.submit(convert, pool, out / name, stream) for name, stream in streams.items()]
        jobs.append(threads.submit(backgrounds, out, limit))
        for job in jobs:
            job.result()
    # Training reads these files. Fail here instead of hours later.
    for part in ("am2k", "am2k-held", "humans", "humans-held"):
        assert len(list((out / part).glob("*.a.png"))) == len(list((out / part).glob("*.fg.jpg"))) > 0
    print("seconds", round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    main()
