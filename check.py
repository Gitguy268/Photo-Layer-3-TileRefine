"""Check native tiling, inference parity, and a real OpenRaster round trip."""

import argparse
import io
import json
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from depth import estimate
from separate import export, load, separate
from tiles import decompose, features, refine, windows


def check_ora(layers, source):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "out"
        export(layers, folder)
        with ZipFile(folder / "layers.ora") as z:
            assert z.testzip() is None
            first = z.infolist()[0]
            assert first.filename == "mimetype" and first.compress_type == ZIP_STORED
            assert z.read("mimetype") == b"image/openraster"
            root = ET.fromstring(z.read("stack.xml"))
            assert (int(root.get("w")), int(root.get("h"))) == source.size
            stack = root.findall("stack/layer")
            assert len(stack) == len(layers) == 2

            def decode(name):
                return Image.open(io.BytesIO(z.read(name))).convert("RGBA")

            fg, bg = [decode(layer.get("src")) for layer in stack]
            assert bg.getchannel("A").getextrema() == (255, 255)
            assert fg.getchannel("A").getextrema()[0] < 20 < fg.getchannel("A").getextrema()[1]
            merged = Image.alpha_composite(bg, fg)
            np.testing.assert_array_equal(merged, decode("mergedimage.png"))
            assert max(decode("Thumbnails/thumbnail.png").size) <= 256
            diff = np.abs(np.asarray(merged.convert("RGB"), int) - np.asarray(source, int))
            assert diff.max() <= 2
            return int(diff.max())


def check(folder, photo):
    for shape in [(1, 25), (511, 512), (513, 977), (1000, 1703)]:
        counts = np.zeros(shape, np.uint8)
        for box, core, inner in windows(*shape, halo=80):
            assert counts[core].shape == counts[box][inner].shape
            counts[core] += 1
        assert np.all(counts == 1)
    model = load(folder / "model.safetensors")
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters <= 12_000_000 and all(not p.requires_grad for p in model.encoder.parameters())
    # Constant uncertain guide forces all tile joins to be evaluated.
    x = np.random.default_rng(42).random((520, 800, 3), dtype=np.float32)
    guide = np.full(x.shape[:2], 0.5, np.float32)
    fill = np.full_like(x, 0.4)
    ramp = np.broadcast_to(np.linspace(0, 1, 800, dtype=np.float32), guide.shape)
    full = model.patch(features(x, guide, fill, ramp))
    tiled = refine(model, x, guide, fill, ramp)
    seam = max(
        float(np.max(np.abs(a[32:-32, 32:-32] - b[32:-32, 32:-32]))) for a, b in zip(full, tiled)
    )
    assert seam < 1e-4, seam
    graphic = Image.new("RGB", (893, 529), "#133642")
    draw = ImageDraw.Draw(graphic)
    draw.ellipse((392, 260, 575, 515), fill="#ffba61")
    draw.text((482, 150), "TileRefine", fill="white", font_size=16)
    report = {"parameters": parameters, "seam_max_error": seam}
    for name, image, depth in [
        ("photo", photo, estimate),
        ("photo without depth", photo, None),
        ("graphic", graphic, estimate),
    ]:
        rgb = np.asarray(image, np.float32) / 255
        reference = decompose(model, rgb, 224, depth)
        assert reference[-1] == (name == "graphic")
        report[name] = {}
        for file in ("model.safetensors", "mlx.safetensors", "tile-refine.gguf"):
            candidate = load(folder / file)
            actual = decompose(candidate, rgb, 224, depth)
            errors = [float(np.mean(np.abs(a - b))) for a, b in zip(reference[:3], actual[:3])]
            assert max(errors) < 1e-4, errors
            delta = check_ora(separate(candidate, image, 1, estimate=depth), image)
            report[name][file] = {"alpha_fg_bg_mae": errors, "max_8bit_error": delta}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("photo", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.folder, Image.open(args.photo).convert("RGB")), indent=2))
