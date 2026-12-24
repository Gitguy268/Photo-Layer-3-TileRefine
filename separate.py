"""Export an image as a back-to-front PNG stack and an editable OpenRaster file."""

import argparse
import io
import os
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image, ImageOps

import depth
from tiles import decompose


def separate(model, original, max_foregrounds=2, size=224, estimate=depth.estimate):
    current = original.convert("RGB")
    foregrounds = []
    previous = None
    for _ in range(max_foregrounds):
        rgb = np.asarray(current, dtype=np.float32) / 255
        alpha, fg, bg, flat = decompose(model, rgb, size, estimate)
        support = alpha > 0.5
        if flat:
            if (alpha > 0.08).sum() < 3 or alpha.max() <= 0.12:
                break
        elif (alpha > 0.65).mean() < 0.008:
            break
        if previous is not None and (support & ~previous).sum() < 0.28 * support.sum():
            break
        previous = support if previous is None else previous | support
        foregrounds.append(Image.fromarray(np.rint(np.dstack((fg, alpha)) * 255).astype("uint8")))
        current = Image.fromarray(np.rint(bg * 255).astype("uint8"))
        if flat:
            break
    return [current.convert("RGBA")] + list(reversed(foregrounds))


def encode(image):
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def export(layers, directory):
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"Choose a new output directory: {directory}")
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp) / "export"
        stage.mkdir()
        w, h = layers[0].size
        root = ET.Element("image", w=str(w), h=str(h), version="0.0.3", name="Photo layers")
        stack = ET.SubElement(root, "stack")
        merged = layers[0].copy()
        with ZipFile(stage / "layers.ora", "w") as archive:
            archive.writestr("mimetype", "image/openraster", compress_type=ZIP_STORED)
            for i, layer in enumerate(layers):
                label = "Background" if i == 0 else f"Foreground {i}"
                name = f"{i:02d}-{label.lower().replace(' ', '-')}.png"
                content = encode(layer)
                (stage / name).write_bytes(content)
                archive.writestr("data/" + name, content)
                stack.insert(
                    0,
                    ET.Element(
                        "layer",
                        name=label,
                        src="data/" + name,
                        attrib={
                            "composite-op": "svg:src-over",
                            "opacity": "1.0",
                            "visibility": "visible",
                            "x": "0",
                            "y": "0",
                        },
                    ),
                )
                if i:
                    merged = Image.alpha_composite(merged, layer)
            archive.writestr("stack.xml", ET.tostring(root, encoding="utf-8", xml_declaration=True))
            preview = encode(merged)
            archive.writestr("mergedimage.png", preview)
            thumb = merged.copy()
            thumb.thumbnail((256, 256))
            archive.writestr("Thumbnails/thumbnail.png", encode(thumb))
        (stage / "preview.png").write_bytes(preview)
        os.rename(stage, directory)


def load(weights):
    if weights.suffix == ".gguf" or weights.name == "mlx.safetensors":
        from photo_runtime import PhotoLayers

        return PhotoLayers(weights)
    import torch
    from safetensors.torch import load_file

    from refine import TileModel

    torch.set_num_threads(4)
    model = TileModel().eval()
    model.load_state_dict(load_file(weights))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--max-foregrounds", type=int, choices=[1, 2, 3, 4], default=2)
    parser.add_argument(
        "--size",
        type=int,
        default=224,
        help="long edge for photo analysis and backdrop classification",
    )
    parser.add_argument(
        "--no-depth",
        action="store_true",
        help="skip Depth Anything V2 Small, a 99 MB download on first use",
    )
    a = parser.parse_args()
    if a.size < 28:
        parser.error("--size must be at least 28")
    weights = a.weights or Path(__file__).with_name("model.safetensors")
    model = load(weights)
    with Image.open(a.image) as source:
        original = ImageOps.exif_transpose(source).convert("RGB")
    layers = separate(
        model, original, a.max_foregrounds, a.size, None if a.no_depth else depth.estimate
    )
    export(layers, a.output)
    print(f"Wrote {len(layers)} layers at {original.width} x {original.height} to {a.output}")


if __name__ == "__main__":
    main()
