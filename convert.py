"""Lossless custom GGUF and MLX exports from a TileRefine checkpoint."""

import argparse
from pathlib import Path

import gguf
import mlx.core as mx
import numpy as np
from safetensors.numpy import load_file

from photo_runtime import PhotoLayers, canonical


def convert(source, out):
    state = load_file(source)
    if "guide.head.weight" not in state:
        raise ValueError("Expected a complete TileRefine 2.0 checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    gg = out / "tile-refine.gguf"
    ml = out / "mlx.safetensors"
    if gg.exists() or ml.exists():
        raise FileExistsError("Choose an output without previous conversions")
    writer = gguf.GGUFWriter(gg, "photo-layer-3")
    writer.add_name("Photo-Layer-3-TileRefine")
    writer.add_uint32("photo-layer-3.tile_size", 512)
    writer.add_uint32("photo-layer-3.guide_size", 256)
    for name, value in state.items():
        writer.add_tensor(name, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    arrays = {k: canonical(k, mx.array(v)) for k, v in state.items()}
    mx.save_safetensors(
        str(ml), arrays, metadata={"architecture": "photo-layer-3", "layout": "NHWC"}
    )
    for path in (gg, ml):
        actual = PhotoLayers(path).w
        assert actual.keys() == arrays.keys()
        for key, value in arrays.items():
            np.testing.assert_array_equal(np.array(actual[key]), np.array(value))
        print(f"{path}: {len(actual)} tensors verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
