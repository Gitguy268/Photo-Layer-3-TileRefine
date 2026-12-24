"""One-pass evaluation on held-out photos and drawn scenes.

Score a checkpoint, in parallel shards if you like, then combine the parts:
  python evaluate.py run model.safetensors data textures part0.json --shard 0/3
  python evaluate.py merge evaluation.json --set v2=part0.json,part1.json,part2.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

GROUPS = ("strands", "type", "silhouette")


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


def cases(data, textures, scenes):
    for part in ("am2k-held", "humans-held"):
        for path in sorted((data / part).glob("*.a.png")):
            yield part, path.name[:-6], path
    for i in range(scenes):
        yield GROUPS[i % 3], str(150000 + i), None
    yield "lemur", "lemur", textures / "lemur_alpha.png"


def load_case(group, name, path, textures):
    from scenes import scene

    if group in GROUPS:
        rgb, truth, plate = scene(textures, int(name), held=True)
        return Image.fromarray(np.rint(rgb * 255).astype("uint8")), truth, plate
    source = textures / "lemur.png" if group == "lemur" else path.with_name(name + ".jpg")
    truth = np.asarray(Image.open(path).convert("L"), np.float32) / 255
    return Image.open(source).convert("RGB"), truth, None


def run(args):
    # --code scores an older checkout with the same pictures and measurements.
    sys.path.insert(0, str(args.code or Path(__file__).parent))
    from separate import load, separate

    model = load(args.weights)
    options = {"estimate": None} if args.no_depth else {}
    index, count = map(int, args.shard.split("/"))
    rows = []
    for group, name, path in list(cases(args.data, args.textures, args.scenes))[index::count]:
        image, truth, plate = load_case(group, name, path, args.textures)
        layers = separate(model, image, 1, **options)
        found = len(layers) > 1
        alpha = np.asarray(layers[-1].getchannel("A"), np.float32) / 255 if found else np.zeros_like(truth)
        bg = np.asarray(layers[0].convert("RGB"), np.float32) / 255
        rows.append({"group": group, "name": name, **score(alpha, bg, truth, plate)})
    args.out.write_text(json.dumps(rows))


def merge(args):
    report = {}
    for item in args.set:
        label, parts = item.split("=")
        groups = defaultdict(dict)
        for part in parts.split(","):
            for row in json.loads(Path(part).read_text()):
                groups[row["group"]][row["name"]] = row
                if row["group"] in GROUPS:
                    groups["all_synthetic"][row["name"]] = row
        for group, rows in groups.items():
            entry = report.setdefault(group, {"count": len(rows), "means": {}})
            assert entry["count"] == len(rows), "every model must see the same pictures"
            keys = [k for k in ("alpha_mae", "edge_mae", "detail_mae", "hidden_mae") if all(k in r for r in rows.values())]
            entry["means"][label] = {k: float(np.mean([r[k] for r in rows.values()])) for k in keys}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for group, entry in report.items():
        print(group, entry["count"])
        for label, means in entry["means"].items():
            print(f"  {label:12}", *(f"{k[:-4]} {v:.4f}" for k, v in means.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("run")
    p.set_defaults(go=run)
    for name in ("weights", "data", "textures", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--scenes", type=int, default=60)
    p.add_argument("--no-depth", action="store_true")
    p.add_argument("--code", type=Path, help="folder with another version of this repository")
    p = commands.add_parser("merge")
    p.set_defaults(go=merge)
    p.add_argument("out", type=Path)
    p.add_argument("--set", action="append", required=True, metavar="NAME=PART,PART")
    args = parser.parse_args()
    args.go(args)
