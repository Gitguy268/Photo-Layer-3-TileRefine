---
license: apache-2.0
base_model: Lucasgitguy-co/Photo-Layer-2
pipeline_tag: image-segmentation
tags:
- alpha-matting
- inpainting
- openraster
- mlx
- gguf
---

# Photo-Layer-3-TileRefine

Turn an RGB photo into an editable OpenRaster document with an opaque background and straight-alpha foregrounds. A frozen Photo-Layer-2 model finds subjects. A learned 512 × 512 refiner revisits their edges at the original pixel scale. The full model has **8,180,334 parameters**.

[GitHub](https://github.com/Gitguy268/Photo-Layer-3-TileRefine) · [Weights on Hugging Face](https://huggingface.co/Lucasgitguy-co/Photo-Layer-3-TileRefine/tree/main) · [GitHub release](https://github.com/Gitguy268/Photo-Layer-3-TileRefine/releases/tag/v1.0.0)

![Two synthetic examples showing the RGB input, coarse alpha and refined alpha from left to right](example/comparison.png)

From left to right, the input, 224px guide enlarged to source size, and refined matte. These are development examples from seeds 120000 and 120001. Try the editable [strand](example/strands.ora) and [lettering](example/text.ora) documents.

## Run locally

Use Python 3.12. The GitHub checkout includes the code and examples. Download one complete weight file. The Hugging Face repository already includes all three.

```sh
git clone https://github.com/Gitguy268/Photo-Layer-3-TileRefine.git
cd Photo-Layer-3-TileRefine
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
curl -fL https://huggingface.co/Lucasgitguy-co/Photo-Layer-3-TileRefine/resolve/main/model.safetensors -o model.safetensors
python separate.py example/strands.png output --max-foregrounds 1
```

Open `output/layers.ora` in Krita or GIMP. The same directory contains separate PNGs and a merged preview. Choose a new directory for each run. Omit `--max-foregrounds` for up to two passes. The second pass analyzes the exposed background. Empty or repeated masks stop the process, so some images yield only a background.

| Weight file | Runtime | How to select |
| --- | --- | --- |
| [model.safetensors](https://huggingface.co/Lucasgitguy-co/Photo-Layer-3-TileRefine/resolve/main/model.safetensors) | PyTorch CPU | Default beside separate.py |
| [mlx.safetensors](https://huggingface.co/Lucasgitguy-co/Photo-Layer-3-TileRefine/resolve/main/mlx.safetensors) | Apple MLX, channels last | `--weights mlx.safetensors` |
| [tile-refine.gguf](https://huggingface.co/Lucasgitguy-co/Photo-Layer-3-TileRefine/resolve/main/tile-refine.gguf) | Included MLX reader | `--weights tile-refine.gguf` |

Keep the MLX filename for format detection. All three are lossless FP32 exports of the same network, about 31 MiB each. GGUF uses the custom architecture `photo-layer-3` and requires this runtime. llama.cpp cannot execute it. The CLI uses NumPy and OpenCV for image processing in both runtimes. See [SHA256SUMS](SHA256SUMS).

## What changed

The earlier local Photo-Layer-1 checkpoint uses a 168px long edge. Photo-Layer-2's COCO photo path defaults to 224px. This version retains the latter as its guide, including DA3 Small's patch embedding and first four transformer blocks. Only the **185,317** parameters of the new encoder-decoder were trained.

The refiner reads RGB, coarse opacity and fill, local foreground and background colors, and color distances. It corrects opacity and predicts a background blend and RGB residual. Only tiles intersecting the expanded uncertainty band run through the refiner. An 80px margin is discarded at internal tile boundaries. The band tapers into the coarse prediction. Confident interiors are protected unless the observed color matches the predicted background.

A multiscale fill propagates visible color into holes and borrows nearby high-frequency texture where colors agree. A final compositing step constrains the foreground and background to reproduce the input. Nearly uniform backdrops use the existing Photo-Layer-2 graphic estimator in native-resolution tiles.

## Evaluation

Mean absolute error on 60 fresh 512px composites with known alpha and hidden background, one foreground pass per model. Lower is better on a 0–1 scale. The three groups have 20 scenes each. [Detailed measurements](evaluation.json) include the guide before refinement.

| Measure | Photo-Layer-1, 168px | Photo-Layer-2, 224px | TileRefine |
| --- | ---: | ---: | ---: |
| Whole-image alpha | 0.1930 | 0.0930 | **0.0625** |
| Boundary alpha | 0.3747 | 0.3886 | **0.1506** |
| Fine detail in strand scenes | 0.3413 | 0.4430 | **0.1579** |
| Fine detail in lettering scenes | 0.2587 | 0.4524 | **0.1527** |
| Hidden background RGB | 0.1775 | 0.0877 | **0.0798** |

The benchmark uses seeds 150000–150059, new texture sources relative to training, and the same generator family. The animal silhouette also occurs in training. Each image gets equal weight. Boundary pixels span an alpha range above 0.1 in a 7 × 7 neighborhood. Fine detail uses the positive residual of a 9 × 9 morphological opening above 0.2 with a two-pixel margin. Hidden RGB is measured where true alpha exceeds 0.95.

**Limitations.** The lettering group improved at thin edges but regressed slightly on overall alpha (0.1100 to 0.1106) and hidden RGB (0.1089 to 0.1155) versus Photo-Layer-2. Simulated strands provide limited evidence for human hair. On the [PyMatting lemur](https://github.com/pymatting/pymatting/tree/6d5c4a6bed0e5672abac0bad078e594423ffe4fd/data/lemur), boundary error against its example matte fell from 0.2055 to 0.1386. This single fur photo informed development. The model can miss entire subjects, merge adjacent objects or invent implausible texture behind them. Check the layers individually. Full-size RGB, alpha and fill arrays still use memory proportional to image area.

## Reproduce training and verification

Training ran on one Apple M4 with 16 GB of unified memory using PyTorch 2.15 MPS. AdamW used two examples per step, 600 steps on 256px edge crops and 600 on 512px patches. Two fifths of guides were simulated from degraded targets. The rest came from the frozen model at 168 or 224px. The objective combines edge-weighted alpha cross-entropy, alpha gradient error and background L1 error. The lowest loss on 12 fixed validation scenes selected step 1100. [Training log](training.json)

```sh
sh data.sh textures
curl -fL https://huggingface.co/Lucasgitguy-co/Photo-Layer-2/resolve/55569ec898ccb76403898e6c65061496d0479c24/runs/modal/model.safetensors -o base.safetensors
python train.py base.safetensors textures run
python convert.py run/model.safetensors run
python check.py run textures/lemur.png
curl -fL https://huggingface.co/Lucasgitguy-co/Photo-Layer-1/resolve/main/weights/model.safetensors -o original.safetensors
python evaluate.py run/model.safetensors original.safetensors textures
```

Use a new training directory. Training falls back to CPU without MPS. Conversion and cross-runtime checks require MLX. To verify the published files directly, download all three into the checkout, then run `python check.py . textures/lemur.png`. Conversion verifies all 138 tensors. [Runtime checks](checks.json) cover joins, layer order, dimensions, opacity and preview reconstruction on a photo and a graphic. The largest recomposition difference was one 8-bit level.

## License and data

Apache-2.0 applies to this release. See [LICENSE](LICENSE), [NOTICE](NOTICE) and the [MIT notice](LICENSE-MIT) for inherited code. The frozen weights come from [Photo-Layer-2](https://huggingface.co/Lucasgitguy-co/Photo-Layer-2), which includes part of [DA3 Small](https://huggingface.co/depth-anything/DA3-SMALL). The refiner uses procedural composites and [scikit-image samples](https://scikit-image.org/docs/0.25.x/api/skimage.data.html). Training used grass, gravel, camera, coffee, astronaut and a horse silhouette. Evaluation used brick, Chelsea and text textures. The PyMatting photo and reference matte are fetched separately for local checks.
