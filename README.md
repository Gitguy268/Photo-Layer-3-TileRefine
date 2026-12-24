---
license: apache-2.0
base_model: Lucasgitguy-co/Photo-Layer-2
pipeline_tag: image-segmentation
tags:
- alpha-matting
- depth
- inpainting
- openraster
- mlx
- gguf
---

# Photo-Layer-3-TileRefine

Turn an RGB photo into an editable OpenRaster document with an opaque background and straight-alpha foregrounds. A frozen Photo-Layer-2 model finds subjects, a small network corrects its mask with the help of a depth map, and a 512 × 512 refiner redraws the edges at the original pixel scale. The full model has 9,119,522 parameters.

Version 2.0 adds depth from [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) and training on photos. Version 1.0 stays available under the [`v1.0` tag](https://huggingface.co/Lucasgitguy-co/Photo-Layer-3-TileRefine/tree/v1.0).

[GitHub](https://github.com/Gitguy268/Photo-Layer-3-TileRefine) · [Weights on Hugging Face](https://huggingface.co/Lucasgitguy-co/Photo-Layer-3-TileRefine/tree/main) · [GitHub release](https://github.com/Gitguy268/Photo-Layer-3-TileRefine/releases)

![Two drawn examples, each with the input, the version 1.0 mask and the version 2.0 mask](example/comparison.png)

From left to right, the input, the mask from version 1.0 and the mask from version 2.0. The examples are drawn scenes from seeds 120000 and 120001. Try the editable [strand](example/strands.ora) and [lettering](example/text.ora) documents.

## Run locally

Use Python 3.12. The Hugging Face repository holds the code, the examples and all three weight files.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install huggingface_hub
hf download Lucasgitguy-co/Photo-Layer-3-TileRefine --local-dir Photo-Layer-3-TileRefine
cd Photo-Layer-3-TileRefine
python -m pip install -r requirements.txt
python separate.py example/strands.png output --max-foregrounds 1
```

The first run also downloads the 99 MB depth model. `--no-depth` skips it, and the scores without it are in the table below.

Open `output/layers.ora` in Krita or GIMP. The same directory contains separate PNGs and a merged preview. Choose a new directory for each run. Omit `--max-foregrounds` for up to two passes. The second pass analyzes the exposed background. Empty or repeated masks stop the process, so some images yield only a background.

| Weight file | Runtime | How to select |
| --- | --- | --- |
| [model.safetensors](https://huggingface.co/Lucasgitguy-co/Photo-Layer-3-TileRefine/resolve/main/model.safetensors) | PyTorch CPU | Default beside separate.py |
| [mlx.safetensors](https://huggingface.co/Lucasgitguy-co/Photo-Layer-3-TileRefine/resolve/main/mlx.safetensors) | Apple MLX, channels last | `--weights mlx.safetensors` |
| [tile-refine.gguf](https://huggingface.co/Lucasgitguy-co/Photo-Layer-3-TileRefine/resolve/main/tile-refine.gguf) | Included MLX reader | `--weights tile-refine.gguf` |

Keep the MLX filename for format detection. All three are lossless FP32 exports of the same network, about 35 MiB each. Depth always runs through ONNX Runtime. GGUF uses the custom architecture `photo-layer-3` and requires this runtime. llama.cpp cannot execute it. The CLI uses NumPy and OpenCV for image processing in both runtimes. See [SHA256SUMS](SHA256SUMS).

## How it works

Photo-Layer-2 looks at the photo at 224px. That is DA3 Small's patch embedding and first four transformer blocks with a mask head, and it stays frozen. It can miss part of a subject or merge two of them.

The guide correction is new. It is a 938,900-parameter U-Net that sees the whole photo at 256 × 256 with the coarse mask, the colors on both sides and the depth map, and shifts the mask and the hidden colors before any edge work.

The refiner reads RGB, coarse opacity and fill, local foreground and background colors, color distances, depth, and depth relative to the background nearby. It corrects opacity and predicts a background blend and RGB residual. Only tiles intersecting the expanded uncertainty band run through it. An 80px margin is discarded at internal tile boundaries, and the band tapers into the coarse prediction. Confident interiors are protected unless the observed color matches the predicted background.

Depth is recomputed for every pass, because the photo changes once a subject is lifted. 15% of the training batches had no depth, so the model also runs without it.

A multiscale fill propagates visible color into holes and borrows nearby high-frequency texture where colors agree. A final compositing step constrains the foreground and background to reproduce the input. Nearly uniform backdrops use the existing Photo-Layer-2 graphic estimator in native-resolution tiles.

## Evaluation

Mean absolute error on a 0–1 scale, one foreground pass, lower is better. The animal photos come from AM-2K and were set aside before training. [Detailed measurements](evaluation.json)

| Measure | v1.0 | v2.0 | v2.0 with `--no-depth` | Trained without depth |
| --- | ---: | ---: | ---: | ---: |
| 200 animal photos, whole alpha | 0.1122 | 0.0344 | 0.0697 | 0.0599 |
| 200 animal photos, edges | 0.2512 | 0.1399 | 0.2343 | 0.2207 |
| 40 generated people, whole alpha | 0.1276 | 0.0248 | 0.0880 | 0.0805 |
| 40 generated people, edges | 0.3155 | 0.1400 | 0.2848 | 0.2739 |
| 60 drawn scenes, whole alpha | 0.0625 | 0.0291 | 0.0426 | 0.0377 |
| 60 drawn scenes, edges | 0.1506 | 0.0966 | 0.1397 | 0.1135 |
| 60 drawn scenes, hidden background | 0.0798 | 0.0705 | 0.0743 | 0.0681 |
| 20 strand scenes, fine detail | 0.1579 | 0.0973 | 0.1772 | 0.1469 |
| 20 lettering scenes, whole alpha | 0.1106 | 0.0661 | 0.0764 | 0.0731 |
| 20 lettering scenes, fine detail | 0.1527 | 0.1642 | 0.1523 | 0.1408 |

Depth accounts for much of the gain. The last column is the same training run without it, on the same kind of GPU for the same time (3,412 steps against 3,430).

The drawn scenes use seeds 150000–150059, textures that training did not see, and the generator that made the training scenes. The horse silhouette also occurs in training. Edges are pixels where alpha changes by more than 0.1 in a 7 × 7 neighborhood. Fine detail is what a 9 × 9 opening removes. Hidden background is measured where true alpha exceeds 0.95.

On the [PyMatting lemur](https://github.com/pymatting/pymatting/tree/6d5c4a6bed0e5672abac0bad078e594423ffe4fd/data/lemur), edge error fell from 0.1386 to 0.0818. That photo informed version 1.0, so it is no independent test.

### Limitations

- Fine detail in lettering is slightly worse than in version 1.0 (0.1527 to 0.1642).
- Without depth, the edges of strands are worse than in version 1.0 (0.1490 to 0.1643).
- The photo scores cover animals and generated people. Real portraits, products and other scenes were not measured.
- Close-ups are the weakest photos. On the 14 animal photos where the subject fills more than 60% of the frame, whole alpha error is 0.1197 (version 1.0: 0.2391), and parts of the subject can come out see-through.
- The rebuilt background is blurry behind large subjects.
- The model can still pick up the ground at a subject's feet, or a nearby object. Check the layers one by one.
- Full-size RGB, alpha and fill arrays use memory proportional to image area.

## Reproduce training and verification

Training took 60 minutes on one Tesla T4 on Kaggle, starting from the version 1.0 weights. It made 3,430 steps of eight pictures each: three composites of AM-2K animals and generated people on new backgrounds, two unedited photos and three drawn scenes. The guide correction and the refiner train together, 1,124,505 parameters in total. Photo-Layer-2 and the depth model stay frozen.

The objective combines edge-weighted alpha cross-entropy, alpha gradient error, background L1 error, and the difference between the picture the predicted layers make on a new background and the true one. The published weights are a running average over the steps. No checkpoint was picked by its test score. [Training log](training.json)

```sh
sh data.sh textures
python prepare.py data
hf download Lucasgitguy-co/Photo-Layer-3-TileRefine model.safetensors --revision v1.0 --local-dir v1
python train.py v1/model.safetensors data textures run --steps 8000 --minutes 60
python convert.py run/model.safetensors run
python check.py run textures/lemur.png
python evaluate.py run run/model.safetensors data textures scores.json
python evaluate.py merge evaluation.json --set v2=scores.json
```

Use new directories. `prepare.py` streams about 28 GB and writes 1.5 GB. Training uses CUDA, MPS or the CPU. Conversion and the cross-runtime checks need MLX. To verify the published files directly, run `python check.py . textures/lemur.png`. Conversion verifies all 188 tensors. [Runtime checks](checks.json) cover joins, layer order, dimensions, opacity and preview reconstruction on a photo, a graphic and a photo without depth. The largest recomposition difference was one 8-bit level.

## License and data

Apache-2.0 applies to this release. See [LICENSE](LICENSE), [NOTICE](NOTICE) and the [MIT notice](LICENSE-MIT) for inherited code. The training pictures are not included here.

| Source | Used for | License |
| --- | --- | --- |
| [Photo-Layer-2](https://huggingface.co/Lucasgitguy-co/Photo-Layer-2) with part of [DA3 Small](https://huggingface.co/depth-anything/DA3-SMALL) | Frozen weights | Apache-2.0 |
| [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small) | Depth, downloaded separately | Apache-2.0 |
| [AM-2K](https://huggingface.co/datasets/nobg/am2k-rgba), animal photos with hand-made mattes ([Li et al., IJCV 2021](https://arxiv.org/abs/2010.16188)) | 1,600 for training, 200 for testing | MIT per its agreement, photographers keep their copyright |
| [humans-rgba](https://huggingface.co/datasets/nobg/humans-rgba), generated people | 1,000 for training, 40 for testing | Published as Apache-2.0. The rights of the generator's own training images were not checked |
| [Poly Haven](https://polyhaven.com) panoramas and textures | Backgrounds | CC0 |
| [scikit-image samples](https://scikit-image.org/docs/0.25.x/api/skimage.data.html) | Drawn scenes | Public domain or CC0 |

The loss that judges layers by the picture they make on a new background follows an idea from [FLiTo](https://arxiv.org/abs/2612.29504). FLiTo's weights and code are for non-commercial research only, so none of them were used. The PyMatting photo and its matte are fetched separately for local checks.
