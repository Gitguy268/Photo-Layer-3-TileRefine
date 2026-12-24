"""Relative depth from Depth Anything V2 Small (Apache-2.0), shared by every runtime."""

from functools import lru_cache

import cv2
import numpy as np

REPO = "onnx-community/depth-anything-v2-small"
REVISION = "4472b7362082ad9968fee890ca0f1e5aca36b93d"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@lru_cache(1)
def session():
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    path = hf_hub_download(REPO, "onnx/model.onnx", revision=REVISION)
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def input_size(h, w):
    # Short side 518 as in the original preprocessing. The cap bounds memory on panoramas.
    scale = min(518 / min(h, w), 1036 / max(h, w))
    return tuple(max(14, 14 * round(n * scale / 14)) for n in (h, w))


def normalize(d):
    # Relative depth has no fixed scale. Percentiles give 0 = far, 1 = near for each picture.
    low, high = np.percentile(d, (2, 98))
    return ((d - low) / max(high - low, 1e-6)).clip(0, 1).astype(np.float32)


def estimate(rgb):
    h, w = rgb.shape[:2]
    ih, iw = input_size(h, w)
    small = cv2.resize(rgb, (iw, ih), interpolation=cv2.INTER_AREA if ih < h else cv2.INTER_CUBIC)
    x = ((small - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    net = session()
    out = net.run(None, {net.get_inputs()[0].name: x})[0]
    return cv2.resize(normalize(out.reshape(out.shape[-2:])), (w, h))
