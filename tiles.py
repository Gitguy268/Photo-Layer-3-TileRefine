"""Source-resolution refinement and compositing shared by both runtimes."""

import cv2
import numpy as np

TILE = 512
GUIDE = 256


def guides(model, rgb, depth, size):
    h, w = rgb.shape[:2]
    scale = size / max(w, h)
    small = cv2.resize(
        rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
    )
    alpha, bg = model.coarse(small)
    fill = (small + (bg - small) / np.maximum(alpha[..., None], 0.001)).clip(0, 1)
    # A whole-picture pass at a fixed square corrects missed and merged subjects with depth.
    square = [
        cv2.resize(a, (GUIDE, GUIDE), interpolation=mode)
        for a, mode in (
            (rgb, cv2.INTER_AREA),
            (alpha, cv2.INTER_LINEAR),
            (fill, cv2.INTER_LINEAR),
            (depth, cv2.INTER_AREA),
        )
    ]
    shift, tint = model.correct(features(*square))
    alpha, fill = cv2.resize(alpha, (w, h)), cv2.resize(fill, (w, h))
    odds = alpha.clip(0.001, 0.999)
    logits = np.log(odds / (1 - odds)) + cv2.resize(shift, (w, h))
    return 1 / (1 + np.exp(-logits)), (fill + cv2.resize(tint, (w, h))).clip(0, 1)


def features(rgb, alpha, fill, depth):
    # Estimate local color endpoints from confident pixels on each side.
    def endpoint(weight, values, fallback):
        totals = cv2.boxFilter(np.dstack((values * weight[..., None], weight)), -1, (97, 97))
        return (totals[..., :-1] + 0.003 * fallback) / (totals[..., -1:] + 0.003)

    behind = endpoint((1 - alpha) ** 6, np.dstack((rgb, depth)), np.dstack((fill, depth)))
    bg, far = behind[..., :3], behind[..., 3]
    fg = endpoint(alpha**6, rgb, rgb)
    db = np.abs(rgb - bg).mean(2)
    df = np.abs(rgb - fg).mean(2)
    direction = fg - bg
    projection = ((rgb - bg) * direction).sum(2) / ((direction**2).sum(2) + 0.005)
    return np.dstack(
        (alpha - 0.5, rgb, fill, bg, fg, db, df, projection.clip(-1, 2), depth, depth - far)
    )


def windows(h, w, halo):
    # Overlap covers the feature filter and network receptive field. Keep only the cores.
    def axis(n):
        start = 0
        while start < n:
            left = max(0, start - halo)
            end = n if left + TILE >= n else left + TILE - halo
            yield slice(left, left + TILE), slice(start, end), slice(start - left, end - left)
            start = end

    for y, row, iy in axis(h):
        for x, col, ix in axis(w):
            yield (y, x), (row, col), (iy, ix)


def refine(model, rgb, a, fill, depth):
    # Widen uncertain edges to include disconnected wisps and small lettering.
    uncertain = ((a > 0.06) & (a < 0.94)).astype(np.uint8)
    edge = cv2.morphologyEx(
        (a >= 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
    )
    region = cv2.dilate(uncertain | edge, np.ones((97, 97), np.uint8))
    band = cv2.blur(region.astype(np.float32), (33, 33)).clip(0, 1)
    # Protect opaque interiors where a change of texture can resemble a hole.
    interior = cv2.erode(a, np.ones((17, 17), np.uint8))
    floor = ((interior - 0.65) / 0.25).clip(0, 1)
    alpha, plate = a.copy(), fill.copy()
    for box, core, inner in windows(*a.shape, halo=80):
        mix = band[core]
        if not mix.any():
            continue
        x = features(rgb[box], a[box], fill[box], depth[box])
        h, w = x.shape[:2]
        if min(h, w) < TILE:
            x = np.pad(x, ((0, TILE - h), (0, TILE - w), (0, 0)), mode="reflect")
        matte, bg = model.patch(x)
        alpha[core] += mix * (matte[inner] - a[core])
        plate[core] += mix[..., None] * (bg[inner] - fill[core])
    # Where the input matches the inferred plate, keep gaps between strands open.
    floor *= ((np.abs(rgb - plate).max(2) - 0.08) / 0.10).clip(0, 1)
    return np.maximum(alpha, floor).clip(0, 1), plate.clip(0, 1)


def complete(rgb, alpha, fill):
    # Propagate only visible colors into holes, from coarsest scale to finest.
    weight = (1 - cv2.dilate(alpha, np.ones((5, 5), np.uint8))) ** 8
    samples = np.dstack((rgb * weight[..., None], weight))
    levels = []
    while min(samples.shape[:2]) > 2:
        samples = cv2.pyrDown(samples)
        levels.append(samples)
    if not levels:
        return fill
    color = cv2.resize(fill, samples.shape[1::-1])
    for samples in reversed(levels):
        color = cv2.resize(color, samples.shape[1::-1])
        color = (samples[..., :3] + 0.04 * color) / (samples[..., 3:] + 0.04)
    plate = 0.3 * fill + 0.7 * cv2.resize(color, rgb.shape[1::-1])
    # Borrow fine texture from nearby visible regions of similar color.
    smooth = cv2.blur(rgb, (11, 11))
    detail = (rgb - smooth).clip(-0.12, 0.12)
    strength = cv2.erode(weight, np.ones((11, 11), np.uint8))
    for axis, offset in ((1, 64), (0, -64), (1, -128), (0, 128)):
        before, after = slice(None, -abs(offset)), slice(abs(offset), None)
        dst, src = (after, before) if offset > 0 else (before, after)
        if axis == 1:
            dst, src = (slice(None), dst), (slice(None), src)
        match = (1 - 5 * np.abs(plate[dst] - smooth[src]).mean(2)).clip(0, 1)
        plate[dst] += 0.5 * (match * strength[src])[..., None] * detail[src]
    return plate.clip(0, 1)


def decompose(model, rgb, size, estimate=None):
    # estimate maps RGB to depth. Without it the depth channels are zero, as in part of training.
    h, w = rgb.shape[:2]
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    color = np.median(border, axis=0)
    flat = (np.abs(border - color).max(1) < 0.025).mean() >= 0.98 and (
        np.abs(rgb - color).max(2) < 0.025
    ).mean() >= 0.55
    if flat:
        a = np.empty((h, w), np.float32)
        for box, core, inner in windows(h, w, halo=8):
            a[core] = model.graphic(rgb[box], color)[inner]
        fill = np.broadcast_to(color, rgb.shape)
    else:
        depth = estimate(rgb) if estimate else np.zeros((h, w), np.float32)
        a, fill = refine(model, rgb, *guides(model, rgb, depth, size), depth)
        fill = complete(rgb, a, fill)
        # Raise opacity where the estimated background cannot explain a source channel.
        lower = np.maximum(
            (rgb - fill) / np.maximum(1 - fill, 0.001), (fill - rgb) / np.maximum(fill, 0.001)
        ).max(2)
        a = np.maximum(a, lower * np.minimum(1, a * 3))
    # Enforce a feasible straight-alpha pair even when the predicted fill is wrong.
    t = a[..., None]
    bg = fill if flat else rgb + np.minimum(1, 4 * t) * (fill - rgb)
    fg = np.clip(bg + (rgb - bg) / np.maximum(t, 1e-6), 0, 1)
    bg = np.where(t < 0.99999, (rgb - t * fg) / np.maximum(1 - t, 1e-6), bg).clip(0, 1)
    return a, fg, bg, flat
