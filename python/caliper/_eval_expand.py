"""Batch expansions of a scores ``run.eval`` request: occlusion and the affine grid.

A request with ``reply: "scores"`` and an input of shape ``[1, C, H, W]`` may name one expansion in
``expand``. The run builds the whole batch on the model device, and row 0 is always the input.

``occlude {size, stride, fill}``: each next row sets one ``size`` by ``size`` square to ``fill`` on
every channel. The origins run ``oy`` outer and ``ox`` inner, from 0 to ``H - size`` and ``W - size``
in steps of ``stride``.

``affine {dx, dy, angles, fill}``: one row for each grid point, ``dx`` outer, ``dy`` middle and
``angles`` inner, after row 0, which is the natural input and not a grid point. Engstrom and others,
"Exploring the Landscape of Spatial Robustness" (ICML 2019, arXiv:1712.02779), Section 5, give the
MNIST grid: translations of at most 3 pixels and rotations of at most 30 degrees, with 5, 5 and 31
equally spaced values, and empty space filled with zeros. The paper does not give the resampling,
thus the order follows their reference code (MadryLab/adversarial_spatial, commit a1c9e36,
resnet.py lines 40 to 49): the image is padded by half its size on each side, rotated about its center
with bilinear samples, translated with a separate bilinear resample, and cropped back to its center, with
zero fill. Each row thus takes two resamples. As in that code
(tf.contrib.image.rotate, and tf.contrib.image.transform with -dx and -dy in its matrix), a positive
angle turns the image counterclockwise as displayed, and a positive ``dx`` and ``dy`` move it right
and down. Samples outside the padded image take ``fill``.

``fill`` is in model input space, thus a normalized model takes the normalized value of an empty
pixel.
"""
from __future__ import annotations

import math

__all__ = ["expand"]


def _occlude(x, size: int, stride: int, fill: float):
    import torch
    _, _, height, width = x.shape
    oy = torch.arange(0, height - size + 1, stride, device=x.device)
    ox = torch.arange(0, width - size + 1, stride, device=x.device)
    oy, ox = torch.meshgrid(oy, ox, indexing="ij")
    oy, ox = oy.reshape(-1, 1, 1), ox.reshape(-1, 1, 1)
    rows = torch.arange(height, device=x.device).reshape(1, -1, 1)
    cols = torch.arange(width, device=x.device).reshape(1, 1, -1)
    covered = (rows >= oy) & (rows < oy + size) & (cols >= ox) & (cols < ox + size)
    occluded = torch.where(covered.unsqueeze(1), torch.full((), fill, dtype=x.dtype, device=x.device), x)
    return torch.cat((x, occluded), dim=0)


def _resample(images, theta, fill: float):
    """One bilinear resample of each image by its affine map, with ``fill`` outside the image."""
    import torch.nn.functional as F
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    return F.grid_sample(images - fill, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + fill


def _canvas(x, fill: float):
    """The input padded by half its size on each side, with ``fill``, and the sizes of the canvas.

    As the reference pads a 32-pixel image by 16 on each side, the canvas adds half the height and half the
    width on each side (14 pixels for MNIST), so that content a rotation moves out of the frame stays for
    the translation.
    """
    import torch.nn.functional as F
    height, width = x.shape[-2:]
    pad_h, pad_w = height // 2, width // 2
    canvas = F.pad(x - fill, (pad_w, pad_w, pad_h, pad_h)) + fill
    return canvas, pad_h, pad_w, height + 2 * pad_h, width + 2 * pad_w


def _rotation(degrees: float, canvas_h: int, canvas_w: int):
    """The map of one rotation about the center: the output pixel (u', v'), in pixels from the center with v down,
    samples the input at (c u' - s v', s u' + c v'), as tf.contrib.image.rotate does; affine_grid takes that map in
    coordinates normalized by half the canvas width and half the canvas height."""
    c = math.cos(math.radians(degrees))
    s = math.sin(math.radians(degrees))
    return ((c, -s * canvas_h / canvas_w, 0.0), (s * canvas_w / canvas_h, c, 0.0))


def _shift(tx: float, ty: float, canvas_h: int, canvas_w: int):
    """The map of one translation: the output pixel samples the input at (u' - dx, v' - dy), as the matrix
    [1, 0, -dx, 0, 1, -dy] of tf.contrib.image.transform does."""
    return ((1.0, 0.0, -2.0 * tx / canvas_w), (0.0, 1.0, -2.0 * ty / canvas_h))


def _affine(x, dx: list, dy: list, angles: list, fill: float):
    import torch
    _, channels, height, width = x.shape
    canvas, pad_h, pad_w, canvas_h, canvas_w = _canvas(x, fill)
    rotations = [_rotation(degrees, canvas_h, canvas_w) for degrees in angles]
    shifts = [_shift(tx, ty, canvas_h, canvas_w) for tx in dx for ty in dy]
    rotation = torch.tensor(rotations, dtype=x.dtype, device=x.device)
    shift = torch.tensor(shifts, dtype=x.dtype, device=x.device)
    turned = _resample(canvas.expand(len(angles), channels, canvas_h, canvas_w), rotation, fill)
    moved = _resample(turned.repeat(len(shifts), 1, 1, 1), shift.repeat_interleave(len(angles), dim=0), fill)
    return torch.cat((x, moved[:, :, pad_h:pad_h + height, pad_w:pad_w + width]), dim=0)


def affine_rows(images, triples: list, fill: float):
    """Row ``i`` of ``images`` (shape ``[N, C, H, W]``) transformed by ``triples[i]`` = (dx, dy, degrees), with the
    same pad, rotation, translation, crop and interpolation as the ``affine`` expansion, which shares the
    helpers above. The training script calls it for the random and worst-of-10 transforms of Engstrom and others,
    which draw one transform for each digit."""
    import torch
    channels, height, width = images.shape[1:]
    canvas, pad_h, pad_w, canvas_h, canvas_w = _canvas(images, fill)
    rotation = torch.tensor([_rotation(t[2], canvas_h, canvas_w) for t in triples], dtype=images.dtype, device=images.device)
    shift = torch.tensor([_shift(t[0], t[1], canvas_h, canvas_w) for t in triples], dtype=images.dtype, device=images.device)
    moved = _resample(_resample(canvas, rotation, fill), shift, fill)
    return moved[:, :, pad_h:pad_h + height, pad_w:pad_w + width]


def expand(x, expansion):
    """Return the evaluation batch for input ``x`` of shape ``[1, C, H, W]`` and ``expansion``.

    ``expansion`` is ``None`` (the batch is ``x``) or the pair of the expansion name and its object, as
    ``caliper._interpret_protocol.eval_options`` returns it.
    """
    if expansion is None:
        return x
    kind, spec = expansion
    if kind == "occlude":
        return _occlude(x, int(spec["size"]), int(spec["stride"]), float(spec["fill"]))
    if kind == "affine":
        return _affine(x, [float(v) for v in spec["dx"]], [float(v) for v in spec["dy"]],
                       [float(v) for v in spec["angles"]], float(spec["fill"]))
    raise ValueError(f"unknown expansion {kind!r}")
