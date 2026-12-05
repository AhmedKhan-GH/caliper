"""Batch expansions of a scores ``run.eval`` request: occlusion and the affine grid.

A request with ``reply: "scores"`` and an input of shape ``[1, C, H, W]`` may name one expansion in
``expand``. The run builds the whole batch on the model device, and row 0 is always the input.

``occlude {size, stride, fill}``: each next row sets one ``size`` by ``size`` square to ``fill`` on
every channel. The origins run ``oy`` outer and ``ox`` inner, from 0 to ``H - size`` and ``W - size``
in steps of ``stride``.

``affine {dx, dy, angles, fill}``: one row for each grid point, ``dx`` outer, ``dy`` middle and
``angles`` inner. Each row rotates the input about its center by the angle in degrees, then
translates it by ``dx`` and ``dy`` pixels, with one bilinear resample, after Engstrom and others,
"Exploring the Landscape of Spatial Robustness" (ICML 2019, arXiv:1712.02779), Section 3. A
positive angle turns the image counterclockwise as displayed, and a positive ``dx`` and ``dy`` move
it right and down. Samples outside the input take ``fill``.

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


def _affine(x, dx: list, dy: list, angles: list, fill: float):
    import torch
    import torch.nn.functional as F
    _, channels, height, width = x.shape
    thetas = []
    for tx in dx:
        for ty in dy:
            for degrees in angles:
                c = math.cos(math.radians(degrees))
                s = math.sin(math.radians(degrees))
                # The output pixel (u', v'), in pixels from the center with v down, samples the input at
                # R(-angle) (u' - dx, v' - dy); affine_grid takes that map in coordinates normalized by
                # half the width and half the height.
                thetas.append((
                    (c, -s * height / width, -2.0 / width * (c * tx - s * ty)),
                    (s * width / height, c, -2.0 / height * (s * tx + c * ty)),
                ))
    theta = torch.tensor(thetas, dtype=x.dtype, device=x.device)
    count = theta.shape[0]
    grid = F.affine_grid(theta, [count, channels, height, width], align_corners=False)
    shifted = (x - fill).expand(count, channels, height, width)
    moved = F.grid_sample(shifted, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + fill
    return torch.cat((x, moved), dim=0)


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
