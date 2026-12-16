"""Hidden app captures compare scene resources with the saved-recording converter.
The test-only legacy encoder supplies the recording form on the second attachment.
"""
from __future__ import annotations

import os
import shutil
import tempfile

import numpy as np
import torch

import caliper
from caliper import _scene, _net_scene, _wire

from test_scene_app import App, Subscriber, Where, keep, read_png, require_scene_renderer

SCENE = "landscape"          # the scene that test_scene_app's Subscriber subscribes to


def log_scene(scene) -> int:
    """Logs the scene; returns its points and image batches."""
    g = torch.Generator().manual_seed(7)
    cloud = torch.randn(400, 3, generator=g) * 0.5
    assert scene.points("cloud", cloud, values=cloud[:, 2], cmap="magma")
    ring = torch.stack([torch.cos(torch.linspace(0, 6.2, 24)), torch.sin(torch.linspace(0, 6.2, 24)),
                        torch.zeros(24)], -1) * 1.5
    assert scene.points("ring", ring, colors=torch.rand(24, 3, generator=g), radii=torch.full((24,), 0.06))
    scene.classes({0: "floor", 1: "wall", 2: "door"})
    blocks = torch.rand(60, 3, generator=g) * 2 - 1 + torch.tensor([0.0, 0.0, 1.2])
    assert scene.points("blocks", blocks, class_ids=torch.randint(0, 3, (60,), generator=g))
    turn = torch.eye(4)
    turn[:3, 3] = torch.tensor([0.0, -3.0, 0.4])
    turn[:3, :3] = torch.tensor([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])     # looks along +y, y down
    scene.transform("rig", matrix=turn)
    scene.camera("rig", width=64, height=48, focal=60.0)
    img = torch.rand(48, 64, 3, generator=g)
    img[:, :32] = torch.tensor([0.9, 0.3, 0.1])
    assert scene.image("rig/rgb", img, opacity=0.8)
    assert scene.image("rig/grey", (torch.rand(12, 16, generator=g) * 255).to(torch.uint8))
    return 5


def scene_where(app):
    line = app.where(SCENE)
    where = Where(line)
    fields = line.split()
    assert "scale_bar" in fields, line
    start = fields.index("scale_bar") + 1
    where.scale_bar = tuple(float(v) for v in fields[start:start + 4])
    return where


def area_of(png, where):
    img = read_png(png)
    scale = where.capture_scale(img)
    ax, ay, aw, ah = np.rint(where.area * np.tile(scale, 2)).astype(int)
    return img[ay:ay + ah, ax:ax + aw], scale


def test_the_piece_form_draws_as_the_per_shape_parts(monkeypatch):
    renderer = require_scene_renderer()
    monkeypatch.setenv("CALIPER_SESSION", "0")
    monkeypatch.setenv("CALIPER_NETIO", "0")
    s = caliper.serve(port=0)
    tmp = tempfile.mkdtemp(prefix="caliper-scene-pieces-")
    sub = None
    try:
        scene = caliper.scene(SCENE, up="+z", units="")
        sub = Subscriber(s.stream_url)
        sub.wait_subscribed()
        log_scene(scene)
        sub.wait_updates({"cloud", "ring", "blocks", "rig/rgb", "rig/grey"})

        frames = {}
        for name in ("form", "parts"):
            if name == "parts":
                import legacy_scene_encoder
                legacy_scene_encoder.install()
                def recorded_frames(self, batch, state):
                    return [_wire.SceneUpdate(self.sub, self.view, batch.seq, batch.stamp_ns,
                                              batch.path, batch.part, batch.arrays, batch.params,
                                              static=batch.static, state=state, axes=batch.axes)]
                monkeypatch.setattr(_net_scene.SubQueue, "frames", recorded_frames)
            # The complete replay still needs a draw event for both encodings.
            ui = f"scene-ready {SCENE} cloud ring blocks rig/rgb rig/grey; where {SCENE}"
            with App(s.stream_url, os.path.join(tmp, name), ui) as app:
                app.require_renderer(renderer)
                where = scene_where(app)
                png = app.capture()
                area, scale = area_of(png, where)
                keep(f"scene-pieces-{name}.png", png)
                frames[name] = (area, where, scale)
        (a, wa, scale), (b, wb, other_scale) = frames["form"], frames["parts"]
        assert np.array_equal(scale, other_scale)
        assert (wa.target_px, wa.distance, wa.azimuth, wa.elevation) == (wb.target_px, wb.distance, wb.azimuth,
                                                                         wb.elevation)
        assert a.shape == b.shape
        assert (wa.area, wa.scale, wa.scale_bar) == (wb.area, wb.scale, wb.scale_bar)
        origin = np.rint(np.asarray(wa.area[:2]) * scale).astype(int)
        band = np.rint(np.asarray(wa.scale_bar) * np.tile(scale, 2)).astype(int) - np.tile(origin, 2)
        x0, y0, x1, y1 = band
        assert 0 <= x0 < x1 <= a.shape[1] and 0 <= y0 < y1 <= a.shape[0]
        scene_drawn = np.any(a != a[0, 0], axis=-1)
        scene_drawn[y0:y1, x0:x1] = False
        assert scene_drawn.any(), "the scene is blank"
        # ImGui draws this UI overlay after the scene. Its font atlas can differ between attachments.
        different = np.any(a != b, axis=-1)
        different[y0:y1, x0:x1] = False
        differ = int(different.sum())
        compared = a.shape[0] * a.shape[1] - (x1 - x0) * (y1 - y0)
        print(f"[scene-pieces-app] {differ} of {compared} scene pixels outside the scale-bar overlay differ")
        assert differ == 0
    finally:
        if sub:
            sub.close()
        s.close()
        for name in list(_scene.SCENES):
            caliper.remove(name)
        shutil.rmtree(tmp, ignore_errors=True)
