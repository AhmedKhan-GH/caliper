"""Picks, hovers and selections in the Caliper app's scene view reach the
script through caliper.serve() (design/scenes.md, "Picking, hover and
selection"), end to end, with nothing on screen.

A script serves a 3-D scene of three points on the x axis, logged static so
that the app receives them when it attaches late with ``caliper --hidden
--url``. The fitted orbit puts the middle point, which sits at the bounds'
centre, at the picture's centre. Separate app attachments let each gesture
finish its readback before the next gesture. The app's UI driver
(``CALIPER_TEST_UI``) moves the pointer to the middle of the scene view,
clicks there, and drags a shift+alt rectangle around it. The script's
``server.events()`` then shows a hover and a pick of the middle point (its
entity, primitive, index, row id and a world position on its disc) and a
selection of that point alone.

Caliper LIB refuses ``items=`` on points, so the linked selections of a scene
are covered by the native test in tests/test_live_net.cpp only.

It needs the app (``CALIPER_TEST_CALIPER_EXE``) and its GPU renderer."""
from __future__ import annotations

import math
import os
import shutil
import tempfile

import numpy as np

import caliper
from caliper import _scene
from caliper._env_gen import CALIPER_NETIO, CALIPER_SESSION
from test_scene_app import App, require_scene_renderer

RADIUS = 0.12
UI = {
    "hover": "hover world 0.5 0.5",
    "pick": "pick world 0.5 0.5",
    "select": "rect world 0.45 0.45 0.55 0.55",
}


def test_picks_hovers_and_selections_in_the_apps_scene_view_reach_the_script(monkeypatch):
    renderer = require_scene_renderer()
    monkeypatch.setenv(CALIPER_SESSION, "0")
    monkeypatch.setenv(CALIPER_NETIO, "0")
    s = caliper.serve(port=0)
    tmp = tempfile.mkdtemp(prefix="caliper-scene-events-")
    try:
        scene = caliper.scene("world", up="+z", units="m")
        positions = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], np.float32)
        assert scene.points("cloud", positions, radii=RADIUS, colors=(255, 80, 80), static=True)
        s.events()
        got = {}

        def received():
            for event in s.events():
                if event["view"] == "world" and event["type"] in UI:
                    got.setdefault(event["type"], event)
            return got.keys() == UI.keys()

        script = "; ".join(["scene-ready world cloud", "where world", *UI.values()])
        with App(s.stream_url, tmp, script, capture=False) as app:
            notify = s.on_event(app.event_received)
            try:
                app.require_renderer(renderer)
                app.where("world")
                app.wait_for(received)
            finally:
                s.remove_event_handler(notify)

        # The hover and the pick: the middle point, index 1, its row id the index (no payload axes),
        # and a position on its disc around the origin.
        for kind in ("hover", "pick"):
            d = got[kind]["detail"]
            assert d["entity"] == "cloud", (kind, d)
            assert d["primitive"] == "points", (kind, d)
            assert d["index"] == 1, (kind, d)
            assert d["row_id"] == 1, (kind, d)
            assert "position" in d, (kind, d)
            assert math.dist(d["position"], (0.0, 0.0, 0.0)) < RADIUS, (kind, d)

        # The rectangle around the picture's centre selects the middle point alone.
        d = got["select"]["detail"]
        assert len(d["entities"]) == 1, d
        e = d["entities"][0]
        assert e["entity"] == "cloud" and e["primitive"] == "points", d
        assert e["indices"] == [1], d
        assert e["row_ids"] == [1], d
        assert "space" not in d, d
    finally:
        s.close()
        for name in list(_scene.SCENES):
            caliper.remove(name)
        shutil.rmtree(tmp, ignore_errors=True)
