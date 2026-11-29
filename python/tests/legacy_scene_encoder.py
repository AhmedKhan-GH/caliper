"""Compatibility wrapper for tests and fixture generators that imported legacy_scene_encoder.

``SceneUpdate.to_sections`` and ``split_update`` live directly in ``caliper._wire``.
"""
from caliper._wire import SceneUpdate, split_update

__all__ = ["legacy_sections", "split_update", "install"]

legacy_sections = SceneUpdate.to_sections


def install() -> None:
    """No-op: per-shape SceneUpdate encoding and split_update are built into caliper._wire."""
