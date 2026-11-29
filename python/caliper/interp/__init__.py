"""Live interpretability publication and attribution bridges for the caliper Python package."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._backend import load_backend, make_tiny_backend, make_tiny_sae_backend
    from ._graph import Graph, Tracer
    from ._index import FeatureIndex, LiveFeatureIndex
    from ._sweep import patch_sweep

__all__ = [
    "publish",
    "Graph",
    "Tracer",
    "FeatureIndex",
    "LiveFeatureIndex",
    "patch_sweep",
    "load_backend",
    "make_tiny_backend",
    "make_tiny_sae_backend",
]


def publish(name, tensor):
    """Register a named tensor for read-only use by a derive half."""
    from ._publish import publish as implementation
    return implementation(name, tensor)


def __getattr__(name):
    if name in ("Graph", "Tracer"):
        from ._graph import Graph, Tracer
        return {"Graph": Graph, "Tracer": Tracer}[name]
    if name in ("FeatureIndex", "LiveFeatureIndex"):
        from ._index import FeatureIndex, LiveFeatureIndex
        return {"FeatureIndex": FeatureIndex, "LiveFeatureIndex": LiveFeatureIndex}[name]
    if name == "patch_sweep":
        from ._sweep import patch_sweep
        return patch_sweep
    if name in ("load_backend", "make_tiny_backend", "make_tiny_sae_backend"):
        from ._backend import load_backend, make_tiny_backend, make_tiny_sae_backend
        return {
            "load_backend": load_backend,
            "make_tiny_backend": make_tiny_backend,
            "make_tiny_sae_backend": make_tiny_sae_backend,
        }[name]
    raise AttributeError(name)
