"""Named device tensors for the existing producer runtime."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import re

from ._codes_gen import INTERPRET_WATCH_CHANGED

_TENSORS = {}
_VERSIONS = {}
_VERSION = 0
_LEASE = ContextVar("caliper_publication_lease", default=None)
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")
# These documented inputs can await their first trace, output, sweep, or example query.
INTERPRETATION_TENSORS = frozenset({
    "trace.counts", "trace.node_i", "trace.node_f", "trace.edge_i", "trace.edge_f",
    "trace.label_text", "trace.probs", "trace.logit_tokens", "trace.logit_label_text",
    "examples.tokens", "examples.activations", "examples.example_ids",
    "examples.valid_tokens", "examples.label_text",
    "output.probs", "output.tokens", "output.label_text",
    "patch.grid", "patch.rows", "patch.cols",
})


class _WatchChanged(RuntimeError):
    code = INTERPRET_WATCH_CHANGED


@dataclass(frozen=True)
class _WatchLease:
    epoch: int
    model: object


def _check_lease(lease):
    """Check ownership under the program lock without model work or service waits."""
    from . import _programs
    current = _programs._STATE["model"]
    if (lease.epoch != _programs._WATCH_EPOCH or
            (current is not None and lease.model is not current)):
        raise _WatchChanged("The watch changed before interpretation publication.")


@contextmanager
def _publication_scope(model=None):
    """Carry the request's watch lifetime through lazy resources and nested traces."""
    from . import _programs
    with _programs._LOCK:
        parent = _LEASE.get()
        if parent is None:
            lease = _WatchLease(_programs._WATCH_EPOCH,
                                _programs._STATE["model"] if model is None else model)
        else:
            if model is not None and parent.model is not None and model is not parent.model:
                raise _WatchChanged("The interpretation model does not own this publication request.")
            lease = _WatchLease(parent.epoch, parent.model if model is None else model)
        _check_lease(lease)
    token = _LEASE.set(lease)
    try:
        yield
    finally:
        _LEASE.reset(token)


def publish(name, tensor):
    """Bind ``name`` to tensor storage for read-only ``live:<name>`` imports."""
    _validate_name(name)
    _publish_many({name: tensor})


def _validate_name(name):
    if not isinstance(name, str) or _NAME.fullmatch(name) is None:
        raise ValueError("a publication name must contain letters, digits, dots, hyphens, or underscores "
                         "and start with a letter, digit, or underscore")


def _publish_many(values, *, versions=None):
    """Admit and replace a complete tensor group under the program lock."""
    global _VERSION
    import torch
    from . import _programs

    detached = {}
    for name, tensor in values.items():
        _validate_name(name)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("publish expects a torch.Tensor")
        detached[name] = tensor.detach()
    with _programs._LOCK:
        lease = _LEASE.get()
        if lease is not None:
            _check_lease(lease)
        model = _programs._STATE["model"]
        for name in detached:
            if model is not None and _model_name(model, name):
                raise ValueError(f"publication {name!r} conflicts with a model tensor")
        _TENSORS.update(detached)
        for name in detached:
            _VERSION += 1
            _VERSIONS[name] = _VERSION
            if versions is not None:
                versions[name] = _VERSION


def _remove_versions(versions):
    """Release the specified publications if their owner still holds the slot."""
    from . import _programs

    with _programs._LOCK:
        for name, version in versions.items():
            if _VERSIONS.get(name) == version:
                del _TENSORS[name]
                del _VERSIONS[name]


def _model_name(model, name):
    """Whether the name belongs to a parameter, buffer, gradient, or module output."""
    parameters = dict(model.named_parameters())
    return (name in parameters or name in dict(model.named_buffers()) or
            (name.endswith(".grad") and name[:-5] in parameters) or
            (name.endswith(".act") and name[:-4] in dict(model.named_modules())))


def _resolve(name):
    return _TENSORS.get(name)


def _clear():
    _TENSORS.clear()
    _VERSIONS.clear()
