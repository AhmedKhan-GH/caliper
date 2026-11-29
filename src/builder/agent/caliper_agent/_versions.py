"""Generated version constants shared with caliper without importing caliper."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from types import ModuleType


def _load_from_path(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_caliper_versions_gen", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load version constants from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_versions_gen() -> ModuleType:
    parents = Path(__file__).resolve().parents
    if len(parents) > 4:
        source_path = parents[4] / "python" / "caliper" / "_versions_gen.py"
        if source_path.is_file():
            return _load_from_path(source_path)

    if len(parents) > 1:
        sibling_path = parents[1] / "caliper" / "_versions_gen.py"
        if sibling_path.is_file():
            return _load_from_path(sibling_path)

    caliper_spec = importlib.util.find_spec("caliper")
    if caliper_spec is not None and caliper_spec.submodule_search_locations:
        for location in caliper_spec.submodule_search_locations:
            candidate = Path(location) / "_versions_gen.py"
            if candidate.is_file():
                return _load_from_path(candidate)

    if caliper_spec is not None:
        gen_spec = importlib.util.find_spec("caliper._versions_gen")
        if gen_spec is not None:
            if gen_spec.origin and Path(gen_spec.origin).is_file():
                return _load_from_path(Path(gen_spec.origin))
            return importlib.import_module("caliper._versions_gen")

    raise ImportError("cannot locate caliper._versions_gen")


_gen = _load_versions_gen()

ABI_EPOCH: int = _gen.ABI_EPOCH
BLUEPRINT_FORMAT: int = _gen.BLUEPRINT_FORMAT
HTTP_API_PREFIX: str = _gen.HTTP_API_PREFIX
PYTHON_PACKAGE: str = _gen.PYTHON_PACKAGE
SDK_VERSION: str = _gen.SDK_VERSION
WIRE_PROTOCOL_MAJOR: int = _gen.WIRE_PROTOCOL_MAJOR

__all__ = [
    "ABI_EPOCH",
    "BLUEPRINT_FORMAT",
    "HTTP_API_PREFIX",
    "PYTHON_PACKAGE",
    "SDK_VERSION",
    "WIRE_PROTOCOL_MAJOR",
]
