"""Registers static replay assets (<caliper-replay>, MNIST recording, fallback, and WASM views) in MkDocs."""
from __future__ import annotations

import os
from mkdocs.structure.files import File

STATIC_ASSETS = (
    ("web/docs-embed/caliper-replay.js", "assets/caliper-replay/caliper-replay.js"),
    ("examples/mnist/recording/recording.calrec", "assets/caliper-replay/mnist/recording.calrec"),
    ("web/docs-embed/mnist-fallback.png", "assets/caliper-replay/mnist/fallback.png"),
)

WASM_NAMES = (
    "caliper-views-loader.js",
    "caliper-views.js",
    "caliper-views.wasm",
)


def _root(config) -> str:
    return os.path.dirname(os.path.abspath(config.config_file_path))


def _register(files, config, src_abs: str, dest_rel: str) -> None:
    if not os.path.isfile(src_abs):
        raise FileNotFoundError("replay_assets: missing required asset %s" % src_abs)
    f = File(
        path=os.path.basename(src_abs),
        src_dir=os.path.dirname(src_abs),
        dest_dir=config.site_dir,
        use_directory_urls=False,
    )
    f.dest_uri = dest_rel
    f.url = dest_rel
    f.abs_dest_path = os.path.normpath(os.path.join(config.site_dir, dest_rel))
    files.append(f)


def on_files(files, config, **kwargs):
    root = _root(config)
    for src_rel, dest_rel in STATIC_ASSETS:
        _register(files, config, os.path.join(root, src_rel), dest_rel)

    wasm_dir = os.environ.get("CALIPER_WASM_DIR") or os.path.join(root, "python", "caliper", "_web")
    if all(os.path.isfile(os.path.join(wasm_dir, name)) for name in WASM_NAMES):
        for name in WASM_NAMES:
            _register(
                files,
                config,
                os.path.join(wasm_dir, name),
                "assets/caliper-replay/wasm/%s" % name,
            )
    return files
