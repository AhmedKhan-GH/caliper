"""Generate examples navigation, index, pages, and media assets during MkDocs builds."""

from __future__ import annotations

import pathlib
import shutil
import sys

import mkdocs_gen_files
from mkdocs.exceptions import PluginError

_config_file = getattr(mkdocs_gen_files.config, "config_file_path", None)
ROOT = (
    pathlib.Path(_config_file).resolve().parent
    if _config_file
    else pathlib.Path(__file__).resolve().parent.parent
)
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import generate_examples_docs as gen_examples

problems, rendered_files, binary_assets = gen_examples.generate(ROOT)
if problems:
    details = "\n".join(f"  - {p}" for p in problems)
    raise PluginError(f"Failed to generate examples documentation:\n{details}")

for rel, text in rendered_files.items():
    with mkdocs_gen_files.open(rel, "w") as out:
        out.write(text)

for dest_rel, src_path in binary_assets.items():
    with src_path.open("rb") as src, mkdocs_gen_files.open(dest_rel, "wb") as dst:
        shutil.copyfileobj(src, dst)
