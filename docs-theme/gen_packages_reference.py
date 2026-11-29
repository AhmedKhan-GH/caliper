"""Generate reference/packages-and-dependencies.md during MkDocs builds."""

from __future__ import annotations

import pathlib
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

import generate_packages_reference as gen_pkgs

problems, rendered = gen_pkgs.generate(ROOT)
if problems:
    details = "\n".join(f"  - {p}" for p in problems)
    raise PluginError(f"Failed to generate {gen_pkgs.PAGE_REL}:\n{details}")

with mkdocs_gen_files.open(gen_pkgs.PAGE_REL, "w") as out:
    out.write(rendered)
