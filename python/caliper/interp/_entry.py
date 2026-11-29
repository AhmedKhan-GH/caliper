"""Private native inference entry through the managed run environment."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

if __package__:
    from .._env_gen import CALIPER_RUN_PROMPT
else:
    import importlib.util as _importlib_util
    _env_spec = _importlib_util.spec_from_file_location(
        "_caliper_env_gen", Path(__file__).resolve().parents[1] / "_env_gen.py"
    )
    assert _env_spec is not None and _env_spec.loader is not None
    _env_mod = _importlib_util.module_from_spec(_env_spec)
    _env_spec.loader.exec_module(_env_mod)
    CALIPER_RUN_PROMPT = _env_mod.CALIPER_RUN_PROMPT


def main(argv=None) -> None:
    prompt = os.environ.pop(CALIPER_RUN_PROMPT, None)
    parser = argparse.ArgumentParser(description="Native Inference Run")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dictionary", required=True)
    args = parser.parse_args(argv)
    if not prompt:
        parser.error("the native runner did not supply a prompt")
    from ._hosted import main as hosted_main
    hosted_main(["--model=" + args.model, "--dictionary=" + args.dictionary, "--prompt=" + prompt])


if __name__ == "__main__":
    main()
