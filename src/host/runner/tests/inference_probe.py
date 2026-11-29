"""Bounded native launcher fixture with no model or network dependencies."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import sysconfig
import time
import venv


def _load_env_gen(source):
    spec = importlib.util.spec_from_file_location(
        "_caliper_env_gen", Path(source) / "caliper" / "_env_gen.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare(workspace, source, editable):
    """Install the real entry helper and a harmless hosted stand-in."""
    env_gen = _load_env_gen(source)
    workspace = Path(workspace)
    environment = workspace / ".venv"
    venv.EnvBuilder(with_pip=False).create(environment)
    site = Path(sysconfig.get_path("purelib", vars={"base": str(environment),
                                                  "platbase": str(environment)}))
    site.mkdir(parents=True, exist_ok=True)
    root = workspace / "installed-source" if editable else site
    package = root / "caliper" / "interp"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    shutil.copyfile(Path(source) / "caliper" / "_env_gen.py", package.parent / "_env_gen.py")
    shutil.copyfile(Path(source) / "caliper" / "_codes_gen.py", package.parent / "_codes_gen.py")
    shutil.copyfile(Path(source) / "caliper" / "interp" / "_entry.py", package / "_entry.py")
    shutil.copyfile(__file__, package / "_hosted.py")
    if editable:
        (site / "caliper-fixture.pth").write_text(str(root) + "\n")
    for location in (workspace, workspace / "shadow-path"):
        shadow = location / "caliper"
        shadow.mkdir(parents=True)
        (shadow / "__init__.py").write_text('raise RuntimeError("shadow package executed")\n')
    (workspace / "shadow-path" / "script_dependency.py").write_text('VALUE = "script path retained"\n')
    (workspace / "script_probe.py").write_text(
        'import json, os, sys\nimport script_dependency\n'
        'print(json.dumps({"argv": sys.argv[1:], "value": script_dependency.VALUE, '
        f'"prompt_removed": {env_gen.CALIPER_RUN_PROMPT!r} not in os.environ}}))\n')


def main(argv=None):
    """Observe the entry contract without model imports or an inference run."""
    from caliper._env_gen import (
        CALIPER_RUN_INTERVENTIONS,
        CALIPER_RUN_PARAMS,
        CALIPER_RUN_PARENT,
        CALIPER_RUN_PROMPT,
        CALIPER_RUN_RESUME,
        CALIPER_TEST_INFERENCE_HOLD,
    )
    parser = argparse.ArgumentParser()
    for name in ("model", "dictionary", "prompt"):
        parser.add_argument("--" + name, required=True)
    values = vars(parser.parse_args(argv))
    values["prompt_sha256"] = hashlib.sha256(values.pop("prompt").encode("utf-8")).hexdigest()
    params = json.loads(os.environ.get(CALIPER_RUN_PARAMS, "{}"))
    if "prompt" in params:
        params["prompt_sha256"] = hashlib.sha256(params.pop("prompt").encode("utf-8")).hexdigest()
    values.update(original_argv=sys.orig_argv, argv=sys.argv,
                  prompt_removed=CALIPER_RUN_PROMPT not in os.environ,
                  params=params,
                  parent=os.environ.get(CALIPER_RUN_PARENT),
                  resume=os.environ.get(CALIPER_RUN_RESUME),
                  interventions=json.loads(os.environ.get(CALIPER_RUN_INTERVENTIONS, "[]")),
                  executable=sys.executable)
    print(json.dumps(values), flush=True)
    release = os.environ.get(CALIPER_TEST_INFERENCE_HOLD)
    deadline = time.monotonic() + 60  # hang guard: stops a stuck probe, not a speed bar
    while release and Path(release).exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("the native test did not release its inference fixture")
        time.sleep(0.01)


if __name__ == "__main__":
    prepare(sys.argv[1], sys.argv[2], sys.argv[3] == "editable")
