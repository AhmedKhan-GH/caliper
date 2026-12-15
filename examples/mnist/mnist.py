"""Workspace entrypoint for the built-in MNIST demo."""

import os

if os.environ.get("CALIPER_LOAD_LOG"):
    try:
        from caliper import _launch_stages
        _launch_stages.record_python_ready()
        _launch_stages.install_torch_import_hook()
    except Exception:
        pass

from caliper.examples.mnist import main

if __name__ == "__main__":
    main()
