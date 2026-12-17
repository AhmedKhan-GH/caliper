"""Workspace entrypoint for the built-in MNIST demo."""

import os

if os.environ.get("CALIPER_RUN_DIR") or os.environ.get("CALIPER_LOAD_LOG"):
    try:
        import importlib.util as _ilu
        import sys as _sys
        _cls = _sys.modules.get("caliper._launch_stages")
        if _cls is None:
            _sp = _ilu.find_spec("caliper")
            if _sp and _sp.submodule_search_locations:
                _lp = os.path.join(_sp.submodule_search_locations[0], "_launch_stages.py")
                _ms = _ilu.spec_from_file_location("caliper._launch_stages", _lp)
                if _ms and _ms.loader:
                    _cls = _ilu.module_from_spec(_ms)
                    _sys.modules["caliper._launch_stages"] = _cls
                    _ms.loader.exec_module(_cls)
        if _cls is not None:
            _cls.record_python_ready()
            _cls.install_torch_import_hook()
    except Exception:
        pass

from caliper.examples.mnist import main

if __name__ == "__main__":
    main()
