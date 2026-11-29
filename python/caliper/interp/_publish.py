"""Alias of caliper._publish for the interpretability package."""
import sys as _sys
from .. import _publish as _impl

_sys.modules[__name__] = _impl
