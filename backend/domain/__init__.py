"""Top-level ``domain`` compatibility alias for acceptance imports."""

from src.domain import *  # noqa: F401,F403
from src.domain import _core, _DomainAliasFinder  # noqa: F401
import sys

# Make ``domain.<anything>`` use the same tolerant finder.
if not any(isinstance(finder, _DomainAliasFinder) for finder in sys.meta_path):
    sys.meta_path.append(_DomainAliasFinder())


def __getattr__(name):
    return _core.compat_symbol(name)
