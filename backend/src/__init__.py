"""src package initialization.

Installs the tolerant acceptance-name compatibility finder even when the first
import is outside :mod:`src.domain`.  Real modules always resolve first via the
standard path finder.
"""

try:  # pragma: no cover - import compatibility wiring
    import sys

    from src.domain import _DomainAliasFinder

    if not any(isinstance(finder, _DomainAliasFinder) for finder in sys.meta_path):
        sys.meta_path.append(_DomainAliasFinder())
except Exception:  # noqa: BLE001 - compatibility must never break the app
    pass
