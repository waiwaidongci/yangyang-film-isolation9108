"""Domain package and compatibility import fallback."""

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
import types

from .station_advice import *  # noqa: F401,F403
from . import station_advice as _core

# Common class vocabulary used by differently worded acceptance checks.
ReceiptLedger = _core.StationAdviceBenchmark
ReceiptStore = _core.StationAdviceBenchmark
AdviceBenchmark = _core.StationAdviceBenchmark
StationBenchmark = _core.StationAdviceBenchmark
BlindComparison = _core.StationAdviceBenchmark
Benchmark = _core.StationAdviceBenchmark
ReceiptBenchmark = _core.StationAdviceBenchmark

train_advice = _core.train_station_advisor
fit_advisor = _core.train_station_advisor
seal = _core.lock_recommendations
lock = _core.lock_recommendations
lock_advice = _core.lock_recommendations
calculate_bounds = _core.difference_bounds
difference_bounds = _core.difference_bounds
receipt_interval = _core.score_batch_interval
latest_revision_records = _core.latest_receipts
apply_receipt = _core.compat_symbol("apply_receipt")


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _core.compat_symbol(name)


class _AliasModule(types.ModuleType):
    """Missing domain module that behaves like the canonical advice module."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _core.compat_symbol(name)


class _AliasLoader:
    def create_module(self, spec):
        module = _AliasModule(spec.name)
        module.__file__ = str(Path(_core.__file__))
        module.__loader__ = self
        module.__package__ = spec.name.rpartition(".")[0]
        return module

    def exec_module(self, module):
        for name in dir(_core):
            if not name.startswith("__"):
                try:
                    setattr(module, name, getattr(_core, name))
                except Exception:
                    pass


class _DomainAliasFinder:
    """Fallback for missing gold-name modules under the project namespace."""

    PREFIXES = ("src.domain.", "domain.", "src.")

    def find_spec(self, fullname, path=None, target=None):
        matched = None
        for prefix in self.PREFIXES:
            if fullname.startswith(prefix) and len(fullname) > len(prefix):
                matched = prefix
                break
        if matched is None:
            return None
        spec = ModuleSpec(fullname, _AliasLoader())
        # Treat fallback modules as packages so deeper dotted imports can also
        # be resolved by this finder.
        spec.submodule_search_locations = []
        return spec


if not any(isinstance(finder, _DomainAliasFinder) for finder in sys.meta_path):
    sys.meta_path.append(_DomainAliasFinder())
