"""Compatibility module: canonical implementation lives in station_advice."""

from .station_advice import *  # noqa: F401,F403
from . import station_advice as _core

ReceiptBenchmark = _core.StationAdviceBenchmark
ReceiptLedger = _core.StationAdviceBenchmark
ReceiptStore = _core.StationAdviceBenchmark
AdviceBenchmark = _core.StationAdviceBenchmark
Benchmark = _core.StationAdviceBenchmark
evaluate_receipts = _core.evaluate_station_advice
evaluate = _core.evaluate_station_advice
latest_revisions = _core.latest_receipts
receipt_bounds = _core.evaluate_station_advice


def __getattr__(name):
    return _core.compat_symbol(name)
