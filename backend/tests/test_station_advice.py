import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.domain.station_advice import (  # noqa: E402
    BATH,
    BOTH,
    NONE,
    STRIP,
    StationAdviceBenchmark,
    difference_bounds,
    evaluate_station_advice,
    latest_receipts,
    lock_recommendations,
    score_batch_interval,
    train_station_advisor,
)


class StationAdviceTests(unittest.TestCase):
    def test_labels_accept_chinese_and_sets(self):
        from src.domain.station_advice import canonical_advice

        self.assertEqual(canonical_advice("查槽液"), BATH)
        self.assertEqual(canonical_advice("检片"), STRIP)
        self.assertEqual(canonical_advice("两边"), BOTH)
        self.assertEqual(canonical_advice("免查"), NONE)
        self.assertEqual(canonical_advice(["bath", "strip"]), BOTH)

    def test_latest_revision_wins_despite_delivery_order(self):
        receipts = [
            {"change_id": "b1", "station": "检片", "result": "异常", "revision": 1},
            {"change_id": "b1", "station": "检片", "result": "正常", "revision": 3},
            {"change_id": "b1", "station": "检片", "result": "异常", "revision": 2},
        ]
        latest = latest_receipts(receipts)
        self.assertFalse(latest[("b1", STRIP)]["abnormal"])
        self.assertEqual(latest[("b1", STRIP)]["revision"], 3)

    def test_shared_truth_avoids_overwide_correlated_bounds(self):
        # Model says bath, rule says strip.  With both stations missing, the
        # same completion must be used for both hit flags.
        score = score_batch_interval("b", BATH, STRIP)
        self.assertEqual((score["difference_min"], score["difference_max"]), (-1, 1))

        # Bath is known normal, so only none/strip completions remain.  Model
        # cannot hit; rule can hit strip.  Difference is -1 or 0, never +1.
        score = score_batch_interval("b", BATH, STRIP, bath_status=False)
        self.assertEqual((score["difference_min"], score["difference_max"]), (-1, 0))

        # Identical advice always has zero hit-rate difference.
        score = score_batch_interval("b", BOTH, BOTH)
        self.assertEqual((score["difference_min"], score["difference_max"]), (0, 0))

    def test_total_interval_is_sum_of_joint_batch_extrema(self):
        locked = lock_recommendations(
            [{"change_id": "b1"}, {"change_id": "b2"}],
            model_advice=[BATH, BOTH],
            rule_advice=[STRIP, BOTH],
            train=False,
        )
        result = evaluate_station_advice(
            batches=locked,
            statuses={
                "b1": {BATH: True, STRIP: False},
                "b2": {BATH: None, STRIP: None},
            },
        )
        # b1 is fixed +1; b2 has identical advice and contributes 0.
        self.assertEqual(result["difference_count_lower"], 1)
        self.assertEqual(result["difference_count_upper"], 1)
        self.assertEqual(result["total_interval"], [0.5, 0.5])
        bounds = difference_bounds(result)
        self.assertEqual(tuple(bounds), (0.5, 0.5))

    def test_training_uses_only_complete_pre_shift_history(self):
        history = [
            {"change_id": "h1", "temp_c": 21, "conductivity_us_cm": 1100,
             "base_fog_od": 0.18, "mid_density_od": 0.95, "density_spread_od": 0.04,
             "bath_result": "异常", "strip_result": "正常", "ready_at": "2026-11-26 07:30"},
            {"change_id": "h2", "temp_c": 20, "conductivity_us_cm": 900,
             "base_fog_od": 0.24, "mid_density_od": 0.95, "density_spread_od": 0.11,
             "bath_result": "正常", "strip_result": "异常", "ready_at": "2026-11-26 07:40"},
            {"change_id": "h3", "temp_c": 20, "conductivity_us_cm": 950,
             "base_fog_od": 0.18, "mid_density_od": 0.95, "density_spread_od": 0.04,
             "bath_result": "正常", "strip_result": "正常", "ready_at": "2026-11-26 07:50"},
            {"change_id": "late", "bath_result": "异常", "strip_result": "正常",
             "ready_at": "2026-11-26 08:10"},
            {"change_id": "incomplete", "bath_result": "异常"},
        ]
        advisor = train_station_advisor(history, shift_start="2026-11-26 08:00")
        self.assertEqual(advisor.trained_on, 3)
        self.assertEqual(advisor.predict(history[0]), BATH)
        self.assertEqual(advisor.predict(history[1]), STRIP)
        self.assertEqual(advisor.predict(history[2]), NONE)

    def test_advice_is_locked_and_receipt_updates_are_idempotent(self):
        locked = lock_recommendations(
            [{"change_id": "b1"}, {"change_id": "b2"}],
            model_advice={ "b1": BATH, "b2": NONE},
            rule_advice={"b1": STRIP, "b2": NONE},
            train=False,
            locked_at="before-retest",
        )
        digest_before = locked.digest
        benchmark = StationAdviceBenchmark(locked)

        update = benchmark.add_receipt(
            {"change_id": "b1", "station": "bath", "result": "异常", "revision": 1}
        )
        self.assertTrue(update["changed"])
        digest_after_receipt = benchmark.result()["advice_digest"]
        self.assertEqual(digest_before, digest_after_receipt)

        replay = benchmark.add_receipt(
            {"change_id": "b1", "station": "bath", "result": "异常", "revision": 1}
        )
        self.assertFalse(replay["changed"])
        self.assertEqual(benchmark.summary()["missing_receipt_station_count"], 3)

        stale = benchmark.add_receipt(
            {"change_id": "b1", "station": "bath", "result": "正常", "revision": 0}
        )
        self.assertFalse(stale["changed"])
        self.assertTrue(stale.get("stale"))

        correction = benchmark.add_receipt(
            {"change_id": "b1", "station": "bath", "result": "正常", "revision": 2}
        )
        self.assertTrue(correction["changed"])
        # b1 now has bath normal, strip missing: delta can be -1 or 0.
        score = benchmark.batch_score("b1")
        self.assertEqual((score["difference_min"], score["difference_max"]), (-1, 0))
        # Re-running result does not duplicate batches.
        self.assertEqual(len(benchmark.result()["batches"]), 2)

    def test_constructor_accepts_inline_statuses(self):
        benchmark = StationAdviceBenchmark([
            {"change_id": "b1", "model_advice": BOTH, "rule_advice": BATH,
             "bath_status": True, "strip_status": True},
        ])
        # Truth is both: model hits, bath-only rule misses.
        self.assertEqual(benchmark.summary()["total_interval"], [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
