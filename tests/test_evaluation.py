import pytest

from evaluation.evaluate import Result, calibrate, metrics


def test_metrics_use_unique_reference_pages_and_fixed_four_slots():
    rows = [
        Result("test", "ru", "a", {"1:2", "1:3"},
               [("1:1", 0.1), ("1:2", 0.2), ("1:2", 0.3), ("1:3", 0.4)], 1),
        Result("test", "en", "b", set(), [("1:2", 0.7)], 1),
    ]
    assert metrics(rows, 0.3) == {
        "Hit@1": 0, "Hit@4": 1, "MRR@4": 0.5,
        "Recall@4": 0.5, "Precision@4": 0.25, "Reject": 1,
    }


def test_calibration_ignores_test_split_and_uses_reference_rank():
    rows = [
        Result("cal", "en", "a", {"2:1"}, [("1:1", 0.1), ("2:1", 0.623)], 1),
        Result("cal", "ru", "b", set(), [("1:1", 0.8)], 1),
        Result("test", "en", "c", {"2:2"}, [("2:2", 0.7)], 1),
    ]
    assert calibrate(rows) == pytest.approx(0.63)
