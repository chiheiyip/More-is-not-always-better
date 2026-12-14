"""Timestamp-based valid tracking time and export gaps (eye QC)."""
import numpy as np
import pandas as pd

from paper_analysis.teacher.eye import GAP_CUTOFF_S, timestamp_tracking_metrics


def _clock(n: int, rate_hz: float = 240.0, gaps: dict[int, float] | None = None) -> pd.Series:
    """Integer-millisecond timestamps of a regular tracker, with gaps (seconds) inserted after given rows."""
    t = np.arange(n) / rate_hz
    for row, length in (gaps or {}).items():
        t[row + 1:] += length
    return pd.Series(np.floor(t * 1000))


def test_regular_sampling_without_gaps():
    stamps = _clock(2401)
    valid = pd.Series([True] * 1800 + [False] * 601)
    m = timestamp_tracking_metrics(stamps, valid)
    assert m["TimestampStatus"] == "measured"
    assert abs(m["MeanSampleInterval"] - 1 / 240) < 1e-4  # 4/5 ms integer clock averages to 1/240 s
    assert abs(m["ValidTrackingDuration"] - 1800 / 240) < 0.01
    assert m["GapDuration"] == 0 and m["GapCount"] == 0


def test_gaps_are_measured_and_insensitive_to_the_cutoff():
    stamps = _clock(2401, gaps={500: 1.5, 1500: 0.3})
    m = timestamp_tracking_metrics(stamps, pd.Series([True] * 2401))
    assert m["GapCount"] == 2
    assert abs(m["GapDuration"] - 1.8) < 0.003
    for cutoff in ("6", "50", "100"):
        assert abs(m[f"GapDuration_gt{cutoff}ms"] - m["GapDuration"]) < 1e-9
    # Gap time is not tracking time: the valid duration counts samples only.
    assert abs(m["ValidTrackingDuration"] - 2401 / 240) < 0.01


def test_no_threshold_and_explicit_na_reasons():
    stamps = _clock(100, gaps={10: 5.0})  # a long gap does not suppress the values
    assert np.isfinite(timestamp_tracking_metrics(stamps, pd.Series([True] * 100))["ValidTrackingDuration"])
    backwards = pd.Series([0, 4, 8, 6, 12])
    m = timestamp_tracking_metrics(backwards, pd.Series([True] * 5))
    assert np.isnan(m["ValidTrackingDuration"]) and "decreasing" in m["TimestampStatus"]
    m = timestamp_tracking_metrics(pd.Series([0.0, np.nan, 8.0]), pd.Series([True] * 3))
    assert np.isnan(m["GapDuration"]) and "not available" in m["TimestampStatus"]
    repeated = pd.Series([0, 4, 4, 8, 12])
    assert timestamp_tracking_metrics(repeated, pd.Series([True] * 5))["RepeatedTimestamps"] == 1
    assert GAP_CUTOFF_S == 0.012
