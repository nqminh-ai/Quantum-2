"""Tests for the leave-one-out protocol selection audit."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.analog_selection_audit import gaps, median_coin, summarize


def test_gaps_are_relative_to_the_realized_magnitude() -> None:
    var_gap, es_gap = gaps(-0.09, -0.11, -0.10, -0.10)
    assert var_gap == pytest.approx(0.10)
    assert es_gap == pytest.approx(0.10)


def test_gaps_survive_a_realized_value_of_zero() -> None:
    """A degenerate event must not divide by zero and poison the median."""
    var_gap, es_gap = gaps(-0.05, -0.05, 0.0, 0.0)
    assert np.isfinite(var_gap) and np.isfinite(es_gap)


def test_median_coin_takes_the_median_not_the_mean() -> None:
    """tail_index runs 0.01 to 3.86 in training, where a mean tracks the tail."""
    fingerprints = [
        {"calibrated_coin": {"theta": 0.5, "phi": 0.0, "tail_index": value}}
        for value in (0.01, 0.02, 0.03, 3.86)
    ]
    coin = median_coin(fingerprints)
    assert coin["tail_index"] == pytest.approx(0.025)
    assert coin["tail_index"] < np.mean([0.01, 0.02, 0.03, 3.86])


def test_summarize_counts_an_event_only_when_both_metrics_pass() -> None:
    pairs = [(0.10, 0.10), (0.10, 0.50), (0.50, 0.10), (0.19, 0.19)]
    stats = summarize(pairs, 0.20)
    assert stats["within_tolerance"] == 2
    assert stats["events"] == 4


def test_summarize_reports_both_median_and_mean_var_gap() -> None:
    """A protocol can have a good median and a few catastrophic events.

    The unmatched-median coin does exactly that in the audit, so hiding the mean
    would hide the failure mode.
    """
    pairs = [(0.10, 0.10), (0.12, 0.12), (0.14, 0.14), (3.00, 3.00)]
    stats = summarize(pairs, 0.20)
    assert stats["median_var_gap"] == pytest.approx(0.13)
    assert stats["mean_var_gap"] > 0.8
