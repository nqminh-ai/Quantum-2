"""Tests for the per-minute early-warning dataset and its metrics."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.train_ews import MinuteWindows, scores  # noqa: E402


@pytest.fixture
def dataset(tmp_path):
    """Two ragged events with known onsets, stored the way the builder stores them."""
    lookback, horizon = 4, 3
    lengths = (20, 14)
    generator = np.random.default_rng(1)
    flat = generator.normal(size=(sum(lengths), 5)).astype(np.float32)
    # Mark each bar with its global row index so a window's provenance is visible.
    flat[:, 0] = np.arange(sum(lengths), dtype=np.float32)
    path = tmp_path / "ews.npz"
    np.savez_compressed(
        path,
        flat=flat,
        offsets=np.array([0, lengths[0], sum(lengths)], dtype=np.int64),
        onset=np.array(lengths, dtype=np.int64),
        split=np.array(["train", "validation"]),
        symbol=np.array(["AAAUSDT", "BBBUSDT"]),
        date=np.array(["2020-01-01", "2021-01-01"]),
        lookback=np.array(lookback),
        horizon=np.array(horizon),
        feature_names=np.array(["a", "b", "c", "d", "e"]),
    )
    return MinuteWindows(path)


def test_a_window_never_reaches_into_the_previous_event(dataset) -> None:
    """The series are stored flat, so an unguarded slice would cross events."""
    events, ends, _ = dataset.index("validation")
    windows = dataset.windows(events, ends)
    # Column 0 carries the global row index; every row must belong to event 1.
    first_row_of_event = int(dataset.offsets[1])
    assert (windows[:, :, 0] >= first_row_of_event).all()


def test_every_window_ends_at_its_own_bar_and_looks_only_backwards(dataset) -> None:
    events, ends, _ = dataset.index("train")
    windows = dataset.windows(events, ends)
    for row, end in enumerate(ends):
        expected = np.arange(end - dataset.lookback + 1, end + 1)
        assert np.allclose(windows[row, :, 0], expected)


def test_labels_are_positive_exactly_inside_the_horizon(dataset) -> None:
    events, ends, labels = dataset.index("train")
    onset = int(dataset.onset[0])
    for end, label in zip(ends, labels):
        assert bool(label) == bool(onset - end <= dataset.horizon)


def test_no_sample_sits_at_or_after_onset(dataset) -> None:
    """The series is truncated at onset; labelling a crash as calm is the risk."""
    for split in ("train", "validation"):
        events, ends, _ = dataset.index(split)
        for event, end in zip(events, ends):
            assert end < int(dataset.onset[event])


def test_positives_are_a_small_minority(dataset) -> None:
    _, _, labels = dataset.index("train")
    assert 0 < labels.sum() < len(labels)


def test_a_constant_predictor_does_not_get_free_recall() -> None:
    """A quantile threshold flagged everything on ties and reported 100 percent.

    A model with no signal has to look like one, otherwise the whole comparison
    is meaningless.
    """
    labels = np.zeros(1000, dtype=np.int64)
    labels[:15] = 1
    constant = np.full(1000, 0.5)
    result = scores(labels, constant, 0.01)
    assert result["alert_rate"] == pytest.approx(0.01, abs=1e-3)
    assert result["recall_at_budget"] < 0.2


def test_average_precision_of_a_constant_predictor_equals_the_base_rate() -> None:
    labels = np.zeros(2000, dtype=np.int64)
    labels[:40] = 1
    result = scores(labels, np.full(2000, 0.3), 0.01)
    assert result["average_precision"] == pytest.approx(labels.mean(), abs=1e-6)


def test_a_perfect_predictor_reaches_full_recall_within_budget() -> None:
    labels = np.zeros(1000, dtype=np.int64)
    labels[:5] = 1
    result = scores(labels, labels.astype(float), 0.01)
    assert result["recall_at_budget"] == pytest.approx(1.0)
    assert result["average_precision"] == pytest.approx(1.0)


def test_alert_budget_is_exact_regardless_of_the_score_distribution() -> None:
    labels = np.zeros(5000, dtype=np.int64)
    labels[:50] = 1
    generator = np.random.default_rng(2)
    for prediction in (
        generator.random(5000),
        np.round(generator.random(5000), 1),  # many ties
        np.full(5000, 7.0),                   # all ties
    ):
        assert scores(labels, prediction, 0.02)["alert_rate"] == pytest.approx(
            0.02, abs=1e-3
        )


def test_scores_are_undefined_when_a_split_has_one_class() -> None:
    labels = np.zeros(100, dtype=np.int64)
    result = scores(labels, np.random.default_rng(0).random(100), 0.01)
    assert np.isnan(result["average_precision"])
