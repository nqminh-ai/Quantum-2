"""The regime model must be fitted on training events only.

Baum-Welch is unsupervised, so fitting on every event is not label leakage in
the supervised sense. It is still a leak that matters: the regime boundaries
would be drawn using the validation and holdout events' dynamics, and every
early-warning number downstream is computed from those boundaries.
"""

from __future__ import annotations

import json

import pytest

from scripts.track_b_phase1 import fit_event_names
from src.models.event_split import build_split_manifest


def _manifest(tmp_path, **overrides):
    """A minimal frozen manifest with the fields fit_event_names reads."""
    payload = {
        "schema_version": "vn_event_split_manifest_v1",
        "event_ids": {
            "development_train": ["crisis_a", "crisis_b"],
            "development_validation": ["crisis_c"],
            "final_test": ["crisis_d"],
        },
        "control_ids": {
            "development_train": ["control_crisis_a_1", "control_crisis_b_1"],
            "development_validation": ["control_crisis_c_1"],
            "final_test": ["control_crisis_d_1"],
        },
        **overrides,
    }
    path = tmp_path / "split_manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


ALL_EVENTS = [
    "crisis_a", "crisis_b", "crisis_c", "crisis_d",
    "control_crisis_a_1", "control_crisis_b_1",
    "control_crisis_c_1", "control_crisis_d_1",
]


@pytest.fixture(autouse=True)
def _unhashed_manifest(monkeypatch):
    """These fixtures are not hash-signed; the hash check is tested elsewhere."""
    monkeypatch.setattr(
        "scripts.track_b_phase1.load_frozen_split",
        lambda path: json.loads(path.read_text(encoding="utf-8"))["event_ids"],
    )


def test_only_training_crises_and_their_controls_are_fitted(tmp_path) -> None:
    fit, held_out = fit_event_names(ALL_EVENTS, _manifest(tmp_path))
    assert fit == {"crisis_a", "crisis_b", "control_crisis_a_1", "control_crisis_b_1"}
    assert held_out == {
        "crisis_c", "crisis_d", "control_crisis_c_1", "control_crisis_d_1"
    }


def test_fit_and_held_out_are_disjoint_and_cover_everything(tmp_path) -> None:
    fit, held_out = fit_event_names(ALL_EVENTS, _manifest(tmp_path))
    assert not fit & held_out
    assert fit | held_out == set(ALL_EVENTS)


def test_a_holdout_control_never_enters_the_fit(tmp_path) -> None:
    """Controls inherit their parent crisis's split, not a name pattern."""
    fit, _ = fit_event_names(ALL_EVENTS, _manifest(tmp_path))
    assert "control_crisis_d_1" not in fit
    assert "control_crisis_c_1" not in fit


def test_a_missing_manifest_refuses_rather_than_fitting_on_everything(tmp_path) -> None:
    """The silent fallback would restore exactly the leak this closes."""
    with pytest.raises(FileNotFoundError, match="Refusing to fit"):
        fit_event_names(ALL_EVENTS, tmp_path / "absent.json")


def test_an_event_in_no_split_is_an_error_not_a_guess(tmp_path) -> None:
    """An unclassifiable event must stop the run, not default to either side."""
    with pytest.raises(ValueError, match="in no split"):
        fit_event_names([*ALL_EVENTS, "crisis_unknown"], _manifest(tmp_path))


def test_events_absent_from_the_data_are_not_invented(tmp_path) -> None:
    """The manifest may list events this run did not import."""
    fit, held_out = fit_event_names(["crisis_a", "crisis_c"], _manifest(tmp_path))
    assert fit == {"crisis_a"}
    assert held_out == {"crisis_c"}


def test_a_manifest_with_no_training_events_yields_an_empty_fit(tmp_path) -> None:
    """The caller raises on this; the filter itself must not silently widen."""
    path = _manifest(
        tmp_path,
        event_ids={
            "development_train": [],
            "development_validation": ["crisis_c"],
            "final_test": ["crisis_d"],
        },
        control_ids={
            "development_train": [],
            "development_validation": ["control_crisis_c_1"],
            "final_test": ["control_crisis_d_1"],
        },
    )
    fit, held_out = fit_event_names(
        ["crisis_c", "crisis_d", "control_crisis_c_1", "control_crisis_d_1"], path
    )
    assert fit == set()
    assert len(held_out) == 4
