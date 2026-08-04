"""The figures read from report artifacts, so the read has to be pinned.

A figure that silently loses a field does not crash -- it draws a slightly
different chart, or drops an arm, and nobody notices until someone is standing
in front of it. These tests fail instead.

They also pin the two places a figure states a number in prose rather than
drawing it, because prose does not get recomputed when the underlying run does.
"""

from __future__ import annotations

import json

import pytest

from scripts.build_figures import DISPLAY, ROOT

REPORTS = ROOT / "reports" / "track_b"


def load(name: str) -> dict:
    path = REPORTS / name
    if not path.exists():
        pytest.skip(f"{name} not built in this checkout")
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_exceedance_figure_finds_every_arm_it_draws() -> None:
    coverage = load("robustness_sweep.json")["coverage_by_level"]
    assert {float(level) for level in coverage} == {0.01, 0.05, 0.10}
    for arms in coverage.values():
        assert {"garch", "climatology", "unconditional"} <= set(arms)


def test_the_interval_figure_finds_a_width_and_a_coverage_per_arm() -> None:
    for arm, value in load("calibrated_intervals_test.json")["results"].items():
        assert {"median_relative_width", "empirical_coverage"} <= set(value["adaptive"])
        assert arm in DISPLAY, f"{arm} would be drawn without a display name"


def test_the_paired_figure_finds_one_forecast_per_event_per_arm() -> None:
    per_event = load("calibrated_intervals_test.json")["per_event"]
    lengths = {len(values) for values in per_event.values()}
    assert lengths == {57}, "an arm with a different length would silently misalign"
    assert {"realized_var_95", "unconditional", "garch"} <= set(per_event)


def test_the_drift_figure_finds_a_split_and_an_onset_on_every_event() -> None:
    report = load("severity_drift.json")
    assert {"spearman_rho", "p_value"} <= set(report["trend_vs_time"]["var_95"])
    for event in report["events"]:
        assert {"onset", "var_95", "split"} <= set(event)
        assert event["split"] in DISPLAY


def test_the_holdout_win_the_figure_annotates_is_the_one_that_was_scored() -> None:
    """The figure recomputes 50 of 57; the report states it. They must agree."""
    import numpy as np

    report = load("calibrated_intervals_test.json")
    per_event = report["per_event"]
    realized = np.array(per_event["realized_var_95"])
    walk = np.abs(np.array(per_event["unconditional"]) - realized) / np.abs(realized)
    garch = np.abs(np.array(per_event["garch"]) - realized) / np.abs(realized)
    drawn = int((walk < garch).sum())

    scored = next(
        row for row in report["prespecified_comparisons"]
        if (row["left"], row["right"]) == ("unconditional", "garch")
    )
    assert drawn == scored["left_closer_on"]


def test_the_architecture_figure_states_the_parameter_counts_the_ladder_measured() -> None:
    """Numbers written into a diagram cannot be recomputed, so pin them here."""
    from src.models.dsqw import ScenarioForecaster

    assert set(load("dsqw_ablation.json")["rungs"]) >= {"dsqw", "direct"}
    for rung, expected in (("dsqw", 20_869), ("direct", 24_103)):
        model = ScenarioForecaster(rung)
        assert sum(p.numel() for p in model.parameters()) == expected, rung
