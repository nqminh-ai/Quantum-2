"""Tests for the out-of-sample scenario forecast protocol."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.scenario_validation import (
    SELECTED_VARIANT,
    VARIANTS,
    amplification,
    check_holdout_is_unspent,
    forecast,
    library_constants,
    precursor_returns,
)
from src.models.crisis_simulator import QRWCrisisSimulator, ReturnScale


def _fingerprint(seed: int, precursor_rows: int = 200) -> dict:
    rng = np.random.default_rng(seed)
    calm = rng.normal(-1e-4, 5e-4, precursor_rows)
    crash = rng.normal(-2e-3, 4e-3, 200)
    return {
        "metadata": {"precursor_rows": precursor_rows},
        "realized": {"log_return": np.concatenate([calm, crash]).tolist()},
        "calibrated_coin": {"theta": 1.05, "phi": 1.2, "tail_index": 0.5},
    }


def _simulator() -> QRWCrisisSimulator:
    return QRWCrisisSimulator(n_steps=20, n_paths=300, random_state=5)


def _library_kwargs() -> dict:
    return {
        "library_amplification": 4.0,
        "library_scale": ReturnScale(
            slope=0.4, intercept=-0.001, fit_error=0.1,
            horizon_minutes=20, n_observations=13,
        ),
        "library_coin": {"theta": 1.0, "phi": 1.5, "tail_index": 0.1},
    }


def test_precursor_returns_stop_at_onset() -> None:
    fingerprint = _fingerprint(1, precursor_rows=150)
    assert len(precursor_returns(fingerprint)) == 150


def test_forecast_ignores_the_target_post_onset_data() -> None:
    """The guarantee that makes this a forecast rather than a fit.

    Replacing everything after onset with different numbers must not move the
    result. If it does, the protocol is reading data it would not have had.
    """
    simulator = _simulator()
    target = _fingerprint(2)
    analog = _fingerprint(3)
    rows = target["metadata"]["precursor_rows"]

    tampered = copy.deepcopy(target)
    rng = np.random.default_rng(99)
    tampered["realized"]["log_return"][rows:] = rng.normal(
        0.05, 0.05, len(target["realized"]["log_return"]) - rows
    ).tolist()

    for variant in VARIANTS:
        base = forecast(
            simulator, target, analog,
            variant=variant, horizon=20, **_library_kwargs(),
        )
        moved = forecast(
            simulator, tampered, analog,
            variant=variant, horizon=20, **_library_kwargs(),
        )
        assert base["var_95"] == pytest.approx(moved["var_95"]), variant
        assert base["es_95"] == pytest.approx(moved["es_95"]), variant


def test_amplification_exceeds_one_when_the_crash_is_larger() -> None:
    """A crisis window is more volatile than its run-up, so the ratio is above 1."""
    assert amplification(_simulator(), _fingerprint(4), 20) > 1.0


def test_amplified_variants_scale_the_forecast() -> None:
    simulator = _simulator()
    target, analog = _fingerprint(5), _fingerprint(6)
    raw = forecast(simulator, target, analog, variant="raw", horizon=20)
    scaled = forecast(
        simulator, target, analog,
        variant="amplified_median", horizon=20, library_amplification=5.0,
    )
    assert scaled["amplification_factor"] == 5.0
    assert scaled["var_95"] < raw["var_95"]


def test_amplified_median_requires_a_library_factor() -> None:
    with pytest.raises(ValueError, match="library amplification"):
        forecast(
            _simulator(), _fingerprint(7), _fingerprint(8),
            variant="amplified_median", horizon=20,
        )


def test_unconditional_ignores_the_target_and_the_analog_completely() -> None:
    """The selected variant has no event-specific input, and that is the finding.

    Leave-one-out on the training events showed a matched analog scores 0/13
    while the unmatched median scores 7/13, so the protocol deliberately reads
    nothing about the event it is forecasting. A future change that quietly
    reintroduces target-specific data would make the reported numbers mean
    something different, so the independence is pinned here.
    """
    simulator = _simulator()
    kwargs = dict(variant="unconditional", horizon=20, **_library_kwargs())
    baseline = forecast(simulator, _fingerprint(10), _fingerprint(11), **kwargs)
    for target_seed, analog_seed, rows in ((20, 21, 150), (30, 31, 400)):
        other = forecast(
            simulator,
            _fingerprint(target_seed, precursor_rows=rows),
            _fingerprint(analog_seed),
            **kwargs,
        )
        assert other["var_95"] == pytest.approx(baseline["var_95"])
        assert other["es_95"] == pytest.approx(baseline["es_95"])


def test_unconditional_needs_the_library_constants() -> None:
    with pytest.raises(ValueError, match="library scale and coin"):
        forecast(
            _simulator(), _fingerprint(12), _fingerprint(13),
            variant="unconditional", horizon=20,
        )


def test_unconditional_runs_without_an_analog() -> None:
    """No analog is matched, so none should be required."""
    result = forecast(
        _simulator(), _fingerprint(14), None,
        variant="unconditional", horizon=20, **_library_kwargs(),
    )
    assert result["var_95"] < 0.0
    assert result["es_95"] <= result["var_95"]


def test_matched_variants_still_require_an_analog() -> None:
    with pytest.raises(ValueError, match="matched analog"):
        forecast(
            _simulator(), _fingerprint(15), None,
            variant="raw", horizon=20, **_library_kwargs(),
        )


def test_unknown_variant_is_rejected() -> None:
    with pytest.raises(ValueError, match="variant must be one of"):
        forecast(
            _simulator(), _fingerprint(16), _fingerprint(17),
            variant="whatever", horizon=20, **_library_kwargs(),
        )


def test_library_constants_are_medians_of_the_training_events() -> None:
    simulator = _simulator()
    train = {
        f"event_{index}": {
            **_fingerprint(40 + index),
            "calibrated_coin": {
                "theta": theta, "phi": 1.0, "tail_index": 0.5,
            },
        }
        for index, theta in enumerate((0.6, 1.0, 1.4))
    }
    _, coin = library_constants(simulator, train, 20)
    assert coin["theta"] == pytest.approx(1.0)
    assert coin["phi"] == pytest.approx(1.0)
    assert coin["tail_index"] == pytest.approx(0.5)


def test_library_constants_reject_an_empty_library() -> None:
    with pytest.raises(ValueError, match="at least one training event"):
        library_constants(_simulator(), {}, 20)


def test_holdout_refuses_a_second_scoring(tmp_path) -> None:
    """A holdout answers one question once."""
    destination = tmp_path / "scenario_validation_final_test.json"
    check_holdout_is_unspent(destination, rescore=False)  # unspent: allowed
    destination.write_text(
        json.dumps({"generated_at": "2026-07-29T00:00:00+00:00"}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="already been scored"):
        check_holdout_is_unspent(destination, rescore=False)


def test_holdout_rescore_needs_an_explicit_override(tmp_path) -> None:
    destination = tmp_path / "scenario_validation_final_test.json"
    destination.write_text(json.dumps({"generated_at": "x"}), encoding="utf-8")
    check_holdout_is_unspent(destination, rescore=True)


def test_selected_variant_is_the_one_the_audit_chose() -> None:
    """The holdout may only be spent on the variant training data picked.

    Scoring it on any other variant would make the holdout a selection set.
    """
    audit = Path("reports/track_b/analog_selection_audit.json")
    if not audit.exists():
        pytest.skip("audit checkpoint not built")
    chosen = json.loads(audit.read_text(encoding="utf-8"))["selected_variant"]
    assert chosen == SELECTED_VARIANT
