"""Track B dashboard figure and smoke tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from src.dashboard.crisis_monitor import (
    build_distribution_figure,
    build_fan_figure,
    build_obi_figure,
    build_radar_figure,
    build_regime_gauge,
    build_regime_timeline,
)


ROOT = Path(__file__).resolve().parents[1]


def test_regime_gauge_has_three_zones() -> None:
    figure = build_regime_gauge("PRE_CRISIS", 50.0)
    assert len(figure.data[0]["gauge"]["steps"]) == 3


def test_regime_timeline_colors_every_observation() -> None:
    history = [
        {"timestamp": "2022-01-01T00:00Z", "regime": "NORMAL", "cps": 10},
        {"timestamp": "2022-01-01T00:01Z", "regime": "CRISIS", "cps": 90},
    ]
    figure = build_regime_timeline(history)
    assert len(figure.data[0]["marker"]["color"]) == 2


def test_distribution_contains_bar_and_overlay() -> None:
    probability = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    figure = build_distribution_figure(probability, probability)
    assert len(figure.data) == 2
    assert figure.data[0].type == "bar"


def test_radar_has_current_and_references() -> None:
    current = np.array([2.0, -0.2, 4.0, 2.0, -0.4])
    figure = build_radar_figure(current, [("Crisis", current * 1.1, "#FFB300")])
    assert len(figure.data) == 2


def test_obi_and_fan_figures_render() -> None:
    assert len(build_obi_figure(np.array([-0.5, 0.2, 0.7])).data) == 2
    assert len(build_fan_figure(np.zeros((10, 20))).data) >= 3


def test_dashboard_smoke() -> None:
    app = AppTest.from_file(str(ROOT / "src/dashboard/crisis_monitor.py"), default_timeout=30)
    app.run()
    assert not app.exception
