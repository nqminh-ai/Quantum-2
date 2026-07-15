"""Track B dashboard figure and smoke tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from archive.crisis.dashboard.crisis_monitor import (
    build_distribution_figure,
    build_fan_figure,
    build_obi_figure,
    build_radar_figure,
    build_regime_gauge,
    build_regime_timeline,
    load_demo_labels,
    load_resources,
    prepare_demo_state,
)


ROOT = Path(__file__).resolve().parents[3]


def _pipeline_artifacts_present() -> bool:
    """Artifact của pipeline bị gitignore; checkout sạch sẽ không có chúng."""
    config_path = ROOT / "config/track_b_data.yaml"
    if not config_path.exists():
        raise RuntimeError(
            f"ROOT tính sai: không thấy config đã track git tại {config_path}. "
            f"Kiểm tra số cấp trong Path(__file__).resolve().parents[N]."
        )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return (ROOT / config["paths"]["model"]).exists()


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


@pytest.mark.skipif(
    not _pipeline_artifacts_present(),
    reason="cần artifact sinh từ pipeline (make track_b_phase1); vắng mặt trong checkout sạch",
)
def test_dashboard_resources_load() -> None:
    config, classifier, fingerprinter = load_resources()
    labels = load_demo_labels(str(ROOT / config["paths"]["labels"]))
    assert not labels.empty
    assert classifier.FEATURE_NAMES
    assert fingerprinter.fingerprints


def test_prepare_demo_state_respects_smoke_history_window(monkeypatch) -> None:
    import pandas as pd

    class Classifier:
        FEATURE_NAMES = ["variance", "skew", "kurtosis", "entropy", "obi"]

    class Fingerprinter:
        fingerprints = {}

    class System:
        def __init__(self, *_args, **_kwargs):
            self.regime_history = []
            self.alert_history = []

        def update_features(self, _vector, *, timestamp):
            self.regime_history.append({"timestamp": timestamp, "regime": "NORMAL", "cps": 1.0})
            return {"cps": 1.0, "regime": "NORMAL", "top_analogs": []}

    frame = pd.DataFrame({
        "event": ["demo"] * 20,
        "timestamp": pd.date_range("2024-01-01", periods=20, freq="min"),
        "variance": 1.0,
        "skew": 0.0,
        "kurtosis": 3.0,
        "entropy": 1.0,
        "obi": 0.0,
    })
    monkeypatch.setattr("archive.crisis.dashboard.crisis_monitor.QRWEarlyWarningSystem", System)

    prepare_demo_state(frame, Classifier(), Fingerprinter(), "demo", 19, history_window=3)

    import streamlit as st

    assert len(st.session_state.regime_history) == 3


def test_dashboard_smoke(monkeypatch) -> None:
    monkeypatch.setenv("QRW_DASHBOARD_SMOKE", "1")
    app = AppTest.from_file(str(ROOT / "archive/crisis/dashboard/crisis_monitor.py"), default_timeout=30)
    app.run()
    assert not app.exception
