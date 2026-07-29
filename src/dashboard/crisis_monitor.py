"""Integrated Track B QRW Crisis Intelligence dashboard."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dashboard.design_system import COLORS, GLOBAL_CSS, PLOTLY_TEMPLATE, cps_css  # noqa: E402
from src.models.crisis_fingerprinter import CrisisFingerprinter  # noqa: E402
from src.models.crisis_simulator import QRWCrisisSimulator, SCENARIOS  # noqa: E402
from src.models.early_warning import QRWEarlyWarningSystem  # noqa: E402
from src.models.regime_classifier import QRWRegimeClassifier  # noqa: E402


def build_regime_gauge(regime: str, intensity: float) -> go.Figure:
    colors = {
        "NORMAL": COLORS["green"],
        "PRE_CRISIS": COLORS["amber"],
        "CRISIS": COLORS["red"],
    }
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(np.clip(intensity, 0.0, 100.0)),
            number={"font": {"color": colors.get(regime, COLORS["cyan"]), "size": 30}},
            title={"text": f"<b>{regime}</b>", "font": {"size": 12}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": COLORS["dim"]},
                "bar": {"color": colors.get(regime, COLORS["cyan"])},
                "bgcolor": COLORS["panel"],
                "bordercolor": COLORS["border"],
                "steps": [
                    {"range": [0, 33], "color": "rgba(0,230,118,.14)"},
                    {"range": [33, 66], "color": "rgba(255,179,0,.14)"},
                    {"range": [66, 100], "color": "rgba(255,68,68,.14)"},
                ],
                "threshold": {
                    "line": {"color": COLORS["red"], "width": 2},
                    "thickness": 0.7,
                    "value": 70,
                },
            },
        )
    )
    figure.update_layout(
        **{
            **PLOTLY_TEMPLATE,
            "height": 205,
            "margin": {"t": 20, "b": 5, "l": 12, "r": 12},
        }
    )
    return figure


def build_regime_timeline(history: list[dict[str, Any]]) -> go.Figure:
    color_map = {
        "NORMAL": COLORS["green"],
        "PRE_CRISIS": COLORS["amber"],
        "CRISIS": COLORS["red"],
    }
    figure = go.Figure(
        go.Bar(
            x=[item["timestamp"] for item in history],
            y=[1] * len(history),
            marker_color=[color_map.get(item["regime"], COLORS["dim"]) for item in history],
            customdata=[item.get("cps", 0.0) for item in history],
            hovertext=[item["regime"] for item in history],
            hovertemplate="%{x}<br>%{hovertext}<br>CPS=%{customdata:.1f}<extra></extra>",
        )
    )
    figure.update_layout(
        **{
            **PLOTLY_TEMPLATE,
            "height": 90,
            "showlegend": False,
            "yaxis": {"visible": False},
            "margin": {"t": 4, "b": 20, "l": 5, "r": 5},
        }
    )
    return figure


def build_distribution_figure(
    probability: np.ndarray,
    overlay: np.ndarray | None = None,
    overlay_name: str = "Closest analog",
) -> go.Figure:
    probability = np.asarray(probability, dtype=np.float64)
    probability = probability / probability.sum()
    positions = np.arange(len(probability)) - len(probability) // 2
    colors = [
        COLORS["red"] if position < 0 else COLORS["cyan"] if position > 0 else COLORS["text"]
        for position in positions
    ]
    figure = go.Figure(
        go.Bar(
            x=positions,
            y=probability,
            marker_color=colors,
            name="QRW P(x)",
            hovertemplate="position=%{x}<br>P=%{y:.5f}<extra></extra>",
        )
    )
    if overlay is not None:
        reference = np.asarray(overlay, dtype=np.float64)
        reference /= reference.sum()
        reference_positions = np.arange(len(reference)) - len(reference) // 2
        figure.add_trace(
            go.Scatter(
                x=reference_positions,
                y=reference,
                mode="lines",
                name=overlay_name,
                line={"color": COLORS["amber"], "dash": "dash", "width": 2},
            )
        )
    positive = float(probability[positions > 0].sum())
    negative = float(probability[positions < 0].sum())
    if positive > 0.55 or negative > 0.55:
        buy = positive > negative
        figure.add_annotation(
            x=int(len(probability) * (0.2 if buy else -0.2)),
            y=float(probability.max() * 0.82),
            text="↑ BUY pressure" if buy else "↑ SELL pressure",
            showarrow=False,
            font={"color": COLORS["green"] if buy else COLORS["red"]},
        )
    figure.update_layout(
        **PLOTLY_TEMPLATE,
        height=285,
        bargap=0.02,
        xaxis_title="Latent price displacement",
        yaxis_title="P(x)",
        legend={"orientation": "h", "y": -0.22},
    )
    return figure


def build_radar_figure(
    current: np.ndarray,
    references: list[tuple[str, np.ndarray, str]],
) -> go.Figure:
    categories = ["Variance", "|Skew|", "Kurtosis", "Entropy", "|OBI|"]
    vectors = [np.asarray(current, dtype=float)] + [np.asarray(item[1], dtype=float) for item in references]
    transformed = [
        np.array([np.log1p(max(v[0], 0)), abs(v[1]), np.log1p(max(v[2], 0)), v[3], abs(v[4])])
        for v in vectors
    ]
    scale = np.maximum(np.max(np.vstack(transformed), axis=0), 1e-9)
    figure = go.Figure()
    names = [("Current", transformed[0], COLORS["cyan"], "solid")]
    names += [(name, transformed[index + 1], color, "dash") for index, (name, _, color) in enumerate(references)]
    for name, values, color, dash in names:
        normalized = values / scale
        figure.add_trace(
            go.Scatterpolar(
                r=np.r_[normalized, normalized[0]],
                theta=categories + [categories[0]],
                fill="toself" if name == "Current" else None,
                fillcolor="rgba(0,212,255,.08)" if name == "Current" else None,
                line={"color": color, "dash": dash, "width": 2},
                name=name,
            )
        )
    figure.update_layout(
        **PLOTLY_TEMPLATE,
        height=255,
        polar={
            "bgcolor": COLORS["panel"],
            "radialaxis": {"range": [0, 1], "showticklabels": False, "gridcolor": COLORS["border"]},
            "angularaxis": {"gridcolor": COLORS["border"]},
        },
        legend={"orientation": "h", "y": -0.18},
    )
    return figure


def build_obi_figure(values: np.ndarray) -> go.Figure:
    obi = np.asarray(values, dtype=np.float64)
    x = np.arange(len(obi))
    positive = np.where(obi > 0.0, obi, 0.0)
    negative = np.where(obi < 0.0, obi, 0.0)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(x=x, y=positive, fill="tozeroy", line={"color": COLORS["green"]}, name="Buy")
    )
    figure.add_trace(
        go.Scatter(x=x, y=negative, fill="tozeroy", line={"color": COLORS["red"]}, name="Sell")
    )
    figure.add_hline(y=0.5, line={"color": COLORS["dim"], "dash": "dash"})
    figure.add_hline(y=-0.5, line={"color": COLORS["dim"], "dash": "dash"})
    if len(obi):
        figure.add_annotation(
            x=len(obi) - 1,
            y=obi[-1],
            text=f" OBI={obi[-1]:.2f}",
            showarrow=False,
            xanchor="left",
            font={"color": COLORS["cyan"]},
        )
    figure.update_layout(
        **{
            **PLOTLY_TEMPLATE,
            "height": 165,
            "showlegend": False,
            "yaxis": {"range": [-1, 1]},
            "margin": {"t": 10, "b": 20, "l": 30, "r": 55},
        }
    )
    return figure


def build_fan_figure(paths: np.ndarray) -> go.Figure:
    paths = np.asarray(paths, dtype=np.float64)
    figure = go.Figure()
    for path in paths[:: max(1, len(paths) // 100)]:
        figure.add_trace(
            go.Scatter(y=path * 100.0, mode="lines", line={"color": "rgba(0,212,255,.045)", "width": 1}, showlegend=False)
        )
    figure.add_trace(
        go.Scatter(y=np.median(paths, axis=0) * 100.0, name="Median", line={"color": COLORS["cyan"], "width": 2})
    )
    for percentile, name in ((5, "VaR 5th"), (95, "95th")):
        figure.add_trace(
            go.Scatter(
                y=np.percentile(paths, percentile, axis=0) * 100.0,
                name=name,
                line={"color": COLORS["red"], "dash": "dash", "width": 1},
            )
        )
    figure.update_layout(
        **{
            **PLOTLY_TEMPLATE,
            "height": 220,
            "showlegend": False,
            "yaxis_title": "Cum. return (%)",
            "margin": {"t": 10, "b": 25, "l": 38, "r": 8},
        }
    )
    return figure


@st.cache_resource
def load_resources() -> tuple[dict[str, Any], QRWRegimeClassifier, CrisisFingerprinter]:
    config = yaml.safe_load((ROOT / "config/track_b_data.yaml").read_text(encoding="utf-8"))
    classifier = QRWRegimeClassifier.load(ROOT / config["paths"]["model"])
    fingerprinter = CrisisFingerprinter()
    fingerprinter.load_all_fingerprints(ROOT / config["paths"]["fingerprints"])
    return config, classifier, fingerprinter


@st.cache_data
def load_demo_labels(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def initialize_session_state() -> None:
    defaults = {
        "cps": 12.0,
        "regime": "NORMAL",
        "top_analogs": [],
        "regime_history": [],
        "alert_history": [],
        "obi_history": [],
        "amplitude": None,
        "sim_results": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def prepare_demo_state(
    labels: pd.DataFrame,
    classifier: QRWRegimeClassifier,
    fingerprinter: CrisisFingerprinter,
    event: str,
    position: int,
    *,
    history_window: int = 180,
) -> None:
    event_frame = labels[labels["event"] == event].sort_values("timestamp", kind="stable")
    if event_frame.empty:
        return
    position = int(np.clip(position, 0, len(event_frame) - 1))
    history_window = max(int(history_window), 1)
    history = event_frame.iloc[max(0, position - history_window + 1) : position + 1]
    system = QRWEarlyWarningSystem(classifier, fingerprinter, alert_persistence=3)
    if "event_kind" in labels:
        controls = labels[labels["event_kind"] == "control"]
        if len(controls) >= 20:
            system.fit_control_calibration(controls)
    results = []
    for _, row in history.iterrows():
        vector = row[list(classifier.FEATURE_NAMES)].to_numpy(dtype=float)
        results.append(
            system.update_features(vector, timestamp=row["timestamp"])
        )
    current = results[-1]
    top = current["top_analogs"]
    if top:
        probability = np.asarray(
            fingerprinter.fingerprints[top[0]["key"]]["precursor_signature"]["amplitude_mean"]
        )
        st.session_state.amplitude = np.sqrt(probability).astype(np.complex128)
    st.session_state.cps = current["cps"]
    st.session_state.regime = current["regime"]
    st.session_state.top_analogs = top
    st.session_state.regime_history = system.regime_history
    st.session_state.alert_history = system.alert_history
    st.session_state.obi_history = history["obi"].astype(float).tolist()
    st.session_state.current_features = history.iloc[-1][list(classifier.FEATURE_NAMES)].to_numpy(dtype=float)
    st.session_state.last_timestamp = pd.Timestamp(history.iloc[-1]["timestamp"]).isoformat()


def render_crisis_proximity_bar(cps: float) -> None:
    if cps < 30:
        color, label = COLORS["green"], "NORMAL"
    elif cps < 60:
        color, label = COLORS["amber"], "ELEVATED"
    elif cps < 80:
        color, label = COLORS["red"], "HIGH RISK"
    else:
        color, label = COLORS["red"], "⚠ ALERT"
    regime = st.session_state.regime
    analogs = st.session_state.top_analogs
    analog = analogs[0] if analogs else {"name": "—", "similarity": 0.0}
    pulse = "animation:pulse-text 1s infinite alternate;" if cps >= 80 else ""
    st.markdown(
        f"""<div class="top-shell crisis-glow" style="display:grid;grid-template-columns:1fr 1.4fr 1fr;align-items:center;">
        <div><b style="color:{COLORS['cyan']};">⚛ QRW CRISIS INTELLIGENCE</b><br>
        <small style="color:{COLORS['dim']};">Quantum Early Warning System</small></div>
        <div style="text-align:center;"><span style="font:700 2.7rem monospace;color:{color};{pulse}">{cps:.0f}</span>
        <small style="display:block;color:{COLORS['dim']};">CRISIS PROXIMITY SCORE · {label}</small>
        <div style="height:6px;background:{COLORS['border']};border-radius:3px;"><div style="width:{min(cps,100):.0f}%;height:100%;background:linear-gradient(90deg,{COLORS['green']},{COLORS['amber']},{COLORS['red']});"></div></div></div>
        <div style="text-align:right;color:{COLORS['muted']};"><b style="color:{color};">{regime}</b><br>
        <small>{analog['similarity']*100:.0f}% ~ {analog['name'][:24]}</small><br><small>{st.session_state.get('last_timestamp', datetime.now().isoformat())}</small></div>
        </div>""",
        unsafe_allow_html=True,
    )


def render_early_warning_panel(backtest: dict[str, Any] | None = None) -> None:
    st.markdown('<div class="section-header">Regime intensity</div>', unsafe_allow_html=True)
    intensity = {"NORMAL": 15.0, "PRE_CRISIS": 50.0, "CRISIS": 85.0}.get(st.session_state.regime, 15.0)
    st.plotly_chart(build_regime_gauge(st.session_state.regime, intensity), use_container_width=True, key="gauge")
    st.markdown('<div class="section-header">Regime history · 3H</div>', unsafe_allow_html=True)
    if st.session_state.regime_history:
        st.plotly_chart(build_regime_timeline(st.session_state.regime_history), use_container_width=True, key="timeline")
    st.markdown('<div class="section-header">Historical analogs</div>', unsafe_allow_html=True)
    for rank, analog in enumerate(st.session_state.top_analogs[:3], 1):
        percent = int(analog["similarity"] * 100)
        st.markdown(
            f"**{rank}. {analog['name']}** · `{percent}%`  \n"
            f"<span style='color:{COLORS['dim']};font-size:.7rem'>{analog['metadata'].get('crisis_timestamp','—')}</span>",
            unsafe_allow_html=True,
        )
        st.progress(percent)
    # The ranking is shown because the similarity level drives the alert score,
    # not because the top match identifies the crisis ahead. Leave-one-out over
    # the training events found this ordering picks the best analog 0 times in
    # 13, and scenarios built on the top match score worse than ones that ignore
    # it (scripts/analog_selection_audit.py). Read the percentages, not the rank.
    st.caption(
        "Similarity level feeds the alert score. The ranking does not predict "
        "which crisis follows — see reports/track_b/analog_selection_audit.json."
    )
    st.markdown('<div class="section-header">Alert log</div>', unsafe_allow_html=True)
    alerts = st.session_state.alert_history[-8:][::-1]
    lines = []
    for alert in alerts:
        color = COLORS["red"] if alert["is_alert"] else COLORS["green"]
        lines.append(f"<div style='color:{color};font:.66rem monospace;padding:.15rem 0'>{alert['timestamp']} · {alert['message']}</div>")
    st.markdown(f"<div class='alert-log'>{''.join(lines) or 'No alerts yet'}</div>", unsafe_allow_html=True)
    with st.expander("EWS backtest results"):
        if backtest:
            rows = [
                {
                    "Event": item["name"],
                    "Lead (min)": item.get("lead_minutes"),
                    "Recalled": "✓" if item.get("recalled") else "✗",
                }
                for item in backtest.get("events", [])
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption(
                f"Exploratory avg lead: {backtest.get('avg_lead_minutes', 0):.1f} min · "
                f"recall: {backtest.get('recall_rate', 0):.0%}"
            )
        else:
            st.info("Run scripts/backtest_early_warning.py")


def render_distribution_monitor(fingerprinter: CrisisFingerprinter) -> None:
    st.markdown('<div class="section-header">QRW probability amplitude · representative live state</div>', unsafe_allow_html=True)
    amplitude = st.session_state.amplitude
    if amplitude is None:
        st.info("No QRW state available")
        return
    probability = np.abs(np.asarray(amplitude)) ** 2
    analogs = st.session_state.top_analogs
    overlay = None
    overlay_name = "Closest analog"
    if analogs:
        key = analogs[0]["key"]
        overlay = np.asarray(fingerprinter.fingerprints[key]["precursor_signature"]["amplitude_mean"])
        overlay_name = analogs[0]["name"]
    st.plotly_chart(build_distribution_figure(probability, overlay, overlay_name), use_container_width=True, key="distribution")
    feature = np.asarray(st.session_state.current_features, dtype=float)
    chips = "".join(
        f"<div class='metric-chip'><small>{label}</small><strong>{value:.3f}</strong></div>"
        for label, value in zip(("Variance", "Skew", "Kurtosis", "Entropy"), feature[:4])
    )
    st.markdown(f"<div class='metric-strip'>{chips}</div>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Market fingerprint comparison</div>', unsafe_allow_html=True)
    references = []
    palette = [COLORS["amber"], COLORS["purple"]]
    for analog, color in zip(analogs[:2], palette):
        vector = np.asarray(fingerprinter.fingerprints[analog["key"]]["precursor_signature"]["feature_mean"])
        references.append((analog["name"], vector, color))
    normal_reference = np.array([np.median(feature[0:1]), 0.0, 3.0, max(feature[3], 1.0), 0.0])
    references.append(("Normal reference", normal_reference, COLORS["text"]))
    st.plotly_chart(build_radar_figure(feature, references), use_container_width=True, key="radar")
    st.markdown('<div class="section-header">Order-flow imbalance · 3H</div>', unsafe_allow_html=True)
    st.plotly_chart(build_obi_figure(np.asarray(st.session_state.obi_history)), use_container_width=True, key="obi")


def render_scenario_simulator(fingerprints: dict[str, dict[str, Any]]) -> None:
    st.markdown('<div class="section-header">Scenario simulator</div>', unsafe_allow_html=True)
    options = list(SCENARIOS) + list(fingerprints) + ["custom"]

    def label(key: str) -> str:
        if key in SCENARIOS:
            return str(SCENARIOS[key]["label"])
        if key in fingerprints:
            return f"Replay · {fingerprints[key]['name']}"
        return "Custom coin"

    selected = st.radio("Scenario", options, format_func=label, key="sim_scenario", label_visibility="collapsed")
    custom_theta = custom_phi = None
    if selected == "custom":
        custom_theta = st.slider("θ (theta)", 0.05, 1.52, float(np.pi / 4), 0.01)
        custom_phi = st.slider("φ (phi)", -3.14, 3.14, 0.0, 0.05)
    severity = st.slider("Severity", 0.5, 2.0, 1.0, 0.1)
    if st.button("▶ Run simulation", type="primary", use_container_width=True) or st.session_state.sim_results is None:
        simulator = QRWCrisisSimulator(n_steps=50, n_paths=500)
        scenario_key = selected if selected != "custom" else "normal"
        try:
            st.session_state.sim_results = simulator.run_scenario(
                scenario_key,
                severity,
                fingerprints,
                theta=custom_theta,
                phi=custom_phi,
            )
        except ValueError as error:
            st.warning(f"Scenario magnitude is not calibrated: {error}")
            return
    result = st.session_state.sim_results
    if result is None:
        return
    st.plotly_chart(build_fan_figure(result["paths"]), use_container_width=True, key="fan")
    for metric, label_text in (("var_95", "VaR 95%"), ("var_99", "VaR 99%"), ("es_95", "ES 95%"), ("worst", "Worst")):
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;border-bottom:1px solid {COLORS['border']};padding:.2rem 0'><span>{label_text}</span><b style='color:{COLORS['red']}'>{result[metric]*100:.2f}%</b></div>",
            unsafe_allow_html=True,
        )
    scale = result.get("return_scale")
    if scale:
        st.caption(
            f"Magnitude fitted to realized returns · slope {scale['slope']:.4f}, "
            f"intercept {scale['intercept']:+.4f}, horizon {scale['horizon_minutes']}m, "
            f"n={scale['n_observations']} ({scale['method']})"
        )
    with st.expander("Coin parameters"):
        st.code(f"theta = {result['theta']:.5f} rad\nphi   = {result['phi']:.5f} rad")
        st.latex(r"C(\theta,\phi)=\begin{bmatrix}\cos\theta&e^{i\phi}\sin\theta\\e^{-i\phi}\sin\theta&-\cos\theta\end{bmatrix}")


def main() -> None:
    st.set_page_config(page_title="QRW Crisis Intelligence", page_icon="⚛", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
    initialize_session_state()
    if os.environ.get("QRW_DASHBOARD_SMOKE") == "1":
        st.markdown("QRW Crisis Intelligence smoke check ready.")
        return
    try:
        config, classifier, fingerprinter = load_resources()
        labels_path = ROOT / config["paths"]["labels"]
        labels = load_demo_labels(str(labels_path))
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Track B artifacts are not ready: {error}")
        st.stop()

    with st.sidebar:
        st.header("Replay controls")
        event_names = labels["event"].drop_duplicates().tolist()
        event = st.selectbox("Event", event_names)
        event_rows = int((labels["event"] == event).sum())
        position = st.slider("Minute", 0, max(event_rows - 1, 0), max(event_rows - 1, 0))
        auto_refresh = st.toggle("Auto-refresh (60s)", False)
        st.caption("Demo uses precomputed one-minute Track B states.")
        if auto_refresh:
            st.markdown('<meta http-equiv="refresh" content="60">', unsafe_allow_html=True)

    prepare_demo_state(
        labels,
        classifier,
        fingerprinter,
        event,
        position,
        history_window=180,
    )
    st.markdown(cps_css(st.session_state.cps), unsafe_allow_html=True)
    backtest_path = ROOT / config["paths"]["backtest"]
    backtest = json.loads(backtest_path.read_text(encoding="utf-8")) if backtest_path.exists() else None
    render_crisis_proximity_bar(st.session_state.cps)
    left, center, right = st.columns([33, 44, 23])
    with left:
        render_early_warning_panel(backtest)
    with center:
        render_distribution_monitor(fingerprinter)
    with right:
        render_scenario_simulator(fingerprinter.fingerprints)


if __name__ == "__main__":
    main()
