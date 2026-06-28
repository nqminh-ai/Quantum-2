# Track B — QRW Crisis Intelligence System

## Implementation Plan · Phase-by-Phase (Chi tiết)

> **Timeline:** 8 tuần · **Layers:** 4 · **Tests target:** 97
> **Demo:** Streamlit crisis monitor · **Win condition:** EWS lead time > 15 phút

---

## Tổng kiến trúc hệ thống

```
DATA LAYER:
  data/processed/*.parquet   ← tick data (existing)
  data/crisis_fingerprints/  ← crisis JSON library (NEW)
  data/features/regime_labels.parquet (NEW)

INTELLIGENCE LAYER:
  B1: QRWRegimeClassifier     → NORMAL / PRE_CRISIS / CRISIS
  B2: CrisisFingerprinter     → similarity score vs library
  B3: QRWCrisisSimulator      → biased coin paths
  B4: QRWEarlyWarningSystem   → CPS 0–100, alert, analogs

PRESENTATION LAYER:
  src/dashboard/crisis_monitor.py
  Layout: Top Bar | Left (33%) | Center (44%) | Right (23%)
```

### Layer Dependency

```
B1 (Regime Classifier)
   ↓ phải complete trước
B2 (Crisis Fingerprinter) ← cần B1 để extract features
   ↓
B3 (Crisis Simulator)     ← cần B2 fingerprints để calibrate
B4 (Early Warning)        ← cần B1 + B2 để compute CPS
   ↓
Dashboard                 ← integrate B1+B2+B3+B4
```

### UX Philosophy cho Track B

```
Crisis monitoring tool → UX phải convey URGENCY:
  CPS < 30: calm cyan/green palette
  CPS 30–60: amber tints
  CPS 60–80: red borders glow
  CPS > 80:  entire dashboard pulse red animation
             header: "⚠ CRISIS ALERT" flashing
           
"Emotional design" có chủ đích:
  Người dùng cảm nhận risk level qua màu sắc + animation,
  không cần đọc số.
```

---

## PHASE 0 — Project Setup & Dashboard Shell

**Ngày 1–2 (trước khi bắt đầu layer)**

### 0.1 Cấu trúc thư mục cần tạo

```
data/
└── crisis_fingerprints/     ← NEW directory
    ├── vn_selloff_2022.json
    ├── covid_dump_2020.json
    └── synthetic_crash.json  (fallback)

src/
└── dashboard/
    ├── design_system.py     ← shared với Track A
    └── crisis_monitor.py    ← NEW dashboard (full single-page)

scripts/
├── build_crisis_library.py  ← NEW: build fingerprint DB
├── backtest_early_warning.py← NEW: EWS backtest
└── run_crisis_monitor.sh    ← NEW: launch script
```

### 0.2 Streamlit Config (same as Track A)

```toml
# .streamlit/config.toml
[theme]
base                     = "dark"
primaryColor             = "#00D4FF"
backgroundColor          = "#080C12"
secondaryBackgroundColor = "#0D1420"
textColor                = "#E8F0FA"
font                     = "monospace"
```

### 0.3 Dashboard Shell `src/dashboard/crisis_monitor.py`

```python
import streamlit as st
import plotly.graph_objects as go
from datetime import datetime
from src.dashboard.design_system import COLORS, GLOBAL_CSS, PLOTLY_TEMPLATE

st.set_page_config(
    page_title="QRW Crisis Intelligence",
    page_icon="⚛",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

# Dynamic CSS injection based on CPS level
def inject_cps_css(cps: float):
    if cps < 30:
        tint = "rgba(0,230,118,0.02)"; glow = "#00E676"
    elif cps < 60:
        tint = "rgba(255,179,0,0.03)"; glow = "#FFB300"
    elif cps < 80:
        tint = "rgba(255,68,68,0.05)"; glow = "#FF4444"
    else:
        tint = "rgba(255,68,68,0.10)"; glow = "#FF4444"
    st.markdown(f"""
    <style>
    .stApp {{ background-color: {tint} !important; }}
    .crisis-glow {{
        box-shadow: 0 0 20px {glow}40;
        border-color: {glow} !important;
        {"animation: pulse 1s infinite alternate;" if cps > 80 else ""}
    }}
    @keyframes pulse {{
        from {{ box-shadow: 0 0 10px {glow}40; }}
        to   {{ box-shadow: 0 0 30px {glow}80; }}
    }}
    </style>
    """, unsafe_allow_html=True)

def main():
    # Placeholder CPS (will be replaced in Phase 7)
    cps = st.session_state.get("cps", 12.0)
    inject_cps_css(cps)

    # ── Top Bar (always visible) ──
    render_crisis_proximity_bar(cps)

    # ── Main 3-column layout ──
    col_left, col_center, col_right = st.columns([33, 44, 23])
    with col_left:   render_early_warning_panel()
    with col_center: render_distribution_monitor()
    with col_right:  render_scenario_simulator()

if __name__ == "__main__":
    main()
```

### 0.4 Fingerprint JSON Schema

```json
{
  "name": "vn_selloff_2022",
  "metadata": {
    "date_start": "2022-04-01",
    "date_end": "2022-06-30",
    "asset": "VNINDEX",
    "peak_drawdown_pct": -22.4,
    "duration_hours": 1872,
    "crisis_type": "gradual_selloff",
    "source": "SSI tick data"
  },
  "qrw_signature": {
    "amplitude_mean": [],
    "amplitude_std": [],
    "variance_series": [],
    "skewness_series": [],
    "kurtosis_series": [],
    "entropy_series": [],
    "obi_series": []
  },
  "onset_signature": {
    "t_minus_30min": {"variance": 0.23, "skew": -0.41, "kurt": 3.2, "ent": 4.1},
    "t_minus_15min": {"variance": 0.51, "skew": -0.78, "kurt": 4.8, "ent": 3.6},
    "t_minus_5min":  {"variance": 0.89, "skew": -1.21, "kurt": 6.3, "ent": 3.1}
  },
  "calibrated_coin": {
    "theta": 0.312, "phi": 0.287,
    "calibration_error": 0.031,
    "calibration_date": "2026-06-14"
  }
}
```

### 0.5 Checklist Phase 0

- [ ] Tạo `data/crisis_fingerprints/` directory
- [ ] Tạo template fingerprint JSON files (empty arrays)
- [ ] Tạo `src/dashboard/design_system.py` (share với Track A)
- [ ] Tạo `src/dashboard/crisis_monitor.py` (shell)
- [ ] `streamlit run src/dashboard/crisis_monitor.py` → chạy không lỗi
- [ ] Dark theme + 3-column layout visible

---

## PHASE 1 — Layer B1: Regime Classifier (Backend)

**Tuần 1 · Foundation của toàn Track B**

### 1.1 Lý thuyết

```
QRW variance Var(t) ∝ t² → fast spreading = high vol regime

3 Regime có QRW signature khác nhau:
  Normal:    coin ≈ Hadamard  → symmetric dist, moderate spread
  Pre-crisis: coin biased     → asymmetric dist, one-sided
  Crisis:    coin extreme     → distribution collapse

5 Observable features (mỗi phút):
  f1 = Var_QRW   (variance của probability distribution)
  f2 = Skew_QRW  (skewness)
  f3 = Kurt_QRW  (kurtosis — fat tail indicator)
  f4 = Ent_QRW   (entropy — disorder measure)
  f5 = OBI       (Order Book Imbalance)

Model: Gaussian HMM (hmmlearn)
  n_components = 3 (Normal / Pre-crisis / Crisis)
  covariance_type = "diag"
```

### 1.2 File: `src/models/regime_classifier.py`

```python
import numpy as np
import pandas as pd
from hmmlearn import hmm

class QRWRegimeClassifier:
    """
    Hidden Markov Model trên QRW features để classify market regime.
    Foundation cho toàn bộ Track B.
    """

    REGIME_NAMES = {0: "NORMAL", 1: "PRE_CRISIS", 2: "CRISIS"}
    REGIME_COLORS = {"NORMAL": "#00E676", "PRE_CRISIS": "#FFB300", "CRISIS": "#FF4444"}

    def __init__(self, n_regimes: int = 3, n_iter: int = 100):
        self.n_regimes = n_regimes
        self.model = hmm.GaussianHMM(
            n_components=n_regimes,
            covariance_type="diag",
            n_iter=n_iter,
            random_state=42
        )
        self._fitted = False

    def extract_qrw_features(self, amplitude_series: list) -> np.ndarray:
        """
        Input:  list of QRW amplitude states (complex arrays)
        Output: (T, 5) feature matrix [var, skew, kurt, entropy, obi_placeholder]
        """
        features = []
        for amp in amplitude_series:
            prob      = np.abs(amp) ** 2
            prob      = np.maximum(prob, 1e-12)
            prob      /= prob.sum()
            positions = np.arange(len(prob)) - len(prob) // 2

            mean  = float(np.sum(positions * prob))
            var   = float(np.sum((positions - mean) ** 2 * prob))
            std   = np.sqrt(var + 1e-10)
            skew  = float(np.sum((positions - mean) ** 3 * prob) / (std ** 3 + 1e-10))
            kurt  = float(np.sum((positions - mean) ** 4 * prob) / (std ** 4 + 1e-10))
            ent   = float(-np.sum(prob * np.log(prob + 1e-10)))

            features.append([var, skew, kurt, ent, 0.0])  # OBI=0 placeholder

        return np.array(features)

    def add_obi(self, feature_matrix: np.ndarray, obi_series: np.ndarray) -> np.ndarray:
        """Inject OBI values into feature matrix column 4"""
        result = feature_matrix.copy()
        n = min(len(result), len(obi_series))
        result[:n, 4] = obi_series[:n]
        return result

    def fit(self, amplitude_series: list, obi_series: np.ndarray = None):
        """Train HMM on normal + mixed data"""
        X = self.extract_qrw_features(amplitude_series)
        if obi_series is not None:
            X = self.add_obi(X, obi_series)
        lengths = [len(X)]
        self.model.fit(X, lengths)
        self._fitted = True

    def predict_regime(self, amplitude_series: list, obi_series: np.ndarray = None) -> list:
        """Return regime label per time step"""
        if not self._fitted:
            raise RuntimeError("Call fit() first")
        X = self.extract_qrw_features(amplitude_series)
        if obi_series is not None:
            X = self.add_obi(X, obi_series)
        hidden_states = self.model.predict(X)
        return [self.REGIME_NAMES[s] for s in hidden_states]

    def predict_proba(self, amplitude_series: list) -> np.ndarray:
        """Return (T, n_regimes) posterior probability matrix"""
        X = self.extract_qrw_features(amplitude_series)
        return self.model.predict_proba(X)

    def label_historical_data(self, processed_dir: str, qrw_model) -> pd.DataFrame:
        """
        Chạy qua tất cả data/processed/*.parquet
        Output: DataFrame với column 'regime'
        Lưu vào data/features/regime_labels.parquet
        """
        import os, glob
        parquet_files = glob.glob(os.path.join(processed_dir, "*.parquet"))
        all_records   = []
        for fp in sorted(parquet_files):
            df = pd.read_parquet(fp)
            amplitudes = []
            obi_vals   = []
            step = max(1, len(df) // 500)
            for i in range(30, len(df), step):
                amp = qrw_model.run(df["obi"].values[:i])
                amplitudes.append(amp)
                obi_vals.append(df["obi"].iloc[i])
            regimes = self.predict_regime(amplitudes, np.array(obi_vals))
            for i, (idx, regime) in enumerate(zip(range(30, len(df), step), regimes)):
                all_records.append({
                    "timestamp": df["timestamp"].iloc[idx],
                    "regime":    regime,
                    "file":      os.path.basename(fp),
                })
        result_df = pd.DataFrame(all_records)
        os.makedirs("data/features", exist_ok=True)
        result_df.to_parquet("data/features/regime_labels.parquet", index=False)
        return result_df

    def validate_regime_separation(self, feature_matrix: np.ndarray,
                                   regime_labels: list) -> dict:
        """
        Statistical test: are features different between regimes?
        Returns: {feature: t_stat, p_val} for Normal vs Crisis
        """
        from scipy import stats
        feature_names = ["variance", "skewness", "kurtosis", "entropy", "obi"]
        results = {}
        arr    = np.array(feature_matrix)
        labels = np.array(regime_labels)
        normal_mask = labels == "NORMAL"
        crisis_mask = labels == "CRISIS"
        for i, fname in enumerate(feature_names):
            if normal_mask.sum() < 2 or crisis_mask.sum() < 2:
                results[fname] = {"t_stat": 0, "p_val": 1.0, "significant": False}
                continue
            t_stat, p_val = stats.ttest_ind(
                arr[normal_mask, i],
                arr[crisis_mask, i],
            )
            results[fname] = {
                "t_stat": float(t_stat),
                "p_val":  float(p_val),
                "significant": p_val < 0.05,
            }
        return results
```

### 1.3 Tests: `tests/test_regime_classifier.py`

```python
# 10 tests
import pytest
import numpy as np

def make_amplitude(n=101, bias=0.0):
    amp = np.zeros(n, dtype=complex)
    c = n // 2
    amp[c] = np.sqrt(1 - bias)
    if bias > 0 and c - int(bias*20) >= 0:
        amp[c - int(bias*20)] = np.sqrt(bias)
    amp /= (np.abs(amp)**2).sum() ** 0.5
    return amp

def test_feature_extraction_shape():
    from src.models.regime_classifier import QRWRegimeClassifier
    clf = QRWRegimeClassifier()
    amps = [make_amplitude() for _ in range(10)]
    feat = clf.extract_qrw_features(amps)
    assert feat.shape == (10, 5)

def test_variance_always_positive():
    from src.models.regime_classifier import QRWRegimeClassifier
    clf = QRWRegimeClassifier()
    amps = [make_amplitude(bias=b) for b in [0.0, 0.2, 0.5, 0.8]]
    feat = clf.extract_qrw_features(amps)
    assert (feat[:, 0] >= 0).all()

def test_entropy_always_positive():
    from src.models.regime_classifier import QRWRegimeClassifier
    clf = QRWRegimeClassifier()
    amps = [make_amplitude()]
    feat = clf.extract_qrw_features(amps)
    assert feat[0, 3] > 0

def test_predict_before_fit_raises():
    from src.models.regime_classifier import QRWRegimeClassifier
    clf = QRWRegimeClassifier()
    with pytest.raises(RuntimeError):
        clf.predict_regime([make_amplitude()])

def test_predict_returns_valid_labels():
    from src.models.regime_classifier import QRWRegimeClassifier
    clf = QRWRegimeClassifier()
    amps = [make_amplitude(bias=b) for b in np.linspace(0, 0.8, 30)]
    clf.fit(amps)
    labels = clf.predict_regime(amps[:5])
    valid = {"NORMAL", "PRE_CRISIS", "CRISIS"}
    assert all(l in valid for l in labels)

def test_fit_runs_without_error():
    from src.models.regime_classifier import QRWRegimeClassifier
    clf = QRWRegimeClassifier()
    amps = [make_amplitude(bias=b) for b in np.linspace(0, 0.8, 50)]
    clf.fit(amps)
    assert clf._fitted

def test_high_bias_different_from_low():
    """High-bias amplitude should have different features from low-bias"""
    from src.models.regime_classifier import QRWRegimeClassifier
    clf = QRWRegimeClassifier()
    low  = clf.extract_qrw_features([make_amplitude(bias=0.0)])
    high = clf.extract_qrw_features([make_amplitude(bias=0.8)])
    # At least one feature should differ significantly
    assert not np.allclose(low, high, atol=1e-3)

def test_predict_proba_sums_to_one():
    from src.models.regime_classifier import QRWRegimeClassifier
    clf = QRWRegimeClassifier()
    amps = [make_amplitude(bias=b) for b in np.linspace(0, 0.8, 30)]
    clf.fit(amps)
    proba = clf.predict_proba(amps[:5])
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

def test_n_regimes_configurable():
    from src.models.regime_classifier import QRWRegimeClassifier
    clf = QRWRegimeClassifier(n_regimes=2)
    assert clf.model.n_components == 2

def test_obi_integration():
    from src.models.regime_classifier import QRWRegimeClassifier
    clf = QRWRegimeClassifier()
    amps  = [make_amplitude() for _ in range(5)]
    feat  = clf.extract_qrw_features(amps)
    obi   = np.array([0.1, 0.2, -0.3, 0.5, -0.1])
    feat2 = clf.add_obi(feat, obi)
    assert np.allclose(feat2[:, 4], obi)
```

### 1.4 Dependencies

```bash
pip install hmmlearn scipy
```

### 1.5 Checklist Phase 1

- [ ] `pip install hmmlearn` thành công
- [ ] Tạo `src/models/regime_classifier.py`
- [ ] Tạo `tests/test_regime_classifier.py`
- [ ] `pytest tests/test_regime_classifier.py -v` → 10 tests pass
- [ ] Validate regime separation: t-test p < 0.05 cho variance feature
- [ ] Tổng: 61 + 10 = **71 tests pass**

---

## PHASE 2 — Left Panel B1: Regime Display UI

**Tuần 1–2 · Render B1 trong crisis_monitor.py**

### 2.1 Component: Regime Gauge + Timeline

```
Left Panel (33% width):

┌─────────────────────────────────────┐
│  REGIME INTENSITY     [Gauge 220px] │
│  Semicircular: 0–100               │
│  0–33: Normal (green)              │
│  33–66: Pre-crisis (amber)         │
│  66–100: Crisis (red)              │
│  Current: 45.2 → PRE-CRISIS        │
└─────────────────────────────────────┘

┌─────────────────────────────────────┐
│  REGIME HISTORY (last 3h) [150px]  │
│  Horizontal bar per minute          │
│  Green/Yellow/Red segments          │
│  Hover: "14:23 — PRE_CRISIS 82%"   │
└─────────────────────────────────────┘

┌─────────────────────────────────────┐
│  HISTORICAL ANALOGS [200px]         │
│  ① VN-Index Selloff 2022            │
│    [████████░░] 78%                 │
│    Apr 21, 2022 — Gradual selloff   │
│  ② COVID Flash (Mar 12, 2020) 61%  │
│  ③ China Rate Shock (Aug 2015) 44% │
└─────────────────────────────────────┘

┌─────────────────────────────────────┐
│  ALERT LOG (scrollable, 150px)      │
│  [14:23:12] ⚠ CPS spike to 74.3   │
│  [13:51:03] ✓ Regime: NORMAL       │
└─────────────────────────────────────┘
```

### 2.2 Code: `render_early_warning_panel()`

```python
def render_early_warning_panel():
    regime = st.session_state.get("regime", "NORMAL")
    regime_intensity = {"NORMAL": 15.0, "PRE_CRISIS": 50.0, "CRISIS": 85.0}[regime]

    # ── Regime Gauge ──
    st.markdown('<div class="section-header">REGIME INTENSITY</div>', unsafe_allow_html=True)
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=regime_intensity,
        domain={"x": [0, 1], "y": [0, 1]},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#4A6080"},
            "bar":  {"color": "#00D4FF"},
            "bgcolor": "#0D1420",
            "borderwidth": 1,
            "bordercolor": "#1C2A3D",
            "steps": [
                {"range": [0, 33],   "color": "rgba(0,230,118,0.15)"},
                {"range": [33, 66],  "color": "rgba(255,179,0,0.15)"},
                {"range": [66, 100], "color": "rgba(255,68,68,0.15)"},
            ],
            "threshold": {
                "line": {"color": "#FF4444", "width": 2},
                "thickness": 0.75, "value": 70
            }
        },
        title={"text": f"<b>{regime}</b>", "font": {"color": "#8FA3BE", "size": 14}},
        number={"font": {"color": "#00D4FF", "family": "JetBrains Mono"}}
    ))
    fig_gauge.update_layout(**PLOTLY_TEMPLATE, height=220, margin=dict(t=20, b=10, l=10, r=10))
    st.plotly_chart(fig_gauge, use_container_width=True)

    # ── Regime History Timeline ──
    st.markdown('<div class="section-header">REGIME HISTORY (3H)</div>', unsafe_allow_html=True)
    history = st.session_state.get("regime_history", [])
    if history:
        colors_map = {"NORMAL": "#00E676", "PRE_CRISIS": "#FFB300", "CRISIS": "#FF4444"}
        times   = [h["timestamp"] for h in history]
        regimes = [h["regime"] for h in history]
        colors  = [colors_map.get(r, "#4A6080") for r in regimes]
        fig_timeline = go.Figure(go.Bar(
            x=times, y=[1] * len(times),
            marker_color=colors, hovertext=regimes,
            hovertemplate="%{x}<br>%{hovertext}<extra></extra>"
        ))
        fig_timeline.update_layout(
            **PLOTLY_TEMPLATE, height=80,
            showlegend=False, yaxis=dict(visible=False),
            margin=dict(t=0, b=0, l=0, r=0)
        )
        st.plotly_chart(fig_timeline, use_container_width=True)

    # ── Historical Analogs ──
    st.markdown('<div class="section-header">HISTORICAL ANALOGS</div>', unsafe_allow_html=True)
    analogs = st.session_state.get("top_analogs", [
        {"name": "VN-Index Selloff 2022", "similarity": 0.78, "date": "Apr 21, 2022",
         "desc": "Gradual selloff, -5.2% over 4h"},
        {"name": "COVID Flash (Mar 2020)", "similarity": 0.61, "date": "Mar 12, 2020",
         "desc": "Panic sell, circuit breaker triggered"},
        {"name": "China Rate Shock",       "similarity": 0.44, "date": "Aug 2015",
         "desc": "Contagion from CN markets"},
    ])
    for i, analog in enumerate(analogs[:3]):
        pct  = int(analog["similarity"] * 100)
        rank = ["①", "②", "③"][i]
        bar  = "█" * (pct // 10) + "░" * (10 - pct // 10)
        st.markdown(f"""
        <div style="padding:0.5rem 0; border-bottom:1px solid #1C2A3D;">
            <div style="font-family:'JetBrains Mono'; font-size:0.8rem; color:#E8F0FA;">
                {rank} {analog['name']}
            </div>
            <div style="font-family:'JetBrains Mono'; font-size:0.75rem; color:#00D4FF;">
                {bar} {pct}%
            </div>
            <div style="font-size:0.68rem; color:#4A6080;">
                {analog['date']} — {analog.get('desc', '')}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Alert Log ──
    st.markdown('<div class="section-header">ALERT LOG</div>', unsafe_allow_html=True)
    alerts = st.session_state.get("alert_history", [])
    for alert in alerts[-5:][::-1]:
        icon  = "⚠" if alert.get("is_alert") else "✓"
        color = "#FF4444" if alert.get("is_alert") else "#00E676"
        st.markdown(f"""
        <div style="font-family:'JetBrains Mono'; font-size:0.68rem; color:{color};
                    padding:0.2rem 0;">
            [{alert.get('time', '—')}] {icon} {alert.get('message', '')}
        </div>
        """, unsafe_allow_html=True)
```

### 2.3 Checklist Phase 2

- [ ] `render_early_warning_panel()` implemented
- [ ] Regime gauge semicircular với 3 color zones
- [ ] Regime history bar chart (colored per regime)
- [ ] Historical analogs list với progress bars
- [ ] Alert log scrollable, color-coded
- [ ] `st.session_state` keys initialized với defaults

---

## PHASE 3 — Layer B2: Crisis Fingerprinter (Backend)

**Tuần 3 · Core research contribution**

### 3.1 Data Collection Strategy

```
Priority 1: VN-Index data (SSI/VCBS API)
  - Window: 2022-04-01 → 2022-06-30
  - Format: tick CSV / LOB parquet

Priority 2: Binance BTC/USDT (nếu VN data khó)
  - 2022-05-09 (LUNA collapse)
  - Free API, easy to download
  
Priority 3: Synthetic crisis (backup)
  - Generate với biased QRW coin
  - Label clearly as "synthetic" trong paper
```

### 3.2 File: `src/models/crisis_fingerprinter.py`

```python
import numpy as np
import pandas as pd
import json
import os
from typing import Optional
from src.models.regime_classifier import QRWRegimeClassifier

class CrisisFingerprinter:
    """
    Extract, store, and compare QRW signatures of historical crisis events.
    Core contribution of Track B.
    """

    def __init__(self, qrw_model, regime_classifier: QRWRegimeClassifier):
        self.qrw        = qrw_model
        self.rc         = regime_classifier
        self.fingerprints = {}  # name → fingerprint dict

    def extract_fingerprint(self, crisis_df: pd.DataFrame,
                             name: str, metadata: dict) -> dict:
        """
        Run QRW pipeline on crisis data, extract QRW signature.
        Reuses FULL existing pipeline (phase2/phase3 scripts).
        """
        amplitudes = []
        step = max(1, len(crisis_df) // 500)
        for i in range(30, len(crisis_df), step):
            amp = self.qrw.run(crisis_df["obi"].values[:i])
            amplitudes.append(amp)

        amp_array  = np.array([np.abs(a)**2 for a in amplitudes])
        amp_mean   = amp_array.mean(axis=0)
        amp_std    = amp_array.std(axis=0)

        features = self.rc.extract_qrw_features(amplitudes)
        var_series  = features[:, 0].tolist()
        skew_series = features[:, 1].tolist()
        kurt_series = features[:, 2].tolist()
        ent_series  = features[:, 3].tolist()
        obi_series  = crisis_df["obi"].values[30::step][:len(amplitudes)].tolist()

        # Onset signature: features at T-30min, T-15min, T-5min
        n = len(features)
        onset_30 = features[max(0, n - 30), :]
        onset_15 = features[max(0, n - 15), :]
        onset_5  = features[max(0, n - 5), :]

        def feat_to_dict(f):
            return {"variance": f[0], "skew": f[1], "kurt": f[2], "ent": f[3]}

        fp = {
            "name": name,
            "metadata": metadata,
            "qrw_signature": {
                "amplitude_mean": amp_mean.tolist(),
                "amplitude_std":  amp_std.tolist(),
                "variance_series":  var_series,
                "skewness_series":  skew_series,
                "kurtosis_series":  kurt_series,
                "entropy_series":   ent_series,
                "obi_series":       obi_series,
            },
            "onset_signature": {
                "t_minus_30min": feat_to_dict(onset_30),
                "t_minus_15min": feat_to_dict(onset_15),
                "t_minus_5min":  feat_to_dict(onset_5),
            },
            "calibrated_coin": {"theta": None, "phi": None}  # filled by B3
        }
        return fp

    def save_fingerprint(self, name: str, fingerprint: dict,
                          fingerprint_dir: str = "data/crisis_fingerprints"):
        os.makedirs(fingerprint_dir, exist_ok=True)
        path = os.path.join(fingerprint_dir, f"{name}.json")
        with open(path, "w") as f:
            json.dump(fingerprint, f, indent=2)
        self.fingerprints[name] = fingerprint

    def load_all_fingerprints(self, fingerprint_dir: str = "data/crisis_fingerprints"):
        import glob
        for fp_path in glob.glob(os.path.join(fingerprint_dir, "*.json")):
            name = os.path.splitext(os.path.basename(fp_path))[0]
            with open(fp_path) as f:
                self.fingerprints[name] = json.load(f)

    def compute_similarity(self, current_features: np.ndarray,
                            fingerprint: dict,
                            method: str = "cosine") -> float:
        """
        Compute similarity between current market and a fingerprint.
        Returns: similarity score [0, 1]
        """
        fp_amp = np.array(fingerprint["qrw_signature"]["amplitude_mean"])
        fp_features = np.array([
            np.var(fp_amp),
            float(pd.Series(fp_amp).skew()),
            float(pd.Series(fp_amp).kurt()),
            float(-np.sum(fp_amp * np.log(fp_amp + 1e-10))),
            np.mean(fingerprint["qrw_signature"].get("obi_series", [0]))
        ])

        if method == "cosine":
            norm_c = np.linalg.norm(current_features) + 1e-10
            norm_f = np.linalg.norm(fp_features) + 1e-10
            return float(np.dot(current_features, fp_features) / (norm_c * norm_f))

        elif method == "wasserstein":
            from scipy.stats import wasserstein_distance
            cur_dist = np.abs(current_features) / (np.abs(current_features).sum() + 1e-10)
            fp_dist  = np.abs(fp_features) / (np.abs(fp_features).sum() + 1e-10)
            dist = wasserstein_distance(cur_dist, fp_dist)
            return float(1.0 / (1.0 + dist))

        elif method == "combined":
            s_cos = self.compute_similarity(current_features, fingerprint, "cosine")
            s_was = self.compute_similarity(current_features, fingerprint, "wasserstein")
            return 0.6 * s_cos + 0.4 * s_was

        return 0.0

    def get_top_similar_crisis(self, current_features: np.ndarray,
                                n: int = 3,
                                method: str = "combined") -> list:
        """Return top-N most similar historical crisis events"""
        scores = {}
        for name, fp in self.fingerprints.items():
            try:
                scores[name] = self.compute_similarity(current_features, fp, method)
            except Exception:
                scores[name] = 0.0
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for name, score in sorted_items[:n]:
            fp  = self.fingerprints[name]
            results.append({
                "name":       fp.get("metadata", {}).get("date_start", name) + " — " + fp["name"],
                "similarity": score,
                "metadata":   fp.get("metadata", {}),
            })
        return results
```

### 3.3 Script: `scripts/build_crisis_library.py`

```python
#!/usr/bin/env python
"""
Build crisis fingerprint library.
Usage:
  python scripts/build_crisis_library.py --source vnindex_2022 --output data/crisis_fingerprints/vn_selloff_2022.json
"""
import argparse
import pandas as pd
from src.models.qrw_core import QRWCore
from src.models.regime_classifier import QRWRegimeClassifier
from src.models.crisis_fingerprinter import CrisisFingerprinter

def build_synthetic_fingerprint(name, crisis_type="gradual_selloff"):
    """Fallback: generate synthetic crisis fingerprint using biased QRW"""
    import numpy as np
    # Generate synthetic tick data with OBI bias
    n = 5000
    obi_bias = -0.4 if crisis_type == "gradual_selloff" else -0.8
    obi = np.random.normal(obi_bias, 0.15, n).clip(-1, 1)
    price = 1000.0
    prices = [price]
    for o in obi:
        price *= (1 + o * 0.001 + np.random.normal(0, 0.002))
        prices.append(price)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2022-04-01", periods=n, freq="1s"),
        "price": prices[:n],
        "obi": obi,
        "volume": np.random.lognormal(10, 1, n),
    })
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Data source name")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    qrw = QRWCore()
    rc  = QRWRegimeClassifier()
    fp_builder = CrisisFingerprinter(qrw, rc)

    if args.synthetic:
        df = build_synthetic_fingerprint(args.source)
    else:
        df = pd.read_parquet(f"data/processed/{args.source}.parquet")

    metadata = {
        "date_start": str(df["timestamp"].min().date()),
        "date_end":   str(df["timestamp"].max().date()),
        "source":     args.source,
        "synthetic":  args.synthetic,
        "crisis_type": "gradual_selloff",
    }
    fp   = fp_builder.extract_fingerprint(df, args.source, metadata)
    name = args.source
    fp_builder.save_fingerprint(name, fp)
    print(f"Fingerprint saved: {args.output}")
    print(f"  Amplitude length: {len(fp['qrw_signature']['amplitude_mean'])}")
    print(f"  Variance series:  {len(fp['qrw_signature']['variance_series'])} points")
```

### 3.4 Tests: `tests/test_crisis_fingerprinter.py`

```python
# 8 tests
def test_fingerprint_has_required_keys(): ...    # name, metadata, qrw_signature, onset_signature
def test_amplitude_mean_is_probability(): ...    # sums to ≈1.0
def test_save_and_load_roundtrip(): ...          # JSON roundtrip
def test_cosine_similarity_range(): ...          # [0, 1]
def test_identical_features_similarity_1(): ...  # same input → sim ≈ 1
def test_wasserstein_non_negative(): ...
def test_combined_similarity_is_weighted(): ...
def test_top_n_sorted_descending(): ...
```

### 3.5 Checklist Phase 3

- [ ] Tạo `src/models/crisis_fingerprinter.py`
- [ ] Tạo `scripts/build_crisis_library.py`
- [ ] Tạo `tests/test_crisis_fingerprinter.py`
- [ ] 8 tests pass
- [ ] `python scripts/build_crisis_library.py --synthetic --source synthetic_crash --output data/crisis_fingerprints/synthetic_crash.json`
- [ ] JSON file tạo thành công với đúng structure
- [ ] Tổng: 71 + 8 = **79 tests pass**

---

## PHASE 4 — Center Panel B2: Distribution Monitor UI

**Tuần 3–4 · Render distribution + fingerprint comparison**

### 4.1 Layout: Center Zone (44% width)

```
┌─────────────────────────────────────────────┐
│  QRW PROBABILITY AMPLITUDE — Live  [280px]  │
│  X: position space (-50 → +50)              │
│  Positive positions: cyan fill opacity 0.7  │
│  Negative positions: red fill opacity 0.7   │
│  Zero: white thin bar                       │
│  Overlay: closest fingerprint (orange dashed)│
│  Annotations: "↑ BUY pressure" "↑ SELL"     │
│                                             │
│  THIS IS THE HERO VISUALIZATION             │
└─────────────────────────────────────────────┘

Var: 0.42 | Skew: -0.33 | Kurt: 3.8 | Ent: 4.2

┌─────────────────────────────────────────────┐
│  MARKET FINGERPRINT COMPARISON  [250px]     │
│  Spider/Radar chart                         │
│  Axes: Variance|Skew|Kurt|Entropy|OBI|Spread│
│  Current: cyan solid                        │
│  VN2022: orange dashed                      │
│  COVID:  purple dashed                      │
│  Normal ref: white dotted                   │
└─────────────────────────────────────────────┘

┌─────────────────────────────────────────────┐
│  ORDER BOOK IMBALANCE (last 30min)  [160px] │
│  Area chart: green above 0, red below 0     │
│  Thresholds: ±0.5 dashed lines              │
│  Current OBI: large label right edge        │
└─────────────────────────────────────────────┘
```

### 4.2 Code: `render_distribution_monitor()`

```python
def render_distribution_monitor():
    amplitude = st.session_state.get("amplitude", None)
    fingerprints = st.session_state.get("fingerprints", {})

    # ── Hero: QRW Probability Distribution ──
    st.markdown('<div class="section-header">QRW PROBABILITY AMPLITUDE — LIVE</div>',
                unsafe_allow_html=True)

    if amplitude is not None:
        prob = np.abs(amplitude) ** 2
        n    = len(prob)
        positions = np.arange(n) - n // 2

        colors = ["rgba(0,212,255,0.7)" if p > 0 else "rgba(255,68,68,0.7)"
                  for p in positions]
        colors[n // 2] = "rgba(232,240,250,0.9)"

        fig_dist = go.Figure()
        fig_dist.add_trace(go.Bar(
            x=positions, y=prob,
            marker_color=colors,
            name="QRW P(x)", showlegend=False,
            hovertemplate="pos=%{x}<br>P=%{y:.4f}<extra></extra>"
        ))

        # Overlay closest fingerprint
        analogs = st.session_state.get("top_analogs", [])
        if analogs and fingerprints:
            top_fp_name = analogs[0]["name"].split("—")[-1].strip() if analogs else None
            # Find fingerprint by name
            fp_amp = None
            for fname, fp in fingerprints.items():
                fp_amp_raw = np.array(fp["qrw_signature"]["amplitude_mean"])
                fp_amp_raw = fp_amp_raw / (fp_amp_raw.sum() + 1e-10)
                fp_positions = np.arange(len(fp_amp_raw)) - len(fp_amp_raw) // 2
                fig_dist.add_trace(go.Scatter(
                    x=fp_positions, y=fp_amp_raw,
                    name=f"↑ {fname}", mode="lines",
                    line=dict(color="#FFB300", dash="dash", width=1.5),
                    opacity=0.6
                ))
                break  # only top analog

        # Annotations
        p_pos = prob[n//2 + 1:].sum()
        p_neg = prob[:n//2].sum()
        if p_pos > 0.55:
            fig_dist.add_annotation(x=20, y=prob.max() * 0.8,
                text="↑ BUY pressure", showarrow=False,
                font=dict(color="#00E676", size=11))
        elif p_neg > 0.55:
            fig_dist.add_annotation(x=-20, y=prob.max() * 0.8,
                text="↑ SELL pressure", showarrow=False,
                font=dict(color="#FF4444", size=11))

        fig_dist.update_layout(
            **PLOTLY_TEMPLATE, height=280,
            title="QRW PROBABILITY AMPLITUDE — Live",
            xaxis_title="Position", yaxis_title="P(x)",
            bargap=0, legend=dict(orientation="h", y=-0.15)
        )
        st.plotly_chart(fig_dist, use_container_width=True)
    else:
        st.info("⟳ Waiting for live data... (Demo: loading from results/demo/)")

    # ── Distribution Metrics Strip ──
    if amplitude is not None:
        from src.models.regime_classifier import QRWRegimeClassifier
        rc = QRWRegimeClassifier()
        feat = rc.extract_qrw_features([amplitude])[0]
        m1, m2, m3, m4 = st.columns(4)
        for col, label, val in [(m1,"Variance",feat[0]),(m2,"Skewness",feat[1]),
                                 (m3,"Kurtosis",feat[2]),(m4,"Entropy",feat[3])]:
            col.metric(label, f"{val:.3f}")

    # ── Fingerprint Similarity Radar ──
    st.markdown('<div class="section-header">MARKET FINGERPRINT COMPARISON</div>',
                unsafe_allow_html=True)

    categories = ["Variance", "Skewness", "Kurtosis", "Entropy", "OBI"]
    fig_radar = go.Figure()
    # Current (cyan)
    if amplitude is not None:
        feat = feat.tolist()[:5]
        feat_norm = [f / (max(abs(f), 1e-6)) for f in feat]
        fig_radar.add_trace(go.Scatterpolar(
            r=feat_norm + [feat_norm[0]], theta=categories + [categories[0]],
            fill="toself", fillcolor="rgba(0,212,255,0.1)",
            line=dict(color="#00D4FF", width=2), name="Current"
        ))
    # Fingerprint overlays
    fp_colors = {"vn_selloff_2022": "#FFB300", "covid_dump_2020": "#B388FF"}
    for fname, color in fp_colors.items():
        if fname in fingerprints:
            fp = fingerprints[fname]
            sig = fp["qrw_signature"]
            fp_vals = [np.var(sig["variance_series"]),
                       np.mean(sig["skewness_series"]),
                       np.mean(sig["kurtosis_series"]),
                       np.mean(sig["entropy_series"]),
                       np.mean(sig.get("obi_series", [0]))]
            fp_norm = [v / (max(abs(v), 1e-6)) for v in fp_vals]
            fig_radar.add_trace(go.Scatterpolar(
                r=fp_norm + [fp_norm[0]], theta=categories + [categories[0]],
                line=dict(color=color, dash="dash", width=1.5),
                name=fname.replace("_", " ").title()
            ))
    fig_radar.update_layout(
        **PLOTLY_TEMPLATE, height=250,
        polar=dict(
            bgcolor="#0D1420",
            radialaxis=dict(visible=True, range=[-2, 2], color="#4A6080"),
            angularaxis=dict(color="#4A6080")
        ),
        showlegend=True, legend=dict(orientation="h", y=-0.2),
        title="MARKET FINGERPRINT COMPARISON"
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # ── OBI Timeline ──
    st.markdown('<div class="section-header">ORDER BOOK IMBALANCE</div>', unsafe_allow_html=True)
    obi_history = st.session_state.get("obi_history", [])
    if obi_history:
        obi_arr = np.array(obi_history[-1800:])  # last 30 min (at 1/s)
        times   = list(range(len(obi_arr)))
        fig_obi = go.Figure()
        fig_obi.add_trace(go.Scatter(
            x=times, y=obi_arr,
            fill="tozeroy",
            line=dict(color="#00E676", width=1),
            fillcolor="rgba(0,230,118,0.2)",
            name="OBI"
        ))
        # Mark negatives in red
        neg_obi = obi_arr.copy(); neg_obi[neg_obi > 0] = 0
        fig_obi.add_trace(go.Scatter(
            x=times, y=neg_obi, fill="tozeroy",
            line=dict(color="#FF4444", width=1),
            fillcolor="rgba(255,68,68,0.2)", showlegend=False
        ))
        # Threshold lines
        fig_obi.add_hline(y=0.5,  line=dict(color="#4A6080", dash="dash"))
        fig_obi.add_hline(y=-0.5, line=dict(color="#4A6080", dash="dash"))
        current_obi = obi_arr[-1] if len(obi_arr) > 0 else 0
        fig_obi.add_annotation(
            x=len(obi_arr), y=current_obi, text=f" OBI={current_obi:.2f}",
            showarrow=False, font=dict(color="#00D4FF"), xanchor="left"
        )
        fig_obi.update_layout(**PLOTLY_TEMPLATE, height=160,
                              showlegend=False, yaxis=dict(range=[-1, 1]))
        st.plotly_chart(fig_obi, use_container_width=True)
```

### 4.3 Checklist Phase 4

- [ ] `render_distribution_monitor()` implemented
- [ ] Hero QRW bar chart: cyan positive, red negative
- [ ] Fingerprint overlay (orange dashed)
- [ ] BUY/SELL pressure annotations
- [ ] Distribution metrics strip (4 inline KPIs)
- [ ] Radar/spider chart với 3 overlays
- [ ] OBI area chart: green above, red below

---

## PHASE 5 — Layer B3: Crisis Simulator (Backend)

**Tuần 5 · Most novel engineering**

### 5.1 Lý thuyết: Biased Coin Operator

```
Standard Hadamard: H = (1/√2) [[1,1],[1,-1]] → θ=π/4, φ=0

Crisis coin: C(θ,φ) = [[cos(θ)·e^{iφ},  sin(θ)],
                         [-sin(θ),         cos(θ)·e^{-iφ}]]

  θ → 0:   extreme right bias (crash)
  θ → π/2: extreme left bias (bubble)
  φ ≠ 0:   modified interference patterns

Calibration:
  (θ_opt, φ_opt) = argmin W₂(QRW(θ,φ), crisis_fingerprint)
  target: W₂ < 0.05
```

### 5.2 File: `src/models/crisis_simulator.py`

```python
import numpy as np
from scipy.optimize import minimize
from scipy.stats import wasserstein_distance

SCENARIOS = {
    "normal":         {"theta": np.pi/4,  "phi": 0.0,  "label": "Thị trường bình thường"},
    "mild_stress":    {"theta": np.pi/5,  "phi": 0.1,  "label": "Căng thẳng nhẹ"},
    "moderate_crash": {"theta": np.pi/6,  "phi": 0.3,  "label": "Sụt giảm vừa"},
    "severe_crisis":  {"theta": np.pi/8,  "phi": 0.5,  "label": "Khủng hoảng nghiêm trọng"},
}

class QRWCrisisSimulator:
    """
    Generate crisis scenarios using biased QRW coin operators.
    Calibrate coin parameters from historical crisis fingerprints.
    """

    def __init__(self, n_steps: int = 100, n_paths: int = 1000, n_positions: int = 101):
        self.n_steps     = n_steps
        self.n_paths     = n_paths
        self.n_positions = n_positions
        self.rng         = np.random.default_rng(42)

    def hadamard_coin(self) -> np.ndarray:
        """Standard QRW coin — normal market"""
        return np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)

    def crisis_coin(self, theta: float, phi: float) -> np.ndarray:
        """
        Biased coin parameterized by (theta, phi).
        theta = pi/4, phi = 0 → Hadamard (normal)
        theta → 0 → crash scenario
        """
        return np.array([
            [np.cos(theta) * np.exp(1j * phi),  np.sin(theta)],
            [-np.sin(theta),                      np.cos(theta) * np.exp(-1j * phi)]
        ], dtype=complex)

    def _run_qrw_deterministic(self, coin: np.ndarray) -> np.ndarray:
        """
        Single deterministic QRW run.
        Returns final probability distribution.
        """
        N = self.n_positions
        center = N // 2
        # Amplitude: shape (N, 2) — coin space {up, down}
        amp = np.zeros((N, 2), dtype=complex)
        amp[center, 0] = 1.0 / np.sqrt(2)
        amp[center, 1] = 1.0j / np.sqrt(2)

        for _ in range(self.n_steps):
            new_amp = np.zeros_like(amp)
            for pos in range(N):
                # Apply coin
                rotated = coin @ amp[pos]
                # Shift up component right, down component left
                if pos + 1 < N: new_amp[pos + 1, 0] += rotated[0]
                if pos - 1 >= 0: new_amp[pos - 1, 1] += rotated[1]
            amp = new_amp

        prob = (np.abs(amp[:, 0]) ** 2 + np.abs(amp[:, 1]) ** 2)
        prob /= prob.sum() + 1e-10
        return prob

    def calibrate_from_fingerprint(self, fingerprint: dict) -> tuple:
        """
        Find (theta, phi) that minimizes Wasserstein distance to fingerprint.
        Uses Nelder-Mead optimization.
        Returns: (theta_opt, phi_opt, calibration_error)
        """
        target = np.array(fingerprint["qrw_signature"]["amplitude_mean"])
        target = np.abs(target) / (np.abs(target).sum() + 1e-10)
        N_fp = len(target)

        def objective(params):
            theta, phi = params[0], params[1]
            if theta <= 0 or theta >= np.pi / 2: return 10.0
            coin = self.crisis_coin(theta, phi)
            # Temporarily use fingerprint's n_positions
            orig_n = self.n_positions
            self.n_positions = N_fp
            try:
                simulated = self._run_qrw_deterministic(coin)
            finally:
                self.n_positions = orig_n
            # Align sizes
            min_n = min(len(simulated), len(target))
            return wasserstein_distance(simulated[:min_n], target[:min_n])

        result = minimize(objective, x0=[np.pi / 4, 0.0],
                          method="Nelder-Mead",
                          options={"maxiter": 500, "xatol": 1e-4})
        theta_opt, phi_opt = result.x
        cal_error = result.fun
        return float(theta_opt), float(phi_opt), float(cal_error)

    def simulate_crisis_paths(self, theta: float, phi: float,
                               severity: float = 1.0) -> np.ndarray:
        """
        Generate N stochastic crisis paths.
        severity: 0.5=mild, 1.0=moderate, 1.5=severe
        Returns: (n_paths, n_steps) cumulative return array
        """
        theta_scaled = np.pi / 4 + (theta - np.pi / 4) * severity
        coin = self.crisis_coin(theta_scaled, phi)
        prob = self._run_qrw_deterministic(coin)
        positions = np.arange(len(prob)) - len(prob) // 2

        paths = []
        for _ in range(self.n_paths):
            cum_ret = 0.0
            path    = []
            for _ in range(self.n_steps):
                pos = self.rng.choice(len(prob), p=prob)
                ret = positions[pos] / (len(prob) // 2) * 0.005  # scale
                cum_ret += ret
                path.append(cum_ret)
            paths.append(path)
        return np.array(paths)

    def run_scenario(self, scenario_name: str, severity: float = 1.0,
                     fingerprints: dict = None) -> dict:
        """
        High-level scenario runner.
        Returns: {label, theta, phi, paths, var_95, var_99, es_95, worst}
        """
        if scenario_name in SCENARIOS:
            sc = SCENARIOS[scenario_name]
            theta, phi = sc["theta"], sc["phi"]
            label = sc["label"]
        elif fingerprints and scenario_name in fingerprints:
            fp    = fingerprints[scenario_name]
            theta = fp.get("calibrated_coin", {}).get("theta", np.pi/4)
            phi   = fp.get("calibrated_coin", {}).get("phi", 0.0)
            if theta is None: theta = np.pi / 4
            label = f"Tái hiện {fp.get('name', scenario_name)}"
        else:
            theta, phi, label = np.pi/4, 0.0, "Normal"

        paths       = self.simulate_crisis_paths(theta, phi, severity)
        final_rets  = paths[:, -1]
        var_95 = float(np.percentile(final_rets, 5))
        var_99 = float(np.percentile(final_rets, 1))
        es_95  = float(final_rets[final_rets < var_95].mean()) if (final_rets < var_95).any() else var_95
        worst  = float(final_rets.min())

        return {
            "label": label, "theta": theta, "phi": phi,
            "paths": paths, "var_95": var_95, "var_99": var_99,
            "es_95": es_95, "worst": worst,
        }
```

### 5.3 Tests: `tests/test_crisis_simulator.py`

```python
# 10 tests
def test_hadamard_is_unitary(): ...              # H†H = I
def test_crisis_coin_unitary(): ...              # C†C = I for all θ,φ
def test_normal_coin_symmetric_dist(): ...       # θ=π/4 → symmetric P(x)
def test_biased_coin_asymmetric_dist(): ...      # θ<π/4 → P(x) skewed
def test_calibrate_returns_tuple(): ...          # (theta, phi, error)
def test_calibration_error_below_threshold(): ...# error < 0.1
def test_simulate_paths_shape(): ...             # (n_paths, n_steps)
def test_severity_increases_tail(): ...          # higher severity → more extreme VaR
def test_scenario_names_valid(): ...             # SCENARIOS dict accessible
def test_run_scenario_returns_all_keys(): ...    # label, theta, phi, paths, var_95...
```

### 5.4 Checklist Phase 5

- [ ] Tạo `src/models/crisis_simulator.py`
- [ ] Tạo `tests/test_crisis_simulator.py`
- [ ] 10 tests pass
- [ ] Hadamard produces symmetric distribution ✓
- [ ] Biased coin produces asymmetric distribution ✓
- [ ] Calibration error < 0.1 on synthetic fingerprint
- [ ] Tổng: 79 + 10 = **89 tests pass**

---

## PHASE 6 — Right Panel B3: Scenario Simulator UI

**Tuần 5–6 · Render scenario simulator**

### 6.1 Layout: Right Zone (23% width)

```
┌──────────────────────┐
│  SCENARIO SIMULATOR  │
│                      │
│  ○ Thị trường BT     │
│  ○ Căng thẳng nhẹ   │
│  ○ Sụt giảm vừa     │
│  ● VN-Index 2022     │  ← selected (cyan border)
│  ○ COVID Mar 2020    │
│  ○ Custom...         │
│                      │
│  SEVERITY  [──●──]   │
│  1.0×                │
│                      │
│ [▶ RUN SIMULATION]   │
│                      │
│  [Fan chart 200px]   │
│  500 paths           │
│  Median: cyan bold   │
│  VaR 5/95: red dash  │
│                      │
│  VaR 95%: -4.2%      │
│  VaR 99%: -7.1%      │
│  ES 95%:  -5.8%      │
│  Worst:  -12.3%      │
│                      │
│  ▼ Coin Parameters   │
│  θ = 0.312 rad       │
│  φ = 0.287 rad       │
└──────────────────────┘
```

### 6.2 Code: `render_scenario_simulator()`

```python
def render_scenario_simulator():
    st.markdown('<div class="section-header">SCENARIO SIMULATOR</div>', unsafe_allow_html=True)

    # Scenario selection
    scenario_options = list(SCENARIOS.keys()) + ["custom"]
    scenario_labels  = [SCENARIOS[s]["label"] if s != "custom" else "Custom..." 
                        for s in scenario_options]

    selected_idx = st.radio("", scenario_options,
                            format_func=lambda s: SCENARIOS.get(s, {"label": "Custom"})["label"],
                            key="sim_scenario")

    if selected_idx == "custom":
        theta_custom = st.slider("θ (theta)", 0.1, 1.5, np.pi/4, 0.01, key="custom_theta")
        phi_custom   = st.slider("φ (phi)", -np.pi, np.pi, 0.0, 0.05, key="custom_phi")

    severity = st.slider("SEVERITY", 0.5, 2.0, 1.0, 0.1, key="sim_severity",
                         help="1.0 = calibrated | >1.0 = amplified crisis")

    run_sim = st.button("▶ RUN SIMULATION", type="primary", use_container_width=True, key="run_sim")

    if run_sim or "sim_results" in st.session_state:
        if run_sim:
            with st.spinner("Simulating 500 paths..."):
                sim = QRWCrisisSimulator(n_paths=500, n_steps=50)
                fps = st.session_state.get("fingerprints", {})
                result = sim.run_scenario(selected_idx, severity, fps)
                st.session_state["sim_results"] = result

        result = st.session_state.get("sim_results", {})
        paths  = result.get("paths", np.zeros((10, 50)))

        # Fan chart
        fig_fan = go.Figure()
        for path in paths[::5]:  # 1 in 5 for display
            fig_fan.add_trace(go.Scatter(
                y=path * 100, mode="lines",
                line=dict(color="rgba(0,212,255,0.04)", width=0.5),
                showlegend=False
            ))
        fig_fan.add_trace(go.Scatter(
            y=np.median(paths, axis=0) * 100,
            name="Median", line=dict(color="#00D4FF", width=2)
        ))
        for pct, color, name in [(5, "#FF4444", "VaR 5th"), (95, "#FF4444", "95th")]:
            fig_fan.add_trace(go.Scatter(
                y=np.percentile(paths, pct, axis=0) * 100,
                name=name, line=dict(color=color, width=1, dash="dash")
            ))
        fig_fan.update_layout(**PLOTLY_TEMPLATE, height=200, showlegend=False,
                              yaxis_title="Cum. Return (%)", margin=dict(t=10))
        st.plotly_chart(fig_fan, use_container_width=True)

        # Metrics chips
        for label, val, color in [
            ("VaR 95%", result.get("var_95", 0) * 100, "#FF4444"),
            ("VaR 99%", result.get("var_99", 0) * 100, "#FF4444"),
            ("ES 95%",  result.get("es_95", 0) * 100,  "#FF4444"),
            ("Worst",   result.get("worst", 0) * 100,  "#FF4444"),
        ]:
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between; padding:0.2rem 0;
                        border-bottom:1px solid #1C2A3D;">
                <span style="color:#8FA3BE; font-size:0.72rem;">{label}</span>
                <span style="color:{color}; font-family:'JetBrains Mono'; font-size:0.8rem;">
                    {val:.1f}%
                </span>
            </div>
            """, unsafe_allow_html=True)

        # Coin parameters expander
        with st.expander("Coin Parameters"):
            st.markdown(f"""
            θ = `{result.get('theta', np.pi/4):.3f}` rad  
            φ = `{result.get('phi', 0):.3f}` rad  
            """)
            st.latex(r"""C(\theta,\phi) = \begin{bmatrix} \cos\theta e^{i\phi} & \sin\theta \\ -\sin\theta & \cos\theta e^{-i\phi} \end{bmatrix}""")
```

### 6.3 Checklist Phase 6

- [ ] `render_scenario_simulator()` implemented
- [ ] Vertical radio scenario selector with highlight
- [ ] Severity slider
- [ ] Fan chart: 500 paths (display 100 for performance)
- [ ] Median + VaR percentile lines
- [ ] 4 metric chips (VaR 95%, VaR 99%, ES 95%, Worst)
- [ ] Coin parameters expander với LaTeX formula

---

## PHASE 7 — Layer B4: Early Warning System (Backend + UI)

**Tuần 7 · Product layer + research validation**

### 7.1 Architecture

```
Input (mỗi phút):
  amplitude_state + obi_value
  ↓
1. Feature extraction:  [var, skew, kurt, ent, obi]
2. Regime classification: NORMAL / PRE_CRISIS / CRISIS
3. Fingerprint similarity: cosine + wasserstein
4. CPS = max_similarity × 100 × regime_weight
5. Alert if CPS > 70
```

### 7.2 File: `src/models/early_warning.py`

```python
import numpy as np
from datetime import datetime
from src.models.regime_classifier import QRWRegimeClassifier
from src.models.crisis_fingerprinter import CrisisFingerprinter

REGIME_WEIGHTS = {"NORMAL": 0.5, "PRE_CRISIS": 1.0, "CRISIS": 1.5}
CPS_ALERT_THRESHOLD = 70.0

class QRWEarlyWarningSystem:
    """
    Combines B1+B2 to produce Crisis Proximity Score (CPS 0–100).
    Core product layer of Track B.
    """

    def __init__(self, regime_classifier: QRWRegimeClassifier,
                 fingerprinter: CrisisFingerprinter,
                 alert_threshold: float = CPS_ALERT_THRESHOLD):
        self.rc              = regime_classifier
        self.fp              = fingerprinter
        self.alert_threshold = alert_threshold
        self.cps_history     = []
        self.alert_history   = []
        self.regime_history  = []

    def update(self, amplitude_state: np.ndarray, obi: float = 0.0) -> dict:
        """
        Main method — call every minute.
        Returns: {cps, regime, alert, top_analogs, recommendation}
        """
        features = self.rc.extract_qrw_features([amplitude_state])[0]
        features[4] = obi  # inject OBI

        regime = self.rc.predict_regime([amplitude_state])[0] if self.rc._fitted else "NORMAL"

        top_analogs = self.fp.get_top_similar_crisis(features, n=3)
        max_sim     = top_analogs[0]["similarity"] if top_analogs else 0.0

        weight = REGIME_WEIGHTS.get(regime, 1.0)
        cps    = min(100.0, max_sim * 100.0 * weight)

        is_alert = cps > self.alert_threshold

        # Record history
        now = datetime.now().strftime("%H:%M:%S")
        self.cps_history.append({"time": now, "cps": cps})
        self.regime_history.append({"timestamp": now, "regime": regime, "cps": cps})
        if is_alert or (self.alert_history and self.alert_history[-1].get("is_alert")):
            self.alert_history.append({
                "time": now,
                "message": f"CPS spike to {cps:.1f} — {top_analogs[0]['name'][:30] if top_analogs else 'unknown'} analog",
                "is_alert": is_alert
            })

        return {
            "cps":           cps,
            "regime":        regime,
            "alert":         is_alert,
            "top_analogs":   top_analogs,
            "recommendation": self._recommendation(cps, regime),
            "time":          now,
        }

    def _recommendation(self, cps: float, regime: str) -> str:
        if cps < 30:   return f"Market appears normal (CPS={cps:.0f}). No action needed."
        if cps < 60:   return f"Elevated risk (CPS={cps:.0f}). Monitor closely."
        if cps < 80:   return f"HIGH risk (CPS={cps:.0f}, {regime}). Consider reducing exposure."
        return f"⚠ CRISIS ALERT (CPS={cps:.0f}). Immediate risk management required."

    def backtest_lead_time(self, historical_df, qrw_model, crisis_dates: list) -> dict:
        """
        Key research validation: how many minutes before crisis does system alert?
        """
        import pandas as pd
        results = []
        for crisis_date in crisis_dates:
            crisis_dt = pd.Timestamp(crisis_date)
            window_df = historical_df[
                (historical_df["timestamp"] >= crisis_dt - pd.Timedelta(hours=3)) &
                (historical_df["timestamp"] <= crisis_dt)
            ].reset_index(drop=True)
            if len(window_df) < 30: continue

            first_alert_time = None
            for i in range(30, len(window_df), 10):
                amp = qrw_model.run(window_df["obi"].values[:i])
                obi = window_df["obi"].iloc[i]
                result = self.update(amp, obi)
                if result["cps"] > self.alert_threshold and first_alert_time is None:
                    first_alert_time = window_df["timestamp"].iloc[i]
                    break

            if first_alert_time is not None:
                lead_minutes = (crisis_dt - first_alert_time).total_seconds() / 60
            else:
                lead_minutes = None

            results.append({
                "crisis_date":    str(crisis_date),
                "alert_time":     str(first_alert_time),
                "lead_minutes":   lead_minutes,
                "recalled":       lead_minutes is not None and lead_minutes > 0,
            })

        recalled     = [r for r in results if r["recalled"]]
        avg_lead     = np.mean([r["lead_minutes"] for r in recalled]) if recalled else None
        recall_rate  = len(recalled) / len(results) if results else 0.0

        return {
            "events":      results,
            "avg_lead_minutes": avg_lead,
            "recall_rate":      recall_rate,
            "n_events":         len(results),
            "n_recalled":       len(recalled),
        }
```

### 7.3 Tests: `tests/test_early_warning.py`

```python
# 8 tests
def test_update_returns_all_keys(): ...            # cps, regime, alert, top_analogs, recommendation
def test_cps_in_range_0_100(): ...                 # always bounded
def test_regime_weight_applied(): ...              # CRISIS > PRE_CRISIS > NORMAL
def test_alert_triggered_above_threshold(): ...    # CPS > 70 → alert=True
def test_alert_not_triggered_below_threshold(): ...
def test_lead_time_positive(): ...                 # win condition — most important test
def test_recommendation_not_empty(): ...
def test_history_accumulated(): ...                # after N updates, len(history) == N
```

### 7.4 Backtest Script: `scripts/backtest_early_warning.py`

```bash
python scripts/backtest_early_warning.py \
    --start 2020-01-01 \
    --crisis_dates 2020-03-12 2022-04-21 \
    --output results/ews_backtest.json
# Output: lead times per crisis, recall rate, ROC AUC
```

### 7.5 Checklist Phase 7

- [ ] Tạo `src/models/early_warning.py`
- [ ] Tạo `tests/test_early_warning.py`
- [ ] 8 tests pass, đặc biệt `test_lead_time_positive`
- [ ] `scripts/backtest_early_warning.py` chạy thành công
- [ ] Lead time > 0 phút trên synthetic crisis
- [ ] Tổng: 89 + 8 = **97 tests pass ✓**

---

## PHASE 8 — Top Bar + Integration + Final Polish

**Tuần 8 · Crisis Proximity Bar + Auto-refresh + Demo mode**

### 8.1 Crisis Proximity Bar (luôn visible, top)

```
┌─────────────────────────────────────────────────────────────────────┐
│ ⚛ QRW CRISIS INTELLIGENCE          [CPS]     [REGIME]  [LAST TS]  │
│ "Quantum Early Warning System"      47        🟡PRE-CRISIS  14:23  │
│                                  ELEVATED    78%~VN2022             │
│                       [══════════════░░░░░░░░░░░░░░░░] 47/100     │
└─────────────────────────────────────────────────────────────────────┘
```

### 8.2 Code: `render_crisis_proximity_bar()`

```python
def render_crisis_proximity_bar(cps: float):
    if cps < 30:
        cps_color = "#00E676"; cps_label = "NORMAL"; bar_color = "#00E676"
    elif cps < 60:
        cps_color = "#FFB300"; cps_label = "ELEVATED"; bar_color = "#FFB300"
    elif cps < 80:
        cps_color = "#FF4444"; cps_label = "HIGH RISK"; bar_color = "#FF4444"
    else:
        cps_color = "#FF4444"; cps_label = "⚠ ALERT"; bar_color = "#FF4444"

    regime = st.session_state.get("regime", "NORMAL")
    regime_colors = {"NORMAL": "#00E676", "PRE_CRISIS": "#FFB300", "CRISIS": "#FF4444"}
    rc = regime_colors.get(regime, "#4A6080")
    last_update = datetime.now().strftime("%H:%M:%S")
    top_analog  = st.session_state.get("top_analogs", [{"name":"—","similarity":0}])[0]
    analog_txt  = f"{int(top_analog['similarity']*100)}% ~ {top_analog['name'][:20]}"

    # Progress bar HTML
    bar_pct = int(cps)
    bar_html = f"""
    <div style="height:6px; background:#1C2A3D; border-radius:3px; margin-top:4px;">
        <div style="height:100%; width:{bar_pct}%; background:linear-gradient(90deg, #00E676, #FFB300, #FF4444);
                    border-radius:3px; transition:width 0.5s;"></div>
    </div>
    """

    st.markdown(f"""
    <div style="display:flex; justify-content:space-between; align-items:center;
                padding:1rem 1.5rem; background:#0D1420;
                border-bottom:1px solid #1C2A3D; margin-bottom:1rem;">

        <!-- Logo -->
        <div style="min-width:200px;">
            <div style="font-family:'JetBrains Mono'; color:#00D4FF; font-weight:600; font-size:0.9rem;">
                ⚛ QRW CRISIS INTELLIGENCE
            </div>
            <div style="font-family:'Inter'; color:#4A6080; font-size:0.65rem; margin-top:2px;">
                Quantum Early Warning System
            </div>
        </div>

        <!-- CPS Hero -->
        <div style="text-align:center; flex:1;">
            <div style="font-family:'JetBrains Mono'; font-size:3rem; font-weight:600;
                        color:{cps_color}; line-height:1;
                        {"animation: pulse-text 1s infinite alternate;" if cps > 80 else ""}">
                {cps:.0f}
            </div>
            <div style="font-family:'Inter'; font-size:0.65rem; color:#4A6080;
                        letter-spacing:0.15em; text-transform:uppercase;">
                CRISIS PROXIMITY SCORE
            </div>
            <div style="font-family:'JetBrains Mono'; font-size:0.8rem; color:{cps_color};
                        font-weight:600;">
                {cps_label}
            </div>
            {bar_html}
        </div>

        <!-- Status pills -->
        <div style="min-width:200px; text-align:right;">
            <div style="display:inline-block; background:#0D1420; border:1px solid {rc};
                        color:{rc}; padding:0.2rem 0.7rem; border-radius:12px;
                        font-family:'JetBrains Mono'; font-size:0.72rem; margin-bottom:4px;">
                {regime}
            </div>
            <div style="font-family:'JetBrains Mono'; font-size:0.68rem; color:#FFB300;
                        margin-bottom:4px;">
                {analog_txt}
            </div>
            <div style="font-family:'JetBrains Mono'; font-size:0.65rem; color:#4A6080;">
                {last_update}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
```

### 8.3 Auto-refresh + State Management

```python
# Thêm vào main():
def main():
    # ── State initialization ──
    if "cps" not in st.session_state:
        st.session_state.cps         = 12.0
        st.session_state.regime      = "NORMAL"
        st.session_state.alert_history = []
        st.session_state.regime_history= []
        st.session_state.obi_history   = []
        st.session_state.fingerprints  = {}
        st.session_state.top_analogs   = []

    # ── Load fingerprints ──
    @st.cache_resource
    def load_fingerprints():
        from src.models.crisis_fingerprinter import CrisisFingerprinter
        fp = CrisisFingerprinter(None, None)
        fp.load_all_fingerprints("data/crisis_fingerprints")
        return fp.fingerprints

    st.session_state.fingerprints = load_fingerprints()

    cps = st.session_state.cps
    inject_cps_css(cps)

    # Sidebar: replay controls
    with st.sidebar:
        st.markdown("**Data Source**")
        mode = st.radio("Mode", ["Demo (pre-computed)", "Live (requires model)"], key="mode")
        if mode == "Demo (pre-computed)":
            demo_date = st.selectbox("Demo date", ["2022-04-21", "2020-03-12", "Normal day"])
        auto_refresh = st.toggle("Auto-refresh (60s)", False, key="auto_refresh")
        if st.button("↺ Refresh Now"):
            st.rerun()

    # Auto-refresh
    if auto_refresh:
        import time
        time.sleep(60)
        st.rerun()

    render_crisis_proximity_bar(cps)
    col_left, col_center, col_right = st.columns([33, 44, 23])
    with col_left:   render_early_warning_panel()
    with col_center: render_distribution_monitor()
    with col_right:  render_scenario_simulator()
```

### 8.4 Demo Mode

```python
# Trong main(), load pre-computed data for demo:
DEMO_MODE = os.getenv("DEMO_MODE", "true").lower() == "true"

if DEMO_MODE:
    import pandas as pd
    try:
        demo = pd.read_parquet("results/demo/crisis_monitor_state.parquet")
        row  = demo.sample(1).iloc[0]
        st.session_state.cps    = float(row.get("cps", 12.0))
        st.session_state.regime = str(row.get("regime", "NORMAL"))
    except FileNotFoundError:
        pass  # use defaults
```

### 8.5 Backtest Results EWS Expander (Left Panel bottom)

```python
# Append to render_early_warning_panel():
with st.expander("EWS Backtest Results"):
    try:
        import json
        bt = json.load(open("results/ews_backtest.json"))
        rows = []
        for event in bt.get("events", []):
            rows.append({
                "Crisis Event": event["crisis_date"],
                "Alert Time":   event.get("alert_time", "—"),
                "Lead (min)":   f"+{event['lead_minutes']:.0f}" if event.get("lead_minutes") else "MISSED",
                "Recalled":     "✓" if event.get("recalled") else "✗",
            })
        if rows:
            import pandas as pd
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            avg = bt.get("avg_lead_minutes")
            if avg:
                color = "#00E676" if avg > 15 else "#FF4444"
                st.markdown(f'<span style="color:{color}; font-family:JetBrains Mono;">Avg lead: {avg:.0f} min</span>',
                            unsafe_allow_html=True)
    except FileNotFoundError:
        st.info("Run backtest_early_warning.py first")
```

### 8.6 Checklist Phase 8

- [ ] `render_crisis_proximity_bar()` implemented + dynamic color
- [ ] Pulse animation CSS when CPS > 80
- [ ] Background tint changes with CPS level
- [ ] Auto-refresh toggle (60s)
- [ ] Session state initialized properly
- [ ] Fingerprints loaded at startup (`@st.cache_resource`)
- [ ] Demo mode loads pre-computed state
- [ ] EWS backtest results expander
- [ ] `streamlit run src/dashboard/crisis_monitor.py` → full dashboard
- [ ] `python -m pytest tests/ -v` → **97 tests pass ✓**

---

## Tổng kết Timeline Track B

| Phase | Tuần | Nội dung                                   | Tests mới | Tổng tests  |
| ----- | ----- | ------------------------------------------- | ---------- | ------------ |
| 0     | Pre   | Setup + Shell + JSON schema                 | 0          | 61           |
| 1     | 1     | B1 Backend: Regime Classifier               | 10         | 71           |
| 2     | 1–2  | B1 UI: Left Panel (Regime Gauge + Analogs)  | 0          | 71           |
| 3     | 3     | B2 Backend: Crisis Fingerprinter            | 8          | 79           |
| 4     | 3–4  | B2 UI: Center Panel (Distribution + Radar)  | 0          | 79           |
| 5     | 5     | B3 Backend: Crisis Simulator                | 10         | 89           |
| 6     | 5–6  | B3 UI: Right Panel (Scenario Simulator)     | 0          | 89           |
| 7     | 7     | B4 Backend + Backtest: Early Warning System | 8          | **97** |
| 8     | 8     | Top Bar + Integration + Auto-refresh + Demo | 0          | **97** |

---

## File Structure Hoàn chỉnh Track B

```
project-root/
├── .streamlit/config.toml
├── data/
│   ├── crisis_fingerprints/         ← Phase 0 [NEW DIR]
│   │   ├── vn_selloff_2022.json     ← Phase 3
│   │   ├── covid_dump_2020.json     ← Phase 3
│   │   └── synthetic_crash.json    ← Phase 3
│   └── features/
│       └── regime_labels.parquet    ← Phase 1 output
├── src/
│   ├── dashboard/
│   │   ├── design_system.py         ← Phase 0 [NEW]
│   │   └── crisis_monitor.py        ← Phase 0–8 [NEW]
│   └── models/
│       ├── qrw_core.py              (existing)
│       ├── adaptive_qrw.py          (existing)
│       ├── garch.py                 (existing)
│       ├── gbm.py                   (existing)
│       ├── regime_classifier.py     ← Phase 1 [NEW]
│       ├── crisis_fingerprinter.py  ← Phase 3 [NEW]
│       ├── crisis_simulator.py      ← Phase 5 [NEW]
│       └── early_warning.py         ← Phase 7 [NEW]
├── tests/
│   ├── [61 existing]
│   ├── test_regime_classifier.py    ← Phase 1 [NEW]
│   ├── test_crisis_fingerprinter.py ← Phase 3 [NEW]
│   ├── test_crisis_simulator.py     ← Phase 5 [NEW]
│   └── test_early_warning.py        ← Phase 7 [NEW]
├── scripts/
│   ├── [existing phase1–6]
│   ├── build_crisis_library.py      ← Phase 3 [NEW]
│   ├── backtest_early_warning.py    ← Phase 7 [NEW]
│   └── run_crisis_monitor.sh        ← Phase 8 [NEW]
├── results/
│   ├── ews_backtest.json            ← Phase 7 output
│   └── demo/
│       └── crisis_monitor_state.parquet ← Phase 8
├── Dockerfile
└── requirements.txt                 [MODIFY: + hmmlearn, dtaidistance]
```

---

## Dependencies cần install

```bash
pip install hmmlearn      # HMM cho Regime Classifier (Phase 1)
pip install scipy         # Wasserstein, optimization (Phase 3, 5)
pip install dtaidistance  # DTW similarity (Phase 3 optional)
pip install apscheduler   # Background scheduler (Phase 8 optional)
pip install streamlit     # Dashboard (đã có)
pip install plotly        # Charts (đã có)
```

---

## Research Contributions (để viết paper)

| # | Contribution                                                                | Layer | Metric                   |
| - | --------------------------------------------------------------------------- | ----- | ------------------------ |
| 1 | First QRW interference patterns applied to market regime detection with OBI | B1    | t-test p < 0.05          |
| 2 | QRW-based crisis fingerprinting using quantum probability amplitudes        | B2    | Similarity score         |
| 3 | Calibrating QRW coin operators from historical crisis data                  | B3    | Wasserstein error < 0.05 |
| 4 | EWS with positive lead time on VN-Index crisis events                       | B4    | Lead time > 15 min       |

---

*Track B — QRW Crisis Intelligence System · 8 phases · 97 tests · Emotional design + crisis urgency UX*
