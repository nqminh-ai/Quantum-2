# Track B — QRW Crisis Deep Dive: Detailed Implementation Plan

> **Base repo:** `nqminh-ai/Programming-Market-Microstructure-with-Quantum-Random-Walks`  
> **Track:** B — Crisis Deep Dive  
> **Timeline:** 8 tuần  
> **Mục tiêu:** Research contribution mới — QRW crisis fingerprinting, Streamlit crisis simulator + early warning gauge  
> **Win condition:** Early warning backtest có lead time dương (>15 phút trung bình)

---

## Tổng kiến trúc Track B

```
┌─────────────────────────────────────────────────────────┐
│              QRW CRISIS INTELLIGENCE SYSTEM             │
│                                                         │
│  Layer 1: Regime Detection                              │
│  ┌──────────────────────────────────────┐               │
│  │  QRW Amplitude → Regime Classifier  │               │
│  │  Normal / Pre-crisis / Crisis        │               │
│  └──────────────────────────────────────┘               │
│                      ↓                                  │
│  Layer 2: Crisis Fingerprinting                         │
│  ┌──────────────────────────────────────┐               │
│  │  Historical Crisis Windows           │               │
│  │  → QRW Signature Extraction          │               │
│  │  → Fingerprint Library               │               │
│  └──────────────────────────────────────┘               │
│                      ↓                                  │
│  Layer 3: Scenario Generation                           │
│  ┌──────────────────────────────────────┐               │
│  │  Crisis Coin Operator                │               │
│  │  → Biased QRW paths                  │               │
│  │  → Stress scenario distribution      │               │
│  └──────────────────────────────────────┘               │
│                      ↓                                  │
│  Layer 4: Early Warning                                 │
│  ┌──────────────────────────────────────┐               │
│  │  Similarity Score (current vs FP)    │               │
│  │  → Crisis Proximity Gauge 0–100      │               │
│  │  → Alert + historical analog         │               │
│  └──────────────────────────────────────┘               │
│                      ↓                                  │
│         ┌─────────────────────┐                         │
│         │  Streamlit Crisis   │                         │
│         │  Monitor Dashboard  │                         │
│         └─────────────────────┘                         │
└─────────────────────────────────────────────────────────┘
```

---

## Layer B1 — Volatility Regime Classifier
**Tuần 1–2 | Foundation của toàn Track B**

### Lý thuyết: Tại sao QRW detect được regime?

```
QRW amplitude variance Var(t) ∝ t²  →  fast spreading = high volatility regime

Quan sát quan trọng từ physics:
  Normal market:    coin operator ≈ Hadamard (unbiased)
                    → symmetric distribution, moderate spread
  
  Pre-crisis:       coin operator bị bias (OBI lệch mạnh)
                    → asymmetric distribution, one-sided spread
  
  Crisis:           coin operator cực kỳ biased hoặc decoherent
                    → distribution collapse / extreme spike một phía

→ 3 regime có QRW signature khác nhau có thể detect được
```

### Hidden Markov Model trên QRW features

```
States: S = {Normal, Pre-crisis, Crisis}

Observation features từ QRW (tính mỗi 1 phút):
  f1 = distribution variance (Var_QRW)
  f2 = distribution skewness (Skew_QRW)  
  f3 = distribution kurtosis (Kurt_QRW)  ← fat tail indicator
  f4 = entropy of distribution           ← disorder measure
  f5 = OBI value (đã có trong features/)

Emission model: Gaussian per state per feature
Transition matrix: learned từ training data

Training approach (quan trọng):
  - Không có labels → dùng unsupervised: GMM + Viterbi
  - Hoặc: manually label crisis windows → supervised HMM
  - Recommended: manually label 3–5 crisis windows, train
```

### Implementation Steps

**Bước 1:** Tạo `src/models/regime_classifier.py`
```python
import numpy as np
from hmmlearn import hmm  # pip install hmmlearn

class QRWRegimeClassifier:
    def __init__(self, n_regimes=3, n_features=5):
        self.model = hmm.GaussianHMM(
            n_components=n_regimes,
            covariance_type="diag",
            n_iter=100
        )
        self.regime_names = {0: "NORMAL", 1: "PRE_CRISIS", 2: "CRISIS"}
    
    def extract_qrw_features(self, amplitude_series: list) -> np.ndarray:
        """
        amplitude_series: list of QRW amplitude states (one per minute)
        Return: (T, 5) feature matrix
        """
        features = []
        for amp in amplitude_series:
            prob = np.abs(amp)**2
            positions = np.arange(len(prob)) - len(prob)//2
            
            mean = np.sum(positions * prob)
            var  = np.sum((positions - mean)**2 * prob)
            skew = np.sum((positions - mean)**3 * prob) / (var**1.5 + 1e-10)
            kurt = np.sum((positions - mean)**4 * prob) / (var**2 + 1e-10)
            ent  = -np.sum(prob * np.log(prob + 1e-10))
            
            features.append([var, skew, kurt, ent, 0])  # OBI added separately
        
        return np.array(features)
    
    def fit(self, normal_amplitude_series: list):
        """Train HMM trên normal data"""
        X = self.extract_qrw_features(normal_amplitude_series)
        self.model.fit(X)
    
    def predict_regime(self, amplitude_series: list) -> list:
        """Return regime label per time step"""
        X = self.extract_qrw_features(amplitude_series)
        return [self.regime_names[s] for s in self.model.predict(X)]
    
    def label_historical_data(self, processed_dir: str) -> pd.DataFrame:
        """
        Chạy qua toàn bộ data/processed/*.parquet
        Return: DataFrame với column 'regime'
        Lưu vào data/features/regime_labels.parquet
        """
```

**Bước 2:** Validate regime separation
```python
# Statistical test: features có khác nhau giữa regimes không?
from scipy import stats

# t-test: Var_QRW trong Normal vs Crisis
t_stat, p_val = stats.ttest_ind(
    features_normal[:, 0],   # variance Normal
    features_crisis[:, 0]    # variance Crisis
)
# Kỳ vọng: p_val < 0.01 → regimes statistically distinguishable
```

**Bước 3:** Thêm tests vào `tests/test_regime_classifier.py`
```python
# Tests cần có (10 tests):
# - test_feature_extraction_shape()        ← (T, 5)
# - test_variance_always_positive()
# - test_entropy_always_positive()
# - test_fit_runs_without_error()
# - test_predict_returns_valid_labels()    ← only NORMAL/PRE_CRISIS/CRISIS
# - test_normal_lower_variance_than_crisis()
# - test_regime_separation_statistical()   ← t-test p < 0.05
# - test_label_historical_saves_parquet()
# - test_n_regimes_configurable()
# - test_feature_obi_integrated()
```

**Bước 4:** Install dependencies
```bash
pip install hmmlearn scipy
```

### Files cần tạo / chỉnh sửa
| File | Trạng thái | Mô tả |
|------|-----------|-------|
| `src/models/regime_classifier.py` | **[NEW]** | Core class QRWRegimeClassifier |
| `tests/test_regime_classifier.py` | **[NEW]** | 10 unit tests |
| `data/features/regime_labels.parquet` | **[NEW]** | Generated output |
| `requirements.txt` | **[MODIFY]** | Thêm hmmlearn, scipy |

---

## Layer B2 — Crisis Fingerprint Extraction
**Tuần 3–4 | Core research contribution**

### Data Sources cho Crisis Windows

```
Crisis windows cần collect:

1. VN-Index crash Apr–Jun 2022:
   - VN30 futures tick data
   - Source: Fireant API, VNDS, hoặc request từ SSI/VCBS
   - Window: 2022-04-01 → 2022-06-30

2. COVID dump Mar 2020:
   - Window: 2020-03-09 → 2020-03-20 (worst 2 weeks)
   - Source: same as above

3. Crypto flash crash (nếu VN data khó):
   - BTC/USDT tick từ Binance API (free, dễ lấy hơn)
   - 2022-05-09 (LUNA collapse)
   - 2021-05-19 (China ban news)
   
4. Synthetic crisis (backup nếu không có real data):
   - Dùng existing QRW model, inject extreme OBI values
   - Generate synthetic crisis-like tick data
   - Clearly labeled là synthetic trong paper
```

### Data Risk Mitigation

```
Nếu không lấy được VN tick data:
  Option 1: Binance API tick data (BTC/USDT, 2022-05-09 LUNA crash)
            → dễ lấy, free, documented
  
  Option 2: Yahoo Finance minute-level data (VNINDEX approximation)
            → không phải tick nhưng acceptable cho research
  
  Option 3: Synthetic crisis data
            → generate bằng QRW với biased coin
            → clearly labeled "synthetic" trong paper
            → vẫn valid cho methodology demonstration
```

### Fingerprint Extraction Algorithm

```python
def extract_crisis_fingerprint(crisis_tick_df, qrw_model) -> dict:
    """
    Chạy QRW pipeline đã có trên crisis data
    Extract signature features
    
    Fingerprint = {
        'amplitude_mean': mean amplitude state across crisis window,
        'amplitude_std':  std amplitude state,
        'variance_series': rolling variance time series,
        'skew_series':     rolling skewness time series,
        'ent_series':      rolling entropy time series,
        'obi_series':      OBI during crisis,
        'onset_signature': features tại T-30min, T-15min, T-5min trước crisis peak,
        'crisis_type':     'gradual_selloff' | 'flash_crash' | 'liquidity_dry',
        'metadata': {
            'date': ...,
            'peak_drawdown': ...,
            'duration_minutes': ...,
        }
    }
    """
```

### Fingerprint Comparison Methodology

```
Similarity giữa current pattern và stored fingerprint:

1. Cosine similarity trên feature vectors:
   sim_cosine(f_current, f_fingerprint) = (f_c · f_fp) / (|f_c| · |f_fp|)

2. Wasserstein distance giữa distributions:
   W2(P_current, P_fingerprint) = sqrt(∫(F_c - F_fp)² dx)
   → thấp = similar = nguy hiểm

3. DTW (Dynamic Time Warping) trên time series:
   DTW(series_current, series_fingerprint)
   → handle time scaling (crisis xảy ra nhanh/chậm khác nhau)

Crisis Proximity Score:
  CPS = 100 × (1 - normalize(min_distance_to_any_fingerprint))
  CPS = 100 → current market = identical to known crisis
  CPS = 0   → completely normal
```

### Implementation Steps

**Bước 1:** Tạo `src/models/crisis_fingerprinter.py`
```python
class CrisisFingerprinter:
    def __init__(self, qrw_model, regime_classifier):
        self.fingerprints = {}   # stored fingerprint library
    
    def run_qrw_on_crisis_data(self, crisis_df: pd.DataFrame) -> dict:
        """
        Reuse TOÀN BỘ pipeline hiện có:
        scripts/phase2_pipeline.py → data processing
        scripts/phase3_pipeline.py → QRW run
        Chỉ thêm: save fingerprint output
        """
    
    def save_fingerprint(self, name: str, fingerprint: dict):
        """Lưu vào data/crisis_fingerprints/{name}.json"""
    
    def load_all_fingerprints(self, fingerprint_dir: str):
        """Load library khi khởi động dashboard"""
    
    def compute_similarity(self, current_features: np.ndarray,
                           fingerprint: dict,
                           method: str = 'cosine') -> float:
        """
        method: 'cosine' | 'wasserstein' | 'dtw'
        Return: similarity score [0, 1]
        """
    
    def get_top_similar_crisis(self, current_features: np.ndarray,
                                n=3) -> list:
        """
        Return top-3 most similar historical crisis events
        Format: [{'name': ..., 'similarity': ..., 'metadata': ...}]
        """
```

**Bước 2:** Tạo `data/crisis_fingerprints/` với ít nhất 3 fingerprints

```bash
# Script để build fingerprint library:
python scripts/build_crisis_library.py \
    --source vnindex_2022_04_jun \
    --output data/crisis_fingerprints/vn_selloff_2022.json

python scripts/build_crisis_library.py \
    --source covid_2020_03 \
    --output data/crisis_fingerprints/covid_dump_2020.json
```

**Bước 3:** Thêm tests vào `tests/test_crisis_fingerprinter.py`
```python
# Tests cần có (8 tests):
# - test_fingerprint_structure_valid()   ← all required keys present
# - test_save_and_load_fingerprint()
# - test_cosine_similarity_range()       ← [0, 1]
# - test_identical_fingerprint_sim_1()   ← same = 1.0
# - test_opposite_fingerprint_sim_low()
# - test_wasserstein_non_negative()
# - test_dtw_computed_correctly()
# - test_top_n_returned_correctly()
```

### Files cần tạo / chỉnh sửa
| File | Trạng thái | Mô tả |
|------|-----------|-------|
| `src/models/crisis_fingerprinter.py` | **[NEW]** | Core class CrisisFingerprinter |
| `tests/test_crisis_fingerprinter.py` | **[NEW]** | 8 unit tests |
| `scripts/build_crisis_library.py` | **[NEW]** | Script build fingerprint DB |
| `data/crisis_fingerprints/` | **[NEW DIR]** | Fingerprint JSON library |
| `data/crisis_fingerprints/vn_selloff_2022.json` | **[NEW]** | VN 2022 fingerprint |
| `data/crisis_fingerprints/covid_dump_2020.json` | **[NEW]** | COVID 2020 fingerprint |
| `data/crisis_fingerprints/synthetic_crash.json` | **[NEW]** | Synthetic backup |

---

## Layer B3 — Crisis Scenario Generator (QRW Simulator)
**Tuần 5–6 | Most novel engineering**

### Key Insight: Biased Coin Operator

```
Standard QRW dùng Hadamard coin:
  H = (1/√2) [[1, 1], [1, -1]]
  → unbiased, symmetric spreading

Crisis coin operator:
  C(θ, φ) = [[cos(θ)·e^(iφ), sin(θ)], [-sin(θ), cos(θ)·e^(-iφ)]]
  
  θ: mixing angle (controls asymmetry)
     θ = π/4 → Hadamard (normal)
     θ → 0   → extreme right bias (crash scenario)
     θ → π/2 → extreme left bias (euphoria / bubble)
  
  φ: phase parameter (controls interference pattern)
     φ = 0   → standard
     φ ≠ 0   → modified interference = unusual market dynamics

Crisis calibration:
  Fit (θ, φ) từ crisis fingerprint:
  (θ_crisis, φ_crisis) = argmin W2(QRW(θ,φ), P_crisis_observed)
```

### Implementation Steps

**Bước 1:** Tạo `src/models/crisis_simulator.py`
```python
class QRWCrisisSimulator:
    def __init__(self, n_steps=100, n_paths=1000):
        self.n_steps = n_steps
        self.n_paths = n_paths
    
    def hadamard_coin(self) -> np.ndarray:
        """Standard coin: normal market"""
        return np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    
    def crisis_coin(self, theta: float, phi: float) -> np.ndarray:
        """
        Biased coin operator parameterized by (theta, phi)
        Calibrated từ crisis fingerprints
        """
        return np.array([
            [np.cos(theta) * np.exp(1j*phi), np.sin(theta)],
            [-np.sin(theta),                  np.cos(theta) * np.exp(-1j*phi)]
        ])
    
    def calibrate_from_fingerprint(self, fingerprint: dict) -> tuple:
        """
        Fit (theta, phi) such that QRW(theta, phi) ≈ fingerprint distribution
        Uses scipy.optimize.minimize with Wasserstein distance objective
        Return: (theta_opt, phi_opt)
        """
        from scipy.optimize import minimize
        from scipy.stats import wasserstein_distance
        
        target_dist = fingerprint['amplitude_mean']
        
        def objective(params):
            theta, phi = params
            coin = self.crisis_coin(theta, phi)
            simulated = self._run_qrw(coin)
            return wasserstein_distance(
                np.abs(simulated)**2,
                np.abs(target_dist)**2
            )
        
        result = minimize(objective, x0=[np.pi/4, 0], method='Nelder-Mead')
        return result.x  # (theta_opt, phi_opt)
    
    def simulate_crisis_paths(self, theta: float, phi: float,
                               severity: float = 1.0) -> np.ndarray:
        """
        Generate N crisis paths
        severity: 0.5=mild, 1.0=moderate, 1.5=severe (scales theta deviation)
        Return: (n_paths, n_steps) price path array
        """
        theta_scaled = np.pi/4 + (theta - np.pi/4) * severity
        coin = self.crisis_coin(theta_scaled, phi)
        
        paths = []
        for _ in range(self.n_paths):
            path = self._run_qrw_stochastic(coin)
            paths.append(path)
        
        return np.array(paths)
    
    def compute_crisis_var(self, paths: np.ndarray, 
                            confidence: float = 0.95) -> dict:
        """
        VaR / ES từ simulated crisis paths
        Return: {'var': float, 'es': float, 'worst_case': float}
        """
    
    def _run_qrw(self, coin: np.ndarray) -> np.ndarray:
        """Single deterministic QRW run → final amplitude"""
    
    def _run_qrw_stochastic(self, coin: np.ndarray) -> np.ndarray:
        """Single stochastic QRW path → price path"""
```

**Bước 2:** Scenario library
```python
# Pre-defined scenarios cho demo:
SCENARIOS = {
    "normal":         {"theta": np.pi/4,  "phi": 0.0,        "label": "Thị trường bình thường"},
    "mild_stress":    {"theta": np.pi/5,  "phi": 0.1,        "label": "Căng thẳng nhẹ"},
    "moderate_crash": {"theta": np.pi/6,  "phi": 0.3,        "label": "Sụt giảm vừa"},
    "severe_crisis":  {"theta": np.pi/8,  "phi": 0.5,        "label": "Khủng hoảng nghiêm trọng"},
    "vn2022_analog":  {"from_fingerprint": "vn_selloff_2022", "label": "Tái hiện VN 2022"},
    "covid_analog":   {"from_fingerprint": "covid_dump_2020", "label": "Tái hiện COVID 2020"},
}
```

**Bước 3:** Thêm tests vào `tests/test_crisis_simulator.py`
```python
# Tests cần có (10 tests):
# - test_hadamard_coin_unitary()           ← H†H = I
# - test_crisis_coin_unitary()             ← C†C = I (for all θ, φ)
# - test_biased_coin_asymmetric_dist()     ← key property
# - test_calibrate_recovers_theta()        ← calibration accuracy
# - test_simulate_paths_shape()            ← (n_paths, n_steps)
# - test_severity_increases_risk()         ← higher severity → fatter tail
# - test_normal_vs_crisis_path_different()
# - test_crisis_var_higher_than_normal()
# - test_seed_reproducible()
# - test_scenario_library_loadable()
```

**Bước 4:** Dashboard — Scenario Simulator panel
```
SCENARIO SIMULATOR:
[Dropdown: Normal / Mild Stress / Moderate / Severe / VN2022 / COVID]
[Slider: Severity 0.5x → 2.0x]
[Run Simulation] → 1000 paths appear on chart

Chart: Fan chart of simulated paths
       5th percentile (VaR) highlighted in red
       Expected path in white
       Historical analog overlay
```

### Files cần tạo / chỉnh sửa
| File | Trạng thái | Mô tả |
|------|-----------|-------|
| `src/models/crisis_simulator.py` | **[NEW]** | Core class QRWCrisisSimulator |
| `tests/test_crisis_simulator.py` | **[NEW]** | 10 unit tests |
| `src/dashboard/crisis_monitor.py` | **[MODIFY]** | Thêm Scenario panel |

---

## Layer B4 — Early Warning System
**Tuần 7–8 | Product layer + research validation**

### Architecture

```
Input stream (real-time hoặc replay):
  Tick data → QRW pipeline → amplitude state (mỗi 1 phút)

Early Warning Engine:
  1. Regime Classifier (B1): classify current state
  2. Feature Extractor:      extract [var, skew, kurt, ent, obi]
  3. Fingerprint Similarity: compare vs crisis library (B2)
  4. Crisis Proximity Score: aggregate into CPS 0–100
  5. Threshold check:        CPS > 70 → ALERT

Crisis Proximity Score formula:
  sim_i = similarity_to_fingerprint_i  (i ∈ crisis library)
  CPS = 100 × max(sim_i) × regime_weight

  regime_weight:
    NORMAL    → 0.5   (even if similar, don't over-alert)
    PRE_CRISIS → 1.0
    CRISIS    → 1.5   (amplify signal in crisis regime)
```

### Implementation Steps

**Bước 1:** Tạo `src/models/early_warning.py`
```python
class QRWEarlyWarningSystem:
    def __init__(self, regime_classifier, fingerprinter):
        self.rc  = regime_classifier
        self.fp  = fingerprinter
        self.history = []   # CPS history for chart
    
    def update(self, amplitude_state, obi: float) -> dict:
        """
        Call every minute with new amplitude state
        Return: {
            'cps': float,           # Crisis Proximity Score 0–100
            'regime': str,          # NORMAL / PRE_CRISIS / CRISIS
            'alert': bool,          # CPS > threshold
            'top_analogs': list,    # Top-3 similar historical events
            'recommendation': str,  # Human-readable summary
        }
        """
        features = self.rc.extract_qrw_features([amplitude_state])[0]
        regime   = self.rc.predict_regime([amplitude_state])[0]
        
        top_analogs = self.fp.get_top_similar_crisis(features, n=3)
        max_sim     = top_analogs[0]['similarity'] if top_analogs else 0
        
        weights = {"NORMAL": 0.5, "PRE_CRISIS": 1.0, "CRISIS": 1.5}
        cps = min(100, max_sim * 100 * weights[regime])
        
        alert = cps > 70
        
        return {
            'cps': cps,
            'regime': regime,
            'alert': alert,
            'top_analogs': top_analogs,
            'recommendation': self._generate_recommendation(cps, regime)
        }
    
    def backtest_lead_time(self, historical_df, crisis_dates) -> dict:
        """
        Key validation: với mỗi known crisis date,
        hệ thống cảnh báo sớm bao nhiêu phút?
        
        Return: {
            'crisis_date': [...],
            'alert_time':  [...],
            'lead_minutes': [...],   ← dương = cảnh báo trước crisis
            'false_positives': int,
        }
        """
    
    def _generate_recommendation(self, cps: float, regime: str) -> str:
        """
        Human-readable message dựa trên CPS và regime
        VD: "Elevated crisis risk (CPS=78). Pattern similar to VN 2022 selloff.
             Consider reducing exposure."
        """
```

**Bước 2:** Backtest Validation

```bash
python scripts/backtest_early_warning.py \
    --start 2020-01-01 \
    --crisis_dates 2020-03-12 2022-04-21 \
    --output results/ews_backtest.json
```

**Bước 3:** Thêm tests vào `tests/test_early_warning.py`
```python
# Tests cần có (8 tests):
# - test_update_returns_all_keys()
# - test_cps_in_range_0_100()
# - test_regime_weight_applied()
# - test_alert_triggered_above_threshold()
# - test_alert_not_triggered_below_threshold()
# - test_early_warning_lead_time_positive()   ← MUST PASS (win condition)
# - test_false_positive_rate_below_threshold()
# - test_recommendation_text_not_empty()
```

**Bước 4:** Validation targets

```
Metric chính để report trong paper/demo:

1. Lead time: cảnh báo trung bình X phút trước crisis peak
   Target: > 15 phút (actionable lead time)

2. False positive rate: cảnh báo nhầm bao nhiêu lần / ngày
   Target: < 2 lần / ngày (không quá noisy)

3. Recall: % crisis events được cảnh báo đúng
   Target: > 80%

4. ROC AUC: overall discrimination ability
   Target: > 0.75
```

### Files cần tạo / chỉnh sửa
| File | Trạng thái | Mô tả |
|------|-----------|-------|
| `src/models/early_warning.py` | **[NEW]** | Core class QRWEarlyWarningSystem |
| `tests/test_early_warning.py` | **[NEW]** | 8 unit tests |
| `scripts/backtest_early_warning.py` | **[NEW]** | Backtest script |
| `results/ews_backtest.json` | **[NEW]** | Backtest output |
| `src/dashboard/crisis_monitor.py` | **[MODIFY]** | Thêm EWS panel |

---

## Demo Dashboard

```
streamlit run src/dashboard/crisis_monitor.py

┌─────────────────────────────────────────────────────────┐
│  QRW CRISIS INTELLIGENCE MONITOR                        │
│                                                         │
│  ┌──────────────────────┐  ┌──────────────────────────┐ │
│  │  CRISIS PROXIMITY    │  │  REGIME                  │ │
│  │                      │  │                          │ │
│  │    [Gauge 0–100]     │  │  🟡 PRE-CRISIS           │ │
│  │         47           │  │                          │ │
│  │    ELEVATED RISK     │  │  Vol: HIGH               │ │
│  └──────────────────────┘  └──────────────────────────┘ │
│                                                         │
│  TOP HISTORICAL ANALOGS:                                │
│  ① VN-Index Selloff 2022 — 78% similar                  │
│     "Gradual selloff over 3 hours before -5% close"     │
│  ② COVID Flash (Mar 12, 2020) — 61% similar             │
│  ③ China Rate Shock (Aug 2015) — 44% similar            │
│                                                         │
│  QRW PROBABILITY DISTRIBUTION:                          │
│  [Animated chart: distribution evolving over time]      │
│  Normal: ▓▓▓▓▓▓▓▓▓▓▓  Tail building →                  │
│                                                         │
│  SCENARIO SIMULATOR:                                    │
│  [Dropdown: Normal / Mild / Moderate / Severe / VN2022] │
│  [Slider: Severity 1.0x]                                │
│  [Run Simulation] → 1000 paths appear on chart          │
│                                                         │
│  EARLY WARNING HISTORY (last 60 min):                   │
│  [CPS time series with 70% alert threshold line]        │
└─────────────────────────────────────────────────────────┘
```

---

## Research Contributions (để viết paper)

```
Contribution 1: Novel application
  "First application of QRW interference patterns
   to market regime detection using OBI features"

Contribution 2: Crisis fingerprinting methodology
  "QRW-based crisis fingerprinting: a method to
   extract and store market stress signatures
   using quantum probability amplitudes"

Contribution 3: Biased coin calibration
  "Calibrating QRW coin operators from historical
   crisis data for scenario generation"

Contribution 4: Empirical validation
  "Backtest of QRW early warning on VN-Index
   with X minutes average lead time before crisis"
```

---

## Tổng hợp Files cần tạo (Track B)

| File | Trạng thái | Layer | Test count |
|------|-----------|-------|-----------|
| `src/models/regime_classifier.py` | NEW | B1 | 10 |
| `src/models/crisis_fingerprinter.py` | NEW | B2 | 8 |
| `src/models/crisis_simulator.py` | NEW | B3 | 10 |
| `src/models/early_warning.py` | NEW | B4 | 8 |
| `tests/test_regime_classifier.py` | NEW | B1 | 10 |
| `tests/test_crisis_fingerprinter.py` | NEW | B2 | 8 |
| `tests/test_crisis_simulator.py` | NEW | B3 | 10 |
| `tests/test_early_warning.py` | NEW | B4 | 8 |
| `scripts/build_crisis_library.py` | NEW | B2 | — |
| `scripts/backtest_early_warning.py` | NEW | B4 | — |
| `data/crisis_fingerprints/` | NEW DIR | B2 | — |
| `src/dashboard/crisis_monitor.py` | NEW | All | — |
| `requirements.txt` | MODIFY | B1 | — |

**Total new tests:** 36 tests  
**Total target:** 61 (existing) + 36 = **97 tests**

---

## Dependencies cần thêm

```bash
pip install hmmlearn      # HMM cho regime classifier
pip install scipy         # Wasserstein distance, optimization
pip install dtaidistance  # DTW computation (nếu dùng DTW similarity)
pip install streamlit     # Dashboard (đã có)
```

---

## Timeline Tuần 1–8

| Tuần | Layer | Việc cần làm |
|------|-------|-------------|
| 1–2 | **B1** | Regime Classifier + HMM + 10 tests + validate separation |
| 3–4 | **B2** | Crisis data collection + Fingerprint extraction + 8 tests |
| 5–6 | **B3** | Crisis Simulator + biased coin + calibration + 10 tests |
| 7–8 | **B4** | Early Warning System + backtest + 8 tests + dashboard |

---

## Test Plan

```bash
# Chạy tất cả tests:
python -m pytest tests/ -v

# Critical test phải pass (win condition):
python -m pytest tests/test_early_warning.py::test_early_warning_lead_time_positive -v

# Backtest early warning:
python scripts/backtest_early_warning.py \
    --start 2020-01-01 \
    --crisis_dates 2020-03-12 2022-04-21 \
    --output results/ews_backtest.json

# Target: 97 tests pass
```

---

## Tài liệu thi
- Research paper: 4 contributions listed above
- Demo video: Crisis gauge + scenario simulator live
- Backtest report: lead time, false positive rate, ROC AUC

---

## Dependency giữa các Layers

```
B1 (Regime Classifier)
   ↓ cần: QRW amplitude states từ existing pipeline
   
B2 (Crisis Fingerprinter)
   ↓ cần: B1 (regime_classifier) + crisis data + QRW pipeline

B3 (Crisis Simulator)
   ↓ cần: B2 (fingerprints để calibrate) + scipy

B4 (Early Warning)
   ↓ cần: B1 + B2 (tất cả layers trước)
   → B4 là integration layer
```

> [!IMPORTANT]
> **B1 phải hoàn thành trước khi bắt đầu B2, B3, B4.** Nếu làm song song với Track A, B1 share logic với A1 (VolatilityForecaster) — cân nhắc reuse `compute_distribution_variance` và feature extraction.

---

## Điểm mạnh / Rủi ro

| Điểm mạnh | Rủi ro |
|-----------|--------|
| Novel research contribution rõ ràng | Cần crisis data thực (khó lấy VN tick) |
| Demo visual mạnh (crisis gauge) | HMM training cần đủ data |
| 4 research contributions có thể viết paper | Lead time có thể âm nếu model kém |
| Biased coin = đóng góp mới về lý thuyết | DTW computation có thể chậm |

---

*Track B — QRW Crisis Deep Dive | 8 tuần | 4 layers | 97 tests target*
