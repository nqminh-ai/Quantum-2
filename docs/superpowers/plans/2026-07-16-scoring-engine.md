# Scoring Engine (Phase 1) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây `src/scoring/` — proper scoring rules (CRPS, pinball, log-score) và Diebold-Mariano test có HAC — làm nền đo lường cho toàn bộ so sánh QRW vs baseline ở các phase sau.

**Architecture:** Hai module thuần hàm. `rules.py` chấm điểm một dự báo so với một quan sát; `dm.py` so sánh hai chuỗi loss có ý nghĩa thống kê. Mọi hàm test được bằng **neo dạng đóng** (CRPS Gaussian có công thức đóng) hoặc **giá trị hand-computed** — không test tự khẳng định.

**Tech Stack:** Python 3.13, numpy, scipy.stats, pytest. Không thêm dependency mới.

## Global Constraints

- **CRPS dùng ước lượng fair/unbiased (Zamo-Naveau).** Ước lượng thường phạt ensemble nhỏ → thiên vị chống QRW một cách giả tạo. (spec §5.2)
- **Phần pairwise của CRPS fair phải O(n log n) qua sort — KHÔNG được dựng ma trận |x_i − x_j| đầy đủ.** Với n=200k, ma trận đầy đủ cần ~298 GiB và làm nổ bộ nhớ. (đã kiểm chứng)
- **DM bắt buộc HAC (Newey-West).** Horizon chồng lấn tạo tự tương quan MA(h−1); bỏ HAC cho p-value nhỏ giả tạo. Lag mặc định = h−1. (spec §5.3)
- **log_score CHỈ cho model có density giải tích.** Không KDE sample để ép log-score. (spec §5.2)
- **Không in `p=0`.** Báo cáo p-value nhỏ nhất là một sàn (ví dụ `<1e-16`), không phải 0.
- Test chuẩn: `python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-plan`
- Commit message tiếng Việt, kết thúc `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>`. Heredoc (Git Bash).
- **KHÔNG `git add -A`** — chỉ add đường dẫn cụ thể.
- Số test hiện tại: 232 passed, 1 skipped. Mỗi task chỉ được TĂNG số passed.

---

## File Structure

| Đường dẫn | Trách nhiệm |
|---|---|
| `src/scoring/__init__.py` | Export công khai: `crps_gaussian`, `crps_sample`, `pinball_loss`, `log_score`, `diebold_mariano`, `DMResult` |
| `src/scoring/rules.py` | Proper scoring rules (một dự báo vs một quan sát) |
| `src/scoring/dm.py` | Diebold-Mariano có HAC (so hai chuỗi loss) |
| `tests/test_scoring_rules.py` | Neo dạng đóng + hội tụ cho rules |
| `tests/test_scoring_dm.py` | Neo hand-computed cho DM |

**Giá trị golden dạng đóng (đã kiểm chứng, dùng nguyên văn trong test):**

```
CRPS(N(0,1), 0) = 0.2336949773
CRPS(N(0,1), 1) = 0.6024413576
CRPS(N(0,1), 2) = 1.4527918217
CRPS(N(2,3), 5) = 1.8073240729
```

---

### Task 1: CRPS Gaussian dạng đóng

Đây là **neo** cho mọi thứ sau: ước lượng fair (Task 2) phải hội tụ về hàm này, và
các forecaster giải tích dùng nó trực tiếp.

Công thức: `CRPS(N(μ,σ), y) = σ·[ z·(2Φ(z)−1) + 2φ(z) − 1/√π ]`, `z = (y−μ)/σ`.

**Files:**
- Create: `src/scoring/rules.py`
- Create: `src/scoring/__init__.py`
- Test: `tests/test_scoring_rules.py`

**Interfaces:**
- Produces: `crps_gaussian(mu: float, sigma: float, y: float) -> float`

- [ ] **Step 1: Viết test thất bại**

Tạo `tests/test_scoring_rules.py`:

```python
"""Test proper scoring rules với neo dạng đóng."""

from __future__ import annotations

import numpy as np
import pytest

from src.scoring.rules import crps_gaussian


def test_crps_gaussian_khop_dang_dong() -> None:
    assert crps_gaussian(0.0, 1.0, 0.0) == pytest.approx(0.2336949773, abs=1e-9)
    assert crps_gaussian(0.0, 1.0, 1.0) == pytest.approx(0.6024413576, abs=1e-9)
    assert crps_gaussian(0.0, 1.0, 2.0) == pytest.approx(1.4527918217, abs=1e-9)
    assert crps_gaussian(2.0, 3.0, 5.0) == pytest.approx(1.8073240729, abs=1e-9)


def test_crps_gaussian_doi_xung_quanh_mean() -> None:
    # CRPS chỉ phụ thuộc |y-mu|, nên đối xứng quanh mean
    assert crps_gaussian(0.0, 1.0, 1.5) == pytest.approx(
        crps_gaussian(0.0, 1.0, -1.5), abs=1e-12
    )


def test_crps_gaussian_sigma_khong_hop_le() -> None:
    with pytest.raises(ValueError):
        crps_gaussian(0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        crps_gaussian(0.0, -1.0, 1.0)
```

- [ ] **Step 2: Chạy test để xác nhận fail**

Run: `python -m pytest tests/test_scoring_rules.py -q -p no:cacheprovider --basetemp=.test-tmp-plan`
Expected: FAIL với `ModuleNotFoundError: No module named 'src.scoring'`

- [ ] **Step 3: Viết implementation**

Tạo `src/scoring/rules.py`:

```python
"""Proper scoring rules cho dự báo phân bố."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def crps_gaussian(mu: float, sigma: float, y: float) -> float:
    """CRPS dạng đóng cho dự báo N(mu, sigma) tại quan sát y."""
    if not sigma > 0.0:
        raise ValueError("sigma phải dương")
    z = (float(y) - float(mu)) / float(sigma)
    return float(
        sigma * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    )
```

Tạo `src/scoring/__init__.py`:

```python
"""Proper scoring rules và kiểm định so sánh dự báo."""

from .rules import crps_gaussian

__all__ = ["crps_gaussian"]
```

- [ ] **Step 4: Chạy test để xác nhận pass**

Run: `python -m pytest tests/test_scoring_rules.py -q -p no:cacheprovider --basetemp=.test-tmp-plan`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add src/scoring/rules.py src/scoring/__init__.py tests/test_scoring_rules.py
git commit -m "$(cat <<'EOF'
Scoring: CRPS Gaussian dạng đóng làm neo test

CRPS(N(mu,sigma),y) có công thức đóng. Đây là neo cho ước lượng fair
(hội tụ về hàm này) và cho forecaster giải tích dùng trực tiếp.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
EOF
)"
```

---

### Task 2: CRPS fair từ ensemble sample (O(n log n))

Ước lượng fair/unbiased (Zamo-Naveau 2018):

```
CRPS_fair = mean_i |x_i − y|  −  (1 / (2·n·(n−1))) · Σ_i Σ_j |x_i − x_j|
```

Phần pairwise tính qua sort, KHÔNG dựng ma trận đầy đủ. Với `x` sắp tăng, chỉ số
`i = 0..n−1`:

```
Σ_i Σ_j |x_i − x_j| = 2 · Σ_i x_(i) · (2i − n + 1)
```

(đã kiểm chứng khớp naive tới 6 chữ số thập phân, và hội tụ về `crps_gaussian`).

**Files:**
- Modify: `src/scoring/rules.py`
- Modify: `src/scoring/__init__.py`
- Test: `tests/test_scoring_rules.py`

**Interfaces:**
- Consumes: `crps_gaussian` (Task 1) làm neo hội tụ.
- Produces: `crps_sample(samples: np.ndarray, y: float) -> float`

- [ ] **Step 1: Viết test thất bại**

Thêm vào `tests/test_scoring_rules.py`:

```python
from src.scoring.rules import crps_sample


def test_crps_sample_hoi_tu_ve_dang_dong() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(500_000)
    for y in (0.0, 1.0, 2.0):
        assert crps_sample(x, y) == pytest.approx(crps_gaussian(0.0, 1.0, y), abs=3e-3)


def test_crps_sample_khop_naive_tren_n_nho() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(500)
    y = 0.3
    naive = np.abs(x - y).mean() - np.abs(x[:, None] - x[None, :]).sum() / (
        2 * len(x) * (len(x) - 1)
    )
    assert crps_sample(x, y) == pytest.approx(naive, abs=1e-9)


def test_crps_sample_khong_dung_ma_tran_day_du() -> None:
    # 300k mẫu: nếu dựng ma trận đầy đủ sẽ cần ~670 GiB và nổ bộ nhớ.
    # Test này chạy được nghĩa là implementation dùng O(n log n).
    rng = np.random.default_rng(2)
    x = rng.standard_normal(300_000)
    assert np.isfinite(crps_sample(x, 0.0))


def test_crps_sample_can_it_nhat_hai_mau() -> None:
    with pytest.raises(ValueError):
        crps_sample(np.array([1.0]), 0.0)
```

- [ ] **Step 2: Chạy test để xác nhận fail**

Run: `python -m pytest tests/test_scoring_rules.py::test_crps_sample_hoi_tu_ve_dang_dong -q -p no:cacheprovider --basetemp=.test-tmp-plan`
Expected: FAIL với `ImportError: cannot import name 'crps_sample'`

- [ ] **Step 3: Viết implementation**

Thêm vào `src/scoring/rules.py`:

```python
def crps_sample(samples: np.ndarray, y: float) -> float:
    """CRPS ước lượng fair (Zamo-Naveau) từ ensemble, O(n log n)."""
    values = np.asarray(samples, dtype=np.float64).reshape(-1)
    n = values.size
    if n < 2:
        raise ValueError("crps_sample cần ít nhất hai mẫu")
    if not np.isfinite(values).all():
        raise ValueError("samples phải hữu hạn")
    term1 = float(np.abs(values - float(y)).mean())
    ordered = np.sort(values)
    index = np.arange(n, dtype=np.float64)
    pairwise = 2.0 * float(np.sum(ordered * (2.0 * index - n + 1.0)))
    term2 = pairwise / (2.0 * n * (n - 1))
    return term1 - term2
```

Cập nhật `src/scoring/__init__.py`:

```python
from .rules import crps_gaussian, crps_sample

__all__ = ["crps_gaussian", "crps_sample"]
```

- [ ] **Step 4: Chạy test để xác nhận pass**

Run: `python -m pytest tests/test_scoring_rules.py -q -p no:cacheprovider --basetemp=.test-tmp-plan`
Expected: `7 passed`

- [ ] **Step 5: Commit**

```bash
git add src/scoring/rules.py src/scoring/__init__.py tests/test_scoring_rules.py
git commit -m "$(cat <<'EOF'
Scoring: CRPS fair từ ensemble, O(n log n)

Ước lượng Zamo-Naveau, phần pairwise qua sort thay vì ma trận |xi-xj|
đầy đủ (ma trận đầy đủ cần ~298 GiB ở n=200k). Test xác nhận hội tụ về
CRPS Gaussian dạng đóng và khớp naive trên n nhỏ.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
EOF
)"
```

---

### Task 3: Pinball loss + log-score

Pinball (quantile loss) tại mức `tau`:

```
pinball(q, tau, y) = (y − q)·tau        nếu y ≥ q
                     (q − y)·(1 − tau)   nếu y <  q
```

Neo: tại `tau=0.5`, pinball = `0.5·|y − q|` (đã kiểm chứng: pinball(0,0.5,4)=2.0).

log-score = `−log_density` (negative log-likelihood). Chỉ cho model giải tích.

**Files:**
- Modify: `src/scoring/rules.py`
- Modify: `src/scoring/__init__.py`
- Test: `tests/test_scoring_rules.py`

**Interfaces:**
- Produces:
  - `pinball_loss(quantile: float, level: float, y: float) -> float`
  - `log_score(log_density: float) -> float`

- [ ] **Step 1: Viết test thất bại**

Thêm vào `tests/test_scoring_rules.py`:

```python
from src.scoring.rules import log_score, pinball_loss


def test_pinball_median_bang_nua_mae() -> None:
    assert pinball_loss(0.0, 0.5, 4.0) == pytest.approx(2.0)
    assert pinball_loss(0.0, 0.5, -4.0) == pytest.approx(2.0)
    assert pinball_loss(3.0, 0.5, 3.0) == pytest.approx(0.0)


def test_pinball_bat_doi_xung_theo_level() -> None:
    # y trên quantile: phạt theo tau; y dưới: phạt theo (1-tau)
    assert pinball_loss(0.0, 0.9, 10.0) == pytest.approx(9.0)   # (10-0)*0.9
    assert pinball_loss(0.0, 0.9, -10.0) == pytest.approx(1.0)  # (0-(-10))*0.1


def test_pinball_level_khong_hop_le() -> None:
    with pytest.raises(ValueError):
        pinball_loss(0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        pinball_loss(0.0, 1.0, 1.0)


def test_log_score_la_am_log_density() -> None:
    assert log_score(np.log(0.5)) == pytest.approx(-np.log(0.5))
    assert log_score(0.0) == pytest.approx(0.0)
```

- [ ] **Step 2: Chạy test để xác nhận fail**

Run: `python -m pytest tests/test_scoring_rules.py::test_pinball_median_bang_nua_mae -q -p no:cacheprovider --basetemp=.test-tmp-plan`
Expected: FAIL với `ImportError: cannot import name 'pinball_loss'`

- [ ] **Step 3: Viết implementation**

Thêm vào `src/scoring/rules.py`:

```python
def pinball_loss(quantile: float, level: float, y: float) -> float:
    """Pinball/quantile loss của dự báo quantile `quantile` tại mức `level`."""
    if not 0.0 < level < 1.0:
        raise ValueError("level phải trong khoảng (0, 1)")
    error = float(y) - float(quantile)
    return float(error * level if error >= 0.0 else -error * (1.0 - level))


def log_score(log_density: float) -> float:
    """Negative log-likelihood. Chỉ dùng cho model có density giải tích."""
    return float(-log_density)
```

Cập nhật `src/scoring/__init__.py`:

```python
from .rules import crps_gaussian, crps_sample, log_score, pinball_loss

__all__ = ["crps_gaussian", "crps_sample", "log_score", "pinball_loss"]
```

- [ ] **Step 4: Chạy test để xác nhận pass**

Run: `python -m pytest tests/test_scoring_rules.py -q -p no:cacheprovider --basetemp=.test-tmp-plan`
Expected: `11 passed`

- [ ] **Step 5: Commit**

```bash
git add src/scoring/rules.py src/scoring/__init__.py tests/test_scoring_rules.py
git commit -m "$(cat <<'EOF'
Scoring: pinball loss + log-score

Pinball tại tau=0.5 = 0.5*|y-q| (neo test). log_score = -log_density,
chỉ cho model giải tích (không KDE sample để ép log-score).

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
EOF
)"
```

---

### Task 4: Diebold-Mariano có HAC

So hai chuỗi loss theo thời gian. Chuỗi hiệu `d_t = loss_a_t − loss_b_t`.

- Phương sai dài hạn HAC (Newey-West): `γ0 + 2·Σ_{k=1}^{L} (1 − k/(L+1))·γ_k`,
  `γ_k` là tự hiệp phương sai của `d` tại lag `k`.
- `L = hac_lag` nếu truyền, ngược lại `L = horizon − 1` (tối thiểu 0).
- `Var(d̄) = HAC_var / T`.  `DM_stat = d̄ / √Var(d̄)`.
- `DM_stat < 0` nghĩa là model A có loss nhỏ hơn (A tốt hơn B).
- p-value hai phía qua chuẩn N(0,1); sàn `1e-16`, không in 0.
- Nếu `HAC_var ≤ 0` (chuỗi hằng số): trả `stat=0, p_value=1` nếu `d̄=0`, ngược lại
  `stat=±inf, p_value=1e-16` cùng dấu `d̄`.

**Neo hand-computed** (lag=0 → HAC = phương sai mẫu ddof=0):
`d = [1, 2, 3]` → `d̄=2`, `γ0=(1+0+1)/3=0.6667`, `Var(d̄)=0.6667/3=0.2222`,
`DM_stat = 2/√0.2222 = 4.2426`.

**Files:**
- Create: `src/scoring/dm.py`
- Modify: `src/scoring/__init__.py`
- Test: `tests/test_scoring_dm.py`

**Interfaces:**
- Produces:
  - `DMResult` — dataclass `frozen=True` với `stat: float`, `p_value: float`, `ci_95: tuple[float, float]`
  - `diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, horizon: int, hac_lag: int | None = None) -> DMResult`

- [ ] **Step 1: Viết test thất bại**

Tạo `tests/test_scoring_dm.py`:

```python
"""Test Diebold-Mariano với neo hand-computed."""

from __future__ import annotations

import numpy as np
import pytest

from src.scoring.dm import DMResult, diebold_mariano


def test_dm_loss_giong_het_ra_khong() -> None:
    loss = np.array([0.5, 0.4, 0.6, 0.5, 0.45])
    result = diebold_mariano(loss, loss.copy(), horizon=1)
    assert result.stat == pytest.approx(0.0)
    assert result.p_value == pytest.approx(1.0)


def test_dm_neo_hand_computed_lag0() -> None:
    # d = [1,2,3], hac_lag=0 -> HAC = var(ddof=0) = 0.6667
    # Var(d_bar)=0.2222, stat = 2/sqrt(0.2222) = 4.2426
    loss_a = np.array([1.0, 2.0, 3.0])
    loss_b = np.array([0.0, 0.0, 0.0])
    result = diebold_mariano(loss_a, loss_b, horizon=1, hac_lag=0)
    assert result.stat == pytest.approx(4.242640687, abs=1e-6)


def test_dm_dau_stat_bao_model_nao_tot_hon() -> None:
    # d có phương sai dương (không hằng số) -> đi đường DM bình thường,
    # không phải nhánh suy biến. loss_a nhỏ hơn loss_b trung bình 0.1.
    rng = np.random.default_rng(0)
    base = rng.random(200)
    loss_a = base
    loss_b = base + rng.normal(0.1, 0.03, size=200)  # B lớn hơn, có nhiễu
    result = diebold_mariano(loss_a, loss_b, horizon=1, hac_lag=0)
    assert np.isfinite(result.stat)    # đường bình thường, không phải inf
    assert result.stat < 0.0           # A tốt hơn -> stat âm
    assert result.p_value < 0.05


def test_dm_khong_in_p_bang_0() -> None:
    loss_a = np.zeros(500)
    loss_b = np.ones(500)
    result = diebold_mariano(loss_a, loss_b, horizon=1, hac_lag=0)
    assert result.p_value > 0.0        # sàn, không phải 0

def test_dm_do_dai_khong_khop() -> None:
    with pytest.raises(ValueError):
        diebold_mariano(np.zeros(5), np.zeros(4), horizon=1)


def test_dm_lag_mac_dinh_theo_horizon() -> None:
    # horizon=5 -> lag mặc định 4; kết quả khác lag=0 khi d có tự tương quan
    rng = np.random.default_rng(3)
    d = np.cumsum(rng.standard_normal(300)) * 0.01  # có tự tương quan
    loss_a, loss_b = d, np.zeros_like(d)
    r_default = diebold_mariano(loss_a, loss_b, horizon=5)
    r_lag0 = diebold_mariano(loss_a, loss_b, horizon=5, hac_lag=0)
    assert r_default.stat != pytest.approx(r_lag0.stat)
```

- [ ] **Step 2: Chạy test để xác nhận fail**

Run: `python -m pytest tests/test_scoring_dm.py -q -p no:cacheprovider --basetemp=.test-tmp-plan`
Expected: FAIL với `ModuleNotFoundError: No module named 'src.scoring.dm'`

- [ ] **Step 3: Viết implementation**

Tạo `src/scoring/dm.py`:

```python
"""Diebold-Mariano test có hiệu chỉnh HAC (Newey-West)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

_P_FLOOR = 1e-16


@dataclass(frozen=True)
class DMResult:
    stat: float
    p_value: float
    ci_95: tuple[float, float]


def _hac_variance(d: np.ndarray, lag: int) -> float:
    """Phương sai dài hạn Newey-West của chuỗi d."""
    d = d - d.mean()
    n = d.size
    gamma0 = float(np.dot(d, d) / n)
    total = gamma0
    for k in range(1, lag + 1):
        weight = 1.0 - k / (lag + 1.0)
        gamma_k = float(np.dot(d[k:], d[:-k]) / n)
        total += 2.0 * weight * gamma_k
    return total


def diebold_mariano(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    horizon: int,
    hac_lag: int | None = None,
) -> DMResult:
    """So hai chuỗi loss. stat < 0 nghĩa là model A tốt hơn B."""
    a = np.asarray(loss_a, dtype=np.float64).reshape(-1)
    b = np.asarray(loss_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("loss_a và loss_b phải cùng độ dài")
    if a.size < 2:
        raise ValueError("cần ít nhất hai quan sát")
    if horizon < 1:
        raise ValueError("horizon phải >= 1")
    lag = (horizon - 1) if hac_lag is None else hac_lag
    if lag < 0:
        raise ValueError("hac_lag không được âm")

    d = a - b
    d_bar = float(d.mean())
    hac_var = _hac_variance(d, lag)
    var_mean = hac_var / d.size

    if var_mean <= 0.0:
        if d_bar == 0.0:
            return DMResult(0.0, 1.0, (0.0, 0.0))
        stat = float(np.sign(d_bar) * np.inf)
        return DMResult(stat, _P_FLOOR, (d_bar, d_bar))

    se = float(np.sqrt(var_mean))
    stat = d_bar / se
    p_value = max(2.0 * float(norm.cdf(-abs(stat))), _P_FLOOR)
    ci = (d_bar - 1.959964 * se, d_bar + 1.959964 * se)
    return DMResult(stat, p_value, ci)
```

Cập nhật `src/scoring/__init__.py`:

```python
from .dm import DMResult, diebold_mariano
from .rules import crps_gaussian, crps_sample, log_score, pinball_loss

__all__ = [
    "DMResult",
    "crps_gaussian",
    "crps_sample",
    "diebold_mariano",
    "log_score",
    "pinball_loss",
]
```

- [ ] **Step 4: Chạy test để xác nhận pass**

Run: `python -m pytest tests/test_scoring_dm.py -q -p no:cacheprovider --basetemp=.test-tmp-plan`
Expected: `6 passed`

- [ ] **Step 5: Chạy toàn suite + kiểm tra cô lập archive**

Run:
```bash
python scripts/check_archive_isolation.py && python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-plan 2>&1 | tail -1
```
Expected: `OK: ...` rồi `249 passed, 1 skipped` (232 + 11 rules + 6 dm = 249)

- [ ] **Step 6: Commit**

```bash
git add src/scoring/dm.py src/scoring/__init__.py tests/test_scoring_dm.py
git commit -m "$(cat <<'EOF'
Scoring: Diebold-Mariano có HAC (Newey-West)

Horizon chồng lấn tạo MA(h-1), lag HAC mặc định = h-1. stat<0 nghĩa là
model A tốt hơn. Không in p=0 (sàn 1e-16). Neo hand-computed: d=[1,2,3]
lag=0 -> stat=4.2426.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
EOF
)"
```

---

## Tiêu chí hoàn thành plan

- [ ] `src/scoring/` export đủ 6 tên: `crps_gaussian`, `crps_sample`, `pinball_loss`, `log_score`, `diebold_mariano`, `DMResult`.
- [ ] Mọi test dùng neo dạng đóng hoặc hand-computed — không test tự khẳng định.
- [ ] `crps_sample` chạy được với n=300k (không dựng ma trận đầy đủ).
- [ ] Full suite: `249 passed, 1 skipped`, 0 failed.
- [ ] `check_archive_isolation.py` → OK.
- [ ] Không `git add -A`; không file thừa (`.claude/`, `__pycache__`) trong commit.

## Sau plan này

Plan 3 (forecaster): `src/forecast/base.py` protocol `DistributionForecaster`, adapter QRW
(dùng `src.qrw.HeavyTailAdaptiveQRW`), baseline giải tích GARCH-t/EGARCH/HAR-RV — dùng
`crps_sample` cho QRW (sample-based) và `crps_gaussian`/`log_score` cho baseline giải tích.
Plan 4 (harness + tiền đăng ký + chạy test set).
