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
