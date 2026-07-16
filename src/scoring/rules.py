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


def pinball_loss(quantile: float, level: float, y: float) -> float:
    """Pinball/quantile loss của dự báo quantile `quantile` tại mức `level`."""
    if not 0.0 < level < 1.0:
        raise ValueError("level phải trong khoảng (0, 1)")
    error = float(y) - float(quantile)
    return float(error * level if error >= 0.0 else -error * (1.0 - level))


def log_score(log_density: float) -> float:
    """Negative log-likelihood. Chỉ dùng cho model có density giải tích."""
    return float(-log_density)
