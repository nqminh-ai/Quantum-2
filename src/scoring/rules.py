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
