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
