"""Test proper scoring rules với neo dạng đóng."""

from __future__ import annotations

import numpy as np
import pytest

from src.scoring.rules import crps_gaussian, crps_sample, log_score, pinball_loss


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
