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
