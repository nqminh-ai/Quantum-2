"""Test hàm thuần của downloader lịch sử dự báo (không chạm mạng)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.fetch_forecast_data import (
    _normalize_ms,
    iter_months,
    last_complete_month,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data/forecast/sample"
SAMPLE_FILES = sorted(SAMPLE_DIR.glob("*.parquet")) if SAMPLE_DIR.exists() else []


def test_iter_months_bao_gom_hai_dau() -> None:
    assert iter_months("2017-08", "2017-08") == ["2017-08"]
    assert iter_months("2017-11", "2018-02") == [
        "2017-11", "2017-12", "2018-01", "2018-02",
    ]


def test_iter_months_dem_dung_qua_nhieu_nam() -> None:
    assert len(iter_months("2017-08", "2026-07")) == 108


def test_last_complete_month_lui_mot_thang() -> None:
    assert last_complete_month(dt.date(2026, 7, 16)) == "2026-06"
    assert last_complete_month(dt.date(2026, 1, 5)) == "2025-12"


def test_normalize_ms_giu_nguyen_mili_giay() -> None:
    # ms trong dải 2017-2026 không bị đụng
    assert _normalize_ms(pd.Series([1502942400000])).tolist() == [1502942400000]


def test_normalize_ms_micro_giay_ve_mili_giay() -> None:
    # Regression: Binance đổi klines sang micro giây ở data ~2025.
    # 1782863940000000 (µs) phải thành 1782863940000 (ms).
    assert _normalize_ms(pd.Series([1782863940000000])).tolist() == [1782863940000]


def test_normalize_ms_xu_ly_series_tron_don_vi() -> None:
    # Lỗi cũ: chia toàn series khi bất kỳ giá trị nào quá lớn, làm hỏng
    # giá trị vốn đã đúng. Per-value phải giữ giá trị ms nguyên vẹn.
    mixed = pd.Series([1502942400000, 1782863940000000, 1782863940000000000])
    assert _normalize_ms(mixed).tolist() == [
        1502942400000, 1782863940000, 1782863940000,
    ]


def test_normalize_ms_moi_gia_tri_ra_nam_hop_le() -> None:
    values = _normalize_ms(
        pd.Series([1502942400000, 1782863940000000, 1782863940000000000])
    ).tolist()
    for value in values:
        year = dt.datetime.fromtimestamp(value / 1000, dt.UTC).year
        assert 2017 <= year <= 2026


# --- Tự-verify slice mẫu đã commit (repo tự chứng minh data đúng) ---------


@pytest.mark.skipif(not SAMPLE_FILES, reason="chưa có slice mẫu forecast")
@pytest.mark.parametrize("path", SAMPLE_FILES, ids=lambda p: p.stem)
def test_slice_mau_toan_ven(path: Path) -> None:
    """Slice mẫu commit vào git phải sạch: ms, không NaN, OHLC hợp lệ, đơn điệu."""
    df = pd.read_parquet(path)
    ot = df["open_time"].to_numpy()

    # Timestamp là mili giây (không lọt µs — regression cho lỗi Binance ~2025)
    assert (ot < 10**13).all(), "còn timestamp micro giây trong slice đã commit"
    assert bool(np.all(np.diff(ot) > 0)), "open_time phải đơn điệu tăng"
    assert int(df["open_time"].duplicated().sum()) == 0

    # Không thiếu giá trị, OHLC hợp lệ
    assert int(df[["open", "high", "low", "close", "volume"]].isna().sum().sum()) == 0
    o, h, l, c = (df[x].to_numpy() for x in ["open", "high", "low", "close"])
    assert int(((h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (h < l)).sum()) == 0

    # Slice mẫu là một tuần liên tục 1 phút = 10080 nến
    assert len(df) == 10080
