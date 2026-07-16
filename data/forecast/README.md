# Forecast lane data — klines 1 phút

Data cho lane dự báo phân bố (xem `docs/superpowers/roadmap-to-ceiling.md`).

## Nội dung

| Symbol | Rows | Coverage | Nguồn |
|---|---|---|---|
| BTCUSDT | ~4.66M | 2017-08-17 → 2026-06-30 | Binance Vision monthly 1m klines |
| ETHUSDT | ~4.66M | 2017-08-17 → 2026-06-30 | Binance Vision monthly 1m klines |
| BNBUSDT | ~4.54M | 2017-11-06 → 2026-06-30 | Binance Vision monthly 1m klines |

## Cái gì được commit vào git, cái gì không

- `manifest.json` — **commit.** Ghi mọi tháng đã tải kèm SHA256 **Binance công bố**,
  số rows, coverage. Đây là bằng chứng tái lập bằng mật mã.
- `sample/` — **commit.** Một tuần (2024-01-01→08) mỗi symbol, ~2MB, để inspect schema
  và cho test tự-verify chạy không cần mạng.
- `klines/*.parquet` — **gitignore.** Bulk ~781MB, tải lại được từ manifest.

## Tái tạo từ số 0

```bash
python scripts/fetch_forecast_data.py
```

Downloader verify từng file bằng SHA256 Binance công bố (`.CHECKSUM`), chuẩn hoá
timestamp về mili giây (Binance đổi sang micro giây ở data ~2025), khử trùng lặp,
sắp xếp, ghi parquet per-symbol + manifest. Ngân sách chặn cứng 2GB.

## Chất lượng data (đã xác minh)

Timestamp đơn điệu tăng, 0 trùng lặp, 0 NaN, 0 OHLC lỗi. ~35 khoảng trống mỗi symbol
(~6 ngày trên 9 năm) là downtime sàn thật, không phải lỗi pipeline.

## Schema

11 cột kline chuẩn Binance (đã bỏ cột `unused`): `open_time`, `open`, `high`, `low`,
`close`, `volume`, `close_time`, `quote_volume`, `trade_count`,
`taker_buy_base_volume`, `taker_buy_quote_volume`. `open_time`/`close_time` là
Unix mili giây UTC.
