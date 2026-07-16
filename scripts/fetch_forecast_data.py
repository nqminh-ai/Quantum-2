"""Tải lịch sử klines 1 phút liên tục cho lane dự báo phân bố.

Khác với scripts/track_b_import_data.py (chỉ tải cửa sổ khủng hoảng hẹp), script
này tải TOÀN BỘ lịch sử tháng cho nhiều symbol từ Binance Vision, verify từng
file bằng SHA256 mà Binance công bố, và ghi manifest provenance đầy đủ.

Bulk parquet bị gitignore; manifest (kèm checksum công bố) được commit để repo
tự chứng minh tính tái lập.

Chạy:  python scripts/fetch_forecast_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trade_count", "taker_buy_base_volume",
    "taker_buy_quote_volume", "unused",
]
DEFAULT_SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
DEFAULT_START = "2017-08"
BUDGET_BYTES = 2 * 1024**3  # 2 GB cứng, khớp yêu cầu tránh đầy bộ nhớ


def iter_months(start_ym: str, end_ym: str) -> list[str]:
    """Sinh danh sách 'YYYY-MM' từ start tới end (bao gồm cả hai)."""
    start_y, start_m = (int(x) for x in start_ym.split("-"))
    end_y, end_m = (int(x) for x in end_ym.split("-"))
    months: list[str] = []
    y, m = start_y, start_m
    while (y, m) <= (end_y, end_m):
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return months


def last_complete_month(today: date) -> str:
    """Tháng hoàn chỉnh gần nhất (tháng trước tháng hiện tại)."""
    y, m = today.year, today.month - 1
    if m < 1:
        m, y = 12, y - 1
    return f"{y:04d}-{m:02d}"


def _download(url: str, *, timeout: int = 60) -> bytes | None:
    """Trả về nội dung, hoặc None nếu 404 (tháng trước khi symbol niêm yết)."""
    response = requests.get(url, timeout=timeout)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.content


def _published_sha256(symbol: str, month: str) -> str | None:
    """SHA256 Binance công bố cho file tháng, hoặc None nếu không có."""
    url = f"{BASE_URL}/{symbol}/1m/{symbol}-1m-{month}.zip.CHECKSUM"
    content = _download(url, timeout=30)
    if content is None:
        return None
    return content.decode("utf-8").split()[0].strip().lower()


def fetch_month(symbol: str, month: str) -> dict[str, Any] | None:
    """Tải + verify một tháng. None nếu tháng không tồn tại (404)."""
    url = f"{BASE_URL}/{symbol}/1m/{symbol}-1m-{month}.zip"
    zip_bytes = _download(url)
    if zip_bytes is None:
        return None
    actual = hashlib.sha256(zip_bytes).hexdigest()
    published = _published_sha256(symbol, month)
    if published is not None and actual != published:
        raise RuntimeError(
            f"checksum lệch cho {symbol} {month}: "
            f"tải={actual} vs công bố={published}"
        )
    frame = _zip_to_frame(zip_bytes)
    return {
        "month": month,
        "bytes": len(zip_bytes),
        "sha256": actual,
        "sha256_verified": published is not None and actual == published,
        "rows": len(frame),
        "frame": frame,
    }


def _normalize_ms(series: pd.Series) -> pd.Series:
    """Chuẩn hoá timestamp về mili giây, độc lập theo TỪNG giá trị.

    Binance đổi đơn vị klines từ mili giây sang micro giây ở data gần đây
    (~2025). Trong khoảng 2017-2026, mili giây ~1.7e12 (< 1e13); micro giây
    ~1.7e15 (>= 1e13). Chỉ chia những giá trị còn quá lớn — không đụng giá
    trị đã ở dải ms, kể cả khi series trộn nhiều đơn vị. Xử lý cả nano giây.
    """
    values = series.astype("int64")
    mask = values.abs() >= 10**13
    while mask.any():
        values = values.where(~mask, values // 1000)
        mask = values.abs() >= 10**13
    return values


def _zip_to_frame(zip_bytes: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        name = archive.namelist()[0]
        with archive.open(name) as handle:
            head = handle.read(32)
    skip = 1 if head[:9] == b"open_time" else 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        name = archive.namelist()[0]
        frame = pd.read_csv(
            archive.open(name),
            header=None,
            names=KLINE_COLUMNS,
            skiprows=skip,
        )
    frame = frame.drop(columns=["unused"])
    frame["open_time"] = _normalize_ms(frame["open_time"])
    frame["close_time"] = _normalize_ms(frame["close_time"])
    return frame


def fetch_symbol(
    symbol: str,
    months: list[str],
    out_dir: Path,
    *,
    budget_remaining: int,
) -> tuple[dict[str, Any], int]:
    """Tải mọi tháng của một symbol, ghi parquet, trả về (record, bytes_used)."""
    frames: list[pd.DataFrame] = []
    month_records: list[dict[str, Any]] = []
    used = 0
    for month in months:
        if used >= budget_remaining:
            print(f"  [{symbol}] chạm ngân sách, dừng tại {month}", file=sys.stderr)
            break
        result = fetch_month(symbol, month)
        if result is None:
            continue
        used += result["bytes"]
        frames.append(result.pop("frame"))
        month_records.append(result)
        flag = "verified" if result["sha256_verified"] else "no-checksum"
        print(f"  [{symbol}] {month}: {result['rows']} rows, {flag}")
    if not frames:
        return {"symbol": symbol, "months": [], "total_rows": 0}, used
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates("open_time").sort_values("open_time")
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"{symbol}_1m.parquet"
    combined.to_parquet(parquet_path, index=False)
    try:
        parquet_ref = str(parquet_path.relative_to(ROOT))
    except ValueError:
        parquet_ref = str(parquet_path)
    record = {
        "symbol": symbol,
        "interval": "1m",
        "source": BASE_URL,
        "parquet": parquet_ref,
        "total_rows": len(combined),
        "coverage_start": int(combined["open_time"].min()),
        "coverage_end": int(combined["open_time"].max()),
        "months": month_records,
    }
    return record, used


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=last_complete_month(date.today()))
    parser.add_argument("--out", type=Path, default=ROOT / "data/forecast")
    parser.add_argument("--budget-bytes", type=int, default=BUDGET_BYTES)
    args = parser.parse_args()

    months = iter_months(args.start, args.end)
    print(f"Tải {len(args.symbols)} symbol × tối đa {len(months)} tháng "
          f"({args.start} → {args.end}), ngân sách {args.budget_bytes/1024**3:.1f} GB")
    out_klines = args.out / "klines"
    records: list[dict[str, Any]] = []
    total_used = 0
    for symbol in args.symbols:
        record, used = fetch_symbol(
            symbol, months, out_klines,
            budget_remaining=args.budget_bytes - total_used,
        )
        total_used += used
        records.append(record)
        print(f"[{symbol}] xong: {record.get('total_rows', 0)} rows, "
              f"tổng đã dùng {total_used/1024**2:.0f} MB")

    manifest = {
        "schema_version": "forecast_klines_v1",
        "generated_utc": pd.Timestamp.utcnow().isoformat(),
        "budget_bytes": args.budget_bytes,
        "bytes_downloaded": total_used,
        "symbols": records,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nManifest: {manifest_path.relative_to(ROOT)}")
    print(f"Tổng tải: {total_used/1024**2:.0f} MB / {args.budget_bytes/1024**3:.1f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
