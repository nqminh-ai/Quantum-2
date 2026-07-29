"""The discovery cache must key on every parameter that changes the bytes."""

from __future__ import annotations

from datetime import date

import pytest

from scripts import discover_crisis_events as discovery


def _record_requests(monkeypatch) -> list:
    """Capture the cache paths fetch is asked for, and download nothing."""
    seen: list = []

    def fake_fetch(session, url, cache):
        seen.append((url, cache))
        return None

    monkeypatch.setattr(discovery, "fetch", fake_fetch)
    return seen


def test_daily_cache_path_carries_the_symbol(tmp_path, monkeypatch) -> None:
    """Scanning a second asset must not replay the first one's archives.

    Without the symbol in the path, a run for ETHUSDT read BTCUSDT's cached
    zips and reported an identical event list with every magnitude matching to
    the digit. That looked like a finding about market-wide crises and was
    entirely an artifact.
    """
    seen = _record_requests(monkeypatch)
    with pytest.raises(RuntimeError, match="no daily history"):
        discovery.daily_history(
            None, "ETHUSDT", tmp_path, date(2020, 1, 1), date(2020, 3, 1)
        )
    assert seen, "no archive was requested"
    for url, cache in seen:
        assert "ETHUSDT" in url
        assert "ETHUSDT" in cache.parts


def test_minute_cache_path_carries_the_symbol(tmp_path, monkeypatch) -> None:
    seen = _record_requests(monkeypatch)
    assert (
        discovery.measure_window(
            None, "ETHUSDT", tmp_path, (date(2020, 3, 12), date(2020, 3, 12)),
            pad_days=1,
        )
        is None
    )
    assert seen
    for url, cache in seen:
        assert "ETHUSDT" in url
        assert "ETHUSDT" in cache.parts


def test_two_symbols_never_share_a_cache_entry(tmp_path, monkeypatch) -> None:
    paths = {}
    for symbol in ("BTCUSDT", "ETHUSDT"):
        seen = _record_requests(monkeypatch)
        with pytest.raises(RuntimeError):
            discovery.daily_history(
                None, symbol, tmp_path, date(2020, 1, 1), date(2020, 2, 1)
            )
        paths[symbol] = {cache for _, cache in seen}
    assert paths["BTCUSDT"] and paths["ETHUSDT"]
    assert not (paths["BTCUSDT"] & paths["ETHUSDT"])
