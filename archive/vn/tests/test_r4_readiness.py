from __future__ import annotations

from archive.vn.scripts.r4_readiness_audit import build_readiness
from archive.vn.scripts.vn_phase4_events import main as phase4_main


def test_r4_readiness_is_engineering_only_while_upstream_closed() -> None:
    report = build_readiness()
    assert report["engineering_ready"] is True
    assert report["status"] == "ENGINEERING_READY_UPSTREAM_GATES_CLOSED"
    assert report["actual_event_mining_allowed"] is False
    assert report["upstream_blocker"]


def test_phase4_runner_blocks_before_reading_missing_features() -> None:
    result = phase4_main([
        "--features", "definitely-missing.parquet",
        "--train-end", "2024-01-01",
        "--validation-end", "2025-01-01",
    ])
    assert result == 2
