from __future__ import annotations

from archive.vn.scripts.r3_readiness_audit import build_readiness


def test_r3_readiness_is_engineering_ready_but_gate_closed() -> None:
    report = build_readiness()
    assert report["engineering_ready"] is True
    assert report["status"] == "ENGINEERING_READY_WAITING_R2"
    assert report["actual_import_allowed"] is False
    assert report["r2_decision"] == "NO_GO"
    assert report["checks"]["generated_vn_data_not_tracked_as_readiness"] is True
