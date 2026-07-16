"""Tests for the R0 repository stabilization audit."""

from __future__ import annotations

from archive.crisis.scripts.r0_stabilize import classify_entry, inventory, parse_porcelain_z


def test_porcelain_parser_preserves_paths_with_spaces() -> None:
    payload = b"?? Track B plan.md\0 M README.md\0"
    assert parse_porcelain_z(payload) == [
        {"status": "??", "path": "Track B plan.md"},
        {"status": " M", "path": "README.md"},
    ]


def test_active_vn_files_are_separate_from_frozen_crypto() -> None:
    assert (
        classify_entry("??", "Track_B_VN_Remediation_Pipeline.md")
        == "active_vn_migration"
    )
    assert classify_entry("??", "config/vn_market.yaml") == "active_vn_migration"
    assert classify_entry("??", "scripts/vn_build_vendor_checkpoints.py") == "active_vn_migration"
    assert classify_entry("??", "src/data/fiinquant_adapter.py") == "active_vn_migration"
    assert classify_entry("??", "src/models/vn_event_miner.py") == "active_vn_migration"
    assert classify_entry("??", "tests/test_vn_feature_engineer.py") == "active_vn_migration"
    assert (
        classify_entry("??", "scripts/backtest_early_warning.py")
        == "frozen_crypto_prototype"
    )


def test_deleted_historical_outputs_are_cleanup_candidates() -> None:
    assert (
        classify_entry(" D", "reports/checkpoints/phase1_checkpoint.md")
        == "legacy_cleanup_candidate"
    )
    assert classify_entry(" D", "docs/final_report.pdf") == "legacy_cleanup_candidate"
    assert (
        classify_entry(" D", "docs/ke_hoach_QRW_market_microstructure.md")
        == "legacy_cleanup_candidate"
    )


def test_inventory_assigns_every_entry_once() -> None:
    entries = [
        {"status": "??", "path": "scripts/r0_stabilize.py"},
        {"status": " D", "path": "figures/old.png"},
        {"status": " M", "path": "unknown.file"},
    ]
    grouped = inventory(entries)
    assert sum(len(items) for items in grouped.values()) == len(entries)
    assert len(grouped["review_required"]) == 1
