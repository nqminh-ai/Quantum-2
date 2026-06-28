"""Tests for checkpoint claim governance."""

from __future__ import annotations

import pytest

from src.governance.claim_policy import (
    ClaimLevel,
    EngineeringStatus,
    claim_fields,
    is_engineering_pass,
)


def test_engineering_pass_is_not_predictive_validation() -> None:
    fields = claim_fields(True)
    assert fields["status"] == EngineeringStatus.PASS.value
    assert fields["claim_level"] == ClaimLevel.EXPLORATORY_RESEARCH.value
    assert fields["predictive_validation"] is False


def test_engineering_failure_keeps_claim_level_explicit() -> None:
    fields = claim_fields(False, claim_level=ClaimLevel.ENGINEERING_ONLY)
    assert fields["status"] == EngineeringStatus.FAIL.value
    assert fields["claim_level"] == ClaimLevel.ENGINEERING_ONLY.value


def test_validated_claim_requires_predictive_evidence_flag() -> None:
    with pytest.raises(ValueError, match="requires predictive_validation"):
        claim_fields(True, claim_level=ClaimLevel.VALIDATED_RESEARCH)


def test_predictive_flag_requires_validated_claim_level() -> None:
    with pytest.raises(ValueError, match="requires VALIDATED_RESEARCH"):
        claim_fields(True, predictive_validation=True)


def test_pass_reader_supports_current_and_legacy_checkpoints() -> None:
    assert is_engineering_pass({"status": "ENGINEERING_PASS"})
    assert is_engineering_pass({"status": "PASS"})
    assert not is_engineering_pass({"status": "ENGINEERING_FAIL"})
