"""Machine-readable separation of engineering and research claims."""

from __future__ import annotations

from enum import Enum
from typing import Any, Mapping


class EngineeringStatus(str, Enum):
    """Whether the implemented pipeline satisfies its engineering checks."""

    PASS = "ENGINEERING_PASS"
    FAIL = "ENGINEERING_FAIL"


class ClaimLevel(str, Enum):
    """The strongest research/product claim supported by current evidence."""

    ENGINEERING_ONLY = "ENGINEERING_ONLY"
    EXPLORATORY_RESEARCH = "EXPLORATORY_RESEARCH"
    VALIDATED_RESEARCH = "VALIDATED_RESEARCH"
    PRODUCTION_CANDIDATE = "PRODUCTION_CANDIDATE"


_VALIDATED_LEVELS = {
    ClaimLevel.VALIDATED_RESEARCH,
    ClaimLevel.PRODUCTION_CANDIDATE,
}


def claim_fields(
    engineering_passed: bool,
    *,
    claim_level: ClaimLevel = ClaimLevel.EXPLORATORY_RESEARCH,
    predictive_validation: bool = False,
    validation_scope: str = "in_sample_engineering_evidence",
) -> dict[str, str | bool]:
    """Build checkpoint fields while preventing unsupported promotions."""
    if claim_level in _VALIDATED_LEVELS and not predictive_validation:
        raise ValueError(
            f"{claim_level.value} requires predictive_validation=True and audited evidence"
        )
    if predictive_validation and claim_level not in _VALIDATED_LEVELS:
        raise ValueError(
            "predictive_validation=True requires VALIDATED_RESEARCH or "
            "PRODUCTION_CANDIDATE"
        )
    return {
        "status": (
            EngineeringStatus.PASS.value
            if engineering_passed
            else EngineeringStatus.FAIL.value
        ),
        "claim_level": claim_level.value,
        "predictive_validation": bool(predictive_validation),
        "validation_scope": str(validation_scope),
    }


def is_engineering_pass(checkpoint: Mapping[str, Any]) -> bool:
    """Read current checkpoints and legacy ``PASS`` reports during migration."""
    return checkpoint.get("status") in {
        EngineeringStatus.PASS.value,
        "PASS",
    }
