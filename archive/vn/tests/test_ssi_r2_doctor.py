from __future__ import annotations

import json

from archive.vn.scripts.ssi_r2_doctor import build_status


def test_doctor_output_is_redacted_and_actionable() -> None:
    status = build_status()
    rendered = json.dumps(status)
    assert status["decision"] in {"NO_GO", "CONDITIONAL_GO", "GO"}
    assert status["credentials"] == "<redacted>"
    assert "ConsumerSecret" not in rendered
    codes = {item["code"] for item in status["actions"]}
    assert "CONFIRM_DATA_RIGHTS" in codes
    assert "ACTIVATE_FIINQUANT_OR_LICENSED_ARCHIVE" in codes
    assert "RUN_VN_BUDGET_PILOT" in codes

    archive_action = next(
        item["action"]
        for item in status["actions"]
        if item["code"] == "ACTIVATE_FIINQUANT_OR_LICENSED_ARCHIVE"
    )
    assert "pilot-only" in archive_action
