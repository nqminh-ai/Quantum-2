"""Generate the repeatable R0 repository, claims, tests, and secret audit."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance.claim_policy import (  # noqa: E402
    EngineeringStatus,
    is_engineering_pass,
)


DEFAULT_OUTPUT = ROOT / "reports" / "vn" / "remediation_baseline.json"
CHECKPOINT_PATHS = (
    "reports/track_b/phase1_checkpoint.json",
    "reports/track_b/phase3_checkpoint.json",
    "reports/track_b/phase5_checkpoint.json",
    "reports/track_b/phase7_checkpoint.json",
    "reports/track_b/final_checkpoint.json",
)

ACTIVE_VN_PREFIXES = (
    "Track_B_VN_",
    "config/fiinquant_",
    "config/ssi_",
    "config/vn_",
    "data/vn/README.md",
    "docs/vn/",
    "reports/vn/",
    "scripts/configure_fiinquant.py",
    "scripts/configure_ssi.py",
    "scripts/promote_vn_history_route.py",
    "scripts/r3_",
    "scripts/r4_",
    "scripts/run_ssi_r2_local.ps1",
    "scripts/ssi_",
    "scripts/r0_",
    "scripts/validate_vn_history_route.py",
    "scripts/vn_",
    "src/data/fiinquant_",
    "src/data/futures_roll.py",
    "src/data/ssi_",
    "src/data/vn_",
    "src/governance/",
    "src/models/vn_",
    "tests/test_fiinquant_",
    "tests/test_futures_roll.py",
    "tests/test_r3_",
    "tests/test_r4_",
    "tests/test_ssi_",
    "tests/test_claim_policy.py",
    "tests/test_r0_",
    "tests/test_vn_",
)
FROZEN_PROTOTYPE_PREFIXES = (
    "Track_B_Detailed_Plan.md",
    "Track_B_Implementation_Plan.md",
    "config/track_b_",
    "data/track_b/",
    "reports/track_b/",
    "results/track_b/",
    "scripts/track_b_",
    "scripts/build_crisis_library.py",
    "scripts/calibrate_crisis_library.py",
    "scripts/backtest_early_warning.py",
    "scripts/run_crisis_monitor.ps1",
    "src/dashboard/crisis_monitor.py",
    "src/dashboard/design_system.py",
    "src/models/crisis_",
    "src/models/early_warning.py",
    "src/models/gaussian_hmm.py",
    "src/models/regime_classifier.py",
    "tests/test_crisis_",
    "tests/test_early_warning.py",
    "tests/test_regime_classifier.py",
)
INFRASTRUCTURE_FILES = {
    ".gitignore",
    "Makefile",
    "README.md",
    "requirements.txt",
    "start.bat",
    ".streamlit/config.toml",
    "data/README.md",
    "src/data/__init__.py",
    "src/models/__init__.py",
    "src/dashboard/__init__.py",
}
LEGACY_CLEANUP_PREFIXES = (
    "figures/",
    "reports/archive/",
    "reports/audits/",
    "reports/bnb/",
    "reports/checkpoints/",
    "reports/data_quality",
    "reports/eth/",
    "reports/feature_",
    "results/",
)
LEGACY_CLEANUP_FILES = {
    "CHI_TIET_BAI_TOAN.md",
    "GIAI_THICH_DU_AN.md",
    "KICH_BAN_THUYET_TRINH.md",
    "docs/bao_cao_toan_dien.md",
    "docs/final_report.md",
    "docs/final_report.pdf",
    "docs/ke_hoach_QRW_market_microstructure.md",
    "docs/literature_review.md",
    "docs/paper_draft.md",
    "docs/presentation_slides.md",
    "docs/presentation_slides.pdf",
}


def _run_git(*args: str, text: bool = True) -> subprocess.CompletedProcess[Any]:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=text,
        check=False,
    )


def parse_porcelain_z(payload: bytes) -> list[dict[str, str]]:
    """Parse ``git status --porcelain=v1 -z`` without losing spaces in paths."""
    records = payload.split(b"\0")
    entries: list[dict[str, str]] = []
    index = 0
    while index < len(records):
        record = records[index]
        index += 1
        if not record:
            continue
        decoded = record.decode("utf-8", errors="surrogateescape")
        if len(decoded) < 4:
            continue
        status = decoded[:2]
        path = decoded[3:].replace("\\", "/")
        entry = {"status": status, "path": path}
        if "R" in status or "C" in status:
            if index < len(records) and records[index]:
                entry["source_path"] = records[index].decode(
                    "utf-8", errors="surrogateescape"
                ).replace("\\", "/")
                index += 1
        entries.append(entry)
    return entries


def git_status_entries() -> list[dict[str, str]]:
    result = _run_git(
        "status", "--porcelain=v1", "-z", "--untracked-files=all", text=False
    )
    if result.returncode != 0:
        raise RuntimeError("git status failed")
    return parse_porcelain_z(result.stdout)


def classify_entry(status: str, path: str) -> str:
    """Assign every worktree entry to an explicit R0 review bucket."""
    normalized = path.replace("\\", "/")
    if normalized.startswith(ACTIVE_VN_PREFIXES):
        return "active_vn_migration"
    if normalized.startswith(FROZEN_PROTOTYPE_PREFIXES):
        return "frozen_crypto_prototype"
    if normalized.startswith("SSI Fast Connect API/"):
        return "vendor_sdk_reference"
    if normalized in INFRASTRUCTURE_FILES:
        return "repository_infrastructure"
    if "D" in status and (
        normalized.startswith(LEGACY_CLEANUP_PREFIXES)
        or normalized in LEGACY_CLEANUP_FILES
    ):
        return "legacy_cleanup_candidate"
    return "review_required"


def inventory(entries: Iterable[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for entry in entries:
        grouped[classify_entry(entry["status"], entry["path"])].append(entry)
    return dict(sorted(grouped.items()))


def _tracked_files() -> list[Path]:
    result = _run_git("ls-files", "-z", text=False)
    if result.returncode != 0:
        raise RuntimeError("git ls-files failed")
    return [
        ROOT / item.decode("utf-8", errors="surrogateescape")
        for item in result.stdout.split(b"\0")
        if item
    ]


def _local_secret_values() -> list[bytes]:
    values: set[bytes] = set()
    candidates = (
        ROOT / ".secrets" / "ssi_fastconnect.env",
        ROOT / "SSI Fast Connect API" / "Key API SSI Dashboard.txt",
    )
    recognized = {
        "consumerid",
        "consumersecret",
        "ssiconsumerid",
        "ssiconsumersecret",
        "publickey",
        "privatekey",
    }
    for path in candidates:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8-sig", errors="ignore")
        for line in text.splitlines():
            separators = [position for position in (line.find("="), line.find(":")) if position >= 0]
            if not separators:
                continue
            separator = min(separators)
            key = re.sub(r"[^a-z0-9]", "", line[:separator].strip().lower())
            value = line[separator + 1 :].strip().strip("'\"")
            if key in recognized and len(value) >= 8:
                values.add(value.encode("utf-8"))
    return sorted(values)


def secret_audit() -> dict[str, Any]:
    values = _local_secret_values()
    tracked_hits: list[str] = []
    suspicious_names: list[str] = []
    for path in _tracked_files():
        relative = path.relative_to(ROOT).as_posix()
        lowered = relative.lower()
        if any(token in lowered for token in ("private_key", "consumersecret")) or (
            lowered.endswith((".pem", ".key", ".env"))
            and not lowered.endswith(".example.env")
        ):
            suspicious_names.append(relative)
        if not path.is_file():
            continue
        try:
            content = path.read_bytes()
        except OSError:
            continue
        if any(value in content for value in values):
            tracked_hits.append(relative)

    ignored_checks = {}
    for relative in (
        ".secrets/ssi_fastconnect.env",
        "SSI Fast Connect API/Key API SSI Dashboard.txt",
        "SSI Fast Connect API/fc-data.py/config.py",
    ):
        result = _run_git("check-ignore", "--quiet", "--", relative)
        ignored_checks[relative] = result.returncode == 0
    return {
        "secret_values_checked": len(values),
        "tracked_value_hits": sorted(set(tracked_hits)),
        "suspicious_tracked_names": sorted(set(suspicious_names)),
        "required_secret_paths_ignored": ignored_checks,
        "pass": not tracked_hits
        and not suspicious_names
        and all(ignored_checks.values()),
    }


def checkpoint_audit() -> dict[str, Any]:
    checkpoints: list[dict[str, Any]] = []
    for relative in CHECKPOINT_PATHS:
        path = ROOT / relative
        payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        checkpoints.append(
            {
                "path": relative,
                "exists": path.exists(),
                "status": payload.get("status"),
                "claim_level": payload.get("claim_level"),
                "predictive_validation": payload.get("predictive_validation"),
                "engineering_pass": is_engineering_pass(payload),
                "migrated": payload.get("status")
                in {status.value for status in EngineeringStatus}
                and payload.get("claim_level") is not None,
            }
        )
    return {
        "items": checkpoints,
        "all_exist": all(item["exists"] for item in checkpoints),
        "all_migrated": all(item["migrated"] for item in checkpoints),
        "all_exploratory_or_lower": all(
            item["claim_level"] in {"ENGINEERING_ONLY", "EXPLORATORY_RESEARCH"}
            for item in checkpoints
        ),
    }


def dependency_versions() -> dict[str, str]:
    packages = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "pyarrow",
        "pytest",
        "streamlit",
        "ssi-fc-data",
    )
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def run_tests() -> dict[str, Any]:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--basetemp=.test-tmp-r0-audit",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    output = (result.stdout + result.stderr).strip()
    match = re.search(r"(\d+) passed", output)
    return {
        "pass": result.returncode == 0,
        "count": int(match.group(1)) if match else 0,
        "return_code": result.returncode,
        "output_tail": output.splitlines()[-1] if output else "",
    }


def _git_identity() -> dict[str, Any]:
    commit = _run_git("rev-parse", "HEAD")
    branch = _run_git("branch", "--show-current")
    return {
        "commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "branch": branch.stdout.strip() if branch.returncode == 0 else None,
    }


def build_report(
    test_result: dict[str, Any],
    *,
    evidence_path: Path | None = None,
) -> dict[str, Any]:
    entries = git_status_entries()
    grouped = inventory(entries)
    counts = Counter(entry["status"] for entry in entries)
    evidence_relative = (
        evidence_path.resolve().relative_to(ROOT.resolve()).as_posix()
        if evidence_path is not None
        else None
    )
    gate_entries = [
        entry for entry in entries if entry["path"] != evidence_relative
    ]
    claims = checkpoint_audit()
    secrets = secret_audit()
    checks = {
        "tests_pass": bool(test_result["pass"]),
        "tracked_secrets_absent": bool(secrets["pass"]),
        "claim_policy_documented": (ROOT / "docs/vn/claim_policy.md").is_file(),
        "checkpoints_migrated": bool(claims["all_migrated"]),
        "claims_exploratory_or_lower": bool(claims["all_exploratory_or_lower"]),
        "inventory_complete": sum(len(items) for items in grouped.values())
        == len(entries),
        # Generating this evidence file is allowed to dirty only that file. All
        # source, config, data and other report entries must already be clean.
        "clean_worktree": len(gate_entries) == 0,
    }
    return {
        "schema_version": 1,
        "phase": "R0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "r0_status": "PASS" if all(checks.values()) else "IN_PROGRESS",
        "git": {
            **_git_identity(),
            "worktree_entries": len(entries),
            "clean_gate_entries": len(gate_entries),
            "evidence_path_excluded_from_clean_gate": evidence_relative,
            "status_counts": dict(sorted(counts.items())),
            "categories": grouped,
        },
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "dependencies": dependency_versions(),
        },
        "tests": test_result,
        "claims": claims,
        "secrets": secrets,
        "checks": checks,
        "next_actions": [
            "Review and commit active_vn_migration plus frozen_crypto_prototype source",
            "Approve or reject legacy_cleanup_candidate deletions as one explicit batch",
            "Resolve review_required entries without bulk reset or deletion",
            "Re-run this script from the evaluated clean revision",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    test_result = (
        {"pass": False, "count": 0, "return_code": None, "output_tail": "skipped"}
        if args.skip_tests
        else run_tests()
    )
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(test_result, evidence_path=output)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    # Include the newly created report itself in the worktree inventory.
    report = build_report(test_result, evidence_path=output)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "r0_status": report["r0_status"],
        "tests": report["tests"],
        "worktree_entries": report["git"]["worktree_entries"],
        "category_counts": {
            key: len(value) for key, value in report["git"]["categories"].items()
        },
        "checks": report["checks"],
        "report": str(output.relative_to(ROOT)),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
