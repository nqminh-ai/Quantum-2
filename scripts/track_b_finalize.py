"""Build demo state and audit every Track B phase gate."""

from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance.claim_policy import (  # noqa: E402
    claim_fields,
    is_engineering_pass,
)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


STREAMLIT_BOOT_TIMEOUT_SECONDS = 90.0


def smoke_dashboard() -> bool:
    """Start the real Streamlit server and verify its bootstrap page over HTTP.

    The budget is generous on purpose: Streamlit plus a full render of the demo
    state takes well over the 20 seconds this used to allow, so the gate was
    reporting a failure for a dashboard that serves correctly.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "src/dashboard/crisis_monitor.py",
            "--server.headless=true",
            f"--server.port={port}",
            "--browser.gatherUsageStats=false",
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Never route a loopback health check through a proxy. urllib picks up the
    # system proxy from the Windows registry even with no proxy environment
    # variables set, and the server rejects the proxied request form, so the gate
    # failed for a dashboard that was serving correctly.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        deadline = time.monotonic() + STREAMLIT_BOOT_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if process.poll() is not None:
                return False
            try:
                with opener.open(
                    f"http://127.0.0.1:{port}", timeout=2.0
                ) as response:
                    content = response.read().decode("utf-8", errors="ignore")
                    return response.status == 200 and "Streamlit" in content
            except OSError:
                time.sleep(0.25)
        return False
    finally:
        process.terminate()
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-dashboard-smoke", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    paths = config["paths"]

    labels_path = project_path(paths["labels"])
    if not labels_path.exists():
        raise FileNotFoundError("Phase 1 labels are missing")
    labels = pd.read_parquet(labels_path)
    demo_columns = [
        "timestamp",
        "event",
        "event_kind",
        "regime",
        "confidence",
        "variance",
        "skewness",
        "kurtosis",
        "entropy",
        "obi",
    ]
    demo_columns = [column for column in demo_columns if column in labels]
    demo = labels[demo_columns].copy()
    demo_path = project_path(paths["demo_state"])
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    demo.to_parquet(demo_path, index=False)

    phase1 = read_json(project_path(paths["checkpoint_json"]))
    phase3 = read_json(project_path(paths["phase3_checkpoint"]))
    phase5 = read_json(project_path(paths["phase5_checkpoint"]))
    phase7 = read_json(project_path(paths["phase7_checkpoint"]))
    fingerprint_files = sorted(project_path(paths["fingerprints"]).glob("*.json"))

    test_count = 0
    test_output = "skipped"
    # A skipped check is not a passed check. This used to read
    # `tests_pass = args.skip_tests`, so --skip-tests reported all_tests_pass.
    tests_pass: bool | None = None
    if not args.skip_tests:
        # A basetemp inside the repository accumulates one directory per run and
        # a single undeletable one breaks every later run. Use the system temp
        # area, which is cleaned up on exit.
        with tempfile.TemporaryDirectory(prefix="track-b-pytest-") as basetemp:
            test_result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    f"--basetemp={Path(basetemp) / 'pytest'}",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
        test_output = (test_result.stdout + test_result.stderr).strip()
        tests_pass = test_result.returncode == 0
        match = re.search(r"(\d+) passed", test_output)
        test_count = int(match.group(1)) if match else 0
        print(test_output)
    dashboard_runtime_pass: bool | None = (
        None if args.skip_dashboard_smoke else smoke_dashboard()
    )

    checks = {
        "phase1_pass": is_engineering_pass(phase1),
        "phase3_pass": is_engineering_pass(phase3),
        "phase5_pass": is_engineering_pass(phase5),
        "phase7_pass": is_engineering_pass(phase7),
        # Named for a count, not the count: the library grew from four events
        # to twelve. The floor is what matters, since analog matching needs
        # more than a couple of references to mean anything.
        "minimum_fingerprints": len(fingerprint_files) >= 4,
        "demo_state_created": demo_path.exists() and len(demo) > 0,
        "dashboard_present": (ROOT / "src/dashboard/crisis_monitor.py").exists(),
        "dashboard_http_smoke": dashboard_runtime_pass,
        "all_tests_pass": tests_pass,
    }
    skipped = sorted(name for name, value in checks.items() if value is None)
    checkpoint = {
        **claim_fields(
            all(value is True for value in checks.values()),
            validation_scope="exploratory_in_sample_end_to_end_demo",
        ),
        "checks": checks,
        "skipped_checks": skipped,
        "test_count": test_count,
        "test_output_tail": test_output.splitlines()[-1] if test_output else "",
        "label_rows": len(labels),
        "demo_rows": len(demo),
        "fingerprint_count": len(fingerprint_files),
        "phase7": {
            "avg_lead_minutes": phase7.get("avg_lead_minutes"),
            "recall_rate": phase7.get("recall_rate"),
            "control_false_positive_rate": phase7.get("control_windows", {}).get(
                "false_positive_rate"
            ),
        },
        "artifacts": {
            "dashboard": "src/dashboard/crisis_monitor.py",
            "demo_state": str(demo_path.relative_to(ROOT)),
            "backtest": paths["backtest"],
        },
    }
    json_path = project_path(paths["final_checkpoint"])
    markdown_path = project_path(paths["final_checkpoint_markdown"])
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    rows = "\n".join(
        f"| {name} | {'PASS' if passed else 'FAIL'} |"
        for name, passed in checks.items()
    )
    markdown_path.write_text(
        f"""# Track B final checkpoint

**Engineering status:** {checkpoint['status']}  
**Claim level:** {checkpoint['claim_level']}  
**Predictive validation:** {checkpoint['predictive_validation']}  
**Tests:** {test_count} passed  
**Regime labels:** {len(labels):,}  
**Fingerprints:** {len(fingerprint_files)}

| Gate | Result |
|---|---|
{rows}

## Early warning replay

- Average lead: {checkpoint['phase7']['avg_lead_minutes']} minutes
- Recall: {checkpoint['phase7']['recall_rate']}
- Control false-positive rate: {checkpoint['phase7']['control_false_positive_rate']}

The replay is exploratory and in-sample; it is not evidence of prospective
forecasting performance.
""",
        encoding="utf-8",
    )
    print(markdown_path.read_text(encoding="utf-8"))
    if not is_engineering_pass(checkpoint):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
