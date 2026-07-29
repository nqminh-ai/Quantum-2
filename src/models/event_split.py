"""Purged controls, chronological event splits and immutable R4 manifests."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd


class VNEventSplitError(ValueError):
    """Raised when an event/control split violates isolation rules."""


class FrozenManifestError(RuntimeError):
    """Raised when code attempts to mutate an already frozen manifest."""


def _timestamps(frame: pd.DataFrame, required: set[str], label: str) -> pd.DataFrame:
    missing = required.difference(frame.columns)
    if missing:
        raise VNEventSplitError(f"{label} missing fields: {sorted(missing)}")
    result = frame.copy()
    for column in ("timestamp", "onset", "end", "window_start", "window_end"):
        if column in result:
            result[column] = pd.to_datetime(result[column])
    return result


def _overlaps(start: Any, end: Any, other_start: Any, other_end: Any) -> bool:
    return start <= other_end and other_start <= end


def select_matched_controls(
    minute_frame: pd.DataFrame,
    event_catalog: pd.DataFrame,
    *,
    lookback_minutes: int = 180,
    embargo_minutes: int = 240,
    controls_per_event: int = 1,
) -> pd.DataFrame:
    """Select deterministic controls matched on clock time, era and liquidity regime."""
    if min(lookback_minutes, embargo_minutes, controls_per_event) < 1:
        raise VNEventSplitError("lookback, embargo and controls_per_event must be positive")
    frame = _timestamps(minute_frame, {"timestamp"}, "control frame")
    events = _timestamps(event_catalog, {"event_id", "onset", "end"}, "event catalog")
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp", keep=False)
    frame["source_position"] = range(len(frame))
    events = events.sort_values(["onset", "event_id"]).reset_index(drop=True)
    if len(frame) != minute_frame["timestamp"].nunique():
        raise VNEventSplitError("control frame has duplicate timestamps")

    lookback = pd.Timedelta(minutes=lookback_minutes)
    embargo = pd.Timedelta(minutes=embargo_minutes)
    use_positions = {"onset_position", "end_position"}.issubset(events.columns)
    forbidden = (
        [
            (int(row.onset_position) - embargo_minutes, int(row.end_position) + embargo_minutes)
            for row in events.itertuples(index=False)
        ]
        if use_positions
        else [
            (row.onset - embargo, row.end + embargo)
            for row in events.itertuples(index=False)
        ]
    )
    selected_windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    selected_position_windows: list[tuple[int, int]] = []
    rows: list[dict[str, Any]] = []

    for event in events.itertuples(index=False):
        event_era = str(getattr(event, "market_era", "UNSPECIFIED"))
        event_liquidity = str(getattr(event, "liquidity_regime", "UNSPECIFIED"))
        candidates = frame[
            (frame["timestamp"].dt.hour == event.onset.hour)
            & (frame["timestamp"].dt.minute == event.onset.minute)
        ].copy()
        event_split = getattr(event, "split", None)
        split_interval: tuple[pd.Timestamp, pd.Timestamp] | None = None
        if event_split is not None:
            if "split" not in candidates:
                raise VNEventSplitError("candidate split is required to match this event")
            candidates = candidates[candidates["split"] == event_split]
            split_rows = frame[frame["split"] == event_split]
            split_interval = (
                split_rows["timestamp"].min(), split_rows["timestamp"].max()
            )
        if "market_era" in candidates:
            candidates = candidates[candidates["market_era"].astype(str) == event_era]
        elif event_era != "UNSPECIFIED":
            raise VNEventSplitError("market_era is required to match this event")
        if "liquidity_regime" in candidates:
            candidates = candidates[
                candidates["liquidity_regime"].astype(str) == event_liquidity
            ]
        elif event_liquidity != "UNSPECIFIED":
            raise VNEventSplitError("liquidity_regime is required to match this event")

        accepted = 0
        # Prefer the nearest eligible analogue; tie-breaking is timestamp-only.
        candidates["distance"] = (candidates["timestamp"] - event.onset).abs()
        candidates = candidates.sort_values(["distance", "timestamp"])
        for candidate in candidates.itertuples(index=False):
            timestamp = candidate.timestamp
            position = int(candidate.source_position)
            position_window = (position - lookback_minutes, position)
            if position_window[0] < 0:
                continue
            window = (
                frame.iloc[position_window[0]]["timestamp"]
                if use_positions
                else timestamp - lookback,
                timestamp,
            )
            if split_interval is not None and (
                window[0] < split_interval[0] or window[1] > split_interval[1]
            ):
                continue
            if event_split is not None and use_positions:
                if frame.iloc[position_window[0]]["split"] != event_split:
                    continue
            overlap_window = position_window if use_positions else window
            if any(_overlaps(*overlap_window, *interval) for interval in forbidden):
                continue
            prior_windows = selected_position_windows if use_positions else selected_windows
            if any(_overlaps(*overlap_window, *prior) for prior in prior_windows):
                continue
            identity = f"{event.event_id}:{timestamp.isoformat()}:{lookback_minutes}:{embargo_minutes}"
            rows.append({
                "event_id": event.event_id,
                "control_id": "VNC-" + sha256(identity.encode("utf-8")).hexdigest()[:16],
                "timestamp": timestamp,
                "window_start": window[0],
                "window_end": window[1],
                "source_position": position,
                "window_start_position": position_window[0],
                "window_end_position": position_window[1],
                "market_era": event_era,
                "liquidity_regime": event_liquidity,
            })
            selected_windows.append(window)
            selected_position_windows.append(position_window)
            accepted += 1
            if accepted == controls_per_event:
                break
        if accepted != controls_per_event:
            raise VNEventSplitError(
                f"insufficient purged matched controls for event {event.event_id}"
            )
    return pd.DataFrame(rows).sort_values(["event_id", "timestamp"]).reset_index(drop=True)


def assert_isolated_lookback_windows(
    event_catalog: pd.DataFrame,
    controls: pd.DataFrame,
    *,
    lookback_minutes: int = 180,
) -> None:
    """Reject overlapping event-onset and control lookback windows."""
    events = _timestamps(event_catalog, {"event_id", "onset"}, "event catalog")
    control_rows = _timestamps(
        controls, {"control_id", "window_start", "window_end"}, "controls"
    )
    use_positions = (
        "onset_position" in events
        and {"window_start_position", "window_end_position"}.issubset(control_rows.columns)
    )
    if use_positions:
        windows = [
            (int(row.onset_position) - lookback_minutes, int(row.onset_position), str(row.event_id))
            for row in events.itertuples(index=False)
        ]
        windows.extend(
            (int(row.window_start_position), int(row.window_end_position), str(row.control_id))
            for row in control_rows.itertuples(index=False)
        )
    else:
        lookback = pd.Timedelta(minutes=lookback_minutes)
        windows = [
            (row.onset - lookback, row.onset, str(row.event_id))
            for row in events.itertuples(index=False)
        ]
        windows.extend(
            (row.window_start, row.window_end, str(row.control_id))
            for row in control_rows.itertuples(index=False)
        )
    windows.sort(key=lambda item: (item[0], item[1], item[2]))
    for previous, current in zip(windows, windows[1:]):
        if _overlaps(previous[0], previous[1], current[0], current[1]):
            raise VNEventSplitError(
                f"lookback windows overlap: {previous[2]} and {current[2]}"
            )


def chronological_event_split(
    event_catalog: pd.DataFrame,
    controls: pd.DataFrame,
    *,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
    train_end: str | pd.Timestamp | None = None,
    validation_end: str | pd.Timestamp | None = None,
    lookback_minutes: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign whole event clusters and their controls by onset chronology."""
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1):
        raise VNEventSplitError("split fractions must be inside (0, 1)")
    if train_fraction + validation_fraction >= 1:
        raise VNEventSplitError("final test fraction must be positive")
    events = _timestamps(event_catalog, {"event_id", "onset", "end"}, "event catalog")
    control_rows = _timestamps(controls, {"event_id", "control_id"}, "controls")
    if events["event_id"].duplicated().any():
        raise VNEventSplitError("event IDs must be unique")
    if len(events) < 3:
        raise VNEventSplitError("at least three event clusters are required")
    if not set(control_rows["event_id"]).issubset(set(events["event_id"])):
        raise VNEventSplitError("a control references an unknown event")

    events = events.sort_values(["onset", "event_id"]).reset_index(drop=True)
    if (events["onset"].iloc[1:].reset_index(drop=True) <= events["end"].iloc[:-1].reset_index(drop=True)).any():
        raise VNEventSplitError("event clusters overlap")
    if (train_end is None) != (validation_end is None):
        raise VNEventSplitError("train_end and validation_end must be supplied together")
    if train_end is not None:
        train_cutoff = pd.Timestamp(train_end)
        validation_cutoff = pd.Timestamp(validation_end)
        timezone = events["onset"].dt.tz
        if timezone is not None:
            if train_cutoff.tzinfo is None:
                train_cutoff = train_cutoff.tz_localize(timezone)
            if validation_cutoff.tzinfo is None:
                validation_cutoff = validation_cutoff.tz_localize(timezone)
        if train_cutoff >= validation_cutoff:
            raise VNEventSplitError("train_end must precede validation_end")
        crosses_train = (events["onset"] <= train_cutoff) & (events["end"] > train_cutoff)
        crosses_validation = (
            (events["onset"] <= validation_cutoff)
            & (events["end"] > validation_cutoff)
        )
        if crosses_train.any() or crosses_validation.any():
            raise VNEventSplitError("an event cluster crosses an explicit split cutoff")
        if lookback_minutes is not None:
            lookback = pd.Timedelta(minutes=lookback_minutes)
            leaks_train = (
                (events["onset"] > train_cutoff)
                & (events["onset"] - lookback <= train_cutoff)
            )
            leaks_validation = (
                (events["onset"] > validation_cutoff)
                & (events["onset"] - lookback <= validation_cutoff)
            )
            if leaks_train.any() or leaks_validation.any():
                raise VNEventSplitError("an event lookback crosses an explicit split cutoff")
        labels = [
            "development_train"
            if onset <= train_cutoff
            else "development_validation"
            if onset <= validation_cutoff
            else "final_test"
            for onset in events["onset"]
        ]
        if set(labels) != {"development_train", "development_validation", "final_test"}:
            raise VNEventSplitError("explicit cutoffs must produce three non-empty splits")
    else:
        count = len(events)
        train_count = max(1, int(count * train_fraction))
        validation_count = max(1, int(count * validation_fraction))
        if train_count + validation_count >= count:
            train_count = count - validation_count - 1
        if train_count < 1:
            raise VNEventSplitError("not enough clusters for non-empty chronological splits")
        labels = (
            ["development_train"] * train_count
            + ["development_validation"] * validation_count
            + ["final_test"] * (count - train_count - validation_count)
        )
    events["split"] = labels
    mapping = events.set_index("event_id")["split"]
    control_rows = control_rows.copy()
    control_rows["split"] = control_rows["event_id"].map(mapping)
    return events, control_rows.sort_values(["split", "event_id", "control_id"]).reset_index(drop=True)


def canonical_frame_json(frame: pd.DataFrame, *, sort_by: list[str]) -> str:
    """Serialize a catalog deterministically for hashing and write-once storage."""
    missing = set(sort_by).difference(frame.columns)
    if missing:
        raise VNEventSplitError(f"canonical sort fields missing: {sorted(missing)}")
    ordered = frame.sort_values(sort_by).reset_index(drop=True)
    ordered = ordered.reindex(sorted(ordered.columns), axis=1)
    return ordered.to_json(orient="records", date_format="iso", date_unit="us") + "\n"


def build_split_manifest(
    event_splits: pd.DataFrame,
    control_splits: pd.DataFrame,
    *,
    policy_hash: str,
    lookback_minutes: int,
    embargo_minutes: int,
    severe_tags: tuple[str, ...] = ("FAST_CRASH", "GRADUAL_SELLOFF", "LIMIT_PRESSURE"),
    control_policy: str = "deterministic_nearest_matched_v1",
) -> dict[str, Any]:
    events = _timestamps(event_splits, {"event_id", "onset", "split", "tags"}, "event splits")
    controls = _timestamps(control_splits, {"event_id", "control_id", "split"}, "control splits")
    allowed = {"development_train", "development_validation", "final_test"}
    if set(events["split"]) != allowed:
        raise VNEventSplitError("all three event splits must be non-empty")
    if not controls.empty and not (controls["split"] == controls["event_id"].map(
        events.set_index("event_id")["split"]
    )).all():
        raise VNEventSplitError("control split differs from its event split")
    severe_count = int(events["tags"].map(
        lambda tags: bool(set(tags).intersection(severe_tags))
        if isinstance(tags, (tuple, list, set))
        else False
    ).sum())
    if not events["tags"].map(lambda tags: isinstance(tags, (tuple, list, set))).all():
        raise VNEventSplitError("event tags must be a sequence, not serialized text")
    claim_level = "EXPLORATORY" if len(events) < 15 or severe_count < 5 else "VALIDATION_ELIGIBLE"
    split_ids = {
        split: sorted(events.loc[events["split"] == split, "event_id"].astype(str))
        for split in sorted(allowed)
    }
    control_ids = {
        split: sorted(controls.loc[controls["split"] == split, "control_id"].astype(str))
        for split in sorted(allowed)
    }
    manifest: dict[str, Any] = {
        "schema_version": "vn_event_split_manifest_v1",
        "policy_hash": policy_hash,
        "lookback_minutes": int(lookback_minutes),
        "embargo_minutes": int(embargo_minutes),
        "split_order": ["development_train", "development_validation", "final_test"],
        "event_ids": split_ids,
        "control_ids": control_ids,
        "event_count": int(len(events)),
        "severe_event_count": severe_count,
        "claim_level": claim_level,
        "final_test_event_count": len(split_ids["final_test"]),
        "reporting_mode": (
            "aggregate_metrics_with_event_intervals"
            if len(split_ids["final_test"]) >= 5
            else "event_by_event_only"
        ),
        "final_test_frozen": True,
        "control_selection": {
            "policy": control_policy,
            "random_seed": None,
            "match_fields": ["time_of_day", "market_era", "liquidity_regime", "split"],
        },
        "event_catalog_sha256": sha256(canonical_frame_json(
            events, sort_by=["onset", "event_id"]
        ).encode("utf-8")).hexdigest(),
        "control_catalog_sha256": sha256(canonical_frame_json(
            controls, sort_by=["event_id", "control_id"]
        ).encode("utf-8")).hexdigest(),
    }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["manifest_hash"] = sha256(canonical.encode("utf-8")).hexdigest()
    return manifest


SPLIT_NAMES = ("development_train", "development_validation", "final_test")


def load_frozen_split(path: str | Path) -> dict[str, list[str]]:
    """Read the frozen split manifest and verify it still hashes to itself.

    Every consumer reads the assignment through here so a hand-edited manifest
    cannot quietly move an event out of the holdout.
    """
    source = Path(path)
    if not source.is_file():
        raise FrozenManifestError(
            f"frozen split manifest is missing: {source}. Run "
            "scripts/build_event_split.py"
        )
    manifest = json.loads(source.read_text(encoding="utf-8"))
    recorded = manifest.get("manifest_hash")
    payload = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    if recorded != sha256(canonical.encode("utf-8")).hexdigest():
        raise FrozenManifestError(
            "frozen split manifest does not match its own hash; it has been edited"
        )
    event_ids = manifest.get("event_ids", {})
    missing = [name for name in SPLIT_NAMES if name not in event_ids]
    if missing:
        raise FrozenManifestError(f"split manifest lacks {missing}")
    return {name: list(event_ids[name]) for name in SPLIT_NAMES}


def write_frozen_manifest(path: str | Path, manifest: Mapping[str, Any]) -> None:
    """Write once; exact replays are idempotent and every mutation is rejected."""
    destination = Path(path)
    canonical = json.dumps(dict(manifest), sort_keys=True, indent=2) + "\n"
    if destination.exists():
        try:
            existing = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FrozenManifestError("frozen manifest is unreadable") from exc
        if existing != dict(manifest):
            raise FrozenManifestError("frozen manifest cannot be changed")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(canonical, encoding="utf-8")
    temporary.replace(destination)


def write_frozen_payload(path: str | Path, payload: str) -> None:
    """Atomically write content once and reject later byte changes."""
    destination = Path(path)
    if destination.exists():
        if destination.read_text(encoding="utf-8") != payload:
            raise FrozenManifestError("frozen catalog cannot be changed")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(destination)
