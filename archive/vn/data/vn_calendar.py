"""Versioned Vietnam trading-session classification."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Any, Mapping

import pandas as pd

from archive.vn.data.vn_schema import VNDataValidationError, VN_TIMEZONE


@dataclass(frozen=True)
class SessionSegment:
    name: str
    start: time
    end: time
    kind: str
    minute_offset: int

    @property
    def duration_minutes(self) -> int:
        start_minutes = self.start.hour * 60 + self.start.minute
        end_minutes = self.end.hour * 60 + self.end.minute
        return end_minutes - start_minutes


def _parse_time(value: str) -> time:
    try:
        return time.fromisoformat(value)
    except ValueError as exc:
        raise VNDataValidationError(f"invalid session time: {value}") from exc


class VNTradingCalendar:
    """Session rules loaded from versioned config; segment ends are exclusive."""

    def __init__(self, rule_config: Mapping[str, Any], *, market: str) -> None:
        if market not in {"futures", "cash"}:
            raise VNDataValidationError("market must be futures or cash")
        entries = rule_config.get(market)
        if not isinstance(entries, list) or not entries:
            raise VNDataValidationError(f"no session entries for {market}")
        segments: list[SessionSegment] = []
        offset = 0
        previous_end: time | None = None
        for entry in entries:
            start, end = _parse_time(entry["start"]), _parse_time(entry["end"])
            if start >= end or (previous_end is not None and start < previous_end):
                raise VNDataValidationError("session segments overlap or are invalid")
            segment = SessionSegment(entry["name"], start, end, entry["kind"], offset)
            segments.append(segment)
            offset += segment.duration_minutes
            previous_end = end
        self.market = market
        self.schema_version = str(rule_config["schema_version"])
        self.effective_from = pd.Timestamp(rule_config["effective_from"]).date()
        self.segments = tuple(segments)

    def classify(self, timestamp: pd.Timestamp) -> tuple[str, str, int | None]:
        point = pd.Timestamp(timestamp)
        if point.tzinfo is None:
            point = point.tz_localize(VN_TIMEZONE)
        else:
            point = point.tz_convert(VN_TIMEZONE)
        if point.date() < self.effective_from:
            raise VNDataValidationError(
                f"session rule {self.schema_version} is not effective on {point.date()}"
            )
        local_time = point.time().replace(tzinfo=None)
        for segment in self.segments:
            if segment.start <= local_time < segment.end:
                current = local_time.hour * 60 + local_time.minute
                start = segment.start.hour * 60 + segment.start.minute
                return segment.name, segment.kind, segment.minute_offset + current - start
        return "OUTSIDE", "outside", None

    def attach(self, frame: pd.DataFrame, *, timestamp_column: str = "timestamp") -> pd.DataFrame:
        if timestamp_column not in frame:
            raise VNDataValidationError(f"missing timestamp column: {timestamp_column}")
        result = frame.copy()
        classified = [self.classify(value) for value in result[timestamp_column]]
        result["session"] = [value[0] for value in classified]
        result["session_kind"] = [value[1] for value in classified]
        result["minute_in_session"] = pd.array(
            [value[2] for value in classified], dtype="Int64"
        )
        result["session_rule_version"] = self.schema_version
        return result

    def expected_minutes(self, *, include_auctions: bool = True) -> int:
        return sum(
            segment.duration_minutes
            for segment in self.segments
            if include_auctions or segment.kind == "continuous"
        )
