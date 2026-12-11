"""Deterministic MockPlannerAgent for Tutor isolation tests (§ 9)."""

from __future__ import annotations

import json
import re
from datetime import datetime, time, timedelta, timezone


class MockPlannerAgent:
    """Stub implementing contracts.planner.PlannerAgent."""

    def __init__(self, mode: str = "ok", tz_offset_hours: int = 3) -> None:
        self.mode = mode
        self.tz = timezone(timedelta(hours=tz_offset_hours))
        self.history: list[str] = []

    def request(self, message: str) -> str:
        if not isinstance(message, str) or not message.strip():
            return json.dumps({"status": "error", "error": "Request message must not be blank."})

        self.history.append(message)

        if self.mode == "calendar_not_linked":
            return json.dumps({"status": "calendar_not_linked", "error": "Yandex Calendar is not linked."})
        if self.mode == "no_free_slot":
            return json.dumps({"status": "no_free_slot", "error": "No free slot found in the next 7 days."})
        if self.mode == "error":
            return json.dumps({"status": "error", "error": "Simulated Yandex Calendar backend failure."})

        low = message.lower()
        if "schedule" in low or "book" in low or "add" in low:
            iso_m = re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?", message)
            if not iso_m:
                return json.dumps({"status": "error", "error": "Missing ISO 8601 start timestamp."})
            return json.dumps({"status": "ok"})

        tomorrow = (datetime.now(self.tz) + timedelta(days=1)).date()
        start_dt = datetime.combine(tomorrow, time(11, 35), tzinfo=self.tz)
        end_dt = datetime.combine(tomorrow, time(13, 0), tzinfo=self.tz)
        return json.dumps({"status": "ok", "start": start_dt.isoformat(), "end": end_dt.isoformat()})
