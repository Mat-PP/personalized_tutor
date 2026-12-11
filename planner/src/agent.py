"""Autonomous PlannerAgent implementing `contracts.planner.PlannerAgent`."""

from __future__ import annotations

import json
import re
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

from planner.src.caldav_client import (
    CalendarBackendError,
    CalendarNotLinkedError,
    NoFreeSlotError,
    YandexCalDAVBackend,
)
from planner.src.gigachat import GigaChat2Client


class ChatModel(Protocol):
    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str: ...


class PlannerAgent:
    """Planner agent communicating with Tutor via English text -> JSON string."""

    def __init__(
        self,
        backend: YandexCalDAVBackend | None = None,
        llm_client: ChatModel | None = None,
        repo_root: str | Path = ".",
        tz_offset_hours: int = 3,
    ) -> None:
        self.tz = timezone(timedelta(hours=tz_offset_hours))
        self.backend = backend or YandexCalDAVBackend(
            repo_root=repo_root,
            tz_offset_hours=tz_offset_hours,
        )
        self.llm: ChatModel = llm_client or GigaChat2Client(repo_root=repo_root)

    @staticmethod
    def _json_ok(payload: dict[str, Any] | None = None) -> str:
        out: dict[str, Any] = {"status": "ok"}
        if payload:
            out.update(payload)
        return json.dumps(out, ensure_ascii=False)

    @staticmethod
    def _json_error(status: str, message: str) -> str:
        return json.dumps({"status": status, "error": message}, ensure_ascii=False)

    @staticmethod
    def _parse_hhmm(raw: str | None, default: time) -> time:
        if not raw:
            return default
        m = re.match(r"^\s*(\d{1,2}):(\d{2})(?::\d{2})?\s*$", str(raw))
        if not m:
            raise ValueError(f"Invalid time format: {raw!r}")
        hh, mm = int(m.group(1)), int(m.group(2))
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError(f"Time out of range: {raw!r}")
        return time(hh, mm)

    def _plan_with_llm(self, message: str, now: datetime) -> dict[str, Any]:
        system_prompt = (
            "You are the Planner agent in an AI English Tutor system. "
            "Analyze the Tutor's English request and output ONLY a valid JSON object without markdown.\n"
            "Supported commands:\n"
            '1. "find_free_slot" — find the earliest free slot in the next 7 days starting tomorrow '
            "within a daily time window and minimum duration.\n"
            '2. "schedule_lesson" — add an English lesson event at the specified ISO 8601 date/time.\n\n'
            "Strict JSON schema:\n"
            "{\n"
            '  "command": "find_free_slot" | "schedule_lesson",\n'
            '  "window_start": "HH:MM (default 09:00)",\n'
            '  "window_end": "HH:MM (default 21:00)",\n'
            '  "min_duration_minutes": 10,\n'
            '  "start_iso": "YYYY-MM-DDTHH:MM:SS+03:00 or null",\n'
            '  "duration_minutes": 30\n'
            "}"
        )
        user_prompt = (
            f"Current calendar time: {now.isoformat()}.\n"
            f"Tutor request: {message}"
        )
        raw = self.llm.chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        cleaned = raw.replace("```json", "").replace("```", "").strip()
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            cleaned = match.group(0)
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("LLM returned non-object JSON")
        return parsed

    def _refine_plan(self, message: str, plan: dict[str, Any]) -> dict[str, Any]:
        """Deterministic validation & self-correction step in the agent decision loop."""
        refined = dict(plan)

        iso_match = re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?", message)
        if iso_match and not refined.get("start_iso"):
            refined["start_iso"] = iso_match.group(0)
            if refined.get("command") not in {"schedule_lesson", "find_free_slot"}:
                refined["command"] = "schedule_lesson"

        between_match = re.search(
            r"between\s+(\d{1,2}:\d{2})\s+and\s+(\d{1,2}:\d{2})",
            message,
            flags=re.IGNORECASE,
        )
        if between_match:
            refined["window_start"] = between_match.group(1)
            refined["window_end"] = between_match.group(2)

        dur_match = re.search(r"(\d+)\s*min", message, flags=re.IGNORECASE)
        if dur_match and not refined.get("min_duration_minutes"):
            refined["min_duration_minutes"] = int(dur_match.group(1))

        return refined

    @staticmethod
    def _parse_tutor_request(message: str) -> dict[str, Any] | None:
        slot = re.fullmatch(
            r"Find a free slot between (\d{2}:\d{2}) and (\d{2}:\d{2}) for at least (\d+) minutes\.",
            message,
        )
        if slot:
            return {
                "command": "find_free_slot",
                "window_start": slot[1],
                "window_end": slot[2],
                "min_duration_minutes": slot[3],
            }

        booking = re.fullmatch(
            r"Schedule an English lesson at (\d{4}-\d{2}-\d{2}T\S+) for (\d+) minutes\.",
            message,
        )
        if booking:
            return {
                "command": "schedule_lesson",
                "start_iso": booking[1],
                "duration_minutes": booking[2],
            }
        return None

    def request(self, message: str, reference_now: datetime | None = None) -> str:
        """Single contract entry point called by Tutor."""
        if not isinstance(message, str) or not message.strip():
            return self._json_error("error", "Request message must not be blank.")

        if not self.backend.is_linked():
            return self._json_error(
                "calendar_not_linked",
                "Yandex Calendar is not linked. Configure YANDEX_USER and YANDEX_APP_PASSWORD.",
            )

        now = self.backend.normalize_dt(reference_now) if reference_now is not None else datetime.now(self.tz)

        try:
            message = message.strip()
            plan = self._parse_tutor_request(message)
            if plan is None:
                plan = self._refine_plan(message, self._plan_with_llm(message, now))
        except Exception as err:
            return self._json_error("error", f"Failed to parse Planner command: {err}")

        command = str(plan.get("command", "")).strip()

        try:
            if command == "find_free_slot":
                w_start = self._parse_hhmm(plan.get("window_start"), time(9, 0))
                w_end = self._parse_hhmm(plan.get("window_end"), time(21, 0))
                min_dur = int(plan.get("min_duration_minutes") or 10)
                if min_dur < 1:
                    return self._json_error("error", "Minimum slot duration must be at least 1 minute.")

                slot = self.backend.find_earliest_slot_7_days(
                    window_start=w_start,
                    window_end=w_end,
                    min_duration_minutes=min_dur,
                    reference_now=now,
                )
                return self._json_ok(
                    {
                        "start": slot.start_at.isoformat(),
                        "end": slot.end_at.isoformat(),
                    }
                )

            if command == "schedule_lesson":
                raw_iso = str(plan.get("start_iso") or "").strip()
                if not raw_iso:
                    return self._json_error("error", "Missing ISO 8601 start date/time for scheduling a lesson.")
                start_dt = datetime.fromisoformat(raw_iso.replace("Z", "+00:00"))
                duration = int(plan.get("duration_minutes") or 30)
                if duration < 1:
                    return self._json_error("error", "Lesson duration must be at least 1 minute.")

                self.backend.schedule_lesson(
                    start_at=start_dt,
                    duration_minutes=duration,
                    title=YandexCalDAVBackend.DEFAULT_LESSON_TITLE,
                )
                return self._json_ok()

            return self._json_error("error", f"Unsupported Planner command: {command!r}")

        except CalendarNotLinkedError as err:
            return self._json_error("calendar_not_linked", str(err))
        except NoFreeSlotError as err:
            return self._json_error("no_free_slot", str(err))
        except ValueError as err:
            return self._json_error("error", str(err))
        except CalendarBackendError as err:
            return self._json_error("error", str(err))
        except Exception as err:
            return self._json_error("error", f"Unexpected Planner failure: {err}")
