"""Yandex Calendar CalDAV backend for Planner (§ 5)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import caldav
from dotenv import load_dotenv
from icalendar import Calendar as ICalCalendar


class CalendarNotLinkedError(RuntimeError):
    """Raised when Yandex Calendar credentials are missing or rejected."""


class NoFreeSlotError(RuntimeError):
    """Raised when no free slot matches the criteria within the 7-day horizon."""


class CalendarBackendError(RuntimeError):
    """Raised on CalDAV transport or parsing failure."""


@dataclass(frozen=True)
class CalendarEventItem:
    event_id: str
    title: str
    start_at: datetime
    end_at: datetime
    description: str = ""


@dataclass(frozen=True)
class FreeSlotItem:
    start_at: datetime
    end_at: datetime


class YandexCalDAVBackend:
    """CalDAV client over Yandex Calendar supporting 7-day slot search and lesson booking."""

    DEFAULT_LESSON_TITLE = "Занятие по английскому с ИИ-тьютором"

    def __init__(
        self,
        repo_root: str | Path = ".",
        caldav_url: str | None = None,
        username: str | None = None,
        app_password: str | None = None,
        tz_offset_hours: int = 3,
    ) -> None:
        root = Path(repo_root).resolve()
        load_dotenv(root / ".env", override=True)
        load_dotenv(override=True)

        self.caldav_url = (caldav_url or os.getenv("YANDEX_CALDAV_URL") or "https://caldav.yandex.ru").strip()
        self.username = (username if username is not None else os.getenv("YANDEX_USER") or "").strip()
        self.app_password = (app_password if app_password is not None else os.getenv("YANDEX_APP_PASSWORD") or "").strip()
        self.tz = timezone(timedelta(hours=tz_offset_hours))
        self._calendar = None

    def is_linked(self) -> bool:
        return bool(self.username and self.app_password)

    def _get_calendar(self):
        if not self.is_linked():
            raise CalendarNotLinkedError("Yandex Calendar is not linked: missing YANDEX_USER or YANDEX_APP_PASSWORD.")
        if self._calendar is not None:
            return self._calendar
        try:
            client = caldav.DAVClient(
                url=self.caldav_url,
                username=self.username,
                password=self.app_password,
            )
            principal = client.principal()
            calendars = principal.calendars()
            if not calendars:
                raise CalendarNotLinkedError("No calendars found in the linked Yandex account.")

            for cal in calendars:
                if "VEVENT" in cal.get_supported_components():
                    self._calendar = cal
                    return cal

            self._calendar = calendars[0]
            return self._calendar
        except CalendarNotLinkedError:
            raise
        except Exception as err:
            msg = str(err).lower()
            if "401" in msg or "403" in msg or "unauthorized" in msg or "auth" in msg:
                raise CalendarNotLinkedError(f"Yandex Calendar authentication failed: {err}") from err
            raise CalendarBackendError(f"Failed to connect to Yandex Calendar: {err}") from err

    def normalize_dt(self, value: datetime | date) -> datetime:
        if isinstance(value, datetime):
            if value.tzinfo is None:
                return value.replace(tzinfo=self.tz)
            return value.astimezone(self.tz)
        return datetime.combine(value, time.min, tzinfo=self.tz)

    def _parse_ical(self, ev):
        raw_data = getattr(ev, "data", None)
        if not raw_data and hasattr(ev, "load"):
            try:
                ev.load()
                raw_data = getattr(ev, "data", None)
            except Exception:
                raw_data = None
        if raw_data:
            if isinstance(raw_data, bytes):
                raw_data = raw_data.decode("utf-8", errors="replace")
            return ICalCalendar.from_ical(raw_data)
        return getattr(ev, "instance", None) or getattr(ev, "icalendar_instance", None)

    def list_events(self, date_from: datetime, date_to: datetime) -> tuple[CalendarEventItem, ...]:
        """Fetch all VEVENT records overlapping [date_from, date_to]."""
        calendar = self._get_calendar()
        start_bound = self.normalize_dt(date_from)
        end_bound = self.normalize_dt(date_to)
        try:
            if hasattr(calendar, "search"):
                raw_events = calendar.search(start=start_bound, end=end_bound, event=True, expand=True)
            else:
                raw_events = calendar.date_search(start=start_bound, end=end_bound, expand=True)

            items: list[CalendarEventItem] = []
            for ev in raw_events:
                ical = self._parse_ical(ev)
                if ical is None:
                    continue
                for comp in ical.walk("VEVENT"):
                    dtstart_raw = comp.get("dtstart")
                    if dtstart_raw is None:
                        continue
                    ev_start = self.normalize_dt(dtstart_raw.dt)
                    dtend_raw = comp.get("dtend")
                    ev_end = (
                        self.normalize_dt(dtend_raw.dt)
                        if dtend_raw is not None
                        else ev_start + timedelta(minutes=30)
                    )
                    items.append(
                        CalendarEventItem(
                            event_id=str(getattr(ev, "url", "")),
                            title=str(comp.get("summary", "(No title)")),
                            start_at=ev_start,
                            end_at=ev_end,
                            description=str(comp.get("description", "")),
                        )
                    )
            items.sort(key=lambda x: x.start_at)
            return tuple(items)
        except (CalendarNotLinkedError, CalendarBackendError):
            raise
        except Exception as err:
            raise CalendarBackendError(f"Failed to read events from Yandex Calendar: {err}") from err

    def find_earliest_slot_7_days(
        self,
        window_start: time = time(9, 0),
        window_end: time = time(21, 0),
        min_duration_minutes: int = 10,
        reference_now: datetime | None = None,
    ) -> FreeSlotItem:
        """Search 7 days ahead starting tomorrow for the earliest free slot inside [window_start, window_end]."""
        if window_start >= window_end:
            raise ValueError("window_start must be earlier than window_end")
        if min_duration_minutes < 1:
            raise ValueError("min_duration_minutes must be at least 1")

        now = self.normalize_dt(reference_now) if reference_now is not None else datetime.now(self.tz)
        first_day = now.date() + timedelta(days=1)
        last_day = first_day + timedelta(days=6)

        horizon_start = datetime.combine(first_day, window_start, tzinfo=self.tz)
        horizon_end = datetime.combine(last_day, window_end, tzinfo=self.tz)
        all_events = self.list_events(horizon_start, horizon_end)

        required = timedelta(minutes=min_duration_minutes)

        for offset in range(7):
            current_day = first_day + timedelta(days=offset)
            day_start = datetime.combine(current_day, window_start, tzinfo=self.tz)
            day_end = datetime.combine(current_day, window_end, tzinfo=self.tz)

            busy: list[tuple[datetime, datetime]] = []
            for ev in all_events:
                s = max(ev.start_at, day_start)
                e = min(ev.end_at, day_end)
                if s < e:
                    busy.append((s, e))

            busy.sort(key=lambda pair: pair[0])
            merged: list[tuple[datetime, datetime]] = []
            for s, e in busy:
                if not merged or s > merged[-1][1]:
                    merged.append((s, e))
                else:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))

            cursor = day_start
            for b_start, b_end in merged:
                if b_start - cursor >= required:
                    return FreeSlotItem(start_at=cursor, end_at=b_start)
                cursor = max(cursor, b_end)

            if day_end - cursor >= required:
                return FreeSlotItem(start_at=cursor, end_at=day_end)

        raise NoFreeSlotError(
            f"No free slot of at least {min_duration_minutes} minutes between "
            f"{window_start.strftime('%H:%M')} and {window_end.strftime('%H:%M')} in the next 7 days."
        )

    def schedule_lesson(
        self,
        start_at: datetime,
        duration_minutes: int = 30,
        title: str = DEFAULT_LESSON_TITLE,
        description: str = "Scheduled by AI Tutor Planner",
    ) -> CalendarEventItem:
        """Create a lesson VEVENT in Yandex Calendar at the agreed start_at."""
        if duration_minutes < 1:
            raise ValueError("duration_minutes must be at least 1")

        calendar = self._get_calendar()
        norm_start = self.normalize_dt(start_at)
        norm_end = norm_start + timedelta(minutes=duration_minutes)
        clean_title = title.strip() or self.DEFAULT_LESSON_TITLE

        try:
            created = calendar.save_event(
                dtstart=norm_start,
                dtend=norm_end,
                summary=clean_title,
                description=description.strip(),
            )
            return CalendarEventItem(
                event_id=str(getattr(created, "url", "")),
                title=clean_title,
                start_at=norm_start,
                end_at=norm_end,
                description=description.strip(),
            )
        except (CalendarNotLinkedError, CalendarBackendError):
            raise
        except Exception as err:
            raise CalendarBackendError(f"Failed to create lesson event in Yandex Calendar: {err}") from err
