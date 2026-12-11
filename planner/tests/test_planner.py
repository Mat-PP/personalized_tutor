"""106 functional and accuracy tests for PlannerAgent (`planner/`)."""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pytest

from planner.datasets.build_dataset import build_100_cases
from planner.mocks.mock_planner import MockPlannerAgent
from planner.src.agent import PlannerAgent
from planner.src.caldav_client import (
    CalendarBackendError,
    CalendarEventItem,
    CalendarNotLinkedError,
    YandexCalDAVBackend,
)

DATASET_PATH = Path("planner/datasets/planner_100_cases.json")
if not DATASET_PATH.exists():
    build_100_cases(DATASET_PATH)
ALL_100_CASES = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

REF_NOW = datetime(2027, 3, 15, 14, 0, 0, tzinfo=timezone(timedelta(hours=3)))


class StubLLM:
    def __init__(self, plan: dict) -> None:
        self.plan = plan
        self.last_tokens = 85
        self.last_latency_sec = 0.01

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        return json.dumps(self.plan, ensure_ascii=False)


class InMemoryCalDAVBackend(YandexCalDAVBackend):
    def __init__(
        self,
        linked: bool = True,
        fail: bool = False,
        preset_events: list[CalendarEventItem] | None = None,
    ) -> None:
        super().__init__(
            caldav_url="https://caldav.yandex.ru",
            username="test@yandex.ru" if linked else "",
            app_password="secret" if linked else "",
            tz_offset_hours=3,
        )
        self.fail = fail
        self.events: list[CalendarEventItem] = list(preset_events or [])

    def _check_state(self) -> None:
        if not self.is_linked():
            raise CalendarNotLinkedError("Yandex Calendar is not linked.")
        if self.fail:
            raise CalendarBackendError("Simulated CalDAV 503 error.")

    def list_events(self, date_from: datetime, date_to: datetime) -> tuple[CalendarEventItem, ...]:
        self._check_state()
        s = self.normalize_dt(date_from)
        e = self.normalize_dt(date_to)
        matched = [ev for ev in self.events if ev.end_at > s and ev.start_at < e]
        matched.sort(key=lambda x: x.start_at)
        return tuple(matched)

    def schedule_lesson(
        self,
        start_at: datetime,
        duration_minutes: int = 30,
        title: str = YandexCalDAVBackend.DEFAULT_LESSON_TITLE,
        description: str = "Scheduled by AI Tutor Planner",
    ) -> CalendarEventItem:
        self._check_state()
        s = self.normalize_dt(start_at)
        ev = CalendarEventItem(
            event_id=f"mem://lesson-{len(self.events) + 1}",
            title=title,
            start_at=s,
            end_at=s + timedelta(minutes=duration_minutes),
            description=description,
        )
        self.events.append(ev)
        return ev


def build_backend_for_case(case: dict) -> InMemoryCalDAVBackend:
    tz = timezone(timedelta(hours=3))
    first_day = date(2027, 3, 16)
    preset: list[CalendarEventItem] = []

    fill_days = int(case.get("fill_full_days", 0))
    for d_off in range(min(fill_days, 7)):
        d = first_day + timedelta(days=d_off)
        preset.append(
            CalendarEventItem(
                event_id=f"busy-full-{d_off}",
                title="Busy full day",
                start_at=datetime.combine(d, time(0, 0), tzinfo=tz),
                end_at=datetime.combine(d, time(23, 59), tzinfo=tz),
            )
        )

    target_off = int(case.get("target_day_offset", 0))
    if target_off < 7:
        target_d = first_day + timedelta(days=target_off)
        for idx, (s_str, e_str) in enumerate(case.get("target_day_busy", [])):
            sh, sm = map(int, s_str.split(":"))
            eh, em = map(int, e_str.split(":"))
            preset.append(
                CalendarEventItem(
                    event_id=f"busy-{idx}",
                    title=f"Meeting {idx}",
                    start_at=datetime.combine(target_d, time(sh, sm), tzinfo=tz),
                    end_at=datetime.combine(target_d, time(eh, em), tzinfo=tz),
                )
            )

    return InMemoryCalDAVBackend(
        linked=bool(case.get("linked", True)),
        fail=bool(case.get("backend_fail", False)),
        preset_events=preset,
    )


@pytest.mark.parametrize("case", ALL_100_CASES, ids=[c["id"] for c in ALL_100_CASES])
def test_planner_100_benchmark_cases(case: dict) -> None:
    backend = build_backend_for_case(case)
    agent = PlannerAgent(backend=backend, llm_client=StubLLM(case["llm_plan"]))

    raw_response = agent.request(case["message"], reference_now=REF_NOW)
    assert isinstance(raw_response, str)
    data = json.loads(raw_response)

    assert data["status"] == case["expected_status"]

    if case["category"] == "find_free_slot":
        assert data["start"] == case["expected_start"]
        assert data["end"] == case["expected_end"]
    elif case["category"] == "schedule_lesson":
        assert len(backend.events) == 1
        assert backend.events[0].start_at.isoformat() == case["expected_event_start"]
        assert backend.events[0].title == YandexCalDAVBackend.DEFAULT_LESSON_TITLE
    else:
        assert "error" in data and len(data["error"]) > 0


def test_blank_request_returns_error_json() -> None:
    agent = PlannerAgent(backend=InMemoryCalDAVBackend(), llm_client=StubLLM({}))
    res = json.loads(agent.request("   "))
    assert res["status"] == "error"
    assert "error" in res


def test_invalid_time_window_returns_error_json() -> None:
    agent = PlannerAgent(
        backend=InMemoryCalDAVBackend(),
        llm_client=StubLLM(
            {"command": "find_free_slot", "window_start": "21:00", "window_end": "09:00", "min_duration_minutes": 10}
        ),
    )
    res = json.loads(agent.request("Find slot between 21:00 and 09:00", reference_now=REF_NOW))
    assert res["status"] == "error"


def test_refine_preserves_explicit_iso_timestamp() -> None:
    backend = InMemoryCalDAVBackend()
    agent = PlannerAgent(backend=backend, llm_client=StubLLM({"command": "schedule_lesson", "start_iso": None}))
    res = json.loads(agent.request("Schedule an English lesson at 2027-03-16T11:35:00+03:00.", reference_now=REF_NOW))
    assert res == {"status": "ok"}
    assert backend.events[0].start_at.isoformat() == "2027-03-16T11:35:00+03:00"


def test_7_day_horizon_ignores_day_8() -> None:
    tz = timezone(timedelta(hours=3))
    first_day = date(2027, 3, 16)
    busy_7 = [
        CalendarEventItem(
            event_id=f"d-{i}",
            title="Full day",
            start_at=datetime.combine(first_day + timedelta(days=i), time(0, 0), tzinfo=tz),
            end_at=datetime.combine(first_day + timedelta(days=i), time(23, 59), tzinfo=tz),
        )
        for i in range(7)
    ]
    agent = PlannerAgent(
        backend=InMemoryCalDAVBackend(preset_events=busy_7),
        llm_client=StubLLM(
            {"command": "find_free_slot", "window_start": "09:00", "window_end": "21:00", "min_duration_minutes": 10}
        ),
    )
    res = json.loads(agent.request("Find free slot", reference_now=REF_NOW))
    assert res["status"] == "no_free_slot"


def test_today_free_time_is_not_used() -> None:
    agent = PlannerAgent(
        backend=InMemoryCalDAVBackend(),
        llm_client=StubLLM(
            {"command": "find_free_slot", "window_start": "09:00", "window_end": "21:00", "min_duration_minutes": 10}
        ),
    )
    res = json.loads(agent.request("Find free slot", reference_now=REF_NOW))
    assert res["status"] == "ok"
    assert res["start"].startswith("2027-03-16T09:00:00")


def test_mock_planner_modes() -> None:
    ok_mock = MockPlannerAgent(mode="ok")
    slot_res = json.loads(
        ok_mock.request("Find the earliest free slot between 09:00 and 21:00 local time, at least 10 minutes long.")
    )
    assert slot_res["status"] == "ok" and "start" in slot_res and "end" in slot_res

    book_res = json.loads(ok_mock.request("Schedule an English lesson at 2027-03-16T11:35:00+03:00."))
    assert book_res == {"status": "ok"}

    for err_mode in ("no_free_slot", "calendar_not_linked", "error"):
        err_res = json.loads(MockPlannerAgent(mode=err_mode).request("Find free slot"))
        assert err_res["status"] == err_mode
        assert "error" in err_res
