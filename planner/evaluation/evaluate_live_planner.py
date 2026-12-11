"""Run 90 integration checks against GigaChat-2 and an isolated Yandex calendar."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import caldav

from planner.src.agent import PlannerAgent
from planner.src.caldav_client import YandexCalDAVBackend
from planner.src.gigachat import GigaChat2Client


ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent / "results"
METRICS = ("nearest_slot_rate", "booking_success_rate", "error_reporting_rate")
PER_METRIC = 30


@dataclass(frozen=True)
class Case:
    id: str
    metric: str
    prompt: str
    expected_status: str = "ok"
    start: datetime | None = None
    end: datetime | None = None


def build_cases(tomorrow: datetime) -> list[Case]:
    cases = []
    for i in range(PER_METRIC):
        # The first gap before 10:00 is at most 60 minutes. Longer requests
        # must skip it and start when the second occupied interval ends.
        lower = tomorrow.replace(hour=8, minute=45) + timedelta(minutes=i)
        upper = tomorrow.replace(hour=12) + timedelta(minutes=i)
        duration = 10 + i if i < 15 else 65 + (i - 15)
        earliest = tomorrow.replace(hour=9) if i < 15 else tomorrow.replace(hour=10, minute=30)
        cases.append(Case(
            f"slot_{i + 1:02d}", METRICS[0],
            f"Find the earliest free slot between {lower:%H:%M} and {upper:%H:%M} local time, "
            f"at least {duration} minutes long.",
            start=earliest, end=tomorrow.replace(hour=10) if i < 15 else upper,
        ))

    for i in range(PER_METRIC):
        start = tomorrow.replace(hour=13) + timedelta(days=i // 15, minutes=30 * (i % 15))
        duration = (15, 20, 30)[i % 3]
        iso = start.isoformat()
        prompts = (
            f"Schedule a {duration}-minute English lesson at {iso}.",
            f"Book an English lesson starting at {iso} for {duration} minutes.",
            f"At {iso}, add an English lesson lasting {duration} minutes to the calendar.",
        )
        cases.append(Case(
            f"booking_{i + 1:02d}", METRICS[1], prompts[i % 3],
            start=start, end=start + timedelta(minutes=duration),
        ))

    for i in range(PER_METRIC):
        if i < 15:
            # The entire requested range is occupied on all seven days.
            lower = tomorrow.replace(hour=8) + timedelta(minutes=i)
            upper = lower + timedelta(minutes=30)
            duration = 10 + i
        else:
            # Even an empty calendar cannot fit the requested duration here.
            lower = tomorrow.replace(hour=21) + timedelta(minutes=i - 15)
            upper = lower + timedelta(minutes=15)
            duration = 16 + (i - 15)
        cases.append(Case(
            f"error_{i + 1:02d}", METRICS[2],
            f"Find the earliest free slot between {lower:%H:%M} and {upper:%H:%M} local time, "
            f"at least {duration} minutes long.",
            expected_status="no_free_slot",
        ))
    return cases


def run_case(case: Case, agent: PlannerAgent, model: GigaChat2Client, now: datetime) -> dict:
    model.last_tokens = 0
    started = perf_counter()
    response = json.loads(agent.request(case.prompt, reference_now=now))
    elapsed = perf_counter() - started

    status_ok = response.get("status") == case.expected_status
    if case.metric == METRICS[0]:
        passed = status_ok and response.get("start") == case.start.isoformat() and response.get("end") == case.end.isoformat()
    elif case.metric == METRICS[1]:
        passed = False  # Verified against a fresh CalDAV read after all bookings.
    else:
        passed = status_ok and bool(response.get("error"))

    # Avoid writing raw service errors or account data to results.
    return {
        "case": case.id,
        "metric": case.metric,
        "prompt": case.prompt,
        "expected_status": case.expected_status,
        "response_status": response.get("status"),
        "expected_start": case.start.isoformat() if case.start else "",
        "expected_end": case.end.isoformat() if case.end else "",
        "returned_start": response.get("start", ""),
        "returned_end": response.get("end", ""),
        "matching_events": "",
        "passed": int(passed),
        "response_time_sec": elapsed,
        "tokens": model.last_tokens,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path, flush=True)


def run() -> bool:
    backend = YandexCalDAVBackend(repo_root=ROOT, caldav_url="https://caldav.yandex.ru")
    model = GigaChat2Client(repo_root=ROOT, timeout=30)
    agent = PlannerAgent(repo_root=ROOT, backend=backend, llm_client=model)
    now = datetime.now(backend.tz)
    tomorrow = datetime.combine(now.date() + timedelta(days=1), time.min, tzinfo=backend.tz)
    cases = build_cases(tomorrow)
    suffix = uuid4().hex[:8]
    label = f"Planner integration test {suffix}"
    stamp = f"{now:%Y%m%d_%H%M%S}_{suffix}"
    rows = []
    calendar = None
    cleanup = "not_created"
    failure = ""
    stage = "connect"
    started = perf_counter()
    try:
        if not backend.is_linked():
            raise RuntimeError("Missing Yandex Calendar credentials")
        with caldav.DAVClient(
            url=backend.caldav_url, username=backend.username,
            password=backend.app_password, timeout=30,
        ) as client:
            principal = client.principal()
            stage = "create_test_calendar"
            calendar = principal.make_calendar(name=label, supported_calendar_component_set=["VEVENT"])
            try:
                # Yandex may assign a different resource URL during creation.
                calendar = principal.calendar(name=label)
                backend._calendar = calendar
                stage = "seed_test_calendar"
                for i in range(7):
                    day = tomorrow + timedelta(days=i)
                    calendar.save_event(dtstart=day.replace(hour=8), dtend=day.replace(hour=9),
                                        summary="Synthetic occupied interval")
                calendar.save_event(dtstart=tomorrow.replace(hour=10), dtend=tomorrow.replace(hour=10, minute=30),
                                    summary="Synthetic occupied interval")

                stage = "run_cases"
                for case in cases:
                    rows.append(run_case(case, agent, model, now))
                    if len(rows) % 10 == 0:
                        print(f"{len(rows)}/{len(cases)} requests completed", flush=True)

                stage = "verify_bookings"
                events = backend.list_events(tomorrow, tomorrow + timedelta(days=2))
                counts = Counter((event.start_at, event.end_at, event.title) for event in events)
                for case, row in zip(cases, rows, strict=True):
                    if case.metric == METRICS[1]:
                        count = counts[case.start, case.end, backend.DEFAULT_LESSON_TITLE]
                        row["matching_events"] = count
                        row["passed"] = int(row["response_status"] == "ok" and count == 1)
                stage = "completed"
            finally:
                try:
                    calendar.delete()
                    cleanup = "deleted"
                except Exception as error:
                    cleanup = type(error).__name__
                    print(f"Check cleanup of temporary calendar {label}", flush=True)
    except Exception as error:
        cause = error.__cause__ or error
        status = getattr(cause, "status", None)
        failure = f"{type(cause).__name__} (HTTP {status})" if status else type(cause).__name__
        print(f"Stopped at {stage}: {failure}", flush=True)

    total_time = perf_counter() - started
    totals = Counter(row["metric"] for row in rows)
    successes = Counter(row["metric"] for row in rows if row["passed"])
    passed = sum(successes.values())
    completed = stage == "completed" and not failure
    summary = {
        "model": model.model,
        "calendar": "Yandex CalDAV",
        "timestamp": now.isoformat(),
        "planned_cases": len(cases),
        "total_cases": len(rows),
        "passed_cases": passed,
    }
    for metric in METRICS:
        summary[metric] = round(successes[metric] / PER_METRIC, 4) if completed else ""
        summary[f"{metric}_cases"] = totals[metric]
        summary[f"{metric}_passed"] = successes[metric]
    summary.update(
        overall_accuracy=round(passed / len(cases), 4) if completed else "",
        avg_response_time_sec=round(sum(row["response_time_sec"] for row in rows) / len(rows), 4) if rows else "",
        total_tokens=sum(row["tokens"] for row in rows) if rows else "",
        wall_time_sec=round(total_time, 4),
        stage=stage,
        failure=failure,
        cleanup=cleanup,
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    if rows:
        for row in rows:
            row["response_time_sec"] = round(row["response_time_sec"], 4)
        write_csv(RESULTS / f"planner_live_caldav_cases_{stamp}.csv", rows)
    write_csv(RESULTS / f"planner_live_caldav_metrics_{stamp}.csv", [summary])
    print(f"Passed {passed}/{len(cases)} in {total_time:.1f} seconds", flush=True)
    return completed and passed == len(cases) and cleanup == "deleted"


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
