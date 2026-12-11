"""Generates a 100-case benchmark dataset for Planner accuracy metrics (§ 10, § 10.1)."""

from __future__ import annotations

import json
from pathlib import Path


def build_100_cases(out_path: str | Path = "planner/datasets/planner_100_cases.json") -> list[dict]:
    cases: list[dict] = []

    # 1. 45 кейсов поиска ближайшего свободного окна в пределах 7 дней начиная с завтра (2027-03-16 .. 2027-03-22)
    # Референсное "сегодня" в тесте: 2027-03-15T14:00:00+03:00 -> завтра = 2027-03-16
    slot_templates = [
        (0, [], "09:00", "21:00", 10, "2027-03-16T09:00:00+03:00", "2027-03-16T21:00:00+03:00"),
        (0, [("09:00", "11:35"), ("13:00", "18:00")], "09:00", "21:00", 10, "2027-03-16T11:35:00+03:00", "2027-03-16T13:00:00+03:00"),
        (0, [("10:00", "11:35"), ("13:00", "17:00")], "10:00", "17:00", 10, "2027-03-16T11:35:00+03:00", "2027-03-16T13:00:00+03:00"),
        # Первый промежуток 10:00-10:15 (15 мин) меньше минимума 30 мин -> выбирается 11:00-18:00
        (0, [("09:00", "10:00"), ("10:15", "11:00")], "09:00", "18:00", 30, "2027-03-16T11:00:00+03:00", "2027-03-16T18:00:00+03:00"),
        # Завтра (16.03) занят полностью -> окно находится на 2-й день (17.03)
        (1, [], "09:00", "21:00", 20, "2027-03-17T09:00:00+03:00", "2027-03-17T21:00:00+03:00"),
        # Первые 3 дня заняты -> окно находится на 4-й день (19.03) с 14:30 до 16:00
        (3, [("09:00", "14:30"), ("16:00", "21:00")], "09:00", "21:00", 45, "2027-03-19T14:30:00+03:00", "2027-03-19T16:00:00+03:00"),
        # Первые 6 дней заняты -> окно находится на 7-й день (22.03) с 18:00 до 20:00
        (6, [("09:00", "18:00"), ("20:00", "21:00")], "09:00", "21:00", 60, "2027-03-22T18:00:00+03:00", "2027-03-22T20:00:00+03:00"),
        # Событие до начала интервала (07:00-09:00) не мешает окну 09:00-12:00
        (0, [("07:00", "09:00"), ("12:00", "15:00")], "09:00", "15:00", 25, "2027-03-16T09:00:00+03:00", "2027-03-16T12:00:00+03:00"),
        # Пересекающиеся встречи (09:00-12:00 и 11:00-13:30) объединяются -> окно с 13:30
        (0, [("09:00", "12:00"), ("11:00", "13:30")], "09:00", "19:00", 15, "2027-03-16T13:30:00+03:00", "2027-03-16T19:00:00+03:00"),
    ]

    for i in range(45):
        tpl = slot_templates[i % len(slot_templates)]
        fill_days, target_busy, w_start, w_end, min_dur, exp_start, exp_end = tpl
        adjusted_min = min_dur + (i // len(slot_templates)) * 5
        prompt = (
            f"Find the earliest free slot between {w_start} and {w_end} local time, "
            f"at least {adjusted_min} minutes long."
        )
        cases.append(
            {
                "id": f"slot_{i+1:03d}",
                "category": "find_free_slot",
                "message": prompt,
                "linked": True,
                "backend_fail": False,
                "fill_full_days": fill_days,
                "target_day_offset": fill_days,
                "target_day_busy": [list(x) for x in target_busy],
                "llm_plan": {
                    "command": "find_free_slot",
                    "window_start": w_start,
                    "window_end": w_end,
                    "min_duration_minutes": adjusted_min,
                    "start_iso": None,
                    "duration_minutes": 30,
                },
                "expected_status": "ok",
                "expected_start": exp_start,
                "expected_end": exp_end,
            }
        )

    # 2. 30 кейсов добавления занятия на согласованное время
    for i in range(30):
        day_num = 16 + (i % 7)
        hour = 9 + (i % 11)
        minute = (i * 5) % 60
        iso_ts = f"2027-03-{day_num:02d}T{hour:02d}:{minute:02d}:00+03:00"
        prompt = f"Schedule an English lesson at {iso_ts}."
        cases.append(
            {
                "id": f"book_{i+1:03d}",
                "category": "schedule_lesson",
                "message": prompt,
                "linked": True,
                "backend_fail": False,
                "fill_full_days": 0,
                "target_day_offset": 0,
                "target_day_busy": [],
                "llm_plan": {
                    "command": "schedule_lesson",
                    "window_start": "09:00",
                    "window_end": "21:00",
                    "min_duration_minutes": 30,
                    "start_iso": iso_ts,
                    "duration_minutes": 30,
                },
                "expected_status": "ok",
                "expected_event_start": iso_ts,
            }
        )

    # 3. 25 кейсов корректного сообщения об ошибках (no_free_slot, calendar_not_linked, error)
    for i in range(10):
        min_dur = 15 + i * 5
        cases.append(
            {
                "id": f"err_noslot_{i+1:02d}",
                "category": "error_reporting",
                "message": f"Find the earliest free slot between 09:00 and 21:00 local time, at least {min_dur} minutes long.",
                "linked": True,
                "backend_fail": False,
                "fill_full_days": 7,
                "target_day_offset": 0,
                "target_day_busy": [],
                "llm_plan": {
                    "command": "find_free_slot",
                    "window_start": "09:00",
                    "window_end": "21:00",
                    "min_duration_minutes": min_dur,
                    "start_iso": None,
                    "duration_minutes": 30,
                },
                "expected_status": "no_free_slot",
            }
        )

    for i in range(8):
        cases.append(
            {
                "id": f"err_unlinked_{i+1:02d}",
                "category": "error_reporting",
                "message": (
                    "Find the earliest free slot between 10:00 and 18:00 local time, at least 20 minutes long."
                    if i % 2 == 0
                    else "Schedule an English lesson at 2027-03-16T12:00:00+03:00."
                ),
                "linked": False,
                "backend_fail": False,
                "fill_full_days": 0,
                "target_day_offset": 0,
                "target_day_busy": [],
                "llm_plan": {},
                "expected_status": "calendar_not_linked",
            }
        )

    for i in range(7):
        cases.append(
            {
                "id": f"err_backend_{i+1:02d}",
                "category": "error_reporting",
                "message": (
                    "Find the earliest free slot between 09:00 and 20:00 local time, at least 15 minutes long."
                    if i % 2 == 0
                    else "Schedule an English lesson at 2027-03-18T15:00:00+03:00."
                ),
                "linked": True,
                "backend_fail": True,
                "fill_full_days": 0,
                "target_day_offset": 0,
                "target_day_busy": [],
                "llm_plan": {
                    "command": "find_free_slot" if i % 2 == 0 else "schedule_lesson",
                    "window_start": "09:00",
                    "window_end": "20:00",
                    "min_duration_minutes": 15,
                    "start_iso": None if i % 2 == 0 else "2027-03-18T15:00:00+03:00",
                    "duration_minutes": 30,
                },
                "expected_status": "error",
            }
        )

    assert len(cases) == 100
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    return cases


if __name__ == "__main__":
    generated = build_100_cases()
    print(f"Сгенерирован датасет: {len(generated)} кейсов.")
