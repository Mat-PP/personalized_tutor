from collections import Counter
import csv
from unittest.mock import Mock

import pytest

from tutor.evaluation import planner as evaluation
from tutor.evaluation.planner import CalendarMock, UnavailableDependency, case_metrics, load_cases, score_dialogue
from tutor.src.agent import Tutor
from tutor.src.gigachat import GigaChatFormatError


CASES = list(load_cases())


def search_action(case):
    return {
        "action": "find_free_slot",
        "window_start": case.window_start,
        "window_end": case.window_end,
        "min_duration_minutes": case.minimum,
    }


def test_each_planner_metric_has_at_least_100_cases():
    counts = Counter(metric for case in CASES for metric in case_metrics(case))
    assert len({case.id for case in CASES}) == len(CASES)
    assert len({case.message for case in CASES}) == len(CASES)
    assert all(counts[metric] >= 100 for metric in ("search", "booking", "errors"))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_calendar_dialogue_uses_only_the_planner(case):
    model = Mock()
    model.ask.side_effect = [
        search_action(case),
        {"action": "schedule_lesson", "start_time": case.slot.strftime("%H:%M")},
    ]
    assert score_dialogue(case, model) == dict.fromkeys(case_metrics(case), True)


def test_calendar_offer_requires_confirmation_and_cannot_be_booked_twice():
    case = next(case for case in CASES if case.booking_status == "ok")
    planner = CalendarMock(case)
    model = Mock()
    model.ask.side_effect = [
        {"action": "offer_calendar"},
        search_action(case),
        {"action": "schedule_lesson"},
        {"action": "schedule_lesson", "start_time": case.slot.strftime("%H:%M")},
        {"action": "schedule_lesson", "start_time": case.slot.strftime("%H:%M")},
    ]
    tutor = Tutor(model, UnavailableDependency(), UnavailableDependency(), planner=planner)
    assert tutor.reply("На сегодня всё").action == "offer_calendar"
    assert tutor.reply("Да").action == "ask_calendar_window"
    assert not planner.history
    assert tutor.reply(case.message).action == "find_free_slot"
    assert tutor.reply("Добавь на 23:59").action == "chat"
    assert len(planner.history) == 1
    assert tutor.reply(case.confirmation).action == "schedule_lesson"
    assert tutor.reply(case.confirmation).action == "chat"
    assert len(planner.history) == 2


def test_model_format_error_counts_as_miss_and_connection_failure_propagates():
    case = CASES[0]
    model = Mock()
    model.ask.side_effect = GigaChatFormatError("Missing action")
    assert score_dialogue(case, model) == dict.fromkeys(case_metrics(case), False)
    model.ask.side_effect = TimeoutError("GigaChat did not respond")
    with pytest.raises(TimeoutError):
        score_dialogue(case, model)


def test_evaluation_writes_csv_with_jsonl_dataset_and_metric_counts(tmp_path, monkeypatch):
    searches = {case.message: search_action(case) for case in CASES}

    class TestModel:
        model = "test-model"

        def ask(self, instruction, context, *, required=None):
            if required == "status":
                return {"status": "ok"}
            message = context["message"]
            if message in searches:
                return searches[message]
            return {"action": "schedule_lesson", "start_time": message.removeprefix("Добавь на ")}

    monkeypatch.setattr(evaluation, "GigaChat", TestModel)
    monkeypatch.setattr(evaluation, "EVALUATION_DIR", tmp_path)
    evaluation.main()

    report, = tmp_path.glob("planner_metrics_*.csv")
    with report.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["dataset"] for row in rows} == {"planner_dialogues.jsonl"}
    assert {row["model"] for row in rows} == {"test-model"}
    assert {row["metric"]: int(row["total"]) for row in rows} == {
        "search": 216, "booking": 108, "errors": 130,
    }
    assert all(row["correct"] == row["total"] and float(row["accuracy"]) == 1 for row in rows)
