"""Measure Tutor's planner calls with GigaChat and a calendar mock."""
import csv
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from planner.mocks.mock_planner import MockPlannerAgent
from tutor.src.agent import Tutor
from tutor.src.gigachat import GigaChat, GigaChatFormatError


EVALUATION_DIR = Path(__file__).resolve().parent
DATASET = EVALUATION_DIR.parent / "datasets" / "planner_dialogues.jsonl"
ERRORS = {
    "calendar_not_linked": "Яндекс Календарь не подключён.",
    "no_free_slot": "На ближайшие семь дней подходящего окна нет.",
    "error": "Не удалось выполнить запрос к календарю.",
}


@dataclass(frozen=True)
class Case:
    id: str
    message: str
    window_start: str
    window_end: str
    minimum: int
    slot: datetime
    status: str
    booking_status: str | None
    confirmation: str | None


def load_cases():
    with DATASET.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            row["slot"] = datetime.fromisoformat(row["slot"])
            yield Case(**row)


def case_metrics(case):
    metrics = ["search"]
    if case.booking_status is not None:
        metrics.append("booking")
    if case.status != "ok" or case.booking_status == "error":
        metrics.append("errors")
    return metrics


class CalendarMock(MockPlannerAgent):
    def __init__(self, case):
        super().__init__()
        self.case = case

    def request(self, message):
        self.history.append(message)
        status = self.case.status if len(self.history) == 1 else self.case.booking_status
        if status != "ok":
            return json.dumps({"status": status, "error": "Simulated calendar failure."})
        if len(self.history) > 1:
            return '{"status":"ok"}'
        return json.dumps({
            "status": "ok",
            "start": self.case.slot.isoformat(),
            "end": (self.case.slot + timedelta(minutes=60)).isoformat(),
        })


class UnavailableDependency:
    def __getattr__(self, name):
        raise AssertionError(f"Calendar scenarios must not access RAG or the vocabulary: {name}")


def score_dialogue(case, model):
    planner = CalendarMock(case)
    tutor = Tutor(model, UnavailableDependency(), UnavailableDependency(), planner=planner)
    search = (
        f"Find a free slot between {case.window_start} and {case.window_end} "
        f"for at least {case.minimum} minutes."
    )
    booking = f"Schedule an English lesson at {case.slot.isoformat()} for 30 minutes."
    try:
        reply = tutor.reply(case.message)
    except GigaChatFormatError:
        return dict.fromkeys(case_metrics(case), False)
    scores = {"search": planner.history == [search]}
    if case.booking_status is None:
        scores["errors"] = (
            planner.history == [search] and reply.action == "planner_error" and reply.text == ERRORS[case.status]
        )
        return scores
    try:
        final = tutor.reply(case.confirmation)
    except GigaChatFormatError:
        scores.update(dict.fromkeys(case_metrics(case)[1:], False))
        return scores
    scores["booking"] = planner.history[1:] == [booking]
    if case.booking_status == "error":
        scores["errors"] = (
            scores["booking"] and final.action == "planner_error" and final.text == ERRORS["error"]
        )
    return scores


def main():
    cases = list(load_cases())
    totals = Counter(metric for case in cases for metric in case_metrics(case))
    if any(totals[metric] < 100 for metric in ("search", "booking", "errors")):
        raise ValueError("Для каждой календарной метрики нужно не менее 100 проверок.")
    started = datetime.now(timezone.utc)
    with TemporaryDirectory() as directory:
        model = GigaChat()
        model.env_path = Path(directory) / ".env"
        model.ask("Верни объект JSON с полем status.", {"message": "Проверка связи"}, required="status")

        results = []
        for case in cases:
            results.append(score_dialogue(case, model))
            if len(results) % 24 == 0:
                print(f"Обработано {len(results)}/{len(cases)}", flush=True)

    destination = EVALUATION_DIR / f"planner_metrics_{started:%Y%m%dT%H%M%S%fZ}.csv"
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["started_at_utc", "model", "dataset", "metric", "correct", "total", "accuracy"])
        for metric in ("search", "booking", "errors"):
            values = [result[metric] for result in results if metric in result]
            writer.writerow([started.isoformat(), model.model, DATASET.name, metric,
                             sum(values), len(values), sum(values) / len(values)])
    print(destination)


if __name__ == "__main__":
    main()
