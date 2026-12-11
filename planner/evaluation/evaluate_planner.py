"""Evaluation script for Planner metrics defined in docs/general_specification.md § 10 & § 10.1."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from planner.datasets.build_dataset import build_100_cases
from planner.src.agent import PlannerAgent
from planner.src.gigachat import GigaChat2Client
from planner.tests.test_planner import REF_NOW, StubLLM, build_backend_for_case


def run_evaluation(
    use_live_llm: bool = False,
    limit: int | None = None,
    repo_root: str | Path = ".",
) -> Path:
    root = Path(repo_root).resolve()
    dataset_path = root / "planner" / "datasets" / "planner_100_cases.json"
    if not dataset_path.exists():
        build_100_cases(dataset_path)

    cases: list[dict] = json.loads(dataset_path.read_text(encoding="utf-8"))
    if limit is not None and limit > 0:
        by_cat: dict[str, list[dict]] = {}
        for c in cases:
            by_cat.setdefault(c["category"], []).append(c)
        sampled: list[dict] = []
        idx = 0
        while len(sampled) < min(limit, len(cases)):
            for cat_items in by_cat.values():
                if idx < len(cat_items) and len(sampled) < min(limit, len(cases)):
                    sampled.append(cat_items[idx])
            idx += 1
        cases = sampled

    live_client = GigaChat2Client(repo_root=root) if use_live_llm else None
    model_name = live_client.model if live_client else "StubDeterministicLLM"

    slot_total = slot_ok = 0
    book_total = book_ok = 0
    err_total = err_ok = 0

    latencies: list[float] = []
    total_tokens = 0

    for case in cases:
        backend = build_backend_for_case(case)
        llm = live_client if live_client is not None else StubLLM(case["llm_plan"])
        agent = PlannerAgent(backend=backend, llm_client=llm)

        t0 = time.perf_counter()
        raw = agent.request(case["message"], reference_now=REF_NOW)
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)
        total_tokens += int(getattr(llm, "last_tokens", 0))

        data = json.loads(raw)
        cat = case["category"]

        if cat == "find_free_slot":
            slot_total += 1
            if (
                data.get("status") == "ok"
                and data.get("start") == case["expected_start"]
                and data.get("end") == case["expected_end"]
            ):
                slot_ok += 1
        elif cat == "schedule_lesson":
            book_total += 1
            if (
                data.get("status") == "ok"
                and len(backend.events) == 1
                and backend.events[0].start_at.isoformat() == case["expected_event_start"]
            ):
                book_ok += 1
        else:
            err_total += 1
            if data.get("status") == case["expected_status"] and bool(data.get("error")):
                err_ok += 1

    nearest_slot_rate = round(slot_ok / slot_total, 4) if slot_total else 0.0
    booking_success_rate = round(book_ok / book_total, 4) if book_total else 0.0
    error_reporting_rate = round(err_ok / err_total, 4) if err_total else 0.0
    overall_accuracy = round((slot_ok + book_ok + err_ok) / len(cases), 4) if cases else 0.0
    avg_latency = round(sum(latencies) / len(latencies), 4) if latencies else 0.0

    ts = datetime.now(timezone(timedelta(hours=3))).strftime("%Y%m%d_%H%M%S")
    out_dir = root / "planner" / "evaluation" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"planner_metrics_{ts}.csv"

    row = {
        "model": model_name,
        "timestamp": ts,
        "dataset": dataset_path.name,
        "total_cases": len(cases),
        "nearest_slot_rate": nearest_slot_rate,
        "booking_success_rate": booking_success_rate,
        "error_reporting_rate": error_reporting_rate,
        "overall_accuracy": overall_accuracy,
        "avg_response_time_sec": avg_latency,
        "total_tokens": total_tokens,
    }

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    print(f"Отчёт сохранён в: {csv_path}")
    for k, v in row.items():
        print(f"  {k}: {v}")
    return csv_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Use real GigaChat-2 API during evaluation")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of evaluated cases")
    args = parser.parse_args()
    run_evaluation(use_live_llm=args.live, limit=args.limit)
