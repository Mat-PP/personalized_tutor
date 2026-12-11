from datetime import time, timedelta
from pathlib import Path
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from database import SQLiteVocabularyStore
from planner.src.caldav_client import FreeSlotItem, YandexCalDAVBackend
from planner.src.gigachat import GigaChat2Client
from tutor.src.gigachat import GigaChat


def test_app_searches_and_books_through_real_planner(tmp_path, monkeypatch):
    store = SQLiteVocabularyStore(tmp_path / "vocabulary.sqlite")
    monkeypatch.setattr("database.sqlite_vocabulary.SQLiteVocabularyStore", lambda path: store)
    monkeypatch.setattr("app.settings.PKM_PATHS_FILE", tmp_path / ".pkm_paths")
    monkeypatch.setattr(YandexCalDAVBackend, "is_linked", lambda self: True)

    def find_slot(self, *, window_start, window_end, min_duration_minutes, reference_now):
        assert (window_start, window_end, min_duration_minutes) == (time(18), time(21), 20)
        start = (reference_now + timedelta(days=1)).replace(hour=18, minute=0, second=0, microsecond=0)
        return FreeSlotItem(start, start + timedelta(minutes=25))

    book = Mock()
    reparse = Mock(side_effect=AssertionError("The planner already received exact calendar parameters"))
    monkeypatch.setattr(YandexCalDAVBackend, "find_earliest_slot_7_days", find_slot)
    monkeypatch.setattr(YandexCalDAVBackend, "schedule_lesson", book)
    monkeypatch.setattr(GigaChat2Client, "chat", reparse)
    monkeypatch.setattr(GigaChat, "ask", Mock(side_effect=[
        {"action": "find_free_slot", "window_start": "18:00", "window_end": "21:00", "min_duration_minutes": 20},
        {"action": "schedule_lesson", "start_time": "18:00"},
    ]))

    app = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app" / "main.py")).run()
    app.chat_input[0].set_value("Найди окно с 18:00 до 21:00 минимум на 20 минут").run()
    assert "Длительность занятия — 25 мин." in app.markdown[-1].value
    book.assert_not_called()
    tutor, _ = app.session_state.chats[app.session_state.chat]
    start, _ = tutor.lesson_offer

    app.chat_input[0].set_value("Добавь на 18:00").run()
    assert "Занятие добавлено в Яндекс Календарь." in app.markdown[-1].value
    book.assert_called_once_with(
        start_at=start, duration_minutes=25, title=YandexCalDAVBackend.DEFAULT_LESSON_TITLE,
    )
    reparse.assert_not_called()
