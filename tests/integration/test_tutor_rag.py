from pathlib import Path

from streamlit.testing.v1 import AppTest

from database import SQLiteVocabularyStore
from rag.src.embeddings import LocalEmbeddings
from rag.src.gigachat import GigaChatClient
from tutor.src.gigachat import GigaChat


def test_app_reads_selected_pkm_and_shares_vocabulary(tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    notes.mkdir()
    note = notes / "plants.md"
    note.write_text("# Комнатные растения\n\nФикус растёт на подоконнике.", encoding="utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "music.txt").write_text("# Музыка\n\nЯ учусь играть на гитаре.", encoding="utf-8")
    unavailable = tmp_path / "unavailable"
    store = SQLiteVocabularyStore(tmp_path / "vocabulary.sqlite")
    monkeypatch.setattr("database.sqlite_vocabulary.SQLiteVocabularyStore", lambda path: store)
    monkeypatch.setattr("app.settings.PKM_PATHS_FILE", tmp_path / ".pkm_paths")
    monkeypatch.setattr("app.settings.RAG_INDEX_PATH", tmp_path / "rag_index.sqlite")
    monkeypatch.setattr(
        GigaChat, "ask",
        lambda self, instruction, context, **kwargs: {"action": context["message"]},
    )
    embedded = []

    def embed(self, texts):
        embedded.extend(texts)
        return [(0.0, 1.0) if "гитаре" in text else (1.0, 0.0) for text in texts]

    monkeypatch.setattr(LocalEmbeddings, "embed", embed)
    monkeypatch.setattr(
        GigaChatClient, "chat",
        lambda self, messages, **kwargs: '[{"russian":"подоконник","english":"windowsill"}]',
    )

    app_path = str(Path(__file__).resolve().parents[2] / "app" / "main.py")
    app = AppTest.from_file(app_path).run()
    assert not app.exception
    app.chat_input[0].set_value("translation").run()
    assert "Папки с заметками недоступны." in app.markdown[-1].value

    saved_paths = "\n".join(map(str, (notes, extra, unavailable)))
    app.sidebar.text_area[0].set_value(saved_paths).run()
    app = AppTest.from_file(app_path).run()
    assert app.sidebar.text_area[0].value == saved_paths
    assert len(app.sidebar.error) == 1
    app.chat_input[0].set_value("translation").run()
    assert "Комнатные растения" in app.markdown[-1].value
    assert "Музыка" in app.markdown[-1].value
    app.chat_input[0].set_value("Комнатные растения").run()
    assert "Фикус растёт на подоконнике." in app.markdown[-1].value
    assert str(note) in app.markdown[-1].value
    assert "Фикус растёт на подоконнике." in embedded
    embedded.clear()
    app = AppTest.from_file(app_path).run()
    app.chat_input[0].set_value("translation").run()
    app.chat_input[0].set_value("Комнатные растения").run()
    assert str(note) in app.markdown[-1].value
    assert len(embedded) == 1 and "Query:" in embedded[0]
    app.chat_input[0].set_value("refresh").run()
    assert "Добавлено из заметок: 1." in app.markdown[-1].value
    app.chat_input[0].set_value("cards").run()
    assert "windowsill" in app.markdown[-1].value

    app.chat_input[0].set_value("translation").run()
    assert "Комнатные растения" in app.markdown[-1].value
    app.sidebar.text_area[0].set_value(str(empty))
    app.run()
    assert not app.session_state.chats[app.session_state.chat][0].topics
    app.chat_input[0].set_value("translation").run()
    assert "В заметках нет доступных тем." in app.markdown[-1].value
    assert not app.exception

    app.sidebar.text_area[0].set_value("").run()
    app = AppTest.from_file(app_path).run()
    assert app.sidebar.text_area[0].value == ""
    app.chat_input[0].set_value("translation").run()
    assert "Папки с заметками недоступны." in app.markdown[-1].value
