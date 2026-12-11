from datetime import date
import json
import pytest

from contracts.rag import RagError, SentenceMatch
from database import SQLiteVocabularyStore

from rag.src.agent import RAGAgent
from rag.src.embeddings import SearchHit


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def chat(self, messages, temperature=0.2):
        return self.responses.pop(0)


class FakeEmbeddings:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return [
            (1.0, 0.0) if "указател" in text or "разработка ПО" in text else (0.0, 1.0)
            for text in texts
        ]


def test_list_topics_and_find_sentence(tmp_path):
    notes = tmp_path / "pkm"
    notes.mkdir()
    (notes / "coding.md").write_text(
        "# Программирование\n\nЯ изучаю язык C, и работа с указателями требует внимания.\n",
        encoding="utf-8",
    )
    (notes / "neuro.md").write_text(
        "# Нейробиология\n\nСон помогает мозгу закреплять новые знания.\n",
        encoding="utf-8",
    )

    store = SQLiteVocabularyStore(tmp_path / "vocab.sqlite")
    embeddings = FakeEmbeddings()
    agent = RAGAgent(store=store, llm_client=FakeLLM([]), directories=[notes], embeddings=embeddings)

    topics = agent.list_topics(limit=5)
    assert set(topics) == {"Программирование", "Нейробиология"}

    match = agent.find_sentence("разработка ПО")
    assert isinstance(match, SentenceMatch)
    assert "указателями" in match.text
    assert match.source_path.endswith("coding.md")
    assert agent.find_sentence("разработка ПО") == match
    texts = [text for batch in embeddings.calls for text in batch]
    assert len(texts) == 4  # Два предложения индексируются один раз, затем идут два запроса.
    assert sum("Query:" in text for text in texts) == 2
    (notes / "coding.md").unlink()
    assert agent.find_sentence("разработка ПО") is None

    with pytest.raises(ValueError):
        agent.list_topics(limit=0)
    with pytest.raises(ValueError):
        agent.find_sentence("   ")


def test_random_selection_uses_all_topics_and_relevant_sentences(tmp_path, monkeypatch):
    (tmp_path / "notes.md").write_text("# Алгоритмы\n# Базы данных\n# Тесты\n# Тесты\n", encoding="utf-8")
    agent = RAGAgent(SQLiteVocabularyStore(tmp_path / "vocab.sqlite"), directories=[tmp_path])
    monkeypatch.setattr("rag.src.agent.random.sample", lambda topics, count: topics[-count:])
    assert agent.list_topics(limit=2) == ("Базы данных", "Тесты")

    hits = [
        SearchHit(SentenceMatch(text=f"Предложение {i}", source_path="notes.md"), 0.9 - 0.1 * i)
        for i in range(9)
    ]
    monkeypatch.setattr(agent, "search_sentences", lambda topic: hits)
    monkeypatch.setattr("rag.src.agent.random.choice", lambda candidates: candidates[-1])
    assert agent.find_sentence("Алгоритмы") == hits[6].match


def test_refresh_vocabulary_scans_all_files_and_skips_duplicates(tmp_path):
    notes = tmp_path / "pkm"
    notes.mkdir()
    (notes / "note1.md").write_text("Пишу код и делаю отладку.", encoding="utf-8")
    (notes / "note2.md").write_text("Изучаю указатели в памяти.", encoding="utf-8")

    llm = FakeLLM([
        json.dumps([{"russian": "отладка", "english": "debugging"}]),
        json.dumps([{"russian": "указатели", "english": "pointers"}]),
        json.dumps([{"russian": "отладка", "english": "debugging"}]),
        json.dumps([{"russian": "указатели", "english": "pointers"}]),
    ])
    store = SQLiteVocabularyStore(tmp_path / "vocab.sqlite")
    agent = RAGAgent(store=store, llm_client=llm, directories=[notes])

    first = agent.refresh_vocabulary()
    assert first.added_count == 2

    second = agent.refresh_vocabulary()
    assert second.added_count == 0

    due = store.take_due(today=date.today(), limit=5)
    assert len(due) == 2


def test_refresh_vocabulary_wraps_errors_in_rag_error(tmp_path):
    notes = tmp_path / "pkm"
    notes.mkdir()
    (notes / "note1.md").write_text("Тестовая заметка.", encoding="utf-8")

    class BrokenLLM:
        def chat(self, messages, temperature=0.2):
            raise RuntimeError("network down")

    store = SQLiteVocabularyStore(tmp_path / "vocab.sqlite")
    agent = RAGAgent(store=store, llm_client=BrokenLLM(), directories=[notes])

    with pytest.raises(RagError):
        agent.refresh_vocabulary()



def test_search_retries_weak_full_command(tmp_path):
    class RetryEmbeddings:
        def embed(self, texts):
            return [
                (0.0, 1.0) if "Найди предложение" in text else (1.0, 0.0)
                for text in texts
            ]

    note = tmp_path / "note.md"
    note.write_text("Указатели хранят адреса объектов в памяти.", encoding="utf-8")
    agent = RAGAgent(
        store=SQLiteVocabularyStore(tmp_path / "vocab.sqlite"),
        llm_client=FakeLLM([]),
        directories=[tmp_path],
        embeddings=RetryEmbeddings(),
    )

    match = agent.find_sentence("Найди предложение про разработку ПО")
    assert match is not None
    assert match.source_path == str(note)
