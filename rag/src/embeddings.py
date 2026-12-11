"""Клиент локальной Giga-Embeddings и индекс предложений."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from dotenv import dotenv_values

from contracts.rag import SentenceMatch
from rag.src.local_model import start_local_model

ROOT = Path(__file__).resolve().parents[2]


class LocalEmbeddings:
    model = "Giga-Embeddings-instruct-480M-0826 Q8_0"
    dimensions = 1024

    def __init__(self, port: int | None = None) -> None:
        if port is None:
            configured_port = os.getenv("RAG_EMBEDDINGS_PORT") or dotenv_values(ROOT / ".env").get("RAG_EMBEDDINGS_PORT")
            port = int(configured_port or "18081")
        self.port = port
        self.url = f"http://127.0.0.1:{port}/v1/embeddings"
        self.opener = build_opener(ProxyHandler({}))

    def embed(self, texts: list[str]) -> list[tuple[float, ...]]:
        body = json.dumps({"model": "giga-480m-q8", "input": texts}).encode()
        request = Request(self.url, body, {"Content-Type": "application/json"})
        try:
            response = self.opener.open(request, timeout=60)
        except URLError as error:
            if isinstance(error, HTTPError) and error.code == 503:
                error.close()
            elif not isinstance(error.reason, ConnectionRefusedError):
                raise
            start_local_model(self.opener, self.port)
            response = self.opener.open(request, timeout=60)
        with response:
            rows = sorted(json.load(response)["data"], key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("Локальная модель вернула неверные индексы эмбеддингов.")
        vectors = []
        for row in rows:
            vector = tuple(float(value) for value in row["embedding"])
            length = math.hypot(*vector)
            if len(vector) != self.dimensions or not math.isfinite(length) or length == 0:
                raise ValueError("Локальная модель вернула некорректный эмбеддинг.")
            vectors.append(tuple(value / length for value in vector))
        return vectors


@dataclass(frozen=True)
class SearchHit:
    match: SentenceMatch
    score: float


class SentenceIndex:
    # Increase when sentence extraction or vector encoding changes.
    version = 1

    def __init__(self, embeddings: LocalEmbeddings, cache_path: Path | None = None) -> None:
        self.embeddings = embeddings
        self.cache_path = cache_path
        self._signature: tuple = ()
        self._entries: list[tuple[SentenceMatch, tuple[float, ...]]] = []
        self._documents: dict = {}

    @staticmethod
    def _fingerprint(path: Path) -> tuple[int, int, int]:
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def update(self, paths: list[Path]) -> None:
        signature = tuple((path, self._fingerprint(path)) for path in paths)
        if signature == self._signature:
            return

        connection = closing(sqlite3.connect(self.cache_path)) if self.cache_path else nullcontext()
        documents = {}
        with connection as cache:
            if cache is not None:
                cache.execute("""
                    CREATE TABLE IF NOT EXISTS documents (
                        path TEXT PRIMARY KEY,
                        fingerprint TEXT NOT NULL,
                        entries TEXT NOT NULL
                    )
                """)
            for path, fingerprint in signature:
                key = path, fingerprint
                if key in self._documents:
                    documents[key] = self._documents[key]
                elif cache is None:
                    documents[key] = self._embed_document(path)
                else:
                    documents[key] = self._load_document(cache, path, fingerprint)

        self._documents = documents
        self._entries = [entry for key in signature for entry in documents[key]]
        self._signature = signature

    def _load_document(self, cache, path, fingerprint):
        stamp = json.dumps((self.version, self.embeddings.model, self.embeddings.dimensions, fingerprint))
        row = cache.execute(
            "SELECT entries FROM documents WHERE path = ? AND fingerprint = ?", (str(path), stamp)
        ).fetchone()
        if row is not None:
            return [
                (SentenceMatch(text=text, source_path=str(path)), tuple(vector))
                for text, vector in json.loads(row[0])
            ]

        entries = self._embed_document(path)
        if self._fingerprint(path) != fingerprint:
            raise OSError(f"Заметка изменилась во время индексации: {path}")
        payload = json.dumps([(match.text, vector) for match, vector in entries], ensure_ascii=False)
        with cache:
            cache.execute(
                """INSERT INTO documents VALUES (?, ?, ?)
                   ON CONFLICT(path) DO UPDATE SET fingerprint = excluded.fingerprint, entries = excluded.entries""",
                (str(path), stamp, payload),
            )
        return entries

    def _embed_document(self, path: Path) -> list[tuple[SentenceMatch, tuple[float, ...]]]:
        text = path.read_text(encoding="utf-8-sig")
        text = re.sub(r"^\s*```[^\n]*\n.*?^\s*```[^\S\n]*$", "", text, flags=re.M | re.S)
        text = re.sub(r"^\s*#+\s+[^\n]*", "", text, flags=re.M)
        matches = []
        for part in re.split(r"(?<=[.!?])\s+|\n+", text):
            sentence = part.strip()
            if 8 <= len(sentence) <= 750 and re.search("[а-яё]{2}", sentence, re.I):
                matches.append(SentenceMatch(text=sentence, source_path=str(path)))

        entries = []
        for start in range(0, len(matches), 8):
            batch = matches[start : start + 8]
            vectors = self.embeddings.embed([match.text for match in batch])
            entries.extend(zip(batch, vectors, strict=True))
        return entries

    def search(self, topic: str) -> list[SearchHit]:
        if not self._entries:
            return []
        query = "Instruct: Retrieve a Russian sentence relevant to the user's topic.\nQuery: " + topic
        vector, = self.embeddings.embed([query])
        hits = [
            SearchHit(match, sum(a * b for a, b in zip(vector, item, strict=True)))
            for match, item in self._entries
        ]
        return sorted(hits, key=lambda hit: hit.score, reverse=True)
