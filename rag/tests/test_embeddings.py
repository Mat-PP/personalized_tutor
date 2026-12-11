import io
import json
import hashlib
from urllib.error import URLError

import pytest

from rag.src.embeddings import LocalEmbeddings, SentenceIndex
from rag.src import local_model


@pytest.mark.parametrize("invalid", [[], [0.0] * 1024, [float("nan")] * 1024])
def test_reject_invalid_embedding(monkeypatch, invalid):
    client = LocalEmbeddings()
    response = {"data": [{"index": 0, "embedding": invalid}]}
    monkeypatch.setattr(
        client.opener, "open", lambda request, timeout: io.BytesIO(json.dumps(response).encode())
    )

    with pytest.raises(ValueError, match="некорректный эмбеддинг"):
        client.embed(["заметка"])


def test_return_vectors_in_input_order(monkeypatch):
    client = LocalEmbeddings(port=18082)
    first = [3.0, 0.0] + [0.0] * 1022
    second = [0.0, 4.0] + [0.0] * 1022

    def open_response(request, timeout):
        assert request.full_url == "http://127.0.0.1:18082/v1/embeddings"
        assert json.loads(request.data)["input"] == ["первый", "второй"]
        response = {"data": [{"index": 1, "embedding": second}, {"index": 0, "embedding": first}]}
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(client.opener, "open", open_response)
    vectors = client.embed(["первый", "второй"])

    assert [vector[:2] for vector in vectors] == [(1.0, 0.0), (0.0, 1.0)]


def test_embedding_request_starts_local_model_if_needed(monkeypatch):
    client = LocalEmbeddings(port=18082)
    started = []
    result = {"data": [{"index": 0, "embedding": [1.0] * 1024}]}

    def open_response(request, timeout):
        if not started:
            raise URLError(ConnectionRefusedError())
        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(client.opener, "open", open_response)
    monkeypatch.setattr("rag.src.embeddings.start_local_model", lambda opener, port: started.append(port))
    assert len(client.embed(["заметка"])) == 1
    assert started == [18082]


def test_download_rejects_invalid_file_and_reuses_valid_file(tmp_path, monkeypatch):
    path = tmp_path / "model.gguf"
    model = b"test GGUF"
    responses = iter([model[:3], model])
    monkeypatch.setattr(local_model, "MODEL_SHA256", hashlib.sha256(model).hexdigest())
    monkeypatch.setattr(local_model, "urlopen", lambda url, timeout: io.BytesIO(next(responses)))

    with pytest.raises(ValueError, match="Контрольная сумма"):
        local_model.download_weights(path)
    assert list(tmp_path.iterdir()) == []

    local_model.download_weights(path)
    local_model.download_weights(path)
    assert path.read_bytes() == model


def test_persistent_index_updates_only_changed_notes(tmp_path, monkeypatch):
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("Я поливаю фикус.", encoding="utf-8")
    second.write_text("Я играю на гитаре.", encoding="utf-8")
    calls = []

    def embed(texts):
        calls.extend(texts)
        return [(1.0,)] * len(texts)

    embeddings = LocalEmbeddings()
    monkeypatch.setattr(embeddings, "embed", embed)
    cache_path = tmp_path / "rag_index.sqlite"
    SentenceIndex(embeddings, cache_path).update([first, second])
    assert calls == ["Я поливаю фикус.", "Я играю на гитаре."]

    calls.clear()
    second.write_text("Я играю на пианино.", encoding="utf-8")
    reloaded = SentenceIndex(embeddings, cache_path)
    reloaded.update([first, second])
    assert calls == ["Я играю на пианино."]

    first.unlink()
    reloaded.update([second])
    assert [hit.match.text for hit in reloaded.search("музыка")] == ["Я играю на пианино."]
