"""Provision the local embedding model when the application first needs it."""

import atexit
import hashlib
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

MODEL_DIR = Path(__file__).resolve().parents[2] / ".local-model"
MODEL_NAME = "giga-embeddings-0826-480m-q8_0.gguf"
MODEL_URL = (
    "https://huggingface.co/ai-babai/giga-embeddings-0826-480m-gguf/resolve/"
    "34da7d5d7e8dd454e7f40bc5dca98b00a5086c3d/" + MODEL_NAME
)
MODEL_SHA256 = "aefcdd69f5b5e6f27188d27fe471eba90df2168ec7653ddde8b2d16de35f69ae"
START_LOCK = Lock()


def download_weights(path: Path) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    draft = NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
    draft_path = Path(draft.name)
    try:
        with draft, urlopen(MODEL_URL, timeout=60) as response:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                draft.write(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise ValueError("Контрольная сумма скачанной модели эмбеддингов не совпала.")
        draft_path.replace(path)
    finally:
        draft_path.unlink(missing_ok=True)


def _server_ready(opener, port: int) -> bool:
    try:
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            return response.status == 200
    except HTTPError as error:
        if error.code != 503:
            raise
        error.close()
        return False
    except (URLError, TimeoutError):
        return False


def _stop_process(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def start_local_model(opener, port: int) -> None:
    with START_LOCK:
        if _server_ready(opener, port):
            return
        weights = MODEL_DIR / MODEL_NAME
        download_weights(weights)
        packaged = MODEL_DIR / "llama-b13146" / "llama-server"
        executable = str(packaged) if packaged.is_file() else shutil.which("llama-server")
        if executable is None:
            raise RuntimeError("Установите llama-server для локального поиска по заметкам.")
        process = subprocess.Popen([
            executable, "-m", str(weights), "--alias", "giga-480m-q8", "--embedding",
            "--pooling", "mean", "--host", "127.0.0.1", "--port", str(port),
            "-t", "2", "-ngl", "0", "-c", "512", "-b", "512", "-ub", "512", "-np", "1",
        ], stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if _server_ready(opener, port):
                    atexit.register(_stop_process, process)
                    return
                if process.poll() is not None:
                    break
                time.sleep(0.2)
            raise RuntimeError("Не удалось запустить локальный сервер эмбеддингов.")
        except BaseException:
            _stop_process(process)
            raise
