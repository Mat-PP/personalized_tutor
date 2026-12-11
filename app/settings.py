"""Local application settings shared by Streamlit sessions."""

from pathlib import Path
from tempfile import NamedTemporaryFile

PKM_PATHS_FILE = Path(__file__).resolve().with_name(".pkm_paths")
RAG_INDEX_PATH = Path(__file__).resolve().parents[1] / "database" / "rag_index.sqlite"


def load_pkm_paths() -> str:
    try:
        return PKM_PATHS_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def save_pkm_paths(value: str) -> None:
    draft = NamedTemporaryFile(
        dir=PKM_PATHS_FILE.parent,
        prefix=f"{PKM_PATHS_FILE.name}.",
        mode="w",
        encoding="utf-8",
        delete=False,
    )
    draft_path = Path(draft.name)
    try:
        with draft:
            draft.write(value)
        draft_path.replace(PKM_PATHS_FILE)
    finally:
        draft_path.unlink(missing_ok=True)
