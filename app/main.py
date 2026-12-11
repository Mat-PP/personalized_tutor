"""Streamlit application and component setup."""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st

from app.settings import RAG_INDEX_PATH, load_pkm_paths, save_pkm_paths
from contracts import TutorAgent
from database.sqlite_vocabulary import SQLiteVocabularyStore
from planner.src.agent import PlannerAgent
from rag.src.agent import RAGAgent
from tutor.src.agent import Tutor
from tutor.src.gigachat import GigaChat

logger = logging.getLogger(__name__)


def save_pkm_setting() -> None:
    try:
        save_pkm_paths(st.session_state.pkm_paths)
    except OSError:
        logger.exception("Не удалось сохранить пути к ПКМ")
        st.session_state.pkm_paths_error = "Не удалось сохранить пути к папкам заметок."
    else:
        st.session_state.pkm_paths_error = ""


st.title("Тьютор письменного английского")
state = st.session_state
if "chats" not in state:
    state.chats = {}
    state.next_chat = 1
if "store" not in state:
    state.store = SQLiteVocabularyStore(ROOT / "database" / "vocabulary.sqlite")
limit = st.sidebar.number_input("Карточек в день", min_value=1, max_value=30, value=5)
if "pkm_paths" not in state:
    try:
        state.pkm_paths = load_pkm_paths()
    except (OSError, UnicodeError):
        logger.exception("Не удалось загрузить пути к ПКМ")
        state.pkm_paths = ""
        state.pkm_paths_error = "Не удалось загрузить сохранённые пути к папкам заметок."
directories = st.sidebar.text_area(
    "Абсолютные пути к папкам заметок, по одному на строку",
    key="pkm_paths",
    on_change=save_pkm_setting,
    help=(
        "Для пополнения словаря фрагменты заметок отправляются в GigaChat. "
        "Это также происходит при первом запросе карточек, если словарь пуст."
    ),
)
if settings_error := state.get("pkm_paths_error"):
    st.sidebar.error(settings_error)
entered_paths = [line.strip() for line in directories.splitlines() if line.strip()]
valid_paths = []
for directory in entered_paths:
    try:
        path = Path(directory).expanduser()
        if path.is_absolute() and path.is_dir():
            valid_paths.append(path.resolve())
    except (OSError, RuntimeError, ValueError):
        continue
if len(valid_paths) != len(entered_paths):
    st.sidebar.error("RAG использует только доступные папки с абсолютными путями.")
if "rag" not in state:
    state.rag = RAGAgent(state.store, directories=valid_paths, index_path=RAG_INDEX_PATH)
elif state.rag.directories != tuple(valid_paths):
    state.rag.directories = valid_paths
    for tutor, _ in state.chats.values():
        tutor.topics = ()
if "planner" not in state:
    state.planner = PlannerAgent(repo_root=ROOT)
if st.sidebar.button("Новый чат") or not state.chats:
    state.chats[state.next_chat] = (
        Tutor(GigaChat(), state.rag, state.store, limit, planner=state.planner), [],
    )
    state.chat = state.next_chat
    state.next_chat += 1
chat_id = st.sidebar.selectbox("Чат", list(state.chats), format_func=lambda i: f"Чат {i}", key="chat")
if st.sidebar.button("Удалить чат"):
    del state.chats[chat_id]
    del state["chat"]
    st.rerun()
agent: TutorAgent
agent, messages = state.chats[chat_id]
for role, text in messages:
    st.chat_message(role).markdown(text)
if message := st.chat_input("Карточки, перевод, рассуждение или календарь?"):
    st.chat_message("user").markdown(message)
    try:
        with st.spinner("Тьютор отвечает…"):
            answer = agent.reply(message, daily_limit=limit).text
    except (OSError, ValueError, RuntimeError, KeyError, IndexError):
        logger.exception("Ошибка при обработке запроса к тьютору")
        st.error("Не удалось обработать запрос к тьютору. Проверьте настройки и повторите попытку.")
    else:
        messages.extend([("user", message), ("assistant", answer)])
        st.chat_message("assistant").markdown(answer)
