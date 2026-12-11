"""Stateful tutor with deterministic tools and model-driven decisions."""
from dataclasses import asdict
from datetime import date, datetime, time, timedelta
import json
import re

from contracts import RagAgent, RagError, Turn
from contracts.planner import PlannerAgent
from database.vocabulary import VocabularyEntry, VocabularyStore, VocabularyStoreError

TUTOR_ROLE = (
    "Ты репетитор по английскому языку и помогаешь ученику практиковать письменный английский. "
    "Общайся с учеником по-русски, а английский используй в заданиях и примерах по необходимости. "
    "Учитывай контекст занятия и давай конкретные объяснения, связанные с запросом ученика. "
)

CAPABILITIES = (
    "Я могу:\n"
    "1. Запустить карточки для изучения слов.\n"
    "2. Дать предложение на русском для перевода на английский.\n"
    "3. Предложить тему для письменного рассуждения на английском."
)
CALENDAR_OFFER = "Запланировать следующее занятие в календаре?"
CALENDAR_WINDOW = "Укажите интервал, в который вам удобно заниматься."
CALENDAR_ERRORS = {
    "calendar_not_linked": "Яндекс Календарь не подключён.",
    "no_free_slot": "На ближайшие семь дней подходящего окна нет.",
    "error": "Не удалось выполнить запрос к календарю.",
}


class Tutor:
    def __init__(self, model, rag: RagAgent, store: VocabularyStore, daily_limit=5,
                 *, planner: PlannerAgent | None = None):
        if daily_limit < 1:
            raise ValueError("daily_limit must be positive")
        self.model, self.rag, self.store = model, rag, store
        self.daily_limit = daily_limit
        self.history = []
        self.mode = ""
        self.exercise = ""
        self.cards = ()
        self.pending = ()
        self.topics = ()
        self.planner = planner
        self.lesson_offer: tuple[datetime, int] | None = None

    def reply(self, message: str, *, daily_limit: int | None = None) -> Turn:
        if daily_limit is None:
            daily_limit = self.daily_limit
        if daily_limit < 1:
            raise ValueError("daily_limit must be positive")
        message = message.strip()
        if not message:
            return Turn("Напишите сообщение.", "chat")
        try:
            turn = self._reply(message, daily_limit)
        except RagError:
            turn = Turn("Не удалось обратиться к RAG. Попробуйте ещё раз.", "rag_error")
        except VocabularyStoreError:
            turn = Turn("Не удалось выполнить операцию со словарём. Попробуйте ещё раз.", "store_error")
        self.history = (self.history + [{"user": message}, {"tutor": turn.text}])[-10:]
        return turn

    def _ask_rag(self, message, field, expected_type):
        try:
            result = json.loads(self.rag.request(message))
        except (ValueError, TypeError, OSError) as error:
            raise RagError("RAG request failed") from error
        if not isinstance(result, dict):
            raise RagError("RAG response must be a JSON object")
        status = result.get("status")
        if status in ("no_pkm", "not_found"):
            return result
        value = result.get(field)
        if status != "ok" or type(value) is not expected_type:
            raise RagError("RAG operation failed or returned an invalid result")
        if field == "topics" and any(not isinstance(topic, str) or not topic.strip() for topic in value):
            raise RagError("RAG returned invalid topics")
        if field == "sentence" and not value.strip():
            raise RagError("RAG returned an empty sentence")
        if field == "added_count" and value < 0:
            raise RagError("RAG returned an invalid count")
        return result

    def _refresh(self):
        return self._ask_rag("Refresh the vocabulary from my PKM.", "added_count", int)

    def _ask_planner(self, message, *, booking=False, minimum=1):
        try:
            data = json.loads(self.planner.request(message))
            status = data.get("status") if isinstance(data, dict) else None
            if status != "ok":
                if status not in ("calendar_not_linked", "no_free_slot"):
                    status = "error"
                return Turn(CALENDAR_ERRORS[status], "planner_error")
            if booking:
                return Turn("Занятие добавлено в Яндекс Календарь.", "schedule_lesson")
            start = datetime.fromisoformat(data["start"])
            end = datetime.fromisoformat(data["end"])
            if start.tzinfo is None or end.tzinfo is None or end - start < timedelta(minutes=minimum):
                raise ValueError("Invalid calendar slot")
        except (KeyError, TypeError, ValueError, OSError, RuntimeError):
            return Turn(CALENDAR_ERRORS["error"], "planner_error")
        duration = min(30, (end - start) // timedelta(minutes=1))
        end = end.astimezone(start.tzinfo)
        self.lesson_offer = start, duration
        return Turn(
            f"Есть окно {start:%d.%m.%Y} с {start:%H:%M} до {end:%H:%M} (UTC{start:%z}). "
            f"Длительность занятия — {duration} мин. Для записи напишите «Добавь на {start:%H:%M}».",
            "find_free_slot",
        )

    def _reply(self, message, daily_limit):
        selection = message.casefold().strip(" .!?")
        if self.planner is not None and self.history and self.history[-1]["tutor"] == CALENDAR_OFFER:
            if selection == "да":
                return Turn(CALENDAR_WINDOW, "ask_calendar_window")
            if selection == "нет":
                return Turn("Хорошо, занятие не записано.", "chat")
        for index, topic in enumerate(self.topics, 1):
            if selection in (topic.casefold(), str(index)):
                return self._exercise(topic)
        if selection in {"да", "да, добавь", "да, добавьте", "добавь"}:
            if self.pending:
                return self._save(self.pending, "accept")
            if selection != "да":
                return Turn("Укажите слова или выражения, которые хотите добавить.", "chat")
        calendar_instructions = (
            "Для календаря верни action=find_free_slot, window_start, window_end (HH:MM), min_duration_minutes. "
            "Если удобный интервал ещё не задан, верни action=ask_calendar_window. "
            "При явном подтверждении предложенного времени верни action=schedule_lesson и start_time (HH:MM), если оно указано. "
            "При завершении занятия верни action=offer_calendar, при отказе от окна — action=cancel_lesson. "
        ) if self.planner is not None else ""
        result = self.model.ask(
            TUTOR_ROLE
            + calendar_instructions
            + "Смотри прежде всего на message. Определи действие: "
            "cards (новые карточки), translation (практика перевода на английский), "
            "reasoning (письменное рассуждение), refresh (обновить базу из заметок), "
            "topic (выбор темы, включая её номер), answer (ответ на упражнение), "
            "accept или reject (согласие или отказ от предложенных слов), "
            "add (явная просьба сохранить слова из чата), "
            "capabilities (вопрос о возможностях тьютора), chat (остальное). "
            "Верни action, topic (точное название из списка), reply (краткий ответ для chat), "
            "entries (массив объектов для add, например [{\"russian\":\"кошка\",\"english\":\"cat\"}]). "
            "Вопросы «Что ты умеешь?», «Какие упражнения есть?» и «What can you do?» — capabilities, "
            "даже во время упражнения или если в вопросе упоминается вид практики. "
            "Если exercise непустое и пользователь прислал ответ на задание, выбери answer. "
            "Начинай новый режим только по явной просьбе. "
            "Например «дай тему для письменного рассуждения» — reasoning, «хочу поизучать слова» — cards, "
            "«обнови базу слов из моих заметок» — refresh, «дай задание на перевод» — translation. "
            + ("Верни одно действие в JSON; включи поля, нужные для выбранного действия."
               if self.planner is not None else "Минимальный формат: {\"action\":\"reasoning\"}."),
            {"message": message, "mode": self.mode, "exercise": self.exercise,
             "topics": self.topics, "pending": [asdict(entry) for entry in self.pending],
             **({"offered_lesson_start": self.lesson_offer[0].isoformat() if self.lesson_offer else None}
                if self.planner is not None else {}),
             "history": self.history}, required="action",
        )
        action = result.get("action")
        if action == "capabilities":
            calendar_capability = "\n4. Помочь запланировать занятие в календаре."
            return Turn(CAPABILITIES + (calendar_capability if self.planner is not None else ""), "chat")
        if self.planner is not None:
            if action == "offer_calendar":
                self.lesson_offer = None
                return Turn(CALENDAR_OFFER, action)
            if action == "ask_calendar_window":
                self.lesson_offer = None
                return Turn(CALENDAR_WINDOW, action)
            if action == "cancel_lesson":
                self.lesson_offer = None
                return Turn("Хорошо, занятие не записано.", "chat")
            if action == "schedule_lesson":
                if self.lesson_offer is None:
                    return Turn("Сначала попросите найти окно для занятия.", "chat")
                start, duration = self.lesson_offer
                stated_times = re.findall(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", message)
                if (result.get("start_time") not in (None, start.strftime("%H:%M"))
                        or any((int(hour), int(minute)) != (start.hour, start.minute)
                               for hour, minute in stated_times)):
                    return Turn(f"Для записи на предложенное время напишите «Добавь на {start:%H:%M}».", "chat")
                self.lesson_offer = None
                return self._ask_planner(
                    f"Schedule an English lesson at {start.isoformat()} for {duration} minutes.", booking=True,
                )
            if action == "find_free_slot":
                self.lesson_offer = None
                try:
                    start = time.fromisoformat(result["window_start"])
                    end = time.fromisoformat(result["window_end"])
                    minutes = result.get("min_duration_minutes")
                    if minutes is None:
                        minutes = 30
                    if (type(minutes) is not int or minutes < 1 or start.tzinfo is not None
                            or end.tzinfo is not None or start >= end):
                        raise ValueError("Invalid search window")
                except (KeyError, ValueError, TypeError):
                    return Turn(CALENDAR_WINDOW, "chat")
                return self._ask_planner(
                    f"Find a free slot between {start:%H:%M} and {end:%H:%M} "
                    f"for at least {minutes} minutes.", minimum=minutes,
                )
        if action in {"translation", "reasoning"}:
            result = self._ask_rag("List up to 5 topics from my PKM.", "topics", list)
            topics = tuple(dict.fromkeys(result.get("topics", [])[:5]))
            self.mode, self.exercise, self.topics, self.pending = action, "", topics, ()
            text = "\n".join(f"{i}. {topic}" for i, topic in enumerate(topics, 1))
            if result["status"] == "no_pkm":
                return Turn("Папки с заметками недоступны.", action)
            return Turn(f"Выберите тему.\n\n{text}" if topics else "В заметках нет доступных тем.", action)
        if action == "topic" and self.topics:
            return self._exercise(result.get("topic"))
        if action == "refresh":
            result = self._refresh()
            if result["status"] == "no_pkm":
                return Turn("Папки с заметками недоступны.", action)
            added = result.get("added_count", 0)
            if not added:
                return Turn("В заметках не найдено новых слов для словаря.", action)
            return Turn(f"Добавлено из заметок: {added}.", action, added=added)
        if action == "cards":
            today = date.today()
            cards = self.store.take_due(today=today, limit=daily_limit, cap_per_day=True)
            card_message = "На сегодня нет доступных карточек."
            if not cards and not self.store.has_entries():
                result = self._refresh()
                if result["status"] == "no_pkm":
                    card_message = "Словарь пуст, а папки с заметками недоступны."
                elif not result.get("added_count"):
                    card_message = "Словарь пуст. В заметках не найдено слов для добавления."
                else:
                    cards = self.store.take_due(today=today, limit=daily_limit, cap_per_day=True)
            self.mode, self.topics, self.pending = action, (), ()
            self.cards = cards
            self.exercise = "\n".join(f"{i}. {card.english}" for i, card in enumerate(cards, 1))
            return Turn("Переведите на русский.\n\n" + self.exercise if cards else card_message, action)
        if action == "answer" and self.exercise:
            return self._grade(message)
        if action == "reject" and self.pending:
            self.pending = ()
            return Turn("Хорошо, пропустим.", action)
        if action in {"accept", "add"}:
            entries = self.pending if action == "accept" else self._entries(result)
            if entries:
                return self._save(entries, action)
            return Turn("Укажите слова или выражения, которые хотите добавить.", "chat")
        return Turn(result.get("reply") or "Могу предложить карточки, перевод или рассуждение.", "chat")

    def _save(self, entries, action):
        added = self.store.add_entries(entries)
        self.pending = ()
        return Turn(f"Добавлено в словарь: {added}.", action, added=added)

    def _exercise(self, topic):
        if topic not in self.topics:
            return Turn("Выберите тему из списка.", "topic")
        if self.mode == "translation":
            result = self._ask_rag(
                f"Find a Russian sentence in my PKM for this topic: {topic}", "sentence", str,
            )
            if result["status"] == "no_pkm":
                return Turn("Папки с заметками недоступны.", "topic")
            if result["status"] == "not_found":
                return Turn("По этой теме нет предложения. Выберите другую тему.", "topic")
            exercise = result["sentence"]
            text = f"Переведите на английский.\n\n{exercise}"
            if isinstance(result.get("source_path"), str):
                text += f"\n\nИсточник: `{result['source_path']}`"
        else:
            exercise = self.model.ask(
                TUTOR_ROLE
                + "Сформулируй открытый вопрос на английском для короткого письменного рассуждения. "
                "Верни поле question.", {"topic": topic}, required="question",
            )["question"]
            text = f"{exercise}\n\nНапишите абзац на английском. Незнакомые слова можно написать по-русски."
        self.topics, self.exercise = (), exercise
        return Turn(text, "topic")

    def _grade(self, message):
        result = self.model.ask(
            TUTOR_ROLE
            + "Проверь ответ ученика по заданию. Для перевода оцени точность смысла. "
            "Для рассуждения оцени грамматику, лексику, ясность и связность. Для карточек "
            "проверь каждую карточку согласно русскому переводу. Верни feedback по-русски "
            "с исправленным вариантом, кратким правилом и упражнением при грамматической ошибке. "
            "Верни mistakes как список объектов kind (grammar или lexical), fragment (дословный "
            "фрагмент ответа или исходника при пропуске) и correction. Не отмечай стилистические "
            "предпочтения как ошибки. Верни entries (russian и english) для подтверждённых "
            "лексических пробелов, иначе пустой список. Русские слова внутри английского ответа "
            "считай лексическими пробелами и предложи английские эквиваленты. Пропуск значимого "
            "слова исходника отмечай как lexical, укажи пропущенное русское слово в fragment. "
            "Пример формата: {\"feedback\":\"Вместо кошка напиши cat.\","
            "\"mistakes\":[{\"kind\":\"lexical\",\"fragment\":\"кошка\",\"correction\":\"cat\"}],"
            "\"entries\":[{\"russian\":\"кошка\",\"english\":\"cat\"}]}.",
            {"mode": self.mode, "exercise": self.exercise, "answer": message,
             "cards": [asdict(card) for card in self.cards] if self.mode == "cards" else []}, required="feedback",
        )
        feedback = result["feedback"]
        self.pending = self._entries(result)
        if self.pending:
            pairs = ", ".join(f"{entry.russian} → {entry.english}" for entry in self.pending)
            feedback += f"\n\nДобавить в словарь? {pairs}"
        mistakes = result.get("mistakes")
        if not isinstance(mistakes, list):
            mistakes = []
        return Turn(feedback, "answer", tuple(
            mistake for mistake in mistakes if isinstance(mistake, dict)
            and mistake.get("kind") in ("grammar", "lexical")
            and isinstance(mistake.get("fragment"), str)
        ))

    @staticmethod
    def _entries(result):
        entries = []
        items = result.get("entries")
        if isinstance(items, dict):
            items = [items] if {"russian", "english"} <= items.keys() else [
                {"russian": key, "english": value} for key, value in items.items()
            ]
        for pair in items if isinstance(items, list) else ():
            if not isinstance(pair, dict):
                continue
            russian, english = pair.get("russian"), pair.get("english")
            if isinstance(russian, str) and isinstance(english, str) and russian.strip() and english.strip():
                entries.append(VocabularyEntry(russian.strip(), english.strip()))
        return tuple(entries)
