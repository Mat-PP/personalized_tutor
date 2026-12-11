# Модуль «Планировщик» (`planner/`)

Независимый программный агент интеграции с **Яндекс Календарём** (протокол CalDAV) и **GigaChat-2** для системы `personalized_tutor` (`docs/general_specification.md` § 2, § 5, § 10, § 10.1).

## Контракт взаимодействия (`contracts/planner.py`)

Публичный интерфейс — `PlannerAgent.request(message: str) -> str`:
- **Вход:** строка с командой на английском языке.
- **Выход:** JSON-строка со статусом операции.

| Сценарий | Пример запроса от Тьютора | Пример ответа Планировщика |
| :--- | :--- | :--- |
| Поиск ближайшего окна (на 7 дней вперёд с завтрашнего дня) | `Find the earliest free slot between 09:00 and 21:00 local time, at least 10 minutes long.` | `{"status":"ok","start":"2027-03-16T11:35:00+03:00","end":"2027-03-16T13:00:00+03:00"}` |
| Добавление записи о занятии | `Schedule an English lesson at 2027-03-16T11:35:00+03:00.` | `{"status":"ok"}` (создаёт событие `«Занятие по английскому с ИИ-тьютором»`) |
| Календарь не привязан | — | `{"status":"calendar_not_linked","error":"..."}` |
| Нет свободных слотов | — | `{"status":"no_free_slot","error":"..."}` |
| Прочая ошибка | — | `{"status":"error","error":"..."}` |

## Настройка доступа к Яндекс Календарю (`.env`)

Для подключения используется протокол **CalDAV** (`https://caldav.yandex.ru`) и **пароль приложения** (обычный пароль от почты Яндекса не подходит).

1. Перейдите в настройки аккаунта [Яндекс ID](https://id.yandex.ru).
2. Включите **двухфакторную аутентификацию (2FA)** — без неё раздел паролей приложений недоступен.
3. Откройте **Безопасность** → **Пароли приложений** → выберите тип **Календарь** (CalDAV) и сгенерируйте пароль.
4. В корне репозитория создайте файл `.env` (он добавлен в `.gitignore`):

```env
GIGACHAT_AUTH_KEY=ваш_base64_ключ_gigachat
YANDEX_CALDAV_URL=https://caldav.yandex.ru
YANDEX_USER=ваш_логин@yandex.ru
YANDEX_APP_PASSWORD=скопированный_пароль_приложения
```

## Формулы метрик (`§ 10.1`)

- **Доля запросов с найденным ближайшим окном:** $\text{nearest\_slot\_rate} = \frac{N_{\text{slot\_ok}}}{N_{\text{slot}}}$
- **Доля запросов с добавлением занятия на согласованное время:** $\text{booking\_success\_rate} = \frac{N_{\text{book\_ok}}}{N_{\text{book}}}$
- **Доля корректно переданных ошибок календаря:** $\text{error\_reporting\_rate} = \frac{N_{\text{err\_ok}}}{N_{\text{err}}}$
- **Среднее время ответа:** $\text{avg\_response\_time\_sec} = \frac{1}{N}\sum_{i=1}^{N} t_i$
- **Потребление токенов:** $\text{total\_tokens} = \sum_{i=1}^{N} \text{tokens}_i$

## Команды запуска

```bash
# 1. Генерация бенчмарка из 100 сценариев
PYTHONPATH=. python planner/datasets/build_dataset.py

# 2. Запуск всех 106 автотестов (pytest)
PYTHONPATH=. pytest planner/tests/

# 3. Оценка метрик на 100 кейсах (сохраняет CSV в planner/evaluation/results/)
PYTHONPATH=. python planner/evaluation/evaluate_planner.py

# 4. Оценка метрик с обращением к реальному API GigaChat-2
PYTHONPATH=. python planner/evaluation/evaluate_planner.py --live --limit 15

# 5. Интеграционный прогон с реальными GigaChat-2 и Яндекс Календарём
PYTHONPATH=. python -m planner.evaluation.evaluate_live_planner
```

Для интеграционного прогона нужны пакеты `caldav`, `icalendar`, `python-dotenv` и `requests`, а также доступ к обоим API. Скрипт создаёт временный календарь Яндекса, добавляет тестовые занятые интервалы и выполняет 90 запросов. По 30 запросов проверяют ближайшее окно, запись занятия и возврат `no_free_slot`. Запись подтверждается повторным чтением событий через CalDAV. После прогона скрипт удаляет временный календарь.

В `planner/evaluation/results/` сохраняются сводка метрик `planner_live_caldav_metrics_*.csv` и построчные результаты `planner_live_caldav_cases_*.csv`. Среднее время ответа учитывает вызов планировщика, а полное время прогона также включает подготовку, контрольное чтение и очистку. При сбое до завершения прогона сводка указывает этап остановки. Код возврата равен нулю, если все сценарии прошли и календарь удалён.
