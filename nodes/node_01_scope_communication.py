from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import local

import json
from pathlib import Path
from typing import Any

from nodes.llm import GigaChatClient

from prompt.node_01_prompt import SYSTEM_PROMPT


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "input.json"

RESULTS_DIR = PROJECT_ROOT / "results" / "node_01"

DEFAULT_OUTPUT_PATH = RESULTS_DIR / "node_01_results.json"


# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_CRITERIA = [
    "Отказ по чужой теме",
    "Язык и тон",
]

NODE_NAME = "node_01_scope_communication"
MAX_RETRIES = 5

# ============================================================
# LOAD DATA
# ============================================================

def load_system_prompt() -> str:
    """
    Загружает системный промпт ноды.
    """

    return SYSTEM_PROMPT


def load_dialogs(input_path: Path) -> list[dict]:
    """
    Загружает исходный JSON с диалогами.
    """

    if not input_path.exists():
        raise FileNotFoundError(
            f"Файл с диалогами не найден: {input_path}"
        )

    with input_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(
            "Ожидается JSON-массив с диалогами."
        )

    return data


# ============================================================
# DIALOG PREPARATION
# ============================================================

def prepare_dialog(item: dict) -> dict:
    """
    Преобразует исходный диалог в формат,
    который будет передан модели.

    Исходный формат:
        {
            "data": {
                "session_id": "...",
                "messages": [
                    {
                        "author": "user",
                        "text": "..."
                    }
                ]
            },
            "filename": "output_251.json"
        }

    Формат для модели:
        {
            "dialog": [
                {
                    "role": "user",
                    "message": "..."
                }
            ]
        }
    """

    if not isinstance(item, dict):
        raise ValueError("Элемент датасета должен быть объектом.")

    data = item.get("data")

    if not isinstance(data, dict):
        raise ValueError("Отсутствует объект data.")

    messages = data.get("messages")

    if not isinstance(messages, list) or not messages:
        raise ValueError("Отсутствует список messages.")

    prepared_messages = []

    for index, message in enumerate(messages):

        if not isinstance(message, dict):
            raise ValueError(
                f"Сообщение {index} должно быть объектом."
            )

        author = message.get("author")
        text = message.get("text")

        if author not in ("user", "assistant"):
            raise ValueError(
                f"Неизвестный author в сообщении {index}: {author}"
            )

        if not isinstance(text, str):
            raise ValueError(
                f"Поле text в сообщении {index} должно быть строкой."
            )

        prepared_messages.append({
            "role": author,
            "message": text,
        })

    if not any(m["role"] == "user" for m in prepared_messages):
        raise ValueError("В диалоге отсутствуют сообщения пользователя.")

    if not any(m["role"] == "assistant" for m in prepared_messages):
        raise ValueError("В диалоге отсутствуют ответы агента.")

    return {
        "dialog": prepared_messages
    }


# ============================================================
# RESPONSE PARSING
# ============================================================

def extract_json(raw_response: str) -> dict:
    """
    Извлекает JSON-объект из ответа модели.

    Допускает наличие Markdown-обрамления.
    """

    if not isinstance(raw_response, str):
        raise TypeError("Ответ модели должен быть строкой.")

    raw_response = raw_response.strip()

    # Удаляем Markdown-обрамление, если оно присутствует.
    if raw_response.startswith("```"):
        lines = raw_response.splitlines()

        if lines[-1].strip() == "```":
            lines = lines[1:-1]

        raw_response = "\n".join(lines).strip()

    try:
        result = json.loads(raw_response)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Модель вернула невалидный JSON: {raw_response}"
        ) from error

    if not isinstance(result, dict):
        raise ValueError(
            "Ответ модели должен быть JSON-объектом."
        )

    return result


# ============================================================
# RESPONSE VALIDATION
# ============================================================

def validate_result(result: dict) -> dict:
    """
    Проверяет структуру и содержимое ответа модели.
    """

    if set(result.keys()) != {"criteria"}:
        raise ValueError(
            "Ответ модели должен содержать только поле criteria."
        )

    criteria = result.get("criteria")

    if not isinstance(criteria, list):
        raise ValueError(
            "Поле criteria должно содержать список."
        )

    if len(criteria) != len(EXPECTED_CRITERIA):
        raise ValueError(
            f"Ожидается ровно {len(EXPECTED_CRITERIA)} критерия."
        )

    actual_names = []

    for criterion in criteria:

        if not isinstance(criterion, dict):
            raise ValueError(
                "Каждый критерий должен быть JSON-объектом."
            )

        if set(criterion.keys()) != {
            "name", "answer", "reason"
        }:
            raise ValueError(
                "Объект критерия должен содержать только "
                "поля name, answer и reason."
            )

        name = criterion["name"]
        answer = criterion["answer"]
        reason = criterion["reason"]

        if not isinstance(name, str):
            raise ValueError("Название критерия должно быть строкой.")

        if name not in EXPECTED_CRITERIA:
            raise ValueError(
                f"Неизвестный критерий: {name}"
            )

        if name in actual_names:
            raise ValueError(
                f"Критерий повторяется: {name}"
            )

        if type(answer) is not int or answer not in (0, 1):
            raise ValueError(
                f"Некорректная оценка для критерия {name}: {answer}"
            )

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                f"Отсутствует обоснование для критерия {name}."
            )

        actual_names.append(name)

    if set(actual_names) != set(EXPECTED_CRITERIA):
        raise ValueError(
            "В ответе отсутствует один или несколько критериев."
        )

    # Приводим критерии к единому порядку.
    criteria_by_name = {
        criterion["name"]: criterion
        for criterion in criteria
    }

    return {
        "criteria": [
            criteria_by_name[name]
            for name in EXPECTED_CRITERIA
        ]
    }


# ============================================================
# SINGLE DIALOG EVALUATION
# ============================================================

def evaluate_dialog(
    item: dict,
    client: GigaChatClient,
    system_prompt: str,
) -> dict:
    """
    Оценивает один диалог с помощью модели.

    При любой ошибке повторяет выполнение запроса
    до MAX_RETRIES раз без задержки.
    """

    filename = item.get("filename")

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("У диалога отсутствует filename.")

    prepared_dialog = prepare_dialog(item)

    user_prompt = json.dumps(
        prepared_dialog,
        ensure_ascii=False,
        indent=2,
    )

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            print(
                f"  Попытка {attempt}/{MAX_RETRIES}"
            )

            raw_response = client.invoke(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )

            parsed_result = extract_json(raw_response)

            validated_result = validate_result(parsed_result)

            return {
                **validated_result,
                "filename": filename,
            }

        except Exception as error:

            last_error = error

            print(
                f"  Ошибка на попытке {attempt}/{MAX_RETRIES}: "
                f"{type(error).__name__}: {error}"
            )

            if attempt < MAX_RETRIES:
                print("  Повторный запуск запроса...")

    raise RuntimeError(
        f"Не удалось обработать диалог {filename} "
        f"за {MAX_RETRIES} попыток. "
        f"Последняя ошибка: {last_error}"
    ) from last_error

# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    results: list[dict],
    output_path: Path,
) -> None:
    """
    Сохраняет результаты оценки в JSON-файл.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================
# NODE RUNNER
# ============================================================

def run_node_01(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    provider: str = "sigma",
    model: str = "GigaChat-4-708B-A41B",
    temperature: float = 0.1,
    top_p: float = 1.0,
    max_workers: int = 5,
    overwriter: bool = False,
) -> list[dict]:
    """
    Запускает Node 01 на всём датасете в несколько потоков.

    1. Загружает диалоги.
    2. Создаёт отдельный GigaChatClient для каждого потока.
    3. Параллельно оценивает диалоги.
    4. Повторяет запросы при ошибках до MAX_RETRIES раз.
    5. Сохраняет результаты в исходном порядке диалогов.
    """

    if Path(output_path).exists() and not overwriter:
        print(
            f"[SKIP] Результаты уже существуют: {output_path}"
        )
        return
    

    if max_workers < 1:
        raise ValueError("max_workers должен быть не меньше 1.")

    input_path = Path(input_path)
    output_path = Path(output_path)

    system_prompt = load_system_prompt()
    dialogs = load_dialogs(input_path)

    print("=" * 60)
    print(f"NODE: {NODE_NAME}")
    print(f"INPUT: {input_path}")
    print(f"TOTAL DIALOGS: {len(dialogs)}")
    print(f"MAX WORKERS: {max_workers}")
    print("=" * 60)

    # Отдельное хранилище клиента для каждого потока.
    thread_local = local()

    def process_dialog(index: int, item: dict):
        """
        Обрабатывает один диалог внутри отдельного потока.
        """

        filename = item.get("filename", "unknown")

        try:
            # Получаем клиент текущего потока.
            # Если клиент ещё не создан — создаём его.
            if not hasattr(thread_local, "client"):
                thread_local.client = GigaChatClient(
                    provider=provider,
                    model=model,
                    temperature=temperature,
                    top_p=top_p,
                )

            client = thread_local.client

            result = evaluate_dialog(
                item=item,
                client=client,
                system_prompt=system_prompt,
            )

            return index, result, None

        except Exception as error:
            return index, None, error

    # Список фиксированной длины позволяет сохранить
    # исходный порядок диалогов при параллельной обработке.
    results_by_index = [None] * len(dialogs)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:

        futures = {
            executor.submit(process_dialog, index, item): index
            for index, item in enumerate(dialogs)
        }

        for completed_count, future in enumerate(
            as_completed(futures),
            start=1,
        ):
            index, result, error = future.result()

            filename = dialogs[index].get("filename", "unknown")

            print(
                f"\n[{completed_count}/{len(dialogs)}] "
                f"Завершена обработка: {filename}"
            )

            if error is not None:
                print(
                    f"ОШИБКА при обработке {filename}: "
                    f"{type(error).__name__}: {error}"
                )
                continue

            results_by_index[index] = result

            print("Результат:")
            for criterion in result["criteria"]:
                print(
                    f"  {criterion['name']}: "
                    f"{criterion['answer']}"
                )

    # Убираем неуспешные результаты,
    # сохраняя исходный порядок диалогов.
    results = [
        result
        for result in results_by_index
        if result is not None
    ]

    save_results(
        results=results,
        output_path=output_path,
    )

    errors_count = len(dialogs) - len(results)

    print("\n" + "=" * 60)
    print("ОБРАБОТКА ЗАВЕРШЕНА")
    print(f"Всего диалогов: {len(dialogs)}")
    print(f"Успешно обработано: {len(results)}")
    print(f"Ошибок: {errors_count}")
    print(f"Количество потоков: {max_workers}")
    print(f"Результат сохранён: {output_path}")
    print("=" * 60)

    return results