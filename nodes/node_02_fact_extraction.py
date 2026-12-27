import json
import re
import threading

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from nodes.llm import GigaChatClient
from prompt.node_02_prompt import EXTRACT_SYSTEM_PROMPT


# ============================================================
# CONFIG
# ============================================================

INPUT_PATH = Path("./data/input.json")

RESULTS_DIR = Path("./results/node_02")
OUTPUT_PATH = RESULTS_DIR / "queries.json"
ERRORS_PATH = RESULTS_DIR / "errors.json"

MAX_WORKERS = 5
MAX_RETRIES = 5

# Отдельный клиент для каждого потока
_thread_local = threading.local()


# ============================================================
# CLIENT
# ============================================================

def get_client():
    """
    Возвращает GigaChatClient, закреплённый за текущим потоком.
    """

    if not hasattr(_thread_local, "client"):
        _thread_local.client = GigaChatClient()

    return _thread_local.client


# ============================================================
# DIALOG PREPARATION
# ============================================================

def prepare_dialog(item: dict) -> dict:
    """
    Подготавливает диалог в формате, используемом в Node 01.
    """

    if not isinstance(item, dict):
        raise ValueError("Элемент входного JSON должен быть объектом")

    data = item.get("data")

    if not isinstance(data, dict):
        raise ValueError("Отсутствует объект data")

    messages = data.get("messages")

    # На случай, если messages сохранён как JSON-строка
    if isinstance(messages, str):
        try:
            messages = json.loads(messages)
        except json.JSONDecodeError as e:
            raise ValueError(f"Не удалось разобрать data.messages: {e}")

    if not isinstance(messages, list):
        raise ValueError("data.messages должен быть списком")

    dialog = []

    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(
                f"Сообщение с индексом {index} должно быть объектом"
            )

        author = message.get("author")
        text = message.get("text")

        if author not in ("user", "assistant"):
            raise ValueError(
                f"Неизвестный author в сообщении {index}: {author}"
            )

        if not isinstance(text, str):
            raise ValueError(
                f"Поле text в сообщении {index} должно быть строкой"
            )

        dialog.append({
            "role": author,
            "message": text
        })

    if not dialog:
        raise ValueError("Диалог не содержит сообщений")

    if not any(m["role"] == "user" for m in dialog):
        raise ValueError("В диалоге отсутствуют сообщения пользователя")

    if not any(m["role"] == "assistant" for m in dialog):
        raise ValueError("В диалоге отсутствуют сообщения ассистента")

    return {"dialog": dialog}


# ============================================================
# JSON EXTRACTION
# ============================================================

def extract_json(response: str) -> dict:
    """
    Извлекает JSON-объект из ответа модели.
    Поддерживает ответы, обёрнутые в Markdown code block.
    """

    if not isinstance(response, str):
        raise ValueError(
            f"Ответ модели должен быть строкой, получено: {type(response)}"
        )

    response = response.strip()

    # Удаляем Markdown-обёртку, если модель её добавила
    response = re.sub(
        r"^```(?:json)?\s*",
        "",
        response,
        flags=re.IGNORECASE
    )
    response = re.sub(r"\s*```$", "", response)

    # Если вокруг JSON присутствует дополнительный текст,
    # пытаемся выделить JSON-объект
    start = response.find("{")
    end = response.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("В ответе модели не найден JSON-объект")

    response = response[start:end + 1]

    try:
        result = json.loads(response)
    except json.JSONDecodeError as e:
        raise ValueError(f"Некорректный JSON: {e}")

    return result


# ============================================================
# RESULT VALIDATION
# ============================================================

def validate_result(result: dict) -> dict:
    """
    Проверяет структуру ответа модели.

    Ожидается:
    {
        "facts": [
            {
                "claim": "...",
                "search_query": "..."
            }
        ]
    }
    """

    if not isinstance(result, dict):
        raise ValueError("Результат модели должен быть JSON-объектом")

    if set(result.keys()) != {"facts"}:
        raise ValueError(
            "JSON должен содержать только поле 'facts'"
        )

    facts = result["facts"]

    if not isinstance(facts, list):
        raise ValueError("Поле facts должно быть массивом")

    validated_facts = []

    for index, fact in enumerate(facts):
        if not isinstance(fact, dict):
            raise ValueError(
                f"Факт с индексом {index} должен быть объектом"
            )

        if set(fact.keys()) != {"claim", "search_query"}:
            raise ValueError(
                f"Факт с индексом {index} должен содержать "
                "ровно поля claim и search_query"
            )

        claim = fact["claim"]
        search_query = fact["search_query"]

        if not isinstance(claim, str) or not claim.strip():
            raise ValueError(
                f"Некорректное поле claim у факта {index}"
            )

        if not isinstance(search_query, str) or not search_query.strip():
            raise ValueError(
                f"Некорректное поле search_query у факта {index}"
            )

        validated_facts.append({
            "claim": claim.strip(),
            "search_query": search_query.strip()
        })

    return {"facts": validated_facts}


# ============================================================
# SINGLE DIALOG EVALUATION
# ============================================================

def extract_facts(item: dict) -> dict:
    """
    Извлекает факты из одного диалога.

    При ошибке обращения к модели или некорректном JSON
    выполняет повторные попытки.
    """

    filename = item.get("filename", "unknown")

    # Подготовка диалога выполняется один раз:
    # ошибки структуры входных данных не требуют повторного запроса.
    prepared_dialog = prepare_dialog(item)

    user_prompt = json.dumps(
        prepared_dialog,
        ensure_ascii=False,
        indent=2
    )

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            client = get_client()

            response = client.invoke(
                EXTRACT_SYSTEM_PROMPT,
                user_prompt
            )

            result = extract_json(response)
            result = validate_result(result)

            return {
                "facts": result["facts"],
                "filename": filename
            }

        except Exception as e:
            last_error = e

            print(
                f"[RETRY {attempt}/{MAX_RETRIES}] "
                f"{filename}: {type(e).__name__}: {e}"
            )

    raise RuntimeError(
        f"Не удалось обработать {filename} "
        f"после {MAX_RETRIES} попыток. "
        f"Последняя ошибка: {last_error}"
    )


# ============================================================
# NODE 02
# ============================================================

def run_node_02(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    max_workers: int = MAX_WORKERS
):
    """
    Запускает извлечение фактов для всех диалогов.

    Результаты сохраняются в исходном порядке.
    Ошибки обработки записываются отдельно.
    """

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Входной JSON должен содержать массив объектов")

    total = len(data)

    print("=" * 60)
    print("NODE 02 — ИЗВЛЕЧЕНИЕ ФАКТОВ")
    print("=" * 60)
    print(f"Всего диалогов: {total}")
    print(f"Количество потоков: {max_workers}")
    print(f"Количество попыток: {MAX_RETRIES}")
    print("=" * 60)

    # Индекс исходного объекта -> результат
    results_by_index = {}
    errors = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:

        futures = {
            executor.submit(extract_facts, item): (index, item)
            for index, item in enumerate(data)
        }

        completed = 0

        for future in as_completed(futures):
            index, item = futures[future]
            filename = item.get("filename", "unknown")

            completed += 1

            try:
                result = future.result()
                results_by_index[index] = result

                print(
                    f"[{completed}/{total}] "
                    f"OK: {filename} | "
                    f"Извлечено фактов: {len(result['facts'])}"
                )

            except Exception as e:
                errors.append({
                    "filename": filename,
                    "error": str(e)
                })

                print(
                    f"[{completed}/{total}] "
                    f"ERROR: {filename} | {e}"
                )

    # Восстанавливаем исходный порядок
    results = [
        results_by_index[index]
        for index in sorted(results_by_index)
    ]

    # Сохраняем результаты
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2
        )

    # Сохраняем ошибки отдельно
    with open(ERRORS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            errors,
            f,
            ensure_ascii=False,
            indent=2
        )

    total_facts = sum(
        len(result["facts"])
        for result in results
    )

    print("\n" + "=" * 60)
    print("ОБРАБОТКА ЗАВЕРШЕНА")
    print("=" * 60)
    print(f"Всего диалогов: {total}")
    print(f"Успешно обработано: {len(results)}")
    print(f"Ошибок: {len(errors)}")
    print(f"Всего извлечено фактов: {total_facts}")
    print(f"Результаты: {output_path}")
    print(f"Ошибки: {ERRORS_PATH}")
    print("=" * 60)

    return results


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    run_node_02(max_workers=20)