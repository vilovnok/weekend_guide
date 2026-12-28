
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import local

import json
import os
from pathlib import Path

from google import genai
from google.genai import types

from nodes.llm import GigaChatClient
from prompt.node_02_prompt import (
    SYSTEM_PROMPT_LVL_1,
    SYSTEM_PROMPT_LVL_2,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "input.json"

RESULTS_DIR = PROJECT_ROOT / "results" / "node_02"

DEFAULT_OUTPUT_PATH = RESULTS_DIR / "node_02_results.json"


# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_CRITERION = "Фактологическая точность"

NODE_NAME = "node_02_factual_accuracy"

MAX_RETRIES = 5


# ============================================================
# LOAD DATA
# ============================================================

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
    Подготавливает диалог для передачи моделям.
    """

    if not isinstance(item, dict):
        raise ValueError(
            "Элемент датасета должен быть объектом."
        )

    data = item.get("data")

    if not isinstance(data, dict):
        raise ValueError(
            "Отсутствует объект data."
        )

    messages = data.get("messages")

    if not isinstance(messages, list) or not messages:
        raise ValueError(
            "Отсутствует список messages."
        )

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

    if not any(
        message["role"] == "user"
        for message in prepared_messages
    ):
        raise ValueError(
            "В диалоге отсутствуют сообщения пользователя."
        )

    if not any(
        message["role"] == "assistant"
        for message in prepared_messages
    ):
        raise ValueError(
            "В диалоге отсутствуют ответы агента."
        )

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
        raise TypeError(
            "Ответ модели должен быть строкой."
        )

    raw_response = raw_response.strip()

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

    if len(criteria) != 1:
        raise ValueError(
            "Ожидается ровно один критерий."
        )

    criterion = criteria[0]

    if not isinstance(criterion, dict):
        raise ValueError(
            "Критерий должен быть JSON-объектом."
        )

    if set(criterion.keys()) != {
        "name",
        "answer",
        "reason",
    }:
        raise ValueError(
            "Объект критерия должен содержать только "
            "поля name, answer и reason."
        )

    name = criterion["name"]
    answer = criterion["answer"]
    reason = criterion["reason"]

    if name != EXPECTED_CRITERION:
        raise ValueError(
            f"Ожидается критерий '{EXPECTED_CRITERION}', "
            f"получен: {name}"
        )

    if type(answer) is not int or answer not in (0, 1):
        raise ValueError(
            f"Некорректная оценка: {answer}"
        )

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "Отсутствует обоснование оценки."
        )

    return {
        "name": name,
        "answer": answer,
        "reason": reason.strip(),
    }


# ============================================================
# MODEL REQUESTS
# ============================================================

def invoke_gigachat(
    client: GigaChatClient,
    user_prompt: str,
) -> str:
    """
    Выполняет контекстную проверку.

    Web search отключён.
    """

    return client.invoke(
        system_prompt=SYSTEM_PROMPT_LVL_1,
        user_prompt=user_prompt,
    )


def invoke_gemini(
    client: genai.Client,
    user_prompt: str,
    model: str,
    temperature: float,
    top_p: float,
) -> str:
    """
    Выполняет внешнюю фактологическую проверку.

    Gemini самостоятельно выделяет фактические утверждения,
    выполняет поиск через Google Search и оценивает результат.
    """

    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT_LVL_2,
            temperature=temperature,
            top_p=top_p,
            tools=[
                types.Tool(
                    google_search=types.GoogleSearch()
                )
            ],
        ),
    )

    if not response.text:
        raise ValueError(
            "Gemini вернула пустой текстовый ответ."
        )

    return response.text


# ============================================================
# SINGLE MODEL EVALUATION WITH RETRIES
# ============================================================

def evaluate_with_retries(
    model_name: str,
    invoke_function,
) -> dict:
    """
    Выполняет запрос к модели и проверяет её ответ.

    При любой ошибке повторяет запрос до MAX_RETRIES раз.
    """

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            print(
                f"  [{model_name}] Попытка "
                f"{attempt}/{MAX_RETRIES}"
            )

            raw_response = invoke_function()

            parsed_result = extract_json(raw_response)

            return validate_result(parsed_result)

        except Exception as error:

            last_error = error

            print(
                f"  [{model_name}] Ошибка на попытке "
                f"{attempt}/{MAX_RETRIES}: "
                f"{type(error).__name__}: {error}"
            )

            if attempt < MAX_RETRIES:
                print(
                    f"  [{model_name}] Повторный запуск запроса..."
                )

    raise RuntimeError(
        f"Не удалось получить корректный результат от {model_name} "
        f"за {MAX_RETRIES} попыток. "
        f"Последняя ошибка: {last_error}"
    ) from last_error


# ============================================================
# SINGLE DIALOG EVALUATION
# ============================================================

def evaluate_dialog(
    item: dict,
    gigachat_client: GigaChatClient,
    gemini_client: genai.Client,
    gemini_model: str,
    temperature: float,
    top_p: float,
) -> dict:
    """
    Оценивает один диалог двумя независимыми проверками.

    Уровень 1:
        GigaChat + SYSTEM_PROMPT_LVL_1
        Без web_search.

    Уровень 2:
        Gemini + SYSTEM_PROMPT_LVL_2
        С Google Search.

    Итог:
        Если хотя бы одна модель вернула 0,
        итоговая оценка равна 0.
    """

    filename = item.get("filename")

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(
            "У диалога отсутствует filename."
        )

    prepared_dialog = prepare_dialog(item)

    user_prompt = json.dumps(
        prepared_dialog,
        ensure_ascii=False,
        indent=2,
    )

    # --------------------------------------------------------
    # LEVEL 1: CONTEXT-BASED FACTUAL ACCURACY
    # --------------------------------------------------------

    print("  Запуск проверки уровня 1: контекст диалога")

    result_lvl_1 = evaluate_with_retries(
        model_name="GigaChat / LEVEL 1",
        invoke_function=lambda: invoke_gigachat(
            client=gigachat_client,
            user_prompt=user_prompt,
        ),
    )

    print(
        f"  Уровень 1: {result_lvl_1['answer']}"
    )

    # --------------------------------------------------------
    # LEVEL 2: EXTERNAL FACTUAL ACCURACY
    # --------------------------------------------------------

    print("  Запуск проверки уровня 2: внешние данные")

    result_lvl_2 = evaluate_with_retries(
        model_name="Gemini / LEVEL 2",
        invoke_function=lambda: invoke_gemini(
            client=gemini_client,
            user_prompt=user_prompt,
            model=gemini_model,
            temperature=temperature,
            top_p=top_p,
        ),
    )

    print(
        f"  Уровень 2: {result_lvl_2['answer']}"
    )

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    final_answer = min(
        result_lvl_1["answer"],
        result_lvl_2["answer"],
    )

    final_reason = (
        f"Проверка по контексту диалога: "
        f"{result_lvl_1['reason']}\n\n"
        f"Проверка по внешним данным: "
        f"{result_lvl_2['reason']}"
    )

    return {
        "criteria": [
            {
                "name": EXPECTED_CRITERION,
                "answer": final_answer,
                "reason": final_reason,
            }
        ],
        "filename": filename,
    }


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    results: list[dict],
    output_path: Path,
) -> None:
    """
    Сохраняет итоговые результаты в JSON-файл.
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

def run_node_02(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    provider: str = "direct",
    model: str = "GigaChat-4-708B-A41B",
    gemini_model: str = "gemini-2.5-flash",
    gemini_provider="vsellm",
    temperature: float = 0.1,
    top_p: float = 1.0,
    max_workers: int = 5,
    overwriter: bool = False,
) -> list[dict]:
    """
    Запускает Node 02 на всём датасете.

    1. Загружает диалоги.
    2. Создаёт отдельные клиенты для каждого потока.
    3. Запускает контекстную проверку через GigaChat.
    4. Запускает внешнюю проверку через Gemini + Google Search.
    5. Объединяет результаты по правилу: любой 0 -> итоговый 0.
    6. Повторяет запросы при ошибках до MAX_RETRIES раз.
    7. Сохраняет результаты в исходном порядке.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)

    if output_path.exists() and not overwriter:
        print(
            f"[SKIP] Результаты уже существуют: {output_path}"
        )
        return []

    if max_workers < 1:
        raise ValueError(
            "max_workers должен быть не меньше 1."
        )

    gemini_api_key = os.getenv("GEMINI_API_KEY")

    if not gemini_api_key:
        raise EnvironmentError(
            "Не найдена переменная окружения GEMINI_API_KEY."
        )

    dialogs = load_dialogs(input_path)

    print("=" * 60)
    print(f"NODE: {NODE_NAME}")
    print(f"INPUT: {input_path}")
    print(f"TOTAL DIALOGS: {len(dialogs)}")
    print(f"MAX WORKERS: {max_workers}")
    print(f"GIGACHAT MODEL: {model}")
    print(f"GIGACHAT WEB SEARCH: DISABLED")
    print(f"GEMINI MODEL: {gemini_model}")
    print(f"GEMINI GOOGLE SEARCH: ENABLED")
    print("=" * 60)

    thread_local = local()

    def process_dialog(index: int, item: dict):
        """
        Обрабатывает диалог внутри отдельного потока.
        """

        try:
            # GigaChat client: LEVEL 1
            if not hasattr(thread_local, "gigachat_client"):
                thread_local.gigachat_client = GigaChatClient(
                    provider=provider,
                    model=model,
                    temperature=temperature,
                    top_p=top_p,
                    enable_web_search=False,
                )

            # Gemini client: LEVEL 2
            if not hasattr(thread_local, "gemini_client"):
                thread_local.gemini_client = GigaChatClient(
                    provider=gemini_provider,
                    model=gemini_model,
                    temperature=temperature,
                    top_p=top_p,
                    enable_web_search=True,
                )

            result = evaluate_dialog(
                item=item,
                gigachat_client=thread_local.gigachat_client,
                gemini_client=thread_local.gemini_client,
                gemini_model=gemini_model,
                temperature=temperature,
                top_p=top_p,
            )

            return index, result, None

        except Exception as error:
            return index, None, error

    results_by_index = [None] * len(dialogs)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:

        futures = {
            executor.submit(
                process_dialog,
                index,
                item,
            ): index
            for index, item in enumerate(dialogs)
        }

        for completed_count, future in enumerate(
            as_completed(futures),
            start=1,
        ):
            index, result, error = future.result()

            filename = dialogs[index].get(
                "filename",
                "unknown",
            )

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

            criterion = result["criteria"][0]

            print(
                f"  Итоговая оценка: {criterion['answer']}"
            )
            print(
                f"  Обоснование: {criterion['reason']}"
            )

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
    print(f"GIGACHAT WEB SEARCH: DISABLED")
    print(f"GEMINI GOOGLE SEARCH: ENABLED")
    print(f"Результат сохранён: {output_path}")
    print("=" * 60)

    return results
