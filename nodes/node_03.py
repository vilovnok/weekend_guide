
import os
import json
import time
import logging
import threading

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from nodes.llm import GigaChatClient
from prompt.node_03_prompt import system_prompt


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path("./data/input.json")

RESULTS_DIR = Path("./results/node_03")
OUTPUT_PATH = RESULTS_DIR / "node_03_results.json"
ERRORS_PATH = RESULTS_DIR / "node_03_errors.json"

PROVIDER = "direct"
MODEL = "GigaChat-4-708B-A41B"

TEMPERATURE = 0.1
TOP_P = 1.0

MAX_WORKERS = 10

MAX_RETRIES = 3
RETRY_DELAY = 2

CHECKPOINT_EVERY = 10


# Русские названия используются моделью.
# Технические названия используются при сохранении результатов
# и последующем расчёте метрик.

CRITERIA_MAPPING = {
    "Учёт ограничений пользователя": "User_constraints",
    "Непротиворечивость в диалоге": "Dialogue_consistency",
}


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)


# ============================================================
# THREAD-LOCAL CLIENT
# ============================================================

thread_local = threading.local()


def get_client():
    """
    Создаёт отдельный GigaChatClient для каждого потока.
    """

    if not hasattr(thread_local, "client"):
        thread_local.client = GigaChatClient(
            provider=PROVIDER,
            model=MODEL,
            temperature=TEMPERATURE,
            top_p=TOP_P,
        )

    return thread_local.client


# ============================================================
# JSON UTILITIES
# ============================================================

def load_json(path: Path):
    """
    Загружает JSON-файл.
    """

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json_atomic(path: Path, data):
    """
    Атомарное сохранение JSON:
    сначала запись во временный файл, затем замена основного.
    """

    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )

    os.replace(temp_path, path)


def extract_json(text: str):
    """
    Извлекает JSON из ответа модели.
    Поддерживает ответы с Markdown-блоком ```json.
    """

    if not isinstance(text, str):
        raise ValueError(
            f"Ответ модели должен быть строкой, получен: {type(text).__name__}"
        )

    text = text.strip()

    if not text:
        raise ValueError("Модель вернула пустой ответ")

    # Удаление Markdown-обёртки.
    if text.startswith("```"):
        lines = text.splitlines()

        if lines[-1].strip() == "```":
            lines = lines[1:-1]
        else:
            lines = lines[1:]

        text = "\n".join(lines).strip()

    try:
        return json.loads(text)

    except json.JSONDecodeError:
        # Дополнительная попытка найти JSON-объект внутри ответа.
        start = text.find("{")
        end = text.rfind("}")

        if start == -1 or end == -1 or end <= start:
            raise ValueError("В ответе модели не найден JSON-объект")

        return json.loads(text[start:end + 1])


# ============================================================
# RESULT VALIDATION
# ============================================================

def validate_result(result):
    """
    Проверяет структуру ответа модели и значения критериев.

    Преобразует русские названия критериев
    в технические идентификаторы.
    """

    if not isinstance(result, dict):
        raise ValueError("Ответ модели должен быть JSON-объектом")

    criteria = result.get("criteria")

    if not isinstance(criteria, list):
        raise ValueError("В ответе отсутствует массив criteria")

    criteria_by_name = {}

    for criterion in criteria:

        if not isinstance(criterion, dict):
            raise ValueError("Некорректный элемент criteria")

        name = criterion.get("name")
        answer = criterion.get("answer")
        reason = criterion.get("reason")

        if name not in CRITERIA_MAPPING:
            raise ValueError(f"Неизвестный критерий: {name}")

        if name in criteria_by_name:
            raise ValueError(f"Критерий продублирован: {name}")

        # bool является подклассом int, поэтому используем type().
        if type(answer) is not int or answer not in (0, 1):
            raise ValueError(
                f"Некорректная оценка для критерия '{name}': {answer}"
            )

        if not isinstance(reason, str):
            raise ValueError(
                f"Поле reason должно быть строкой для критерия '{name}'"
            )

        # Преобразование русского названия в техническое.
        technical_name = CRITERIA_MAPPING[name]

        criteria_by_name[name] = {
            "name": technical_name,
            "answer": answer,
            "reason": reason,
        }

    # Проверяем наличие всех ожидаемых критериев.
    missing = set(CRITERIA_MAPPING) - set(criteria_by_name)

    if missing:
        raise ValueError(
            f"В ответе отсутствуют критерии: {sorted(missing)}"
        )

    # Сохраняем критерии в фиксированном порядке.
    return {
        "criteria": [
            criteria_by_name[name]
            for name in CRITERIA_MAPPING
        ]
    }


# ============================================================
# PROMPT PREPARATION
# ============================================================

def prepare_user_prompt(messages):
    """
    Передаёт модели полный диалог в исходной структуре.

    Сохраняются author, query_id, tool и text,
    если соответствующие поля присутствуют.
    """

    dialogue = {
        "messages": messages
    }

    return (
        "Оцени качество ответов агента по системному промпту.\n\n"
        "Диалог для анализа:\n"
        f"{json.dumps(dialogue, ensure_ascii=False, indent=2)}"
    )


# ============================================================
# SINGLE RECORD PROCESSING
# ============================================================

def process_record(item):
    """
    Обрабатывает один диалог.

    Возвращает результат с исходным filename.
    """

    filename = item.get("filename")

    try:
        data = item.get("data")

        if not isinstance(data, dict):
            raise ValueError("Отсутствует объект data")

        messages = data.get("messages")

        if not isinstance(messages, list):
            raise ValueError("Отсутствует массив data.messages")

        if not filename:
            raise ValueError("Отсутствует поле filename")

        user_prompt = prepare_user_prompt(messages)

        client = get_client()

        last_error = None

        for attempt in range(1, MAX_RETRIES + 1):

            try:
                response = client.invoke(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )

                parsed = extract_json(response)

                validated = validate_result(parsed)

                return {
                    **validated,
                    "filename": filename,
                }

            except Exception as error:

                last_error = error

                logger.warning(
                    "[%s] Попытка %s/%s завершилась ошибкой: %s",
                    filename,
                    attempt,
                    MAX_RETRIES,
                    error,
                )

                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY * attempt)

        raise RuntimeError(
            f"Не удалось обработать запись после {MAX_RETRIES} попыток: "
            f"{last_error}"
        )

    except Exception as error:

        logger.error(
            "[%s] Ошибка обработки: %s",
            filename or "unknown",
            error,
        )

        return {
            "filename": filename,
            "error": str(error),
        }


# ============================================================
# MAIN
# ============================================================

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Не найден входной файл: {INPUT_PATH}"
        )

    input_data = load_json(INPUT_PATH)

    if not isinstance(input_data, list):
        raise ValueError(
            "Входной JSON должен содержать массив объектов"
        )

    total = len(input_data)

    # Проверяем уникальность filename.
    filenames = [
        item.get("filename")
        for item in input_data
        if isinstance(item, dict)
    ]

    if len(filenames) != len(input_data):
        raise ValueError(
            "Некоторые элементы входного массива не являются объектами"
        )

    if any(not filename for filename in filenames):
        raise ValueError(
            "В некоторых элементах отсутствует filename"
        )

    if len(filenames) != len(set(filenames)):
        raise ValueError(
            "Во входном файле обнаружены повторяющиеся filename"
        )

    logger.info("Загружено записей: %s", total)
    logger.info("Количество потоков: %s", MAX_WORKERS)
    logger.info("Провайдер: %s", PROVIDER)
    logger.info("Модель: %s", MODEL)

    # --------------------------------------------------------
    # Load previous results for resume
    # --------------------------------------------------------

    results_by_filename = {}

    if OUTPUT_PATH.exists():

        previous_results = load_json(OUTPUT_PATH)

        if not isinstance(previous_results, list):
            raise ValueError(
                f"Файл результатов должен содержать массив: {OUTPUT_PATH}"
            )

        for result in previous_results:

            if (
                isinstance(result, dict)
                and result.get("filename")
                and "error" not in result
            ):
                results_by_filename[result["filename"]] = result

    # --------------------------------------------------------
    # Skip already processed records
    # --------------------------------------------------------

    pending_items = [
        item
        for item in input_data
        if item.get("filename") not in results_by_filename
    ]

    logger.info(
        "Уже обработано: %s",
        len(results_by_filename),
    )

    logger.info(
        "Осталось обработать: %s",
        len(pending_items),
    )

    if not pending_items:
        logger.info("Все записи уже обработаны.")
        return

    errors = []

    completed = 0

    # --------------------------------------------------------
    # ThreadPoolExecutor
    # --------------------------------------------------------

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:

        futures = {
            executor.submit(process_record, item): item
            for item in pending_items
        }

        for future in as_completed(futures):

            try:
                result = future.result()

            except Exception as error:
                # Дополнительная защита на случай неожиданного
                # исключения вне process_record.
                item = futures[future]

                result = {
                    "filename": item.get("filename"),
                    "error": str(error),
                }

            completed += 1

            filename = result.get("filename")

            if "error" in result:
                errors.append(result)

            else:
                results_by_filename[filename] = result

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            logger.info(
                "Прогресс: %s/%s | Успешно: %s | Ошибки: %s",
                completed,
                len(pending_items),
                len(results_by_filename),
                len(errors),
            )

            # ------------------------------------------------
            # Checkpoint
            # ------------------------------------------------

            if completed % CHECKPOINT_EVERY == 0:

                ordered_results = [
                    results_by_filename[item["filename"]]
                    for item in input_data
                    if item["filename"] in results_by_filename
                ]

                save_json_atomic(
                    OUTPUT_PATH,
                    ordered_results,
                )

                save_json_atomic(
                    ERRORS_PATH,
                    errors,
                )

                logger.info(
                    "Промежуточные результаты сохранены."
                )

    # --------------------------------------------------------
    # Final save
    # --------------------------------------------------------

    ordered_results = [
        results_by_filename[item["filename"]]
        for item in input_data
        if item["filename"] in results_by_filename
    ]

    save_json_atomic(
        OUTPUT_PATH,
        ordered_results,
    )

    save_json_atomic(
        ERRORS_PATH,
        errors,
    )

    # --------------------------------------------------------
    # Final statistics
    # --------------------------------------------------------

    logger.info("=" * 60)
    logger.info("Обработка завершена.")
    logger.info("Всего записей: %s", total)
    logger.info("Успешно обработано: %s", len(results_by_filename))
    logger.info("Ошибок в текущем запуске: %s", len(errors))
    logger.info("Результаты: %s", OUTPUT_PATH)
    logger.info("Ошибки: %s", ERRORS_PATH)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
