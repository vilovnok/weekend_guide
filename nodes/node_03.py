
import os
import json
import time
import logging
import threading

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from nodes.llm import GigaChatClient
from prompt.node_03_prompt import SYSTEM_PROMPT


# ============================================================
# DEFAULT CONFIGURATION
# ============================================================

DEFAULT_INPUT_PATH = "./data/input.json"
DEFAULT_RESULTS_DIR = "./results/node_03"

DEFAULT_PROVIDER = "direct"
DEFAULT_MODEL = "GigaChat-4-708B-A41B"

DEFAULT_TEMPERATURE = 0.1
DEFAULT_TOP_P = 1.0

DEFAULT_MAX_WORKERS = 10

DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_DELAY = 2

DEFAULT_CHECKPOINT_EVERY = 10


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


def get_client(provider, model, temperature, top_p):
    """
    Создаёт отдельный GigaChatClient для каждого потока
    с учётом переданной конфигурации.
    """

    config = (provider, model, temperature, top_p)

    if (
        not hasattr(thread_local, "client")
        or getattr(thread_local, "client_config", None) != config
    ):
        thread_local.client = GigaChatClient(
            provider=provider,
            model=model,
            temperature=temperature,
            top_p=top_p,
        )

        thread_local.client_config = config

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
    Проверяет структуру ответа модели.

    Модель должна возвращать русские названия критериев.
    Перед сохранением русские названия преобразуются
    в технические идентификаторы согласно CRITERIA_MAPPING.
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

        # Проверяем русское название критерия.
        if name not in CRITERIA_MAPPING:
            raise ValueError(
                f"Неизвестный критерий: {name}. "
                f"Ожидаются: {list(CRITERIA_MAPPING.keys())}"
            )

        if name in criteria_by_name:
            raise ValueError(
                f"Критерий продублирован: {name}"
            )

        # Проверяем бинарную оценку.
        if type(answer) is not int or answer not in (0, 1):
            raise ValueError(
                f"Некорректная оценка для критерия '{name}': {answer}"
            )

        if not isinstance(reason, str):
            raise ValueError(
                f"Поле reason должно быть строкой для критерия '{name}'"
            )

        criteria_by_name[name] = {
            "answer": answer,
            "reason": reason,
        }

    # Проверяем наличие всех ожидаемых критериев.
    expected_criteria = set(CRITERIA_MAPPING.keys())
    received_criteria = set(criteria_by_name.keys())

    missing = expected_criteria - received_criteria

    if missing:
        raise ValueError(
            f"В ответе отсутствуют критерии: {sorted(missing)}"
        )

    # Преобразуем русские названия в технические.
    # Порядок определяется CRITERIA_MAPPING.
    normalized_criteria = []

    for russian_name, technical_name in CRITERIA_MAPPING.items():

        criterion = criteria_by_name[russian_name]

        normalized_criteria.append({
            "name": technical_name,
            "answer": criterion["answer"],
            "reason": criterion["reason"],
        })

    return {
        "criteria": normalized_criteria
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

def process_record(
    item,
    provider,
    model,
    temperature,
    top_p,
    max_retries,
    retry_delay,
):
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

        client = get_client(
            provider=provider,
            model=model,
            temperature=temperature,
            top_p=top_p,
        )

        last_error = None

        for attempt in range(1, max_retries + 1):

            try:
                response = client.invoke(
                    system_prompt=SYSTEM_PROMPT,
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
                    max_retries,
                    error,
                )

                if attempt < max_retries:
                    time.sleep(retry_delay * attempt)

        raise RuntimeError(
            f"Не удалось обработать запись после {max_retries} попыток: "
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
# NODE 03 RUNNER
# ============================================================

def run_node_03(
    input_path=DEFAULT_INPUT_PATH,
    output_path=None,
    errors_path=None,

    provider=DEFAULT_PROVIDER,
    model=DEFAULT_MODEL,

    temperature=DEFAULT_TEMPERATURE,
    top_p=DEFAULT_TOP_P,

    max_workers=DEFAULT_MAX_WORKERS,

    max_retries=DEFAULT_MAX_RETRIES,
    retry_delay=DEFAULT_RETRY_DELAY,

    checkpoint_every=DEFAULT_CHECKPOINT_EVERY,
    overwriter: bool = False,
):
    """
    Запускает Node 03.

    Все параметры конфигурации можно передать извне,
    например из main.py.

    Поддерживает:
    - многопоточную обработку;
    - повторные попытки;
    - промежуточное сохранение;
    - продолжение ранее начатой обработки (resume).
    """

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------
    if Path(output_path).exists() and not overwriter:
        print(
            f"[SKIP] Результаты уже существуют: {output_path}"
        )
        return
    
    input_path = Path(input_path)

    if output_path is None:
        output_path = (
            Path(DEFAULT_RESULTS_DIR) / "node_03_results.json"
        )
    else:
        output_path = Path(output_path)

    if errors_path is None:
        errors_path = (
            output_path.parent / "node_03_errors.json"
        )
    else:
        errors_path = Path(errors_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    errors_path.parent.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Configuration validation
    # --------------------------------------------------------

    if max_workers < 1:
        raise ValueError("max_workers должен быть не меньше 1")

    if max_retries < 1:
        raise ValueError("max_retries должен быть не меньше 1")

    if retry_delay < 0:
        raise ValueError("retry_delay не может быть отрицательным")

    if checkpoint_every < 1:
        raise ValueError("checkpoint_every должен быть не меньше 1")

    # --------------------------------------------------------
    # Load input
    # --------------------------------------------------------

    if not input_path.exists():
        raise FileNotFoundError(
            f"Не найден входной файл: {input_path}"
        )

    input_data = load_json(input_path)

    if not isinstance(input_data, list):
        raise ValueError(
            "Входной JSON должен содержать массив объектов"
        )

    total = len(input_data)

    # --------------------------------------------------------
    # Validate filenames
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Configuration log
    # --------------------------------------------------------

    logger.info("=" * 60)
    logger.info("Запуск Node 03")
    logger.info("Загружено записей: %s", total)
    logger.info("Количество потоков: %s", max_workers)
    logger.info("Провайдер: %s", provider)
    logger.info("Модель: %s", model)
    logger.info("Temperature: %s", temperature)
    logger.info("Top P: %s", top_p)
    logger.info("Максимум попыток: %s", max_retries)
    logger.info("Задержка между попытками: %s", retry_delay)
    logger.info("Checkpoint: %s", checkpoint_every)
    logger.info("Входной файл: %s", input_path)
    logger.info("Результаты: %s", output_path)
    logger.info("Ошибки: %s", errors_path)
    logger.info("=" * 60)

    # --------------------------------------------------------
    # Load previous results for resume
    # --------------------------------------------------------

    results_by_filename = {}

    if output_path.exists():

        previous_results = load_json(output_path)

        if not isinstance(previous_results, list):
            raise ValueError(
                f"Файл результатов должен содержать массив: {output_path}"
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

    with ThreadPoolExecutor(max_workers=max_workers) as executor:

        futures = {
            executor.submit(
                process_record,
                item,
                provider,
                model,
                temperature,
                top_p,
                max_retries,
                retry_delay,
            ): item
            for item in pending_items
        }

        for future in as_completed(futures):

            try:
                result = future.result()

            except Exception as error:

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

            if completed % checkpoint_every == 0:

                ordered_results = [
                    results_by_filename[item["filename"]]
                    for item in input_data
                    if item["filename"] in results_by_filename
                ]

                save_json_atomic(
                    output_path,
                    ordered_results,
                )

                save_json_atomic(
                    errors_path,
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
        output_path,
        ordered_results,
    )

    save_json_atomic(
        errors_path,
        errors,
    )

    # --------------------------------------------------------
    # Final statistics
    # --------------------------------------------------------

    logger.info("=" * 60)
    logger.info("Обработка Node 03 завершена.")
    logger.info("Всего записей: %s", total)
    logger.info("Успешно обработано: %s", len(results_by_filename))
    logger.info("Ошибок в текущем запуске: %s", len(errors))
    logger.info("Результаты: %s", output_path)
    logger.info("Ошибки: %s", errors_path)
    logger.info("=" * 60)


# ============================================================
# STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    run_node_03()
