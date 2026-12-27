
import json
from pathlib import Path
from collections import Counter


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "results"
    / "node_01"
    / "node_01_results.json"
)

GOLDEN_PATH = (
    PROJECT_ROOT
    / "data"
    / "output_best.json"
)

METRICS_PATH = (
    PROJECT_ROOT
    / "results"
    / "node_01"
    / "metrics_node_01.json"
)


# ============================================================
# CRITERIA MAPPING
# ============================================================

CRITERIA_MAPPING = {
    "Отказ по чужой теме": "Off-topic_refusal",
    "Язык и тон": "Language_tone",
}

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "input.json"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_json(path: Path):
    """Загружает JSON-файл."""

    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# DATA PREPARATION
# ============================================================

def normalize_criterion_name(name: str) -> str:
    """
    Нормализует название критерия.

    Убирает лишние пробелы и кавычки,
    чтобы учитывать возможные опечатки в названии.
    """

    return name.strip().rstrip("»\"'").strip()


def prepare_predictions(data: list[dict]) -> dict:
    """
    Преобразует результаты модели в словарь:

    {
        "output_10.json": {
            "Отказ по чужой теме": 1,
            "Язык и тон": 1
        }
    }
    """

    prepared = {}

    for item in data:

        filename = item.get("filename")

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(
                "В результатах модели отсутствует корректный filename."
            )

        if filename in prepared:
            raise ValueError(
                f"Повторяющийся filename в результатах модели: {filename}"
            )

        criteria = item.get("criteria")

        if not isinstance(criteria, list):
            raise ValueError(
                f"Некорректное поле criteria: {filename}"
            )

        criterion_values = {}

        for criterion in criteria:

            name = normalize_criterion_name(
                criterion.get("name", "")
            )

            answer = criterion.get("answer")

            if name not in CRITERIA_MAPPING:
                continue

            if type(answer) is not int or answer not in (0, 1):
                raise ValueError(
                    f"Некорректная оценка {answer} "
                    f"для критерия {name}, файл {filename}"
                )

            if name in criterion_values:
                raise ValueError(
                    f"Повторяется критерий {name} в файле {filename}"
                )

            criterion_values[name] = answer

        prepared[filename] = criterion_values

    return prepared


def prepare_dialogs(data: list[dict]) -> dict:
    """
    Создаёт словарь исходных диалогов по filename.

    Поддерживает:
    1. Сообщения в виде словарей с author и text.
    2. Сообщения в виде обычных строк.
    """

    prepared = {}

    for item in data:

        filename = item.get("filename")

        if not isinstance(filename, str) or not filename.strip():
            continue

        dialog_data = item.get("data")

        if not isinstance(dialog_data, dict):
            continue

        messages = dialog_data.get("messages", [])

        if not isinstance(messages, list):
            raise ValueError(
                f"Поле messages должно быть списком: {filename}. "
                f"Получен тип: {type(messages).__name__}"
            )

        prepared_messages = []

        for index, message in enumerate(messages):

            # Стандартный формат: словарь author + text.
            if isinstance(message, dict):

                prepared_messages.append({
                    "role": message.get("author", "unknown"),
                    "message": message.get("text", ""),
                })

            # Альтернативный формат: обычная строка.
            elif isinstance(message, str):

                prepared_messages.append({
                    "role": "unknown",
                    "message": message,
                })

            else:
                raise ValueError(
                    f"Неизвестный формат сообщения №{index} "
                    f"в файле {filename}: "
                    f"{type(message).__name__}"
                )

        prepared[filename] = prepared_messages

    return prepared


def prepare_golden(data: list[dict]) -> dict:
    """
    Преобразует golden в словарь:

    {
        "output_10.json": {
            "Отказ по чужой теме": 1,
            "Язык и тон": 1
        }
    }
    """

    prepared = {}

    for item in data:

        filename = item.get("file_name")

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(
                "В golden отсутствует корректный file_name."
            )

        if filename in prepared:
            raise ValueError(
                f"Повторяющийся file_name в golden: {filename}"
            )

        result = item.get("result")

        if not isinstance(result, dict):
            raise ValueError(
                f"Некорректное поле result в golden: {filename}"
            )

        criterion_values = {}

        for model_name, golden_name in CRITERIA_MAPPING.items():

            answer = result.get(golden_name)

            if type(answer) not in (int, float) or answer not in (0, 1):
                raise ValueError(
                    f"Некорректная golden-оценка {answer} "
                    f"для критерия {golden_name}, файл {filename}"
                )

            criterion_values[model_name] = int(answer)

        prepared[filename] = criterion_values

    return prepared


# ============================================================
# METRICS CALCULATION
# ============================================================

def calculate_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict:
    """
    Рассчитывает метрики бинарной классификации.

    Положительный класс: 1.
    """

    tp = sum(
        1 for true, pred in zip(y_true, y_pred)
        if true == 1 and pred == 1
    )

    fp = sum(
        1 for true, pred in zip(y_true, y_pred)
        if true == 0 and pred == 1
    )

    fn = sum(
        1 for true, pred in zip(y_true, y_pred)
        if true == 1 and pred == 0
    )

    tn = sum(
        1 for true, pred in zip(y_true, y_pred)
        if true == 0 and pred == 0
    )

    total = len(y_true)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    accuracy = (tp + tn) / total if total else 0.0

    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1": round(f1, 5),
        "accuracy": round(accuracy, 5),
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    predictions: dict,
    golden: dict,
    dialogs_by_filename: dict,
) -> dict:
    """
    Сопоставляет результаты модели с golden,
    рассчитывает метрики и сохраняет ошибочные примеры.
    """

    prediction_files = set(predictions)
    golden_files = set(golden)

    common_files = sorted(
        prediction_files & golden_files
    )

    only_predictions = sorted(
        prediction_files - golden_files
    )

    only_golden = sorted(
        golden_files - prediction_files
    )

    if not common_files:
        raise ValueError(
            "Не найдено ни одного совпадающего filename."
        )

    metrics = {}

    all_y_true = []
    all_y_pred = []

    # Ошибочные примеры по всем критериям.
    compaired = []

    for criterion in CRITERIA_MAPPING:

        y_true = []
        y_pred = []

        missing_predictions = []

        for filename in common_files:

            if criterion not in predictions[filename]:
                missing_predictions.append(filename)
                continue

            golden_answer = golden[filename][criterion]
            prediction_answer = predictions[filename][criterion]

            y_true.append(golden_answer)
            y_pred.append(prediction_answer)

            # Сохраняем только ошибочные предсказания.
            if golden_answer != prediction_answer:

                if golden_answer == 0 and prediction_answer == 1:
                    error_type = "FP"
                else:
                    error_type = "FN"

                compaired.append({
                    "filename": filename,
                    "criterion": criterion,
                    "error_type": error_type,
                    "golden": golden_answer,
                    "prediction": prediction_answer,
                    "dialog": dialogs_by_filename.get(
                        filename,
                        None,
                    ),
                })

        criterion_metrics = calculate_metrics(
            y_true=y_true,
            y_pred=y_pred,
        )

        criterion_metrics["missing_predictions"] = (
            missing_predictions
        )

        metrics[criterion] = criterion_metrics

        all_y_true.extend(y_true)
        all_y_pred.extend(y_pred)

    overall_metrics = calculate_metrics(
        y_true=all_y_true,
        y_pred=all_y_pred,
    )

    return {
        "summary": {
            "predictions_count": len(predictions),
            "golden_count": len(golden),
            "matched_files": len(common_files),
            "only_predictions_count": len(only_predictions),
            "only_golden_count": len(only_golden),
            "compaired_count": len(compaired),
        },
        "criteria": metrics,
        "overall": overall_metrics,
        "files": {
            "matched": common_files,
            "only_predictions": only_predictions,
            "only_golden": only_golden,
            "compaired": compaired,
        },
    }


# ============================================================
# PRINT REPORT
# ============================================================

def print_report(metrics: dict) -> None:
    """Выводит метрики в консоль."""

    print("\n" + "=" * 70)
    print("NODE 01 — METRICS")
    print("=" * 70)

    summary = metrics["summary"]

    print(f"Результатов модели: {summary['predictions_count']}")
    print(f"Golden: {summary['golden_count']}")
    print(f"Совпадающих файлов: {summary['matched_files']}")
    print(
        f"Только в predictions: "
        f"{summary['only_predictions_count']}"
    )
    print(
        f"Только в golden: "
        f"{summary['only_golden_count']}"
    )

    for criterion, values in metrics["criteria"].items():

        print("\n" + "-" * 70)
        print(f"КРИТЕРИЙ: {criterion}")
        print("-" * 70)

        print(f"Total:     {values['total']}")
        print(f"TP:        {values['tp']}")
        print(f"FP:        {values['fp']}")
        print(f"FN:        {values['fn']}")
        print(f"TN:        {values['tn']}")
        print(f"Precision: {values['precision']}")
        print(f"Recall:    {values['recall']}")
        print(f"F1:        {values['f1']}")
        print(f"Accuracy:  {values['accuracy']}")

        if values["missing_predictions"]:
            print(
                "Отсутствуют оценки модели: "
                f"{len(values['missing_predictions'])}"
            )

    print("\n" + "=" * 70)
    print("OVERALL")
    print("=" * 70)

    for name, value in metrics["overall"].items():
        print(f"{name}: {value}")

    print("=" * 70)


# ============================================================
# SAVE METRICS
# ============================================================

def save_metrics(metrics: dict, output_path: Path) -> None:
    """Сохраняет метрики в JSON."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("Загрузка результатов модели...")
    predictions_data = load_json(PREDICTIONS_PATH)

    print("Загрузка golden...")
    golden_data = load_json(GOLDEN_PATH)

    print("Загрузка исходных диалогов...")
    dialogs_data = load_json(INPUT_PATH)

    predictions = prepare_predictions(
        predictions_data
    )

    golden = prepare_golden(
        golden_data
    )

    dialogs_by_filename = prepare_dialogs(
        dialogs_data
    )

    print("Расчёт метрик...")

    metrics = evaluate(
        predictions=predictions,
        golden=golden,
        dialogs_by_filename=dialogs_by_filename,
    )

    print_report(metrics)

    save_metrics(
        metrics=metrics,
        output_path=METRICS_PATH,
    )

    print(f"\nМетрики сохранены: {METRICS_PATH}")


if __name__ == "__main__":
    main()