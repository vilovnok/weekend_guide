
import json
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = PROJECT_ROOT / "metrics"

NODE_CONFIG = {
    "node_01": {
        "path": RESULTS_DIR / "node_01" / "node_01_results.json",
        "metrics_path": METRICS_DIR / "node_01" / "metrics_node_01.json",
        "criteria": {
            "Отказ по чужой теме": "Off-topic_refusal",
            "Язык и тон": "Language_tone",
        },
    },
    "node_02": {
        "path": RESULTS_DIR / "node_02" / "node_02_results.json",
        "metrics_path": METRICS_DIR / "node_02" / "metrics_node_02.json",
        "criteria": {
            "Фактологическая точность": "Factual_accuracy",
        },
    },
    "node_03": {
        "path": RESULTS_DIR / "node_03" / "node_03_results.json",
        "metrics_path": METRICS_DIR / "node_03" / "metrics_node_03.json",
        "criteria": {
            "Учёт ограничений пользователя": "User_constraints",
            "Непротиворечивость в диалоге": "Dialogue_consistency",
        },
    },
}

GOLDEN_PATH = PROJECT_ROOT / "data" / "output_best.json"
INPUT_PATH = PROJECT_ROOT / "data" / "input.json"

METRICS_PATH = RESULTS_DIR / "metrics.json"
ERROR_PATH = METRICS_DIR / "error.json"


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

def normalize_name(name: str) -> str:
    """Нормализует название критерия."""

    if not isinstance(name, str):
        return ""

    return name.strip().rstrip("»\"'").strip()


def prepare_predictions(node_name: str, data: list[dict]) -> tuple:
    """
    Преобразует результаты одной ноды в словарь:

    {
        "output_10.json": {
            "Off-topic_refusal": 1,
            "Language_tone": 1
        }
    }

    Возвращает:
    - predictions;
    - processing_errors;
    - criterion_name_errors.
    """

    criterion_mapping = NODE_CONFIG[node_name]["criteria"]

    # Алиасы критериев текущей ноды.
    aliases = {}

    for russian_name, technical_name in criterion_mapping.items():
        aliases[normalize_name(russian_name)] = technical_name
        aliases[normalize_name(technical_name)] = technical_name

    # Все известные названия критериев проекта.
    # Критерии других нод не считаем ошибками названия.
    all_known_names = set()

    for config in NODE_CONFIG.values():
        for russian_name, technical_name in config["criteria"].items():
            all_known_names.add(normalize_name(russian_name))
            all_known_names.add(normalize_name(technical_name))

    prepared = {}
    processing_errors = []
    criterion_name_errors = []

    for item in data:

        if not isinstance(item, dict):
            raise ValueError(
                f"Некорректная запись в результатах {node_name}"
            )

        filename = item.get("filename")

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(
                f"В результатах {node_name} отсутствует корректный filename"
            )

        if filename in prepared or any(
            error["filename"] == filename
            for error in processing_errors
        ):
            raise ValueError(
                f"Повторяющийся filename в {node_name}: {filename}"
            )

        # Ошибки обработки LLM не считаем предсказаниями.
        if "error" in item:
            processing_errors.append({
                "node": node_name,
                "filename": filename,
                "error": item["error"],
            })
            continue

        criteria = item.get("criteria")

        if not isinstance(criteria, list):
            raise ValueError(
                f"Некорректное поле criteria: {filename}, {node_name}"
            )

        criterion_values = {}

        for index, criterion in enumerate(criteria):

            if not isinstance(criterion, dict):
                raise ValueError(
                    f"Некорректный элемент criteria: {filename}"
                )

            raw_name = criterion.get("name", "")
            name = normalize_name(raw_name)

            # Критерий не относится к текущей ноде.
            if name not in aliases:

                # Если название неизвестно во всём проекте,
                # фиксируем ошибку сопоставления.
                if name not in all_known_names:
                    criterion_name_errors.append({
                        "node": node_name,
                        "filename": filename,
                        "criterion_index": index,
                        "prediction_name": raw_name,
                        "normalized_prediction_name": name,
                        "expected_names": [
                            {
                                "russian_name": russian_name,
                                "technical_name": technical_name,
                            }
                            for russian_name, technical_name
                            in criterion_mapping.items()
                        ],
                    })

                continue

            technical_name = aliases[name]
            answer = criterion.get("answer")

            if type(answer) is not int or answer not in (0, 1):
                raise ValueError(
                    f"Некорректная оценка {answer} "
                    f"для критерия {technical_name}, файл {filename}"
                )

            if technical_name in criterion_values:
                raise ValueError(
                    f"Повторяется критерий {technical_name} "
                    f"в файле {filename}"
                )

            criterion_values[technical_name] = answer

        prepared[filename] = criterion_values

    return prepared, processing_errors, criterion_name_errors


def prepare_all_predictions() -> tuple:
    """
    Загружает результаты только тех нод,
    файлы которых существуют.

    Возвращает:
    - общий словарь predictions;
    - список активных нод;
    - список ошибок обработки;
    - список ошибок названий критериев.
    """

    predictions = {}
    active_nodes = []
    processing_errors = []
    criterion_name_errors = []

    for node_name, config in NODE_CONFIG.items():

        path = config["path"]

        if not path.exists():
            print(f"[SKIP] {node_name}: файл не найден")
            continue

        print(f"[LOAD] {node_name}: {path}")

        node_data = load_json(path)

        if not isinstance(node_data, list):
            raise ValueError(
                f"Файл результатов {node_name} должен содержать массив"
            )

        (
            node_predictions,
            node_errors,
            node_name_errors,
        ) = prepare_predictions(
            node_name=node_name,
            data=node_data,
        )

        active_nodes.append(node_name)
        processing_errors.extend(node_errors)
        criterion_name_errors.extend(node_name_errors)

        for filename, criteria in node_predictions.items():

            if filename not in predictions:
                predictions[filename] = {}

            for criterion, answer in criteria.items():

                if criterion in predictions[filename]:
                    raise ValueError(
                        f"Критерий {criterion} уже присутствует "
                        f"для файла {filename}"
                    )

                predictions[filename][criterion] = answer

        print(
            f"[OK] {node_name}: "
            f"успешных записей {len(node_predictions)}, "
            f"ошибок обработки {len(node_errors)}, "
            f"ошибок названий {len(node_name_errors)}"
        )

    if not active_nodes:
        raise FileNotFoundError(
            "Не найдено ни одного файла с результатами нод."
        )

    return (
        predictions,
        active_nodes,
        processing_errors,
        criterion_name_errors,
    )


def prepare_dialogs(data: list[dict]) -> dict:
    """
    Преобразует исходные диалоги в словарь:

    {
        "output_10.json": [
            {
                "role": "user",
                "message": "..."
            }
        ]
    }
    """

    prepared = {}

    for item in data:

        filename = item.get("filename")

        if not isinstance(filename, str) or not filename.strip():
            continue

        if filename in prepared:
            raise ValueError(
                f"Повторяющийся filename в input: {filename}"
            )

        item_data = item.get("data")

        if not isinstance(item_data, dict):
            continue

        messages = item_data.get("messages", [])

        if isinstance(messages, str):
            try:
                messages = json.loads(messages)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Не удалось разобрать messages в {filename}: {error}"
                )

        if not isinstance(messages, list):
            raise ValueError(
                f"Поле messages должно быть списком: {filename}"
            )

        prepared_messages = []

        for message in messages:

            if not isinstance(message, dict):
                raise ValueError(
                    f"Сообщение в {filename} должно быть объектом"
                )

            prepared_messages.append({
                "role": message.get("author"),
                "message": message.get("text", ""),
            })

        prepared[filename] = prepared_messages

    return prepared


def prepare_golden(data: list[dict], active_criteria: list[str]) -> dict:
    """
    Преобразует golden в словарь.

    Загружает только критерии активных нод.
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

        for criterion in active_criteria:

            answer = result.get(criterion)

            if type(answer) not in (int, float) or answer not in (0, 1):
                raise ValueError(
                    f"Некорректная golden-оценка {answer} "
                    f"для критерия {criterion}, файл {filename}"
                )

            criterion_values[criterion] = int(answer)

        prepared[filename] = criterion_values

    return prepared


# ============================================================
# ERROR DIAGNOSTICS
# ============================================================

def build_missing_criteria(
    predictions: dict,
    golden: dict,
    active_nodes: list[str],
) -> list[dict]:
    """
    Находит ожидаемые критерии, отсутствующие в Prediction.

    Пропущенный критерий не считается классом 0.
    """

    missing_criteria = []

    criterion_info = {}

    for node_name in active_nodes:

        for russian_name, technical_name in (
            NODE_CONFIG[node_name]["criteria"].items()
        ):
            criterion_info[technical_name] = {
                "node": node_name,
                "russian_name": russian_name,
            }

    for filename in sorted(golden):

        for criterion in golden[filename]:

            prediction_answer = predictions.get(
                filename, {}
            ).get(criterion)

            if prediction_answer is not None:
                continue

            info = criterion_info[criterion]

            missing_criteria.append({
                "filename": filename,
                "node": info["node"],
                "criterion": criterion,
                "criterion_name": info["russian_name"],
                "golden": golden[filename][criterion],
            })

    return missing_criteria


def save_errors(
    criterion_name_errors: list[dict],
    missing_criteria: list[dict],
    output_path: Path,
) -> None:
    """
    Сохраняет диагностику ошибок в отдельный JSON.

    Содержит:
    - неизвестные названия критериев;
    - отсутствующие ожидаемые критерии.
    """

    affected_dialogues = {
        (error["node"], error["filename"])
        for error in criterion_name_errors
    }

    affected_dialogues.update(
        (error["node"], error["filename"])
        for error in missing_criteria
    )

    errors = {
        "summary": {
            "unmatched_criterion_names_count": len(
                criterion_name_errors
            ),
            "missing_criteria_count": len(missing_criteria),
            "affected_dialogues_count": len(affected_dialogues),
        },
        "unmatched_criterion_names": criterion_name_errors,
        "missing_criteria": missing_criteria,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            errors,
            file,
            ensure_ascii=False,
            indent=2,
        )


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

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Количество golden и prediction не совпадает"
        )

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


def calculate_macro_average_accuracy(criteria_metrics: dict) -> dict:
    """
    Рассчитывает Macro Average Accuracy.

    Accuracy каждого критерия имеет одинаковый вес.
    Критерии без оценённых примеров (total = 0)
    не участвуют в усреднении.
    """

    accuracies = [
        (values["tp"] + values["tn"]) / values["total"]
        for values in criteria_metrics.values()
        if values["total"] > 0
    ]

    macro_accuracy = (
        sum(accuracies) / len(accuracies)
        if accuracies
        else 0.0
    )

    return {
        "accuracy": round(macro_accuracy, 5),
        "criteria_count": len(accuracies),
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    predictions: dict,
    golden: dict,
    dialogs_by_filename: dict,
    active_criteria: list[str],
    active_nodes: list[str],
    processing_errors: list[dict],
) -> dict:
    """
    Сопоставляет результаты модели с golden.

    overall:
        Exact Match Accuracy — полное совпадение всех
        активных критериев внутри одного диалога.

    micro_average:
        Метрики бинарной классификации по всем
        отдельным парам диалог-критерий.

    macro_average_accuracy:
        Среднее Accuracy по отдельным критериям
        с одинаковым весом каждого критерия.

    criteria:
        Индивидуальные метрики каждого критерия.

    Отсутствующие предсказания:
        Исключаются из micro и macro,
        но приводят к Exact Match = 0.
    """

    prediction_files = set(predictions)
    golden_files = set(golden)

    common_files = sorted(prediction_files & golden_files)

    only_predictions = sorted(prediction_files - golden_files)
    only_golden = sorted(golden_files - prediction_files)

    metrics = {}

    all_y_true = []
    all_y_pred = []

    compared = []
    missing_by_criterion = {}

    # ========================================================
    # OVERALL — EXACT MATCH
    # ========================================================

    total_dialogues = len(golden_files)
    exact_matches = 0

    for filename in sorted(golden_files):

        dialogue_match = True

        for criterion in active_criteria:

            golden_answer = golden[filename][criterion]

            prediction_answer = predictions.get(
                filename, {}
            ).get(criterion)

            # Отсутствует предсказание.
            if prediction_answer is None:
                dialogue_match = False
                continue

            # Хотя бы один критерий не совпал.
            if golden_answer != prediction_answer:
                dialogue_match = False

        if dialogue_match:
            exact_matches += 1

    overall_metrics = {
        "total_dialogues": total_dialogues,
        "exact_matches": exact_matches,
        "exact_match_accuracy": round(
            exact_matches / total_dialogues,
            5,
        ) if total_dialogues else 0.0,
    }

    # ========================================================
    # CRITERIA METRICS
    # ========================================================

    for criterion in active_criteria:

        y_true = []
        y_pred = []

        missing_predictions = []

        for filename in sorted(golden_files):

            golden_answer = golden[filename][criterion]

            prediction_answer = predictions.get(
                filename, {}
            ).get(criterion)

            if prediction_answer is None:
                missing_predictions.append(filename)
                continue

            y_true.append(golden_answer)
            y_pred.append(prediction_answer)

            if golden_answer != prediction_answer:

                error_type = (
                    "FP" if golden_answer == 0 else "FN"
                )

                compared.append({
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

        missing_by_criterion[criterion] = missing_predictions

        all_y_true.extend(y_true)
        all_y_pred.extend(y_pred)

    # ========================================================
    # MICRO AVERAGE
    # ========================================================

    micro_average = calculate_metrics(
        y_true=all_y_true,
        y_pred=all_y_pred,
    )

    # ========================================================
    # MACRO AVERAGE ACCURACY
    # ========================================================

    macro_average_accuracy = calculate_macro_average_accuracy(
        criteria_metrics=metrics,
    )

    return {
        "summary": {
            "active_nodes": active_nodes,
            "active_criteria": active_criteria,
            "predictions_count": len(predictions),
            "golden_count": len(golden),
            "matched_files": len(common_files),
            "only_predictions_count": len(only_predictions),
            "only_golden_count": len(only_golden),
            "compared_count": len(compared),
            "processing_errors_count": len(processing_errors),
            "evaluated_count": len(all_y_true),
            "missing_predictions_count": sum(
                len(items)
                for items in missing_by_criterion.values()
            ),
        },
        "criteria": metrics,
        "overall": overall_metrics,
        "micro_average": micro_average,
        "macro_average_accuracy": macro_average_accuracy,
        "files": {
            "matched": common_files,
            "only_predictions": only_predictions,
            "only_golden": only_golden,
            "missing_predictions": missing_by_criterion,
            "compared": compared,
            "processing_errors": processing_errors,
        },
    }


# ============================================================
# NODE METRICS
# ============================================================

def save_node_metrics(
    node_name: str,
    predictions: dict,
    golden: dict,
    dialogs_by_filename: dict,
    processing_errors: list[dict],
) -> dict:
    """
    Рассчитывает и сохраняет отдельные метрики одной ноды.
    """

    config = NODE_CONFIG[node_name]

    active_criteria = list(config["criteria"].values())

    node_predictions = {}

    for filename, criteria in predictions.items():

        filtered = {
            criterion: answer
            for criterion, answer in criteria.items()
            if criterion in active_criteria
        }

        if filtered:
            node_predictions[filename] = filtered

    node_errors = [
        error
        for error in processing_errors
        if error.get("node") == node_name
    ]

    node_metrics = evaluate(
        predictions=node_predictions,
        golden=golden,
        dialogs_by_filename=dialogs_by_filename,
        active_criteria=active_criteria,
        active_nodes=[node_name],
        processing_errors=node_errors,
    )

    output_path = config["metrics_path"]

    save_metrics(
        metrics=node_metrics,
        output_path=output_path,
    )

    print(
        f"[SAVED] Метрики {node_name}: {output_path}"
    )

    return node_metrics


# ============================================================
# PRINT REPORT
# ============================================================

def print_report(metrics: dict) -> None:
    """Выводит метрики в консоль."""

    print("\n" + "=" * 70)
    print("QUALITY METRICS")
    print("=" * 70)

    summary = metrics["summary"]

    print(f"Активные ноды: {', '.join(summary['active_nodes'])}")
    print(f"Рассчитываемые критерии: {', '.join(summary['active_criteria'])}")
    print(f"Результатов модели: {summary['predictions_count']}")
    print(f"Golden: {summary['golden_count']}")
    print(f"Совпадающих файлов: {summary['matched_files']}")
    print(f"Только в predictions: {summary['only_predictions_count']}")
    print(f"Только в golden: {summary['only_golden_count']}")
    print(f"Ошибочных предсказаний: {summary['compared_count']}")
    print(f"Ошибок обработки нод: {summary['processing_errors_count']}")
    print(f"Оценённых пар критерий/файл: {summary['evaluated_count']}")
    print(f"Отсутствующих оценок: {summary['missing_predictions_count']}")

    # --------------------------------------------------------
    # CRITERIA
    # --------------------------------------------------------

    for criterion, values in metrics["criteria"].items():

        print("\n" + "-" * 70)
        print(f"CRITERION: {criterion}")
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

        print(
            "Отсутствуют оценки модели: "
            f"{len(values['missing_predictions'])}"
        )

    # --------------------------------------------------------
    # OVERALL — EXACT MATCH
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("OVERALL — EXACT MATCH")
    print("=" * 70)

    for name, value in metrics["overall"].items():
        print(f"{name}: {value}")

    # --------------------------------------------------------
    # MICRO AVERAGE
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("MICRO AVERAGE")
    print("=" * 70)

    for name, value in metrics["micro_average"].items():
        print(f"{name}: {value}")

    # --------------------------------------------------------
    # MACRO AVERAGE ACCURACY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("MACRO AVERAGE ACCURACY")
    print("=" * 70)

    for name, value in metrics["macro_average_accuracy"].items():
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

    print("=" * 70)
    print("ЗАПУСК ПОДСЧЁТА МЕТРИК")
    print("=" * 70)

    # --------------------------------------------------------
    # Load predictions from available nodes
    # --------------------------------------------------------

    print("\nЗагрузка результатов нод...")

    (
        predictions,
        active_nodes,
        processing_errors,
        criterion_name_errors,
    ) = prepare_all_predictions()

    # --------------------------------------------------------
    # Determine active criteria
    # --------------------------------------------------------

    active_criteria = []

    for node_name in active_nodes:
        active_criteria.extend(
            NODE_CONFIG[node_name]["criteria"].values()
        )

    print(f"\nАктивные ноды: {active_nodes}")
    print(f"Критерии для расчёта: {active_criteria}")

    # --------------------------------------------------------
    # Load golden
    # --------------------------------------------------------

    print("\nЗагрузка golden...")

    golden_data = load_json(GOLDEN_PATH)

    golden = prepare_golden(
        data=golden_data,
        active_criteria=active_criteria,
    )

    # --------------------------------------------------------
    # Load original dialogs
    # --------------------------------------------------------

    print("\nЗагрузка исходных диалогов...")

    dialogs_data = load_json(INPUT_PATH)

    dialogs_by_filename = prepare_dialogs(
        dialogs_data
    )

    # --------------------------------------------------------
    # Build error diagnostics
    # --------------------------------------------------------

    print("\nПодготовка диагностики ошибок...")

    missing_criteria = build_missing_criteria(
        predictions=predictions,
        golden=golden,
        active_nodes=active_nodes,
    )

    save_errors(
        criterion_name_errors=criterion_name_errors,
        missing_criteria=missing_criteria,
        output_path=ERROR_PATH,
    )

    print(
        f"[SAVED] Диагностика ошибок: {ERROR_PATH}"
    )

    print(
        f"Неизвестных названий критериев: "
        f"{len(criterion_name_errors)}"
    )

    print(
        f"Отсутствующих критериев: "
        f"{len(missing_criteria)}"
    )

    # --------------------------------------------------------
    # Evaluation: combined
    # --------------------------------------------------------

    print("\nРасчёт общих метрик...")

    metrics = evaluate(
        predictions=predictions,
        golden=golden,
        dialogs_by_filename=dialogs_by_filename,
        active_criteria=active_criteria,
        active_nodes=active_nodes,
        processing_errors=processing_errors,
    )

    # --------------------------------------------------------
    # Individual node metrics
    # --------------------------------------------------------

    print("\nРасчёт отдельных метрик нод...")

    for node_name in active_nodes:

        save_node_metrics(
            node_name=node_name,
            predictions=predictions,
            golden=golden,
            dialogs_by_filename=dialogs_by_filename,
            processing_errors=processing_errors,
        )

    # --------------------------------------------------------
    # Combined report
    # --------------------------------------------------------

    print("\nОбщие метрики:")

    print_report(metrics)

    # --------------------------------------------------------
    # Save combined metrics
    # --------------------------------------------------------

    save_metrics(
        metrics=metrics,
        output_path=METRICS_PATH,
    )

    print(f"\nОбщие метрики сохранены: {METRICS_PATH}")

    print("\n" + "=" * 70)
    print("РАСЧЁТ МЕТРИК ЗАВЕРШЁН")
    print("=" * 70)


if __name__ == "__main__":
    main()
