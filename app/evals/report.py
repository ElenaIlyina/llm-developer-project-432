"""Render a concise acceptance report from measured results."""

from decimal import Decimal


def metric(result, key):
    value = result.get("metrics", {}).get(key)
    return value.get("score") if isinstance(value, dict) else value


def render(report: dict) -> str:
    lines = [
        "# Отчёт приёмки", "",
        "Начало прогона " + report["started_at"] + ".",
        "Завершение " + report.get("finished_at", "ещё выполняется") + ".", "",
        "Прогон выполнен через HTTP API с настоящими моделями. Состояние задач, "
        "источники и расходы проверены в PostgreSQL.", "",
        "| Документ | Статус | Проверка ссылок процесса | Характеристики | Цитирование | Обоснованность | Стоимость |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    all_costs = []
    for name, result in report["documents"].items():
        models = [
            model
            for attempt in [*result.get("previous_attempts", []), result]
            for model in attempt.get("usage", {}).get("models", [])
        ]
        cost = sum((Decimal(m["cost"]) for m in models if m["cost"] is not None), Decimal(0))
        known = all(m["unpriced_calls"] == 0 for m in models)
        all_costs.append(cost if known else None)
        values = [metric(result, key) for key in ("characteristics", "citations", "groundedness")]
        formatted = ["—" if value is None else f"{value:.3f}" for value in values]
        lines.append(
            "| " + " | ".join([name, result.get("status", "pending"),
                                {True: "пройдена", False: "не пройдена", None: "—"}[
                                    result.get("citations_valid")
                                ], *formatted,
                                str(cost) if known else "неизвестна"]) + " |"
        )
    lines.extend(["", "Средние значения по карточкам с применимыми метриками", ""])
    scores = {}
    for key, value in report.get("means", {}).items():
        score = value["mean"]
        if score is not None:
            scores[key] = score
        lines.append(f"- {key} = {score}, документов {value['scored_documents']}.")
    if scores:
        weakest = [key for key, value in scores.items() if value == min(scores.values())]
        lines.extend(["", "Минимальная оценка у метрик: " + ", ".join(weakest) + "."])
    lines.extend([
        "", "Характеристики сравниваются с оригинальным эталоном после нормализации. "
        "Единицы в ключах и значениях эквивалентны. Для каталогов используются "
        "целевые строки BLD-800 и KTL-1700 из evals/product_cases.json. "
        "Названия ключей должны совпадать после нормализации. "
        "Перефразирование может снизить точную оценку, даже если часть фактов верна. "
        "Цитирование включает эталонные пробы текста и страницы. "
        "Эта метрика проверяет ссылки генератора; отдельная колонка показывает "
        "итоговую проверку процесса, включая независимого критика. "
        "При непройденной проверке одобрение заблокировано, даже если метрика равна 1. "
        "LLM-судья оценивает смысл и может ошибаться.",
        "", "Отказы защиты и скан без OCR исключены из средних метрик качества. "
        "Технический отказ генерации без карточки получает ноль по характеристикам "
        "и цитированию. Судья такой результат не оценивает. "
        "Полные карточки, недостающие поля, ошибки, вердикты судьи и разбивка "
        "вызовов по моделям сохранены в соседнем JSON.",
        "", "Стоимость локальных моделей задана нулём. Это стоимость API, "
        "электроэнергия и оборудование не учитываются. Расходы включают оценочного судью "
        "и сохранённые предыдущие попытки неудавшихся сценариев.",
    ])
    if all(value is not None for value in all_costs):
        lines.extend(["", "Общая стоимость API " + str(sum(all_costs, Decimal(0))) + "."])
    return "\n".join(lines) + "\n"
