"""Визуализация производственных результатов и работы алгоритмов."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

if __package__:
    from .models import Enterprise, OptimizationResult
else:
    from models import Enterprise, OptimizationResult


def _save_or_show(
    figure: Any,
    output_path: str | None,
    *,
    close: bool = True,
) -> None:
    """Сохранить PNG-график и при необходимости освободить его ресурсы.

    Args:
        figure: Объект Matplotlib Figure.
        output_path: Путь для PNG или `None`, если сохранение не требуется.
        close: Закрыть фигуру после обработки.
    """
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150, bbox_inches="tight")
    if close:
        import matplotlib.pyplot as plt

        plt.close(figure)


def _money(value: float) -> str:
    """Форматировать денежное значение с двумя знаками после запятой.

    Args:
        value: Денежное значение.

    Returns:
        Строка с разделителями разрядов и двумя десятичными знаками.
    """
    return f"{float(value):,.2f}"


def _add_exact_value_table(
    axis: Any,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
) -> None:
    """Добавить к графику отдельную панель точных табличных значений.

    Args:
        axis: Ось графика, которую нужно сдвинуть над таблицей.
        columns: Заголовки столбцов.
        rows: Строки точных значений.
    """
    figure = axis.figure
    row_count = len(rows)
    # Give the table its own lower panel. The height grows with the number of
    # rows so that values remain readable instead of being squeezed vertically.
    height = max(7.0, 5.2 + min(row_count, 40) * 0.16)
    figure.set_size_inches(max(10.0, figure.get_size_inches()[0]), height)
    axis.set_position([0.10, 0.52, 0.84, 0.38])

    table_axis = figure.add_axes([0.08, 0.05, 0.84, 0.40])
    table_axis.set_axis_off()
    table = table_axis.table(
        cellText=[[str(value) for value in row] for row in rows],
        colLabels=list(columns),
        loc="upper left",
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.18)


def _results(
    result: OptimizationResult | Sequence[OptimizationResult],
) -> list[OptimizationResult]:
    """Нормализовать один результат или непустую последовательность вариантов.

    Args:
        result: Один `OptimizationResult` либо последовательность таких
            результатов.

    Returns:
        Список проверенных результатов.

    Raises:
        ValueError: Если последовательность пуста или содержит объект другого
            типа.
    """
    if isinstance(result, OptimizationResult):
        return [result]
    if not isinstance(result, Sequence) or not result:
        raise ValueError("Не задано ни одного результата для визуализации.")
    if not all(isinstance(item, OptimizationResult) for item in result):
        raise ValueError("Список вариантов должен содержать OptimizationResult.")
    return list(result)


def plot_production_plan(
    result: OptimizationResult | Sequence[OptimizationResult],
    output_path: str | None = None,
    enterprise: Enterprise | None = None,
    *,
    labels: Sequence[str] | None = None,
) -> Any:
    """Построить динамику выпуска продукции по неделям.

    На графике каждой продукции соответствует отдельная линия. Числовые
    значения дополнительно выводятся в таблице под графиком.

    Args:
        result: Результат оптимизации или список сравниваемых результатов.
        output_path: Необязательный путь сохранения PNG.
        enterprise: Модель для получения полного и упорядоченного списка
            продуктов; без неё продукты берутся из недельных планов.
        labels: Названия вариантов при сравнении нескольких результатов.

    Returns:
        Объект `matplotlib.figure.Figure`.

    Raises:
        ValueError: Если список результатов или названия вариантов некорректны.
        OSError: Если график невозможно сохранить по заданному пути.
    """
    import matplotlib.pyplot as plt

    variants = _results(result)
    names = labels or [f"Вариант {index + 1}" for index in range(len(variants))]
    if len(names) != len(variants):
        raise ValueError("Количество названий вариантов должно совпадать с количеством результатов.")

    product_ids = (
        [product.id for product in enterprise.products]
        if enterprise is not None
        else list(dict.fromkeys(
            product_id
            for variant in variants
            for plan in variant.weekly_plans
            for product_id in plan.quantities
        ))
    )
    figure, axis = plt.subplots(figsize=(10, 6))
    for variant_index, variant in enumerate(variants):
        for product_index, product_id in enumerate(product_ids):
            weeks = [plan.week + 1 for plan in variant.weekly_plans]
            quantities = [plan.quantities.get(product_id, 0.0) for plan in variant.weekly_plans]
            label = product_id
            if len(variants) > 1:
                label = f"{names[variant_index]}: {product_id}"
            linestyle = "-" if variant_index == 0 else "--"
            axis.plot(
                weeks,
                quantities,
                marker="o",
                linestyle=linestyle,
                label=label,
            )

    axis.set_title("Динамика производства по неделям")
    axis.set_xlabel("Неделя")
    axis.set_ylabel("Объём производства, ед.")
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=2)

    rows = []
    for variant_index, variant in enumerate(variants):
        variant_name = names[variant_index]
        for plan in variant.weekly_plans:
            for product_id in product_ids:
                rows.append([
                    variant_name,
                    plan.week + 1,
                    product_id,
                    f"{plan.quantities.get(product_id, 0.0):.6f}",
                ])
    _add_exact_value_table(
        axis,
        ("Вариант", "Неделя", "Продукт", "Выпуск, ед."),
        rows,
    )
    _save_or_show(figure, output_path)
    return figure


def plot_inventory_levels(
    result: OptimizationResult | Sequence[OptimizationResult],
    output_path: str | None = None,
    enterprise: Enterprise | None = None,
    *,
    labels: Sequence[str] | None = None,
) -> Any:
    """Построить динамику запасов и линию вместимости склада.

    Args:
        result: Результат оптимизации или список сравниваемых результатов.
        output_path: Необязательный путь сохранения PNG.
        enterprise: Модель для списка продуктов, горизонта и вместимости склада.
        labels: Названия вариантов при сравнении нескольких результатов.

    Returns:
        Объект `matplotlib.figure.Figure`.

    Raises:
        ValueError: Если список результатов или названия вариантов некорректны.
        OSError: Если график невозможно сохранить по заданному пути.
    """
    import matplotlib.pyplot as plt

    variants = _results(result)
    names = labels or [f"Вариант {index + 1}" for index in range(len(variants))]
    if len(names) != len(variants):
        raise ValueError("Количество названий вариантов должно совпадать с количеством результатов.")
    product_ids = (
        [product.id for product in enterprise.products]
        if enterprise is not None
        else list(dict.fromkeys(
            product_id
            for variant in variants
            for product_id in variant.inventories
        ))
    )
    figure, axis = plt.subplots(figsize=(10, 6))
    for variant_index, variant in enumerate(variants):
        for product_id in product_ids:
            quantities = variant.inventories.get(product_id, [])
            weeks = list(range(1, len(quantities) + 1))
            label = product_id
            if len(variants) > 1:
                label = f"{names[variant_index]}: {product_id}"
            axis.plot(
                weeks,
                quantities,
                marker="o",
                linestyle="-" if variant_index == 0 else "--",
                label=label,
            )
    if enterprise is not None:
        horizon = enterprise.planning_horizon
        axis.axhline(
            enterprise.warehouse.capacity,
            color="black",
            linestyle=":",
            linewidth=2,
            label=f"Вместимость склада: {enterprise.warehouse.capacity:.2f}",
        )
        axis.set_xlim(1, horizon)

    axis.set_title("Динамика складских запасов")
    axis.set_xlabel("Неделя")
    axis.set_ylabel("Запасы, ед.")
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=2)

    rows = []
    for variant_index, variant in enumerate(variants):
        for product_id in product_ids:
            for week_index, quantity in enumerate(
                variant.inventories.get(product_id, []),
                start=1,
            ):
                rows.append([
                    names[variant_index],
                    week_index,
                    product_id,
                    f"{quantity:.6f}",
                ])
    _add_exact_value_table(
        axis,
        ("Вариант", "Неделя", "Продукт", "Запас, ед."),
        rows,
    )
    _save_or_show(figure, output_path)
    return figure


def plot_resource_utilization(
    result: OptimizationResult | Sequence[OptimizationResult],
    output_path: str | None = None,
    enterprise: Enterprise | None = None,
    *,
    labels: Sequence[str] | None = None,
) -> Any:
    """Сравнить суммарный расход ресурсов и доступную мощность.

    Args:
        result: Результат оптимизации или список сравниваемых результатов.
        output_path: Необязательный путь сохранения PNG.
        enterprise: Модель для расчёта суммарной доступной мощности; если
            отсутствует, доступные значения будут показаны как нулевые.
        labels: Названия результатов; функция отображает первый вариант.

    Returns:
        Объект `matplotlib.figure.Figure`.

    Raises:
        ValueError: Если переданы пустые или некорректные результаты.
        OSError: Если график невозможно сохранить по заданному пути.

    Notes:
        При передаче нескольких вариантов график ресурсов показывает первый
        вариант; другие производственные графики поддерживают сравнение линий.
    """
    import matplotlib.pyplot as plt

    variants = _results(result)
    names = labels or [f"Вариант {index + 1}" for index in range(len(variants))]
    if enterprise is None:
        resource_ids = [
            resource_id
            for plan in variants[0].weekly_plans
            for resource_id in plan.resource_usage
        ]
        resource_ids = list(dict.fromkeys(resource_ids))
        used = {
            resource_id: sum(
                plan.resource_usage.get(resource_id, 0.0)
                for plan in variants[0].weekly_plans
            )
            for resource_id in resource_ids
        }
        capacity = {resource_id: 0.0 for resource_id in resource_ids}
    else:
        resource_ids = [resource.id for resource in enterprise.resources]
        capacity = {
            resource.id: resource.weekly_capacity * enterprise.planning_horizon
            for resource in enterprise.resources
        }
        used = {
            resource_id: sum(
                plan.resource_usage.get(resource_id, 0.0)
                for plan in variants[0].weekly_plans
            )
            for resource_id in resource_ids
        }

    figure, axis = plt.subplots(figsize=(10, 6))
    positions = range(len(resource_ids))
    axis.bar(
        [position - 0.18 for position in positions],
        [used[resource_id] for resource_id in resource_ids],
        width=0.36,
        label="Использовано",
    )
    axis.bar(
        [position + 0.18 for position in positions],
        [capacity[resource_id] for resource_id in resource_ids],
        width=0.36,
        label="Доступно",
        alpha=0.55,
    )
    axis.set_xticks(list(positions), resource_ids)
    axis.set_title("Использование производственных ресурсов")
    axis.set_xlabel("Ресурс")
    axis.set_ylabel("Использовано и доступно за весь горизонт")
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()

    rows = [
        [
            names[0],
            resource_id,
            f"{used[resource_id]:.6f}",
            f"{capacity[resource_id]:.6f}",
        ]
        for resource_id in resource_ids
    ]
    _add_exact_value_table(
        axis,
        ("Вариант", "Ресурс", "Использовано", "Доступно"),
        rows,
    )
    _save_or_show(figure, output_path)
    return figure


def plot_profit_cost_structure(
    result: OptimizationResult,
    output_path: str | None = None,
    enterprise: Enterprise | None = None,
) -> Any:
    """Показать выручку, затраты и стоимость неудовлетворённого спроса.

    Штраф оценивается как недополученная выручка при наличии модели
    предприятия; он не входит в целевую функцию оптимизатора.

    Args:
        result: Итоговые агрегированные финансовые показатели.
        output_path: Необязательный путь сохранения PNG.
        enterprise: Модель для вычисления недополученной выручки; без неё
            соответствующий показатель равен нулю.

    Returns:
        Объект `matplotlib.figure.Figure`.

    Raises:
        OSError: Если график невозможно сохранить по заданному пути.
    """
    import matplotlib.pyplot as plt

    revenue = getattr(result, "total_revenue", 0.0)
    production = getattr(result, "total_production_cost", 0.0)
    holding = getattr(result, "total_holding_cost", 0.0)
    setup = getattr(result, "total_setup_cost", 0.0)
    unmet_penalty = 0.0
    if enterprise is not None:
        unmet_penalty = sum(
            max(
                0.0,
                (
                    product.demand_by_week[plan.week]
                    if plan.week < len(product.demand_by_week)
                    else 0.0
                )
                - plan.sales.get(product.id, 0.0),
            )
            * product.unit_price
            for product in enterprise.products
            for plan in result.weekly_plans
        )

    figure, axis = plt.subplots(figsize=(10, 6))
    labels = [
        "Выручка",
        "Производственные затраты",
        "Хранение",
        "Перенастройка",
        "Штраф за неудовлетворённый спрос",
    ]
    values = [revenue, production, holding, setup, unmet_penalty]
    colors = ["#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#7f7f7f"]
    axis.barh(labels, values, color=colors)
    axis.set_title("Структура выручки и производственных затрат")
    axis.set_xlabel("Стоимость, условные единицы")
    axis.grid(True, axis="x", alpha=0.25)
    axis.axvline(0, color="black", linewidth=0.8)

    rows = [[label, _money(value)] for label, value in zip(labels, values)]
    rows.append(["Итоговая прибыль", _money(result.total_profit)])
    _add_exact_value_table(axis, ("Показатель", "Точное значение"), rows)
    _save_or_show(figure, output_path)
    return figure


def plot_demand_vs_sales(
    result: OptimizationResult,
    enterprise: Enterprise,
    output_path: str | None = None,
) -> Any:
    """Сравнить недельный спрос и фактические продажи по продуктам.

    Args:
        result: Итоговые недельные планы с рассчитанными продажами.
        enterprise: Модель с недельным спросом и плановым горизонтом.
        output_path: Необязательный путь сохранения PNG.

    Returns:
        Объект `matplotlib.figure.Figure`.

    Raises:
        OSError: Если график невозможно сохранить по заданному пути.
    """
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(11, 6))
    offsets = range(len(enterprise.products))
    width = 0.38
    rows = []
    for product_index, product in enumerate(enterprise.products):
        weeks = list(range(1, enterprise.planning_horizon + 1))
        demand = [
            product.demand_by_week[week]
            if week < len(product.demand_by_week)
            else 0.0
            for week in range(enterprise.planning_horizon)
        ]
        sales = [
            plan.sales.get(product.id, 0.0)
            for plan in result.weekly_plans
        ]
        x_positions = [
            week_index + (product_index - len(enterprise.products) / 2) * 0.08
            for week_index in weeks
        ]
        axis.plot(
            x_positions,
            demand,
            marker="o",
            linestyle="--",
            label=f"{product.id}: спрос",
        )
        axis.plot(
            x_positions,
            sales,
            marker="s",
            linestyle="-",
            label=f"{product.id}: продажи",
        )
        for week, demand_value, sales_value in zip(weeks, demand, sales):
            rows.append([
                week,
                product.id,
                f"{demand_value:.6f}",
                f"{sales_value:.6f}",
            ])

    axis.set_title("Сравнение спроса и фактических продаж")
    axis.set_xlabel("Неделя")
    axis.set_ylabel("Объём, ед.")
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=2)
    _add_exact_value_table(
        axis,
        ("Неделя", "Продукт", "Спрос, ед.", "Продажи, ед."),
        rows,
    )
    _save_or_show(figure, output_path)
    return figure


def plot_simplex_convergence(simplex_result: Any, output_path: str | None = None) -> Any:
    """Показать историю целевой функции симплекс-метода.

    Args:
        simplex_result: Результат с итоговым значением и историей итераций.
        output_path: Необязательный путь сохранения PNG.

    Returns:
        Объект `matplotlib.figure.Figure`.

    Raises:
        OSError: Если график невозможно сохранить по заданному пути.
    """
    import matplotlib.pyplot as plt

    history = getattr(simplex_result, "history", ())
    iterations = [0] + [entry.number for entry in history]
    objective = [0.0]
    if history:
        objective = [float(history[0].objective_value)] * 1
        objective = [
            float(
                getattr(history[index - 1], "objective_value", 0.0)
            )
            for index in range(1, len(iterations))
        ]
        objective = [objective[0]] + objective
    objective = objective[:len(iterations)]
    if len(objective) < len(iterations):
        objective.extend([float(simplex_result.objective_value)] * (
            len(iterations) - len(objective)
        ))

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(iterations, objective, marker="o", linewidth=2)
    axis.set_title("Сходимость целевой функции симплекс-метода")
    axis.set_xlabel("Номер итерации")
    axis.set_ylabel("Целевая функция")
    axis.grid(True, alpha=0.25)

    rows = [
        [iteration, f"{value:.10f}"]
        for iteration, value in zip(iterations, objective)
    ]
    _add_exact_value_table(
        axis,
        ("Итерация", "Целевая функция"),
        rows,
    )
    _save_or_show(figure, output_path)
    return figure


def plot_simplex_tableau(simplex_result: Any, output_path: str | None = None) -> Any:
    """Показать табличную сводку последних симплекс-итераций.

    Для каждой итерации показываются входящая/выходящая переменные, значение
    целевой функции и первые значения правой части таблицы.

    Args:
        simplex_result: Результат симплекс-решения с историей таблиц.
        output_path: Необязательный путь сохранения PNG.

    Returns:
        Объект `matplotlib.figure.Figure`.

    Raises:
        OSError: Если график невозможно сохранить по заданному пути.

    Notes:
        Для компактности отображаются не более восьми последних итераций и
        первых восьми значений правой части каждой таблицы.
    """
    import matplotlib.pyplot as plt

    history = getattr(simplex_result, "history", ())
    if not history:
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.axis("off")
        axis.text(
            0.5,
            0.5,
            "Симплекс-итерации отсутствуют",
            ha="center",
            va="center",
        )
        _save_or_show(figure, output_path)
        return figure

    entries = list(history)[-8:]
    rows = []
    for entry in entries:
        tableau = entry.tableau
        row_values = [
            f"{float(value):.6f}"
            for value in tableau[:, -1][:8]
        ]
        rows.append([
            entry.number,
            entry.entering_variable,
            entry.leaving_variable,
            f"{entry.objective_value:.6f}",
            ", ".join(row_values),
        ])

    figure, axis = plt.subplots(
        figsize=(14, max(7.0, 5.0 + len(rows) * 0.22)),
    )
    axis.axis("off")
    axis.set_title("Таблица ключевых симплекс-итераций")
    table = axis.table(
        cellText=rows,
        colLabels=[
            "Итерация",
            "Входящий столбец",
            "Выходящая строка",
            "Целевая функция",
            "Правая часть (первые значения)",
        ],
        loc="upper left",
        bbox=[0.03, 0.05, 0.94, 0.82],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.35)
    _save_or_show(figure, output_path)
    return figure


def plot_genetic_convergence(genetic_result: Any, output_path: str | None = None) -> Any:
    """Показать динамику стоимости переналадок по поколениям ГА.

    Fitness алгоритма равен отрицательной стоимости, поэтому отображаемые
    линии имеют обратный знак и показывают стоимость минимизации.

    Args:
        genetic_result: Результат ГА с историей поколений.
        output_path: Необязательный путь сохранения PNG.

    Returns:
        Объект `matplotlib.figure.Figure`.

    Raises:
        OSError: Если график невозможно сохранить по заданному пути.
    """
    import matplotlib.pyplot as plt

    history = list(getattr(genetic_result, "history", ()) or ())
    if history:
        generations = [entry.generation for entry in history]
        best_cost = [-float(entry.best_fitness) for entry in history]
        average_cost = [
            -float(entry.average_fitness)
            if getattr(entry, "average_fitness", None) is not None
            else float("nan")
            for entry in history
        ]
        worst_cost = [
            -float(entry.worst_fitness)
            if getattr(entry, "worst_fitness", None) is not None
            else float("nan")
            for entry in history
        ]
    else:
        generations = [0]
        best_cost = [-float(getattr(genetic_result, "fitness", 0.0))]
        average_cost = [best_cost[0]]
        worst_cost = [best_cost[0]]

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(generations, best_cost, marker="o", linewidth=2, label="Лучшая")
    if any(value == value for value in average_cost):
        axis.plot(generations, average_cost, marker="x", linestyle="--", label="Средняя")
    if any(value == value for value in worst_cost):
        axis.plot(generations, worst_cost, linestyle=":", alpha=0.7, label="Худшая")
    axis.set_title("Сходимость генетического алгоритма")
    axis.set_xlabel("Номер поколения")
    axis.set_ylabel("Стоимость перенастройки")
    axis.grid(True, alpha=0.25)
    axis.legend()

    rows = [
        [
            generation,
            _money(best),
            _money(average) if average == average else "-",
            _money(worst) if worst == worst else "-",
        ]
        for generation, best, average, worst in zip(
            generations,
            best_cost,
            average_cost,
            worst_cost,
        )
    ]
    _add_exact_value_table(
        axis,
        ("Поколение", "Лучшее", "Среднее", "Худшее"),
        rows,
    )
    _save_or_show(figure, output_path)
    return figure


def plot_batch_sequence(genetic_result: Any, output_path: str | None = None) -> Any:
    """Показать порядок и объём каждой найденной партии.

    Args:
        genetic_result: Подробный результат ГА либо объект с атрибутом
            `sequence` или `batch_sequence`.
        output_path: Необязательный путь сохранения PNG.

    Returns:
        Объект `matplotlib.figure.Figure`.

    Raises:
        OSError: Если график невозможно сохранить по заданному пути.
    """
    import matplotlib.pyplot as plt

    sequence = getattr(genetic_result, "sequence", ())
    if not sequence:
        sequence = tuple(getattr(genetic_result, "batch_sequence", ()) or ())

    figure, axis = plt.subplots(figsize=(12, 4))
    axis.set_ylim(-0.5, 0.5)
    axis.set_yticks([0], ["Последовательность"])
    for index, batch in enumerate(sequence):
        product_id = getattr(batch, "product_id", str(batch))
        quantity = getattr(batch, "quantity", 1.0)
        axis.broken_barh(
            [(index, 0.9)],
            (-0.18, 0.36),
            facecolors=f"C{index % 10}",
        )
        axis.text(
            index + 0.45,
            0,
            f"{product_id}\n{float(quantity):.2f}",
            ha="center",
            va="center",
            fontsize=9,
        )
    axis.set_xticks(range(len(sequence)))
    axis.set_xlim(-0.2, max(1, len(sequence)))
    axis.set_xlabel("Позиция партии")
    axis.set_title("Оптимальная последовательность партий")
    axis.grid(True, axis="x", alpha=0.25)
    _save_or_show(figure, output_path)
    return figure


def plot_bellman_values(bellman_optimizer: Any, output_path: str | None = None) -> Any:
    """Показать наибольшие сохранённые значения Беллмана по неделям.

    Args:
        bellman_optimizer: Оптимизатор с заполненным словарём `value_function`.
        output_path: Необязательный путь сохранения PNG.

    Returns:
        Объект `matplotlib.figure.Figure`.

    Raises:
        OSError: Если график невозможно сохранить по заданному пути.

    Notes:
        Для каждого этапа выбирается максимальное значение среди посещённых
        состояний; это сводный график, не траектория единственного состояния.
    """
    import matplotlib.pyplot as plt

    value_function = getattr(bellman_optimizer, "value_function", {})
    grouped: dict[int, list[float]] = {}
    for state_key, value in value_function.items():
        if not isinstance(state_key, tuple) or len(state_key) < 2:
            continue
        week = int(state_key[0])
        grouped.setdefault(week, []).append(float(value))

    weeks = sorted(grouped)
    values = [
        max(grouped[week])
        for week in weeks
    ]
    figure, axis = plt.subplots(figsize=(10, 6))
    if weeks:
        axis.plot(weeks, values, marker="o", linewidth=2)
    else:
        axis.text(
            0.5,
            0.5,
            "Значения функции Беллмана отсутствуют",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    axis.set_title("Максимум функции Беллмана по этапам")
    axis.set_xlabel("Этап (номер недели)")
    axis.set_ylabel("Оптимальная стоимость / прибыль")
    axis.grid(True, alpha=0.25)

    rows = [
        [week, f"{value:.10f}", len(grouped[week])]
        for week, value in zip(weeks, values)
    ]
    _add_exact_value_table(
        axis,
        ("Этап", "Максимальное значение", "Число состояний"),
        rows,
    )
    _save_or_show(figure, output_path)
    return figure


def plot_bellman_actions(
    bellman_optimizer: Any,
    enterprise: Enterprise | None = None,
    output_path: str | None = None,
) -> Any:
    """Показать табличную сводку оптимальных действий Беллмана.

    Args:
        bellman_optimizer: Оптимизатор с заполненным словарём `optimal_actions`.
        enterprise: Модель предприятия для контекста вызова; содержимое
            таблицы формируется из сохранённых данных оптимизатора.
        output_path: Необязательный путь сохранения PNG.

    Returns:
        Объект `matplotlib.figure.Figure`.

    Raises:
        OSError: Если таблицу невозможно сохранить по заданному пути.

    Notes:
        Для сохранения читаемости выводятся первые 30 состояний.
    """
    import matplotlib.pyplot as plt

    actions = getattr(bellman_optimizer, "optimal_actions", {})
    rows = []
    for state_key, plan in actions.items():
        if not isinstance(state_key, tuple) or len(state_key) < 3:
            continue
        week = int(state_key[0])
        stock = tuple(state_key[1])
        last_product = state_key[2] if state_key[2] is not None else "-"
        quantities = ", ".join(
            f"{product_id}={quantity:.6f}"
            for product_id, quantity in plan.quantities.items()
            if quantity != 0
        ) or "нет выпуска"
        rows.append([
            week + 1,
            str(stock),
            str(last_product),
            quantities,
            f"{plan.profit:.6f}",
        ])
    rows.sort(key=lambda row: row[0])

    figure, axis = plt.subplots(
        figsize=(14, max(7.0, 5.0 + len(rows) * 0.22)),
    )
    axis.axis("off")
    axis.set_title("Таблица оптимальных действий Беллмана")
    if rows:
        table = axis.table(
            cellText=rows[:30],
            colLabels=[
                "Неделя",
                "Состояние запасов",
                "Последняя партия",
                "Производство",
                "Прибыль",
            ],
            loc="upper left",
            bbox=[0.03, 0.05, 0.94, 0.82],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.0, 1.35)
    else:
        axis.text(
            0.5,
            0.5,
            "Оптимальные действия отсутствуют",
            ha="center",
            va="center",
        )
    _save_or_show(figure, output_path)
    return figure


def export_visualization_data(
    result: OptimizationResult,
    enterprise: Enterprise,
    output_directory: str,
) -> list[str]:
    """Экспортировать точные исходные значения графиков в CSV.

    Args:
        result: Итог оптимизации без округления значений.
        enterprise: Модель со спросом, ресурсами и параметрами склада.
        output_directory: Каталог для создания CSV-файлов.

    Returns:
        Список путей пяти созданных CSV-файлов.

    Raises:
        OSError: Если невозможно создать каталог или записать таблицы.
    """
    import csv

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    exported: list[str] = []

    def write_csv(filename: str, headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
        """Записать таблицу CSV и добавить созданный путь к отчёту.

        Args:
            filename: Имя CSV-файла внутри каталога экспорта.
            headers: Заголовки таблицы.
            rows: Строки таблицы.
        """
        path = directory / filename
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(headers)
            writer.writerows(rows)
        exported.append(str(path))

    write_csv(
        "production.csv",
        ("week", "product_id", "quantity"),
        [
            (plan.week + 1, product_id, plan.quantities.get(product_id, 0.0))
            for plan in result.weekly_plans
            for product_id in [product.id for product in enterprise.products]
        ],
    )
    write_csv(
        "inventory.csv",
        ("week", "product_id", "quantity"),
        [
            (
                week_index,
                product_id,
                quantity,
            )
            for product_id, quantities in result.inventories.items()
            for week_index, quantity in enumerate(quantities, start=1)
        ],
    )
    write_csv(
        "demand_sales.csv",
        ("week", "product_id", "demand", "sales"),
        [
            (
                week,
                product.id,
                product.demand_by_week[week - 1]
                if week - 1 < len(product.demand_by_week)
                else 0.0,
                result.weekly_plans[week - 1].sales.get(product.id, 0.0),
            )
            for product in enterprise.products
            for week in range(1, enterprise.planning_horizon + 1)
        ],
    )
    write_csv(
        "resource_usage.csv",
        ("week", "resource_id", "used", "available"),
        [
            (
                plan.week + 1,
                resource.id,
                plan.resource_usage.get(resource.id, 0.0),
                resource.weekly_capacity,
            )
            for plan in result.weekly_plans
            for resource in enterprise.resources
        ],
    )
    unmet_demand_penalty = sum(
        max(
            0.0,
            (
                product.demand_by_week[plan.week]
                if plan.week < len(product.demand_by_week)
                else 0.0
            )
            - plan.sales.get(product.id, 0.0),
        )
        * product.unit_price
        for product in enterprise.products
        for plan in result.weekly_plans
    )
    write_csv(
        "profit_cost.csv",
        ("indicator", "value"),
        [
            ("profit", result.total_profit),
            ("cost", result.total_cost),
            ("revenue", result.total_revenue),
            ("production_cost", result.total_production_cost),
            ("setup_cost", result.total_setup_cost),
            ("holding_cost", result.total_holding_cost),
            ("unmet_demand_penalty", unmet_demand_penalty),
        ],
    )
    return exported


def create_visualization_report(
    enterprise: Enterprise,
    result: OptimizationResult,
    output_directory: str,
) -> list[str]:
    """Создать отчёт PNG-графиков и CSV-таблиц производственного результата.

    Args:
        enterprise: Модель предприятия для ограничений и сравнения со спросом.
        result: Результат сквозной оптимизации.
        output_directory: Каталог для создаваемых файлов отчёта.

    Returns:
        Список путей к шести PNG-графикам и пяти CSV-файлам.

    Raises:
        OSError: Если каталог или любой файл отчёта невозможно создать.
    """
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    exports = [
        str(directory / "production.png"),
        str(directory / "inventory.png"),
        str(directory / "resource_utilization.png"),
        str(directory / "profit_cost.png"),
        str(directory / "demand_sales.png"),
        str(directory / "batch_sequence.png"),
    ]
    plot_production_plan(result, exports[0], enterprise)
    plot_inventory_levels(result, exports[1], enterprise)
    plot_resource_utilization(result, exports[2], enterprise)
    plot_profit_cost_structure(result, exports[3], enterprise)
    plot_demand_vs_sales(result, enterprise, exports[4])
    plot_batch_sequence(
        type("BatchContainer", (), {"sequence": result.batch_sequence})(),
        exports[5],
    )
    exports.extend(export_visualization_data(result, enterprise, output_directory))
    return exports
