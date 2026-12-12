"""Точка входа командной строки для оптимизации производства."""

import argparse
from contextlib import nullcontext
import sys

if __package__:
    from .calculation_journal import CalculationJournal
    from .data_loader import load_enterprise
    from .optimizer import ProductionOptimizer
else:
    from calculation_journal import CalculationJournal
    from data_loader import load_enterprise
    from optimizer import ProductionOptimizer


def build_argument_parser() -> argparse.ArgumentParser:
    """Создать парсер аргументов запуска приложения.

    Returns:
        Парсер с путями входных данных и результата, seed и каталогом графиков.
    """
    parser = argparse.ArgumentParser(
        description="Сквозная оптимизация производственного плана."
    )
    parser.add_argument("input", help="Путь к JSON-файлу предприятия.")
    parser.add_argument(
        "--output",
        default="optimization_results.json",
        help="Путь для сохранения результата (по умолчанию: %(default)s).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Фиксированное начальное значение для генетического алгоритма.",
    )
    parser.add_argument(
        "--plots",
        default=None,
        help="Каталог для графиков и числовых CSV-таблиц.",
    )
    parser.add_argument(
        "--log",
        default=None,
        help="Путь к JSONL-журналу промежуточных вычислений.",
    )
    return parser


def run_optimization(
    input_path: str,
    seed: int | None = None,
    output_path: str = "optimization_results.json",
    plots_directory: str | None = None,
    log_path: str | None = None,
) -> int:
    """Выполнить оптимизацию и сохранить результат и необязательный отчёт.

    Args:
        input_path: Путь к JSON-файлу предприятия.
        seed: Необязательный seed генетического алгоритма.
        output_path: Путь выходного JSON-файла.
        plots_directory: Если задан, каталог для PNG-графиков и CSV-таблиц.
        log_path: Если задан, путь к JSONL-журналу промежуточных вычислений.

    Returns:
        Код завершения `0` после успешного сохранения.

    Raises:
        OSError: Если невозможно прочитать или записать указанный файл.
        ValueError: Если входные данные некорректны или оптимизация не может
            построить допустимое решение.
    """
    journal_context = (
        CalculationJournal(log_path)
        if log_path is not None
        else nullcontext()
    )
    with journal_context as journal:
        if journal is not None:
            journal.record(
                "pipeline",
                "started",
                input_data={
                    "input_path": input_path,
                    "output_path": output_path,
                    "seed": seed,
                },
            )
        enterprise = load_enterprise(input_path)
        if journal is not None:
            journal.record(
                "data_loader",
                "enterprise_loaded",
                input_data={"input_path": input_path},
                output_data={
                    "planning_horizon": enterprise.planning_horizon,
                    "products": [
                        {
                            "id": product.id,
                            "demand_by_week": product.demand_by_week,
                        }
                        for product in enterprise.products
                    ],
                    "resource_ids": [
                        resource.id for resource in enterprise.resources
                    ],
                    "equipment_ids": [
                        equipment.id for equipment in enterprise.equipment
                    ],
                    "warehouse_capacity": enterprise.warehouse.capacity,
                    "initial_inventory": enterprise.initial_inventory,
                },
            )
        optimizer = ProductionOptimizer()
        result = optimizer.optimize(enterprise, seed=seed, journal=journal)
        optimizer.save_results(result, output_path)
        if journal is not None:
            journal.record(
                "pipeline",
                "result_saved",
                output_data={
                    "output_path": output_path,
                    "total_profit": result.total_profit,
                    "total_cost": result.total_cost,
                },
            )
        if plots_directory:
            if __package__:
                from .visualization import create_visualization_report
            else:
                from visualization import create_visualization_report
            create_visualization_report(
                enterprise,
                result,
                plots_directory,
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Разобрать CLI-аргументы, запустить оптимизацию и сообщить об ошибках.

    Args:
        argv: Аргументы командной строки; `None` означает `sys.argv`.

    Returns:
        Код завершения `0` при успехе и `2` при ошибке ввода-вывода или данных.

    Raises:
        SystemExit: Может возникнуть у `argparse` при `--help` или ошибке
            разбора аргументов.
    """
    arguments = build_argument_parser().parse_args(argv)
    try:
        return run_optimization(
            arguments.input,
            seed=arguments.seed,
            output_path=arguments.output,
            plots_directory=arguments.plots,
            log_path=arguments.log,
        )
    except (OSError, ValueError) as error:
        print(f"Ошибка оптимизации: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
