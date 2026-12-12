"""Точка входа командной строки для оптимизации производства."""

import argparse
import sys

if __package__:
    from .data_loader import load_enterprise
    from .optimizer import ProductionOptimizer
else:
    from data_loader import load_enterprise
    from optimizer import ProductionOptimizer


def build_argument_parser() -> argparse.ArgumentParser:
    """Создать анализатор аргументов командной строки."""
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
    return parser


def run_optimization(
    input_path: str,
    seed: int | None = None,
    output_path: str = "optimization_results.json",
    plots_directory: str | None = None,
) -> int:
    """Загрузить исходные данные, выполнить оптимизацию и сохранить результат."""
    enterprise = load_enterprise(input_path)
    optimizer = ProductionOptimizer()
    result = optimizer.optimize(enterprise, seed=seed)
    optimizer.save_results(result, output_path)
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
    """Разобрать аргументы командной строки и запустить приложение."""
    arguments = build_argument_parser().parse_args(argv)
    try:
        return run_optimization(
            arguments.input,
            seed=arguments.seed,
            output_path=arguments.output,
            plots_directory=arguments.plots,
        )
    except (OSError, ValueError) as error:
        print(f"Ошибка оптимизации: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
