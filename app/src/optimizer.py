"""Координатор этапов оптимизации производства."""

from dataclasses import asdict, replace
import json
from math import isclose, isfinite
from pathlib import Path

if __package__:
    from .bellman import DynamicProgrammingOptimizer
    from .calculation_journal import CalculationJournal
    from .genetic import GeneticAlgorithm, GeneticAlgorithmConfig
    from .models import (
        Enterprise,
        OptimizationResult,
        ProductionBatch,
        WeeklyProductionPlan,
    )
    from .numeric import FEASIBILITY_TOLERANCE, OBJECTIVE_TOLERANCE
    from .simplex import SimplexOptimizer
else:
    from bellman import DynamicProgrammingOptimizer
    from calculation_journal import CalculationJournal
    from genetic import GeneticAlgorithm, GeneticAlgorithmConfig
    from models import (
        Enterprise,
        OptimizationResult,
        ProductionBatch,
        WeeklyProductionPlan,
    )
    from numeric import FEASIBILITY_TOLERANCE, OBJECTIVE_TOLERANCE
    from simplex import SimplexOptimizer


class ProductionOptimizer:
    """Координирует этапы сквозной производственной оптимизации.

    Симплекс формирует недельные планы, генетический алгоритм упорядочивает
    их партии, а динамическое программирование выбирает действия на всём
    горизонте с учётом запасов и переналадок.

    Attributes:
        _holding_costs: Переопределённые затраты хранения или `None`, если
            используются значения из модели предприятия.
        _genetic_config: Конфигурация поиска порядка партий.
        _simplex: Экземпляр недельного симплекс-оптимизатора.

    Args:
        holding_costs: Необязательные затраты хранения на единицу продукта.
        genetic_config: Необязательная конфигурация генетического алгоритма.

    Raises:
        TypeError: Если задана конфигурация неверного типа.
    """

    def __init__(
        self,
        *,
        holding_costs: dict[str, float] | None = None,
        genetic_config: GeneticAlgorithmConfig | None = None,
    ) -> None:
        """Настроить алгоритмы, используемые координатором.

        Args:
            holding_costs: Переопределение стоимости хранения по продуктам.
            genetic_config: Параметры популяции, операторов и остановки ГА.

        Raises:
            TypeError: Если `genetic_config` не является
                `GeneticAlgorithmConfig`.
        """
        if genetic_config is not None and not isinstance(
            genetic_config,
            GeneticAlgorithmConfig,
        ):
            raise TypeError("genetic_config должен быть GeneticAlgorithmConfig.")
        self._holding_costs = (
            None if holding_costs is None else dict(holding_costs)
        )
        self._genetic_config = genetic_config or GeneticAlgorithmConfig(
            population_size=30,
            generations=50,
            crossover_rate=0.9,
            mutation_rate=0.2,
        )
        self._simplex = SimplexOptimizer()

    def optimize(
        self,
        enterprise: Enterprise,
        initial_inventory: dict[str, float] | None = None,
        *,
        seed: int | None = None,
        journal: CalculationJournal | None = None,
    ) -> OptimizationResult:
        """Выполнить сквозную оптимизацию на всём горизонте предприятия.

        Для каждой недели симплекс строит допустимые планы с пятью
        производственными приоритетами. Генетический алгоритм упорядочивает
        партии каждого плана, а Беллман выбирает стратегию по суммарной
        фактической прибыли с учётом текущих запасов и переналадок.

        Args:
            enterprise: Проверенная модель предприятия.
            initial_inventory: Запасы перед первой неделей, в единицах
                продукции; `None` использует `enterprise.initial_inventory`.
            seed: Целочисленный seed генетического алгоритма для
                воспроизводимого упорядочивания партий.

        Returns:
            Итоговый план по неделям с продажами, остатками и затратами.

        Raises:
            ValueError: Если параметры предприятия, seed или запасы
                некорректны либо не найден допустимый план.
            RuntimeError: Если проверка согласованности результата не пройдена.
            UnboundedProblemError: Если недельная целевая функция не ограничена.
            IterationLimitError: Если симплекс исчерпал лимит итераций.

        Examples:
            >>> enterprise = load_enterprise("app/data/enterprise.json")
            >>> result = ProductionOptimizer().optimize(enterprise, seed=42)
        """
        if seed is not None and (
            not isinstance(seed, int) or isinstance(seed, bool)
        ):
            raise ValueError("Начальное значение генератора должно быть целым числом.")
        if not isinstance(enterprise, Enterprise):
            raise ValueError("enterprise должен быть экземпляром Enterprise.")
        if (
            not isinstance(enterprise.planning_horizon, int)
            or isinstance(enterprise.planning_horizon, bool)
            or enterprise.planning_horizon <= 0
        ):
            raise ValueError("Горизонт планирования должен быть положительным целым числом.")
        if initial_inventory is None:
            initial_inventory = dict(enterprise.initial_inventory)
        elif not isinstance(initial_inventory, dict):
            raise ValueError("Начальные запасы должны быть словарём product_id -> quantity.")
        else:
            initial_inventory = dict(initial_inventory)
        if journal is not None:
            journal.record(
                "optimizer",
                "optimization_started",
                input_data={
                    "planning_horizon": enterprise.planning_horizon,
                    "initial_inventory": initial_inventory,
                    "seed": seed,
                    "product_ids": [product.id for product in enterprise.products],
                },
            )
        weekly_candidates: list[list[WeeklyProductionPlan]] = []
        for week in range(enterprise.planning_horizon):
            plans = self._simplex.optimize_week_alternatives(
                enterprise,
                week,
                available_inventory=initial_inventory if week == 0 else {},
                holding_costs=(
                    self._holding_costs
                    if self._holding_costs is not None
                    else enterprise.holding_costs
                ),
                journal=journal,
            )
            week_seed = (
                seed
                if seed is not None
                else self._genetic_config.seed
            )
            if week_seed is not None:
                week_seed += week
            for plan in plans:
                batches = [
                    ProductionBatch(
                        product_id=product_id,
                        quantity=float(quantity),
                    )
                    for product_id, quantity in plan.quantities.items()
                    if quantity > 0
                ]
                genetic = GeneticAlgorithm(
                    replace(self._genetic_config, seed=week_seed)
                )
                genetic_result = genetic.optimize_result(
                    enterprise,
                    batches,
                    journal=journal,
                    week=week,
                )
                plan.batch_sequence = list(genetic_result.sequence)
            weekly_candidates.append(plans)
            if journal is not None:
                journal.record(
                    "optimizer",
                    "weekly_candidates_built",
                    week=week,
                    input_data={
                        "available_inventory": (
                            initial_inventory if week == 0 else {}
                        )
                    },
                    output_data=plans,
                )

        bellman = DynamicProgrammingOptimizer(
            holding_costs=self._holding_costs,
            feasibility_tolerance=FEASIBILITY_TOLERANCE,
            objective_tolerance=OBJECTIVE_TOLERANCE,
        )
        result = bellman.optimize(
            enterprise,
            weekly_candidates,
            initial_inventory=initial_inventory,
            journal=journal,
        )
        self._validate_result(enterprise, result, initial_inventory, bellman)
        if journal is not None:
            journal.record(
                "optimizer",
                "result_validated",
                output_data={
                    "total_profit": result.total_profit,
                    "total_cost": result.total_cost,
                    "weekly_plans": result.weekly_plans,
                    "inventories": result.inventories,
                },
            )
        return result

    def save_results(self, result: OptimizationResult, output_path: str) -> None:
        """Сохранить результат в JSON с округлением только экспортной копии.

        Args:
            result: Итог оптимизации; объект в памяти не изменяется.
            output_path: Путь к JSON-файлу результата.

        Raises:
            TypeError: Если `result` не является `OptimizationResult`.
            OSError: Если невозможно создать каталог или записать файл.
        """
        if not isinstance(result, OptimizationResult):
            raise TypeError("result должен быть экземпляром OptimizationResult.")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as output_file:
            json.dump(
                self._format_result_for_export(result),
                output_file,
                ensure_ascii=False,
                indent=2,
            )
            output_file.write("\n")

    def _validate_result(
        self,
        enterprise: Enterprise,
        result: OptimizationResult,
        initial_inventory: dict[str, float],
        bellman: DynamicProgrammingOptimizer,
    ) -> None:
        """Повторно проверить ограничения и агрегаты восстановленного плана.

        Args:
            enterprise: Модель, по которой получено решение.
            result: Результат, который требуется проверить.
            initial_inventory: Запасы до первой недели.
            bellman: Оптимизатор, используемый для пересчёта переходов.

        Raises:
            RuntimeError: Если план, запасы, партии или агрегированные
                финансовые показатели не согласованы.
        """
        if len(result.weekly_plans) != enterprise.planning_horizon:
            raise RuntimeError("Итог содержит неверное число недельных планов.")
        expected_product_ids = {product.id for product in enterprise.products}
        if set(result.inventories) != expected_product_ids or any(
            len(result.inventories[product_id]) != enterprise.planning_horizon
            for product_id in expected_product_ids
        ):
            raise RuntimeError("Массивы остатков не соответствуют горизонту планирования.")

        stock = {
            product.id: float(initial_inventory.get(product.id, 0.0))
            for product in enterprise.products
        }
        last_product_id: str | None = None
        expected_batches: list[ProductionBatch] = []
        total_profit = 0.0
        total_cost = 0.0

        for week, plan in enumerate(result.weekly_plans):
            if plan.week != week:
                raise RuntimeError("Недельные планы результата расположены неверно.")
            if plan.batch_sequence is None:
                raise RuntimeError("Итоговый план не содержит порядка партий.")
            self._assert_batches_match_plan(enterprise, plan)

            expected_resource_usage = {
                resource.id: sum(
                    product.resource_requirements.get(resource.id, 0.0)
                    * plan.quantities.get(product.id, 0.0)
                    for product in enterprise.products
                )
                for resource in enterprise.resources
            }
            if any(
                not self._close(plan.resource_usage.get(resource_id, 0.0), usage)
                for resource_id, usage in expected_resource_usage.items()
            ):
                raise RuntimeError("Расход ресурсов в итоговом плане не согласован.")
            total_equipment_capacity = sum(
                equipment.weekly_capacity for equipment in enterprise.equipment
            )
            expected_utilization = (
                100.0
                * sum(plan.quantities.values())
                / total_equipment_capacity
                if total_equipment_capacity > 0
                else 0.0
            )
            expected_defect_rates = {
                product.id: product.defect_rate for product in enterprise.products
            }
            if not self._close(
                plan.equipment_utilization_percent,
                expected_utilization,
            ) or plan.defect_rates != expected_defect_rates:
                raise RuntimeError("Показатели брака/загрузки оборудования не согласованы.")

            transition = bellman.calculate_transition_details(
                enterprise,
                week,
                stock,
                plan,
                last_product_id=last_product_id,
            )
            if not self._close(plan.profit, transition.profit):
                raise RuntimeError("Прибыль недельного плана не согласована.")
            if not self._close(plan.revenue, transition.revenue):
                raise RuntimeError("Выручка недельного плана не согласована.")
            if not self._close(
                plan.production_cost,
                transition.production_cost,
            ) or not self._close(plan.setup_cost, transition.setup_cost) or not self._close(
                plan.holding_cost,
                transition.holding_cost,
            ):
                raise RuntimeError("Разбивка затрат недельного плана не согласована.")
            if set(plan.sales) != expected_product_ids:
                raise RuntimeError("Продажи недельного плана заданы некорректно.")
            for product in enterprise.products:
                actual_inventory = result.inventories[product.id][week]
                if not self._close(
                    actual_inventory,
                    transition.next_inventory[product.id],
                ):
                    raise RuntimeError("Запасы в итоговом плане не согласованы.")
                if not self._close(plan.sales[product.id], transition.sales[product.id]):
                    raise RuntimeError("Объём продаж недельного плана не согласован.")
            total_profit += transition.profit
            total_cost += transition.total_cost
            expected_batches.extend(plan.batch_sequence)
            if plan.batch_sequence:
                last_product_id = plan.batch_sequence[-1].product_id
            stock = transition.next_inventory

        if result.batch_sequence != expected_batches:
            raise RuntimeError("Общая последовательность партий не согласована.")
        expected_sales = {
            product_id: sum(plan.sales[product_id] for plan in result.weekly_plans)
            for product_id in expected_product_ids
        }
        if any(
            not self._close(result.total_sales.get(product_id, 0.0), sales)
            for product_id, sales in expected_sales.items()
        ):
            raise RuntimeError("Суммарные продажи не совпадают с недельными планами.")
        if not self._close(result.total_profit, total_profit):
            raise RuntimeError("Суммарная прибыль не совпадает с недельными планами.")
        if not self._close(result.total_cost, total_cost):
            raise RuntimeError("Суммарные затраты не совпадают с недельными планами.")
        for result_cost, expected_cost in (
            (
                result.total_production_cost,
                sum(plan.production_cost for plan in result.weekly_plans),
            ),
            (
                result.total_setup_cost,
                sum(plan.setup_cost for plan in result.weekly_plans),
            ),
            (
                result.total_holding_cost,
                sum(plan.holding_cost for plan in result.weekly_plans),
            ),
            (
                result.total_revenue,
                sum(plan.revenue for plan in result.weekly_plans),
            ),
        ):
            if not self._close(result_cost, expected_cost):
                raise RuntimeError("Итоговые показатели затрат/доходов не согласованы.")
        if not isfinite(result.elapsed_seconds) or result.elapsed_seconds < 0:
            raise RuntimeError("Время выполнения в итоговом результате некорректно.")

    @staticmethod
    def _assert_batches_match_plan(
        enterprise: Enterprise,
        plan: WeeklyProductionPlan,
    ) -> None:
        """Проверить соответствие суммарных партий выпуску недельного плана.

        Args:
            enterprise: Модель с перечнем продуктов.
            plan: План с количествами и порядком партий.

        Raises:
            RuntimeError: Если партия некорректна или объёмы партий не
                совпадают с выпуском по продуктам.
        """
        batch_totals = {product.id: 0.0 for product in enterprise.products}
        for batch in plan.batch_sequence or []:
            if (
                not isinstance(batch, ProductionBatch)
                or not isinstance(batch.product_id, str)
                or batch.product_id not in batch_totals
                or isinstance(batch.quantity, bool)
                or not isinstance(batch.quantity, (int, float))
                or not isfinite(batch.quantity)
                or batch.quantity <= 0
            ):
                raise RuntimeError("Недельный план содержит некорректную партию.")
            batch_totals[batch.product_id] += float(batch.quantity)
        if any(
            not ProductionOptimizer._close(
                batch_totals[product.id],
                float(plan.quantities.get(product.id, 0.0)),
            )
            for product in enterprise.products
        ):
            raise RuntimeError("Партии не соответствуют объёмам недельного плана.")

    @staticmethod
    def _close(first: float, second: float) -> bool:
        """Сравнить числа с установленным допуском целевой функции.

        Args:
            first: Первое сравниваемое значение.
            second: Второе сравниваемое значение.

        Returns:
            `True`, если значения близки с абсолютным или относительным
            допуском `OBJECTIVE_TOLERANCE`.
        """
        return isclose(first, second, rel_tol=OBJECTIVE_TOLERANCE, abs_tol=OBJECTIVE_TOLERANCE)

    @staticmethod
    def _format_result_for_export(result: OptimizationResult) -> dict[str, object]:
        """Подготовить округлённую копию результата для JSON-экспорта.

        Args:
            result: Исходный результат, значения которого останутся без
                изменений.

        Returns:
            Сериализуемый словарь с форматированными показателями.
        """
        payload = asdict(result)
        for plan in payload["weekly_plans"]:
            plan["quantities"] = {
                product_id: round(quantity)
                for product_id, quantity in plan["quantities"].items()
            }
            plan["sales"] = {
                product_id: round(quantity)
                for product_id, quantity in plan["sales"].items()
            }
            plan["resource_usage"] = {
                resource_id: round(quantity, 2)
                for resource_id, quantity in plan["resource_usage"].items()
            }
            plan["equipment_utilization_percent"] = round(
                plan["equipment_utilization_percent"],
                2,
            )
            plan["defect_rates"] = {
                product_id: round(rate, 2)
                for product_id, rate in plan["defect_rates"].items()
            }
            for field_name in (
                "profit",
                "revenue",
                "production_cost",
                "setup_cost",
                "holding_cost",
            ):
                plan[field_name] = round(plan[field_name], 2)
            plan["batch_count"] = len(plan["batch_sequence"] or [])
            for batch in plan["batch_sequence"] or []:
                batch["quantity"] = round(batch["quantity"])

        for batch in payload["batch_sequence"]:
            batch["quantity"] = round(batch["quantity"])
        payload["inventories"] = {
            product_id: [round(quantity) for quantity in quantities]
            for product_id, quantities in payload["inventories"].items()
        }
        payload["total_sales"] = {
            product_id: round(quantity)
            for product_id, quantity in payload["total_sales"].items()
        }
        for field_name in (
            "total_profit",
            "total_cost",
            "elapsed_seconds",
            "total_revenue",
            "total_production_cost",
            "total_setup_cost",
            "total_holding_cost",
        ):
            payload[field_name] = round(payload[field_name], 2)
        return payload
