"""Координатор этапов оптимизации производства."""

from dataclasses import asdict, replace
import json
from math import isclose, isfinite
from pathlib import Path

if __package__:
    from .bellman import DynamicProgrammingOptimizer
    from .genetic import GeneticAlgorithm, GeneticAlgorithmConfig
    from .models import (
        Enterprise,
        OptimizationResult,
        ProductionBatch,
        WeeklyProductionPlan,
    )
    from .simplex import SimplexOptimizer
else:
    from bellman import DynamicProgrammingOptimizer
    from genetic import GeneticAlgorithm, GeneticAlgorithmConfig
    from models import (
        Enterprise,
        OptimizationResult,
        ProductionBatch,
        WeeklyProductionPlan,
    )
    from simplex import SimplexOptimizer


class ProductionOptimizer:
    """Координирует симплекс, генетический алгоритм и Беллмана."""

    def __init__(
        self,
        *,
        holding_costs: dict[str, float] | None = None,
        genetic_config: GeneticAlgorithmConfig | None = None,
    ) -> None:
        if genetic_config is not None and not isinstance(
            genetic_config,
            GeneticAlgorithmConfig,
        ):
            raise TypeError("genetic_config должен быть GeneticAlgorithmConfig.")
        self._holding_costs = dict(holding_costs or {})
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
    ) -> OptimizationResult:
        """Выполнить сквозную оптимизацию на всём горизонте предприятия.

        Для каждой недели симплекс формирует прибыльный план и план без
        производства. Генетический алгоритм упорядочивает партии прибыльного
        плана, после чего Беллман выбирает недельные действия с учётом запасов
        и переналадок. Оптимальность ограничена этим конечным набором действий.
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
        initial_inventory = dict(initial_inventory or {})
        weekly_candidates: list[list[WeeklyProductionPlan]] = []

        for week in range(enterprise.planning_horizon):
            simplex_plan = self._simplex.optimize_week(
                enterprise,
                week,
                available_inventory=initial_inventory if week == 0 else None,
            )
            batches = [
                ProductionBatch(product_id=product_id, quantity=float(quantity))
                for product_id, quantity in simplex_plan.quantities.items()
                if quantity > 0
            ]
            week_seed = (
                seed
                if seed is not None
                else self._genetic_config.seed
            )
            if week_seed is not None:
                week_seed += week
            genetic = GeneticAlgorithm(
                replace(self._genetic_config, seed=week_seed)
            )
            simplex_plan.batch_sequence = genetic.optimize(enterprise, batches)

            zero_plan = WeeklyProductionPlan(
                week=week,
                quantities={product.id: 0.0 for product in enterprise.products},
                resource_usage={resource.id: 0.0 for resource in enterprise.resources},
                profit=0.0,
                batch_sequence=[],
            )
            candidates = [simplex_plan]
            if any(quantity > 0 for quantity in simplex_plan.quantities.values()):
                candidates.append(zero_plan)
            weekly_candidates.append(candidates)

        bellman = DynamicProgrammingOptimizer(holding_costs=self._holding_costs)
        result = bellman.optimize(
            enterprise,
            weekly_candidates,
            initial_inventory=initial_inventory,
        )
        self._validate_result(enterprise, result, initial_inventory, bellman)
        return result

    def save_results(self, result: OptimizationResult, output_path: str) -> None:
        """Сохранить сводный результат в JSON."""
        if not isinstance(result, OptimizationResult):
            raise TypeError("result должен быть экземпляром OptimizationResult.")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as output_file:
            json.dump(asdict(result), output_file, ensure_ascii=False, indent=2)
            output_file.write("\n")

    def _validate_result(
        self,
        enterprise: Enterprise,
        result: OptimizationResult,
        initial_inventory: dict[str, float],
        bellman: DynamicProgrammingOptimizer,
    ) -> None:
        """Повторно проверить согласованность восстановленного расписания."""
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

            next_stock, stage_profit = bellman.calculate_transition(
                enterprise,
                week,
                stock,
                plan,
                last_product_id=last_product_id,
            )
            if not self._close(plan.profit, stage_profit):
                raise RuntimeError("Прибыль недельного плана не согласована.")
            stage_revenue = 0.0
            for product in enterprise.products:
                actual_inventory = result.inventories[product.id][week]
                if not self._close(actual_inventory, next_stock[product.id]):
                    raise RuntimeError("Запасы в итоговом плане не согласованы.")
                produced_good = plan.quantities.get(product.id, 0.0) * (
                    1.0 - product.defect_rate
                )
                sold = min(
                    stock[product.id] + produced_good,
                    product.demand_by_week[week],
                )
                stage_revenue += sold * product.unit_price
            total_profit += stage_profit
            total_cost += stage_revenue - stage_profit
            expected_batches.extend(plan.batch_sequence)
            if plan.batch_sequence:
                last_product_id = plan.batch_sequence[-1].product_id
            stock = next_stock

        if result.batch_sequence != expected_batches:
            raise RuntimeError("Общая последовательность партий не согласована.")
        if not self._close(result.total_profit, total_profit):
            raise RuntimeError("Суммарная прибыль не совпадает с недельными планами.")
        if not self._close(result.total_cost, total_cost):
            raise RuntimeError("Суммарные затраты не совпадают с недельными планами.")
        if not isfinite(result.elapsed_seconds) or result.elapsed_seconds < 0:
            raise RuntimeError("Время выполнения в итоговом результате некорректно.")

    @staticmethod
    def _assert_batches_match_plan(
        enterprise: Enterprise,
        plan: WeeklyProductionPlan,
    ) -> None:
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
        return isclose(first, second, rel_tol=1e-8, abs_tol=1e-8)
