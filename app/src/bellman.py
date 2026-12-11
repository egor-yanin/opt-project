"""Оптимизация производства и запасов методом динамического программирования."""

from collections.abc import Mapping, Sequence
from functools import lru_cache
from math import isfinite
from time import perf_counter

if __package__:
    from .models import (
        Enterprise,
        OptimizationResult,
        ProductionBatch,
        WeeklyProductionPlan,
    )
else:
    from models import Enterprise, OptimizationResult, ProductionBatch, WeeklyProductionPlan


StateKey = tuple[int, tuple[float, ...], str | None]


class DynamicProgrammingOptimizer:
    """Оптимизатор недельного производства и запасов на всём горизонте.

    Действиями служат переданные недельные планы. Они описывают валовый выпуск
    продукции; продажи учитывают долю брака, спрос и доступные запасы. Внутри
    одной недели переналадки считаются в порядке продукции в ``enterprise``.
    """

    def __init__(
        self,
        holding_costs: Mapping[str, float] | None = None,
    ) -> None:
        if holding_costs is None:
            holding_costs = {}
        self._holding_costs = dict(holding_costs)
        if any(
            not isinstance(product_id, str)
            or not product_id
            or isinstance(cost, bool)
            or not isinstance(cost, (int, float))
            or not isfinite(cost)
            or cost < 0
            for product_id, cost in self._holding_costs.items()
        ):
            raise ValueError(
                "Затраты на хранение должны быть конечными "
                "неотрицательными числами по продуктам."
            )
        self.value_function: dict[StateKey, float] = {}
        self.optimal_actions: dict[StateKey, WeeklyProductionPlan] = {}
        self.elapsed_seconds = 0.0
        self.states_evaluated = 0

    def optimize(
        self,
        enterprise: Enterprise,
        weekly_candidates: Sequence[Sequence[WeeklyProductionPlan]],
        initial_inventory: Mapping[str, float] | None = None,
    ) -> OptimizationResult:
        """Найти оптимальные недельные планы для заданного набора действий.

        ``weekly_candidates[week]`` задаёт конечное множество допустимых
        производственных планов-действий для этой недели. Неуказанные в
        начальном состоянии запасы считаются нулевыми.
        """
        started_at = perf_counter()
        self.value_function = {}
        self.optimal_actions = {}
        self.states_evaluated = 0

        product_ids = self._validate_enterprise(enterprise)
        if not isinstance(weekly_candidates, Sequence):
            raise ValueError("Недельные планы должны быть последовательностью.")
        if len(weekly_candidates) != enterprise.planning_horizon:
            raise ValueError(
                "Число наборов недельных планов должно совпадать "
                "с горизонтом планирования."
            )
        if set(self._holding_costs) - set(product_ids):
            raise ValueError("Затраты на хранение заданы для неизвестной продукции.")
        if initial_inventory is None:
            initial_inventory = {}
        inventory = self._normalize_inventory(
            enterprise, initial_inventory, product_ids
        )
        candidates = self._validate_candidates(
            enterprise, weekly_candidates, product_ids
        )

        @lru_cache(maxsize=None)
        def bellman(
            week: int,
            stock: tuple[float, ...],
            last_product_id: str | None,
        ) -> float | None:
            state_key = (week, stock, last_product_id)
            if week == enterprise.planning_horizon:
                self.value_function[state_key] = 0.0
                return 0.0

            self.states_evaluated += 1
            best_value: float | None = None
            best_action: WeeklyProductionPlan | None = None
            stock_by_id = dict(zip(product_ids, stock))
            for action in candidates[week]:
                transition = self._transition_details(
                    enterprise,
                    week,
                    stock_by_id,
                    action,
                    last_product_id,
                )
                if transition is None:
                    continue
                next_stock, stage_value, _stage_cost, next_last_product = transition
                next_stock_tuple = tuple(next_stock[product_id] for product_id in product_ids)
                future_value = bellman(
                    week + 1,
                    next_stock_tuple,
                    next_last_product,
                )
                if future_value is None:
                    continue
                total_value = stage_value + future_value
                if best_value is None or total_value > best_value:
                    best_value = total_value
                    best_action = self._result_plan(
                        enterprise,
                        week,
                        action,
                        stage_value,
                    )

            if best_value is None or best_action is None:
                return None
            self.value_function[state_key] = best_value
            self.optimal_actions[state_key] = best_action
            return best_value

        initial_stock = tuple(inventory[product_id] for product_id in product_ids)
        best_total_profit = bellman(0, initial_stock, None)
        if best_total_profit is None:
            raise ValueError(
                "Не найден допустимый план на весь горизонт планирования "
                "для заданного начального состояния."
            )

        chosen_plans: list[WeeklyProductionPlan] = []
        inventories = {product_id: [] for product_id in product_ids}
        batch_sequence: list[ProductionBatch] = []
        total_cost = 0.0
        stock = inventory
        last_product_id: str | None = None

        for week in range(enterprise.planning_horizon):
            state_key = (
                week,
                tuple(stock[product_id] for product_id in product_ids),
                last_product_id,
            )
            action = self.optimal_actions[state_key]
            transition = self._transition_details(
                enterprise,
                week,
                stock,
                action,
                last_product_id,
            )
            if transition is None:
                raise RuntimeError("Восстановленное действие оказалось недопустимым.")
            stock, stage_value, stage_cost, last_product_id = transition
            total_cost += stage_cost
            chosen_plans.append(
                self._result_plan(enterprise, week, action, stage_value)
            )
            chosen_batch_sequence = chosen_plans[-1].batch_sequence
            if chosen_batch_sequence is None:
                raise RuntimeError("Восстановленный план потерял порядок партий.")
            batch_sequence.extend(chosen_batch_sequence)
            for product in enterprise.products:
                inventories[product.id].append(stock[product.id])

        self.elapsed_seconds = perf_counter() - started_at
        return OptimizationResult(
            weekly_plans=chosen_plans,
            batch_sequence=batch_sequence,
            inventories=inventories,
            total_profit=best_total_profit,
            total_cost=total_cost,
            elapsed_seconds=self.elapsed_seconds,
            iterations=self.states_evaluated,
        )

    def calculate_transition(
        self,
        enterprise: Enterprise,
        week: int,
        inventory: dict[str, float],
        plan: WeeklyProductionPlan,
        last_product_id: str | None = None,
    ) -> tuple[dict[str, float], float]:
        """Рассчитать запасы и недельную чистую прибыль выбранного действия.

        Недопустимое действие отклоняется понятной ошибкой. Параметр
        ``last_product_id`` позволяет учесть стоимость переналадки через
        границу недель.
        """
        product_ids = self._validate_enterprise(enterprise)
        stock = self._normalize_inventory(enterprise, inventory, product_ids)
        self._validate_plan_shape(enterprise, week, plan, product_ids)
        transition = self._transition_details(
            enterprise,
            week,
            stock,
            plan,
            last_product_id,
        )
        if transition is None:
            raise ValueError("Производственный план недопустим для данного состояния.")
        next_inventory, value, _cost, _last_product = transition
        return next_inventory, value

    def is_state_feasible(
        self,
        enterprise: Enterprise,
        inventory: dict[str, float],
    ) -> bool:
        """Проверить неотрицательность запасов и вместимость склада."""
        try:
            product_ids = self._validate_enterprise(enterprise)
            stock = self._normalize_inventory(enterprise, inventory, product_ids)
        except (TypeError, ValueError):
            return False
        return sum(stock.values()) <= enterprise.warehouse.capacity

    def _transition_details(
        self,
        enterprise: Enterprise,
        week: int,
        inventory: Mapping[str, float],
        plan: WeeklyProductionPlan,
        last_product_id: str | None,
    ) -> tuple[dict[str, float], float, float, str | None] | None:
        product_ids = [product.id for product in enterprise.products]
        if week < 0 or week >= enterprise.planning_horizon:
            raise ValueError("Номер недели выходит за горизонт планирования.")
        self._validate_plan_shape(enterprise, week, plan, product_ids)

        quantities = {
            product_id: float(plan.quantities.get(product_id, 0.0))
            for product_id in product_ids
        }
        resource_usage = {
            resource.id: sum(
                product.resource_requirements.get(resource.id, 0.0)
                * quantities[product.id]
                for product in enterprise.products
            )
            for resource in enterprise.resources
        }
        if any(
            resource_usage[resource.id] > resource.weekly_capacity + 1e-9
            for resource in enterprise.resources
        ):
            return None
        if enterprise.equipment and sum(quantities.values()) > sum(
            equipment.weekly_capacity for equipment in enterprise.equipment
        ) + 1e-9:
            return None

        next_inventory: dict[str, float] = {}
        revenue = 0.0
        production_cost = 0.0
        for product in enterprise.products:
            produced_good = quantities[product.id] * (1.0 - product.defect_rate)
            available = inventory[product.id] + produced_good
            sold = min(available, product.demand_by_week[week])
            next_inventory[product.id] = max(0.0, available - sold)
            revenue += sold * product.unit_price
            production_cost += quantities[product.id] * product.unit_cost

        if sum(next_inventory.values()) > enterprise.warehouse.capacity + 1e-9:
            return None

        ordered_product_ids = self._ordered_product_ids(
            enterprise,
            plan,
            quantities,
            product_ids,
        )
        setup_cost = 0.0
        previous_product = last_product_id
        for product_id in ordered_product_ids:
            if previous_product is not None and previous_product != product_id:
                transition_key = (previous_product, product_id)
                setup_cost += sum(
                    float(equipment.setup_costs.get(transition_key, 0.0))
                    for equipment in enterprise.equipment
                )
            previous_product = product_id

        holding_cost = sum(
            next_inventory[product_id] * float(self._holding_costs.get(product_id, 0.0))
            for product_id in product_ids
        )
        total_cost = production_cost + setup_cost + holding_cost
        return (
            next_inventory,
            revenue - total_cost,
            total_cost,
            previous_product,
        )

    def _ordered_product_ids(
        self,
        enterprise: Enterprise,
        plan: WeeklyProductionPlan,
        quantities: Mapping[str, float],
        product_ids: Sequence[str],
    ) -> list[str]:
        if plan.batch_sequence is None:
            return [
                product.id
                for product in enterprise.products
                if quantities[product.id] > 0
            ]

        batch_quantities = {product_id: 0.0 for product_id in product_ids}
        ordered_product_ids: list[str] = []
        for batch in plan.batch_sequence:
            if (
                not isinstance(batch, ProductionBatch)
                or not isinstance(batch.product_id, str)
                or batch.product_id not in batch_quantities
                or isinstance(batch.quantity, bool)
                or not isinstance(batch.quantity, (int, float))
                or not isfinite(batch.quantity)
                or batch.quantity <= 0
            ):
                raise ValueError("Порядок партий содержит некорректную партию.")
            batch_quantities[batch.product_id] += float(batch.quantity)
            ordered_product_ids.append(batch.product_id)

        if any(
            abs(batch_quantities[product_id] - quantities[product_id]) > 1e-9
            for product_id in product_ids
        ):
            raise ValueError(
                "Суммарные количества партий должны совпадать "
                "с объёмами недельного плана."
            )
        return ordered_product_ids

    @staticmethod
    def _result_plan(
        enterprise: Enterprise,
        week: int,
        action: WeeklyProductionPlan,
        profit: float,
    ) -> WeeklyProductionPlan:
        quantities = {
            product.id: float(action.quantities.get(product.id, 0.0))
            for product in enterprise.products
        }
        resource_usage = {
            resource.id: sum(
                product.resource_requirements.get(resource.id, 0.0)
                * quantities[product.id]
                for product in enterprise.products
            )
            for resource in enterprise.resources
        }
        batch_sequence = (
            list(action.batch_sequence)
            if action.batch_sequence is not None
            else [
                ProductionBatch(product_id=product.id, quantity=quantity)
                for product in enterprise.products
                if (quantity := quantities[product.id]) > 0
            ]
        )
        return WeeklyProductionPlan(
            week=week,
            quantities=quantities,
            resource_usage=resource_usage,
            profit=profit,
            batch_sequence=batch_sequence,
        )

    def _validate_enterprise(self, enterprise: Enterprise) -> list[str]:
        if not isinstance(enterprise, Enterprise):
            raise ValueError("enterprise должен быть экземпляром Enterprise.")
        if (
            not isinstance(enterprise.planning_horizon, int)
            or isinstance(enterprise.planning_horizon, bool)
            or enterprise.planning_horizon <= 0
        ):
            raise ValueError("Горизонт планирования должен быть положительным целым числом.")
        if not enterprise.products:
            raise ValueError("Предприятие должно выпускать хотя бы один продукт.")
        product_ids = [product.id for product in enterprise.products]
        if any(not isinstance(product_id, str) or not product_id for product_id in product_ids):
            raise ValueError("Идентификаторы продуктов должны быть непустыми строками.")
        if len(set(product_ids)) != len(product_ids):
            raise ValueError("Идентификаторы продуктов должны быть уникальными.")
        if (
            isinstance(enterprise.warehouse.capacity, bool)
            or not isinstance(enterprise.warehouse.capacity, (int, float))
            or not isfinite(enterprise.warehouse.capacity)
            or enterprise.warehouse.capacity < 0
        ):
            raise ValueError("Вместимость склада должна быть конечной и неотрицательной.")

        resource_ids = [resource.id for resource in enterprise.resources]
        if len(set(resource_ids)) != len(resource_ids):
            raise ValueError("Идентификаторы ресурсов должны быть уникальными.")
        for resource in enterprise.resources:
            if (
                isinstance(resource.weekly_capacity, bool)
                or not isinstance(resource.weekly_capacity, (int, float))
                or not isfinite(resource.weekly_capacity)
                or resource.weekly_capacity < 0
            ):
                raise ValueError("Мощности ресурсов должны быть конечными и неотрицательными.")
        for equipment in enterprise.equipment:
            if (
                isinstance(equipment.weekly_capacity, bool)
                or not isinstance(equipment.weekly_capacity, (int, float))
                or not isfinite(equipment.weekly_capacity)
                or equipment.weekly_capacity < 0
            ):
                raise ValueError("Мощности оборудования должны быть конечными и неотрицательными.")
            for key, raw_cost in equipment.setup_costs.items():
                if (
                    not isinstance(key, tuple)
                    or len(key) != 2
                    or key[0] not in product_ids
                    or key[1] not in product_ids
                    or isinstance(raw_cost, bool)
                    or not isinstance(raw_cost, (int, float))
                    or not isfinite(raw_cost)
                    or raw_cost < 0
                ):
                    raise ValueError("Таблица переналадок содержит некорректные данные.")
        for product in enterprise.products:
            if len(product.demand_by_week) < enterprise.planning_horizon:
                raise ValueError(
                    f"Для продукта {product.id} не задан спрос на весь горизонт."
                )
            values = (
                product.unit_price,
                product.unit_cost,
                product.defect_rate,
                *product.demand_by_week[: enterprise.planning_horizon],
                *product.resource_requirements.values(),
            )
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                for value in values
            ):
                raise ValueError(f"Данные продукта {product.id} должны быть конечными числами.")
            if (
                product.unit_price < 0
                or product.unit_cost < 0
                or not 0 <= product.defect_rate <= 1
                or any(demand < 0 for demand in product.demand_by_week[: enterprise.planning_horizon])
                or any(value < 0 for value in product.resource_requirements.values())
            ):
                raise ValueError(f"Данные продукта {product.id} содержат отрицательные значения.")
            if set(product.resource_requirements) - set(resource_ids):
                raise ValueError(f"Для продукта {product.id} заданы неизвестные ресурсы.")
        return product_ids

    def _normalize_inventory(
        self,
        enterprise: Enterprise,
        inventory: Mapping[str, float],
        product_ids: Sequence[str],
    ) -> dict[str, float]:
        if not isinstance(inventory, Mapping):
            raise ValueError("Состояние запасов должно быть отображением product_id -> quantity.")
        unknown_ids = set(inventory) - set(product_ids)
        if unknown_ids:
            raise ValueError(f"Запасы заданы для неизвестных продуктов: {sorted(unknown_ids)}.")
        stock: dict[str, float] = {}
        for product_id in product_ids:
            quantity = inventory.get(product_id, 0.0)
            if (
                isinstance(quantity, bool)
                or not isinstance(quantity, (int, float))
                or not isfinite(quantity)
                or quantity < 0
            ):
                raise ValueError("Запасы должны быть конечными неотрицательными числами.")
            stock[product_id] = float(quantity)
        if sum(stock.values()) > enterprise.warehouse.capacity + 1e-9:
            raise ValueError("Начальные запасы превышают вместимость склада.")
        return stock

    def _validate_candidates(
        self,
        enterprise: Enterprise,
        weekly_candidates: Sequence[Sequence[WeeklyProductionPlan]],
        product_ids: Sequence[str],
    ) -> list[list[WeeklyProductionPlan]]:
        validated: list[list[WeeklyProductionPlan]] = []
        for week, week_candidates in enumerate(weekly_candidates):
            if not isinstance(week_candidates, Sequence) or not week_candidates:
                raise ValueError(f"Для недели {week} требуется хотя бы одно действие-кандидат.")
            actions = list(week_candidates)
            for action in actions:
                self._validate_plan_shape(enterprise, week, action, product_ids)
            validated.append(actions)
        return validated

    @staticmethod
    def _validate_plan_shape(
        enterprise: Enterprise,
        week: int,
        plan: WeeklyProductionPlan,
        product_ids: Sequence[str],
    ) -> None:
        if not isinstance(week, int) or isinstance(week, bool) or not 0 <= week < enterprise.planning_horizon:
            raise ValueError("Номер недели выходит за горизонт планирования.")
        if not isinstance(plan, WeeklyProductionPlan) or plan.week != week:
            raise ValueError(f"План действия должен относиться к неделе {week}.")
        if not isinstance(plan.quantities, Mapping):
            raise ValueError("Объёмы выпуска должны быть отображением product_id -> quantity.")
        if plan.batch_sequence is not None and not isinstance(
            plan.batch_sequence, list
        ):
            raise ValueError("Порядок партий должен быть списком.")
        unknown_ids = set(plan.quantities) - set(product_ids)
        if unknown_ids:
            raise ValueError(f"План содержит неизвестные продукты: {sorted(unknown_ids)}.")
        for quantity in plan.quantities.values():
            if (
                isinstance(quantity, bool)
                or not isinstance(quantity, (int, float))
                or not isfinite(quantity)
                or quantity < 0
            ):
                raise ValueError("Объёмы производства должны быть конечными и неотрицательными.")
