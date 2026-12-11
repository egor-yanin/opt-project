"""Проверки динамического программирования производства и запасов."""

import pytest

from app.src.bellman import DynamicProgrammingOptimizer
from app.src.models import (
    Equipment,
    Enterprise,
    Product,
    ProductionBatch,
    Resource,
    Warehouse,
    WeeklyProductionPlan,
)


def create_enterprise(
    *,
    warehouse_capacity: float = 5.0,
    resource_capacity: float = 5.0,
    equipment_capacity: float = 5.0,
) -> Enterprise:
    return Enterprise(
        products=[
            Product(
                id="A",
                name="A",
                unit_price=10.0,
                unit_cost=2.0,
                defect_rate=0.0,
                resource_requirements={"labor": 1.0},
                demand_by_week=[3.0, 0.0],
            ),
            Product(
                id="B",
                name="B",
                unit_price=10.0,
                unit_cost=2.0,
                defect_rate=0.0,
                resource_requirements={"labor": 1.0},
                demand_by_week=[0.0, 4.0],
            ),
        ],
        resources=[
            Resource(
                id="labor",
                name="Labor",
                weekly_capacity=resource_capacity,
            )
        ],
        equipment=[
            Equipment(
                id="machine",
                name="Machine",
                weekly_capacity=equipment_capacity,
                setup_costs={("A", "B"): 4.0, ("B", "A"): 2.0},
            )
        ],
        warehouse=Warehouse(capacity=warehouse_capacity),
        planning_horizon=2,
    )


def plan(week: int, **quantities: float) -> WeeklyProductionPlan:
    return WeeklyProductionPlan(
        week=week,
        quantities=quantities,
        resource_usage={},
        profit=0.0,
    )


def test_optimizer_uses_bellman_recurrence_and_restores_weekly_strategy() -> None:
    enterprise = create_enterprise()
    optimizer = DynamicProgrammingOptimizer(holding_costs={"B": 1.0})

    result = optimizer.optimize(
        enterprise,
        [
            [plan(0, A=3.0), plan(0, B=4.0), plan(0)],
            [plan(1, A=3.0), plan(1, B=4.0), plan(1)],
        ],
    )

    assert [weekly_plan.quantities for weekly_plan in result.weekly_plans] == [
        {"A": 3.0, "B": 0.0},
        {"A": 0.0, "B": 4.0},
    ]
    assert result.total_profit == pytest.approx(52.0)
    assert result.total_cost == pytest.approx(18.0)
    assert result.inventories == {"A": [0.0, 0.0], "B": [0.0, 0.0]}
    assert [(batch.product_id, batch.quantity) for batch in result.batch_sequence] == [
        ("A", 3.0),
        ("B", 4.0),
    ]
    initial_key = (0, (0.0, 0.0), None)
    assert optimizer.value_function[initial_key] == pytest.approx(result.total_profit)
    assert optimizer.optimal_actions[initial_key] == result.weekly_plans[0]
    assert optimizer.states_evaluated > 0
    assert optimizer.elapsed_seconds >= 0.0
    assert result.iterations == optimizer.states_evaluated
    assert result.elapsed_seconds == optimizer.elapsed_seconds


def test_initial_inventory_is_used_to_satisfy_demand() -> None:
    enterprise = create_enterprise()
    optimizer = DynamicProgrammingOptimizer()

    result = optimizer.optimize(
        enterprise,
        [[plan(0)], [plan(1, B=4.0), plan(1)]],
        initial_inventory={"A": 3.0},
    )

    assert result.weekly_plans[0].quantities == {"A": 0.0, "B": 0.0}
    assert result.weekly_plans[1].quantities == {"A": 0.0, "B": 4.0}
    assert result.total_profit == pytest.approx(62.0)
    assert result.inventories["A"] == [0.0, 0.0]


def test_transition_rejects_resource_and_warehouse_violations() -> None:
    enterprise = create_enterprise(resource_capacity=2.0)
    optimizer = DynamicProgrammingOptimizer()

    with pytest.raises(ValueError, match="недопустим"):
        optimizer.calculate_transition(
            enterprise,
            0,
            {},
            plan(0, A=3.0),
        )

    assert not optimizer.is_state_feasible(enterprise, {"A": 6.0})
    assert optimizer.is_state_feasible(enterprise, {"A": 2.0, "B": 3.0})


def test_optimizer_rejects_infeasible_initial_state_and_bad_candidate() -> None:
    enterprise = create_enterprise()
    optimizer = DynamicProgrammingOptimizer()

    with pytest.raises(ValueError, match="превышают вместимость"):
        optimizer.optimize(
            enterprise,
            [[plan(0)], [plan(1)]],
            initial_inventory={"A": 6.0},
        )

    with pytest.raises(ValueError, match="неизвестные продукты"):
        optimizer.optimize(
            enterprise,
            [[plan(0, unknown=1.0)], [plan(1)]],
        )


def test_setup_cost_across_weeks_is_part_of_objective() -> None:
    enterprise = create_enterprise()
    optimizer = DynamicProgrammingOptimizer()

    result = optimizer.optimize(
        enterprise,
        [
            [plan(0, A=3.0), plan(0, B=4.0)],
            [plan(1, B=4.0), plan(1, A=3.0)],
        ],
    )

    assert result.weekly_plans[0].quantities == {"A": 3.0, "B": 0.0}
    assert result.weekly_plans[1].quantities == {"A": 0.0, "B": 4.0}
    assert result.total_profit == pytest.approx(52.0)
    assert result.total_cost == pytest.approx(18.0)


def test_ordered_batches_drive_setup_costs_and_must_match_plan() -> None:
    enterprise = create_enterprise()
    optimizer = DynamicProgrammingOptimizer()
    ordered_plan = WeeklyProductionPlan(
        week=0,
        quantities={"A": 1.0, "B": 1.0},
        resource_usage={"labor": 2.0},
        profit=0.0,
        batch_sequence=[
            ProductionBatch(product_id="B", quantity=1.0),
            ProductionBatch(product_id="A", quantity=1.0),
        ],
    )

    _, profit = optimizer.calculate_transition(
        enterprise,
        0,
        {},
        ordered_plan,
    )
    assert profit == pytest.approx(4.0)

    ordered_plan.batch_sequence[0].quantity = 2.0
    with pytest.raises(ValueError, match="совпадать"):
        optimizer.calculate_transition(enterprise, 0, {}, ordered_plan)


def test_optimizer_rejects_invalid_holding_costs() -> None:
    with pytest.raises(ValueError, match="Затраты на хранение"):
        DynamicProgrammingOptimizer(holding_costs={"A": -1.0})
