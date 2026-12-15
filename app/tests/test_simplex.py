"""Проверки симплекс-метода и недельной производственной оптимизации."""

import numpy as np
import pytest

from app.src.models import Equipment, Enterprise, Product, Resource, Warehouse
from app.src.simplex import (
    InfeasibleProblemError,
    InvalidLinearProgramError,
    SimplexOptimizer,
    UnboundedProblemError,
)


def create_enterprise(
    *,
    unit_price: float = 10.0,
    unit_cost: float = 2.0,
    defect_rate: float = 0.2,
    demand: float = 10.0,
    resource_capacity: float = 100.0,
    equipment_capacity: float = 100.0,
    warehouse_capacity: float = 100.0,
) -> Enterprise:
    return Enterprise(
        products=[
            Product(
                id="product",
                name="Тестовый продукт",
                unit_price=unit_price,
                unit_cost=unit_cost,
                defect_rate=defect_rate,
                resource_requirements={"labor": 1.0},
                demand_by_week=[demand],
            )
        ],
        resources=[Resource(id="labor", name="Труд", weekly_capacity=resource_capacity)],
        equipment=[
            Equipment(
                id="machine",
                name="Оборудование",
                weekly_capacity=equipment_capacity,
                setup_costs={},
            )
        ],
        warehouse=Warehouse(capacity=warehouse_capacity),
        planning_horizon=1,
    )


def test_solve_finds_known_optimum() -> None:
    optimizer = SimplexOptimizer()
    solution = optimizer.solve(
        objective=[3, 2],
        constraints=[[1, 1], [1, 0], [0, 1]],
        bounds=[4, 2, 3],
    )

    assert solution.dtype == np.float64
    assert solution == pytest.approx([2, 2])
    assert np.dot([3, 2], solution) == pytest.approx(10)


def test_solve_terminates_on_cycling_prone_problem() -> None:
    optimizer = SimplexOptimizer(max_iterations=100)
    constraints = np.array(
        [
            [0.5, -5.5, -2.5, 9],
            [0.5, -1.5, -0.5, 1],
            [1, 0, 0, 0],
        ]
    )
    bounds = np.array([0, 0, 1])
    solution = optimizer.solve(
        objective=[10, -57, -9, -24],
        constraints=constraints,
        bounds=bounds, # type: ignore
    )

    assert np.dot([10, -57, -9, -24], solution) == pytest.approx(1)
    assert np.all(constraints @ solution <= bounds + 1e-9)


def test_solve_reports_unbounded_objective() -> None:
    with pytest.raises(UnboundedProblemError):
        SimplexOptimizer().solve(objective=[1], constraints=[], bounds=[])


def test_solve_rejects_negative_right_hand_side() -> None:
    with pytest.raises(InvalidLinearProgramError, match="неотрицательными"):
        SimplexOptimizer().solve(
            objective=[1],
            constraints=[[1]],
            bounds=[-1],
        )


def test_optimize_week_accounts_for_inventory_and_defects() -> None:
    enterprise = create_enterprise()
    plan = SimplexOptimizer().optimize_week(
        enterprise,
        week=0,
        available_inventory={"product": 3},
    )

    assert plan.quantities["product"] == pytest.approx(7 / 0.8)
    assert plan.resource_usage["labor"] == pytest.approx(7 / 0.8)
    assert plan.profit == pytest.approx((7 / 0.8) * (10 * 0.8 - 2) + 3 * 10)


def test_optimize_week_uses_enterprise_initial_inventory_by_default() -> None:
    enterprise = create_enterprise()
    enterprise.initial_inventory = {"product": 3}

    plan = SimplexOptimizer().optimize_week(enterprise, week=0)

    assert plan.quantities["product"] == pytest.approx(7 / 0.8)
    assert plan.profit == pytest.approx((7 / 0.8) * (10 * 0.8 - 2) + 3 * 10)


def test_optimize_week_produces_nothing_when_inventory_covers_demand() -> None:
    plan = SimplexOptimizer().optimize_week(
        create_enterprise(),
        week=0,
        available_inventory={"product": 10},
    )

    assert plan.quantities["product"] == pytest.approx(0)
    assert plan.profit == pytest.approx(100)


def test_week_alternatives_cover_priorities_with_integer_feasible_plans() -> None:
    enterprise = create_enterprise(
        unit_price=10.0,
        unit_cost=2.0,
        defect_rate=0.2,
        demand=1.0,
        resource_capacity=10.0,
        equipment_capacity=10.0,
        warehouse_capacity=5.0,
    )
    enterprise.holding_costs = {"product": 2.0}

    plans = SimplexOptimizer().optimize_week_alternatives(
        enterprise,
        week=0,
    )

    quantities = {
        int(plan.quantities["product"])
        for plan in plans
    }
    assert {0, 1, 2, 7}.issubset(quantities)
    for plan in plans:
        quantity = plan.quantities["product"]
        assert quantity.is_integer()
        assert plan.resource_usage["labor"] <= 10.0
        assert quantity <= 10.0


@pytest.mark.parametrize(
    ("resource_capacity", "equipment_capacity", "expected_quantity"),
    [(4, 6, 4), (10, 6, 6)],
)
def test_optimize_week_enforces_resource_and_equipment_capacities(
    resource_capacity: float,
    equipment_capacity: float,
    expected_quantity: float,
) -> None:
    enterprise = create_enterprise(
        demand=100,
        resource_capacity=resource_capacity,
        equipment_capacity=equipment_capacity,
        defect_rate=0,
    )

    plan = SimplexOptimizer().optimize_week(enterprise, week=0)

    assert plan.quantities["product"] == pytest.approx(expected_quantity)
    assert plan.resource_usage["labor"] <= resource_capacity


def test_optimize_week_rejects_inventory_over_warehouse_capacity() -> None:
    enterprise = create_enterprise(warehouse_capacity=5)

    with pytest.raises(InvalidLinearProgramError, match="вместимость склада"):
        SimplexOptimizer().optimize_week(
            enterprise,
            week=0,
            available_inventory={"product": 6},
        )


def test_optimize_week_rejects_week_outside_planning_horizon() -> None:
    with pytest.raises(InvalidLinearProgramError, match="планового горизонта"):
        SimplexOptimizer().optimize_week(create_enterprise(), week=1)


def test_solve_result_supports_equality_and_tracks_history() -> None:
    result = SimplexOptimizer().solve_result(
        objective=[3, 2],
        constraints=[[1, 1], [1, 0]],
        bounds=[4, 2],
        constraint_signs=["=", "<="],
    )

    assert result.solution == pytest.approx([2, 2])
    assert result.objective_value == pytest.approx(10)
    assert result.status == "optimal"
    assert result.iterations >= 1
    assert result.elapsed_seconds >= 0
    assert len(result.history) == result.iterations
    assert all(tableau.shape[0] >= 1 for tableau in
               (iteration.tableau for iteration in result.history))


def test_solve_result_supports_greater_than_or_equal_constraints() -> None:
    result = SimplexOptimizer().solve_result(
        objective=[-1],
        constraints=[[1]],
        bounds=[2],
        constraint_signs=[">="],
    )

    assert result.solution == pytest.approx([2])
    assert result.objective_value == pytest.approx(-2)


def test_solve_reports_infeasible_problem() -> None:
    with pytest.raises(InfeasibleProblemError, match="несовместна"):
        SimplexOptimizer().solve_result(
            objective=[1],
            constraints=[[1], [1]],
            bounds=[1, 2],
            constraint_signs=["<=", ">="],
        )


@pytest.mark.parametrize("max_iterations", [0, -1, True, 1.5])
def test_optimizer_rejects_invalid_iteration_limit(max_iterations: object) -> None:
    with pytest.raises(ValueError, match="целым числом"):
        SimplexOptimizer(max_iterations=max_iterations)  # type: ignore[arg-type]


@pytest.mark.parametrize("node_limit", [0, -1, True, 1.5])
def test_optimizer_rejects_invalid_integer_search_limit(node_limit: object) -> None:
    with pytest.raises(ValueError, match="Лимит узлов"):
        SimplexOptimizer(
            integer_search_node_limit=node_limit,  # type: ignore[arg-type]
        )
