"""Интеграционные проверки сквозной оптимизации производства."""

import json

import pytest

from app.src.data_loader import load_enterprise, validate_enterprise_data
from app.src.main import main, run_optimization
from app.src.models import (
    Equipment,
    Enterprise,
    Product,
    Resource,
    Warehouse,
)
from app.src.optimizer import ProductionOptimizer


def create_enterprise(
    *,
    demands: tuple[list[float], ...] | None = None,
    setup_costs: dict[tuple[str, str], float] | None = None,
    horizon: int = 1,
) -> Enterprise:
    if demands is None:
        demands = ([1.0] * horizon, [1.0] * horizon)
    products = [
        Product(
            id=product_id,
            name=product_id,
            unit_price=10.0,
            unit_cost=2.0,
            defect_rate=0.0,
            resource_requirements={"labor": 1.0},
            demand_by_week=demands[index],
        )
        for index, product_id in enumerate(("A", "B"))
    ]
    return Enterprise(
        products=products,
        resources=[Resource(id="labor", name="Labor", weekly_capacity=2.0)],
        equipment=[
            Equipment(
                id="machine",
                name="Machine",
                weekly_capacity=2.0,
                setup_costs=setup_costs or {},
            )
        ],
        warehouse=Warehouse(capacity=10.0),
        planning_horizon=horizon,
    )


def enterprise_data() -> dict[str, object]:
    return {
        "planning_horizon": 1,
        "products": [
            {
                "id": "A",
                "name": "Product A",
                "unit_price": 10,
                "unit_cost": 2,
                "defect_rate": 0,
                "resource_requirements": {"labor": 1},
                "demand_by_week": [1],
            }
        ],
        "resources": [
            {"id": "labor", "name": "Labor", "weekly_capacity": 1}
        ],
        "equipment": [
            {
                "id": "machine",
                "name": "Machine",
                "weekly_capacity": 1,
                "setup_costs": [
                    {"from": "A", "to": "A", "cost": 1.5}
                ],
            }
        ],
        "warehouse": {"capacity": 2},
    }


def test_coordinator_passes_genetic_order_to_bellman_setup_costs() -> None:
    enterprise = create_enterprise(
        setup_costs={("A", "B"): 100.0, ("B", "A"): 0.0}
    )

    result = ProductionOptimizer().optimize(enterprise, seed=3)

    assert [
        batch.product_id for batch in result.weekly_plans[0].batch_sequence or []
    ] == ["B", "A"]
    assert result.total_profit == pytest.approx(16.0)
    assert result.total_cost == pytest.approx(4.0)
    assert result.batch_sequence == result.weekly_plans[0].batch_sequence


def test_coordinator_carries_initial_inventory_between_weeks() -> None:
    enterprise = Enterprise(
        products=[
            Product(
                id="A",
                name="A",
                unit_price=10.0,
                unit_cost=2.0,
                defect_rate=0.0,
                resource_requirements={},
                demand_by_week=[1.0, 1.0],
            )
        ],
        resources=[],
        equipment=[],
        warehouse=Warehouse(capacity=5.0),
        planning_horizon=2,
    )

    result = ProductionOptimizer().optimize(
        enterprise,
        initial_inventory={"A": 2.0},
        seed=7,
    )

    assert result.inventories == {"A": [1.0, 0.0]}
    assert [plan.quantities["A"] for plan in result.weekly_plans] == [0.0, 0.0]
    assert result.total_profit == pytest.approx(20.0)
    assert result.total_cost == pytest.approx(0.0)


def test_coordinator_charges_setup_between_weekly_genetic_orders() -> None:
    enterprise = create_enterprise(
        demands=([1.0, 0.0], [0.0, 1.0]),
        setup_costs={("A", "B"): 7.0, ("B", "A"): 2.0},
        horizon=2,
    )

    result = ProductionOptimizer().optimize(enterprise, seed=13)

    assert [
        [batch.product_id for batch in plan.batch_sequence or []]
        for plan in result.weekly_plans
    ] == [["A"], ["B"]]
    assert result.total_cost == pytest.approx(11.0)
    assert result.total_profit == pytest.approx(9.0)


def test_loader_builds_enterprise_and_rejects_bad_data(tmp_path) -> None:
    data_path = tmp_path / "enterprise.json"
    data_path.write_text(json.dumps(enterprise_data()), encoding="utf-8")

    loaded = load_enterprise(str(data_path))

    assert loaded.planning_horizon == 1
    assert loaded.products[0].id == "A"
    assert loaded.equipment[0].setup_costs == {("A", "A"): 1.5}

    invalid_data = enterprise_data()
    invalid_data["planning_horizon"] = 2
    with pytest.raises(ValueError, match="весь горизонт"):
        validate_enterprise_data(invalid_data)

    invalid_data["planning_horizon"] = 1.0
    with pytest.raises(ValueError, match="положительным целым"):
        validate_enterprise_data(invalid_data)


def test_loader_enforces_numeric_scale_required_fields_and_integer_quantities() -> None:
    data = enterprise_data()
    data["products"][0]["unit_price"] = 10.001
    with pytest.raises(ValueError, match="не более 2 знаков"):
        validate_enterprise_data(data)

    data = enterprise_data()
    data["products"][0]["demand_by_week"] = [2.5]
    with pytest.raises(ValueError, match="целым числом"):
        validate_enterprise_data(data)

    data = enterprise_data()
    data["products"][0]["demand_by_week"] = [10**400]
    with pytest.raises(ValueError, match="float64"):
        validate_enterprise_data(data)

    data = enterprise_data()
    data["products"][0]["unit_cost"] = "2"
    with pytest.raises(ValueError, match="конечным числом"):
        validate_enterprise_data(data)

    data = enterprise_data()
    data["resources"][0]["weekly_capacity"] = 1.2345
    validate_enterprise_data(data)
    data["resources"][0]["weekly_capacity"] = 1.23456
    with pytest.raises(ValueError, match="не более 4 знаков"):
        validate_enterprise_data(data)

    data = enterprise_data()
    data["products"][0]["defect_rate"] = float("nan")
    with pytest.raises(ValueError, match="конечным числом"):
        validate_enterprise_data(data)

    data = enterprise_data()
    del data["equipment"]
    with pytest.raises(ValueError, match="equipment"):
        validate_enterprise_data(data)


def test_loader_validates_initial_stock_and_storage_costs() -> None:
    data = enterprise_data()
    data["initial_inventory"] = {"A": 1.5}
    with pytest.raises(ValueError, match="целым числом"):
        validate_enterprise_data(data)

    data["initial_inventory"] = {"A": 3}
    with pytest.raises(ValueError, match="вместимость склада"):
        validate_enterprise_data(data)

    data["initial_inventory"] = {"A": 1}
    data["holding_costs"] = {"A": 1.234}
    with pytest.raises(ValueError, match="не более 2 знаков"):
        validate_enterprise_data(data)


def test_loader_rejects_non_finite_json_literals(tmp_path) -> None:
    input_path = tmp_path / "non-finite.json"
    input_path.write_text('{"value": NaN}', encoding="utf-8")

    with pytest.raises(ValueError, match="Недопустимое числовое значение"):
        load_enterprise(str(input_path))


def test_cli_runs_pipeline_and_serializes_result(tmp_path) -> None:
    input_path = tmp_path / "enterprise.json"
    output_path = tmp_path / "result.json"
    input_path.write_text(json.dumps(enterprise_data()), encoding="utf-8")

    assert run_optimization(str(input_path), seed=11, output_path=str(output_path)) == 0

    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert output["weekly_plans"][0]["quantities"] == {"A": 1.0}
    assert output["batch_sequence"] == [{"product_id": "A", "quantity": 1.0}]
    assert output["total_profit"] == pytest.approx(8.0)


def test_cli_writes_intermediate_calculation_journal(tmp_path) -> None:
    input_path = tmp_path / "enterprise.json"
    output_path = tmp_path / "result.json"
    log_path = tmp_path / "calculation.jsonl"
    data = enterprise_data()
    product_b = dict(data["products"][0])
    product_b.update({"id": "B", "name": "Product B"})
    data["products"].append(product_b)
    data["resources"][0]["weekly_capacity"] = 2
    data["equipment"][0]["weekly_capacity"] = 2
    data["warehouse"]["capacity"] = 2
    input_path.write_text(json.dumps(data), encoding="utf-8")

    assert main(
        [
            str(input_path),
            "--output",
            str(output_path),
            "--log",
            str(log_path),
        ]
    ) == 0

    entries = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    events = {(entry["module"], entry["event"]) for entry in entries}
    assert ("pipeline", "started") in events
    assert ("data_loader", "enterprise_loaded") in events
    assert ("simplex", "problem_prepared") in events
    assert ("simplex", "pivot") in events
    assert ("simplex", "weekly_plan") in events
    assert ("simplex", "weekly_alternatives_completed") in events
    assert ("genetic", "search_completed") in events
    assert ("genetic", "generation_completed") in events
    assert ("bellman", "action_evaluated") in events
    assert ("bellman", "candidate_scored") in events
    assert ("bellman", "optimization_completed") in events
    assert ("optimizer", "result_validated") in events
    assert ("pipeline", "result_saved") in events
    assert [entry["sequence"] for entry in entries] == list(
        range(1, len(entries) + 1)
    )
    assert all(entry["run_id"] == entries[0]["run_id"] for entry in entries)


def test_optimizer_returns_feasible_integer_production_candidate(tmp_path) -> None:
    data = enterprise_data()
    data["products"][0]["defect_rate"] = 0.02
    data["resources"][0]["weekly_capacity"] = 2
    data["equipment"][0]["weekly_capacity"] = 2
    input_path = tmp_path / "enterprise.json"
    output_path = tmp_path / "result.json"
    input_path.write_text(json.dumps(data), encoding="utf-8")
    enterprise = load_enterprise(str(input_path))
    optimizer = ProductionOptimizer()
    result = optimizer.optimize(enterprise, seed=5)
    exact_quantity = result.weekly_plans[0].quantities["A"]

    optimizer.save_results(result, str(output_path))

    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert exact_quantity == 1.0
    assert result.weekly_plans[0].quantities["A"] == exact_quantity
    assert output["weekly_plans"][0]["quantities"]["A"] == 1
    assert output["weekly_plans"][0]["batch_sequence"][0]["quantity"] == 1
    assert output["weekly_plans"][0]["batch_count"] == 1
    assert output["batch_sequence"][0]["quantity"] == 1
    assert output["weekly_plans"][0]["profit"] == round(
        result.weekly_plans[0].profit,
        2,
    )
    assert output["weekly_plans"][0]["defect_rates"] == {"A": 0.02}
    assert output["weekly_plans"][0]["equipment_utilization_percent"] == 50.0
    assert output["total_sales"]["A"] == 1


def test_cli_reports_input_errors_with_nonzero_status(tmp_path, capsys) -> None:
    missing_path = tmp_path / "missing.json"

    assert main([str(missing_path)]) == 2

    captured = capsys.readouterr()
    assert "Не удалось прочитать файл" in captured.err
