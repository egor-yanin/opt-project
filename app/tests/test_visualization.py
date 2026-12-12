"""Проверки экспорта и построения графиков визуализации."""

import os
from pathlib import Path

import pytest

from app.src.data_loader import load_enterprise
from app.src.genetic import GeneticAlgorithmConfig, GeneticAlgorithm
from app.src.models import (
    Equipment,
    Enterprise,
    Product,
    ProductionBatch,
    Resource,
    Warehouse,
    WeeklyProductionPlan,
)
from app.src.optimizer import ProductionOptimizer
from app.src.visualization import (
    create_visualization_report,
    export_visualization_data,
    plot_batch_sequence,
    plot_bellman_actions,
    plot_bellman_values,
    plot_demand_vs_sales,
    plot_genetic_convergence,
    plot_inventory_levels,
    plot_production_plan,
    plot_profit_cost_structure,
    plot_resource_utilization,
)


def create_enterprise() -> Enterprise:
    return Enterprise(
        products=[
            Product(
                id="A",
                name="A",
                unit_price=10.0,
                unit_cost=2.0,
                defect_rate=0.0,
                resource_requirements={"labor": 1.0},
                demand_by_week=[2.0, 1.0],
            ),
        ],
        resources=[Resource(id="labor", name="Labor", weekly_capacity=4.0)],
        equipment=[
            Equipment(
                id="machine",
                name="Machine",
                weekly_capacity=4.0,
                setup_costs={("A", "A"): 1.0},
            )
        ],
        warehouse=Warehouse(capacity=5.0),
        planning_horizon=2,
        holding_costs={"A": 0.5},
    )


@pytest.fixture
def enterprise_and_result():
    enterprise = create_enterprise()
    result = ProductionOptimizer().optimize(enterprise, seed=5)
    return enterprise, result


def test_visualization_exports_production_inventory_and_resource_figures(
    tmp_path,
    enterprise_and_result,
) -> None:
    enterprise, result = enterprise_and_result

    production_path = tmp_path / "production.png"
    inventory_path = tmp_path / "inventory.png"
    resource_path = tmp_path / "resource.png"
    plot_production_plan(result, str(production_path), enterprise)
    plot_inventory_levels(result, str(inventory_path), enterprise)
    plot_resource_utilization(result, str(resource_path), enterprise)

    assert production_path.stat().st_size > 0
    assert inventory_path.stat().st_size > 0
    assert resource_path.stat().st_size > 0


def test_visualization_exports_profit_demand_and_batch_figures(
    tmp_path,
    enterprise_and_result,
) -> None:
    enterprise, result = enterprise_and_result

    profit_path = tmp_path / "profit.png"
    demand_path = tmp_path / "demand.png"
    batch_path = tmp_path / "batch.png"
    plot_profit_cost_structure(result, str(profit_path))
    plot_demand_vs_sales(result, enterprise, str(demand_path))
    plot_batch_sequence(
        type("BatchContainer", (), {"sequence": result.batch_sequence})(),
        str(batch_path),
    )

    assert profit_path.stat().st_size > 0
    assert demand_path.stat().st_size > 0
    assert batch_path.stat().st_size > 0


def test_exact_value_table_has_separate_readable_panel(
    tmp_path,
    enterprise_and_result,
) -> None:
    enterprise, result = enterprise_and_result

    figure = plot_demand_vs_sales(
        result,
        enterprise,
        str(tmp_path / "demand-readable.png"),
    )

    assert figure.get_size_inches()[1] >= 7.0
    assert len(figure.axes) == 2
    table_axis = figure.axes[1]
    assert table_axis.get_position().height >= 0.35


def test_algorithm_visualizations_and_exact_csv_export(
    tmp_path,
    enterprise_and_result,
) -> None:
    enterprise, result = enterprise_and_result
    genetic = GeneticAlgorithm(
        GeneticAlgorithmConfig(
            population_size=4,
            generations=3,
            crossover_rate=0.9,
            mutation_rate=0.2,
            seed=5,
        )
    )
    genetic_result = genetic.optimize_result(
        enterprise,
        result.batch_sequence,
    )
    ga_path = tmp_path / "ga.png"
    batch_path = tmp_path / "ga_batch.png"
    plot_genetic_convergence(genetic_result, str(ga_path))
    plot_batch_sequence(genetic_result, str(batch_path))

    bellman_path = tmp_path / "bellman.png"
    actions_path = tmp_path / "actions.png"
    plot_bellman_values(
        type("BellmanContainer", (), {
            "value_function": {(0, (0.0,), None): 12.0, (1, (0.0,), "A"): 8.0}
        })(),
        str(bellman_path),
    )
    plot_bellman_actions(
        type("BellmanContainer", (), {
            "optimal_actions": {
                (0, (0.0,), None): WeeklyProductionPlan(
                    week=0,
                    quantities={"A": 2.0},
                    resource_usage={"labor": 2.0},
                    profit=12.0,
                    batch_sequence=[ProductionBatch("A", 2.0)],
                )
            }
        })(),
        enterprise,
        str(actions_path),
    )

    csv_directory = tmp_path / "csv"
    exported = export_visualization_data(result, enterprise, str(csv_directory))

    assert ga_path.stat().st_size > 0
    assert batch_path.stat().st_size > 0
    assert bellman_path.stat().st_size > 0
    assert actions_path.stat().st_size > 0
    assert len(exported) == 5
    assert all(os.path.isfile(path) for path in exported)
    assert (csv_directory / "production.csv").is_file()


def test_full_report_creates_png_and_csv_files(
    tmp_path,
    enterprise_and_result,
) -> None:
    enterprise, result = enterprise_and_result
    report_directory = tmp_path / "report"

    exported = create_visualization_report(
        enterprise,
        result,
        str(report_directory),
    )

    assert len(exported) == 11
    assert all(Path(path).is_file() for path in exported)


def test_demonstration_data_has_inventory_holding_and_unmet_demand() -> None:
    enterprise = load_enterprise("app/data/enterprise.json")
    result = ProductionOptimizer().optimize(enterprise, seed=42)

    assert sum(result.inventories["A"]) > 0
    assert result.total_holding_cost > 0
    unmet_penalty = sum(
        max(
            0.0,
            product.demand_by_week[plan.week]
            - plan.sales.get(product.id, 0.0),
        )
        * product.unit_price
        for product in enterprise.products
        for plan in result.weekly_plans
    )
    assert unmet_penalty > 0
