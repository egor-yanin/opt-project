"""Проверки генетического алгоритма упорядочивания производственных партий."""

from collections import Counter

import pytest

from app.src.genetic import GeneticAlgorithm, GeneticAlgorithmConfig
from app.src.models import Equipment, Enterprise, Product, ProductionBatch, Warehouse


def create_enterprise(
    setup_costs: dict[tuple[str, str], float] | None = None,
) -> Enterprise:
    return Enterprise(
        products=[
            Product(
                id=product_id,
                name=product_id,
                unit_price=10.0,
                unit_cost=2.0,
                defect_rate=0.0,
                resource_requirements={},
                demand_by_week=[10.0],
            )
            for product_id in ("A", "B", "C")
        ],
        resources=[],
        equipment=[
            Equipment(
                id="machine-1",
                name="Оборудование 1",
                weekly_capacity=100.0,
                setup_costs=setup_costs or {},
            ),
            Equipment(
                id="machine-2",
                name="Оборудование 2",
                weekly_capacity=100.0,
                setup_costs={("A", "B"): 3.0},
            ),
        ],
        warehouse=Warehouse(capacity=100.0),
        planning_horizon=1,
    )


def batch(product_id: str, quantity: float = 1.0) -> ProductionBatch:
    return ProductionBatch(product_id=product_id, quantity=quantity)


def config(
    *,
    population_size: int = 30,
    generations: int = 20,
    crossover_rate: float = 0.9,
    mutation_rate: float = 0.2,
    seed: int | None = 42,
    stagnation_limit: int | None = None,
) -> GeneticAlgorithmConfig:
    return GeneticAlgorithmConfig(
        population_size=population_size,
        generations=generations,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        seed=seed,
        stagnation_limit=stagnation_limit,
    )


def test_fitness_sums_transition_costs_across_equipment() -> None:
    enterprise = create_enterprise(
        {
            ("A", "B"): 2.0,
            ("B", "A"): 4.0,
        }
    )
    algorithm = GeneticAlgorithm(config())

    fitness = algorithm.calculate_fitness(
        enterprise,
        [batch("A"), batch("B"), batch("A")],
    )

    assert fitness == -9.0


def test_fitness_treats_missing_transition_cost_as_zero() -> None:
    algorithm = GeneticAlgorithm(config())

    assert algorithm.calculate_fitness(
        create_enterprise(),
        [batch("C"), batch("A")],
    ) == 0.0


def test_optimize_returns_no_more_costly_permutation_and_is_reproducible() -> None:
    enterprise = create_enterprise(
        {
            ("A", "B"): 10.0,
            ("B", "C"): 10.0,
            ("A", "C"): 1.0,
            ("C", "B"): 1.0,
        }
    )
    batches = [batch("A"), batch("B"), batch("C")]
    algorithm = GeneticAlgorithm(config(seed=123))

    first_result = algorithm.optimize(enterprise, batches)
    second_result = algorithm.optimize(enterprise, batches)

    assert Counter((item.product_id, item.quantity) for item in first_result) == Counter(
        (item.product_id, item.quantity) for item in batches
    )
    assert algorithm.calculate_fitness(enterprise, first_result) >= (
        algorithm.calculate_fitness(enterprise, batches)
    )
    assert first_result == second_result
    assert batches == [batch("A"), batch("B"), batch("C")]


def test_crossover_preserves_repeated_batches() -> None:
    algorithm = GeneticAlgorithm(config(seed=7))
    first_parent = [batch("A", 1), batch("A", 1), batch("B", 2), batch("C", 3)]
    second_parent = [batch("C", 3), batch("A", 1), batch("B", 2), batch("A", 1)]

    child = algorithm.crossover(first_parent, second_parent)

    assert Counter((item.product_id, item.quantity) for item in child) == Counter(
        (item.product_id, item.quantity) for item in first_parent
    )
    assert first_parent == [
        batch("A", 1),
        batch("A", 1),
        batch("B", 2),
        batch("C", 3),
    ]


def test_selection_handles_negative_fitness() -> None:
    algorithm = GeneticAlgorithm(config(seed=1))
    population = [[batch("A")], [batch("B")]]

    selected = algorithm.select(population, [-10.0, -2.0])

    assert selected == [batch("B")]
    assert selected is not population[1]


def test_mutation_swaps_two_batches_without_changing_the_input() -> None:
    algorithm = GeneticAlgorithm(config(mutation_rate=1.0, seed=2))
    sequence = [batch("A"), batch("B"), batch("C")]

    mutated = algorithm.mutate(sequence)

    assert mutated != sequence
    assert Counter((item.product_id, item.quantity) for item in mutated) == Counter(
        (item.product_id, item.quantity) for item in sequence
    )
    assert sequence == [batch("A"), batch("B"), batch("C")]


@pytest.mark.parametrize(
    ("population_size", "generations", "crossover_rate", "mutation_rate"),
    [
        (0, 1, 0.5, 0.5),
        (1, -1, 0.5, 0.5),
        (1, 1, -0.1, 0.5),
        (1, 1, 0.5, 1.1),
    ],
)
def test_config_rejects_invalid_parameters(
    population_size: int,
    generations: int,
    crossover_rate: float,
    mutation_rate: float,
) -> None:
    with pytest.raises(ValueError):
        GeneticAlgorithmConfig(
            population_size=population_size,
            generations=generations,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
        )


def test_optimize_handles_empty_and_single_batch_inputs() -> None:
    algorithm = GeneticAlgorithm(config())
    enterprise = create_enterprise()
    single_batch = batch("A")

    assert algorithm.optimize(enterprise, []) == []
    assert algorithm.optimize(enterprise, [single_batch]) == [single_batch]


def test_optimize_rejects_batch_for_unknown_product() -> None:
    with pytest.raises(ValueError, match="неизвестные продукты"):
        GeneticAlgorithm(config()).optimize(create_enterprise(), [batch("unknown")])


def test_crossover_rejects_parents_with_different_batches() -> None:
    with pytest.raises(ValueError, match="одинаковые партии"):
        GeneticAlgorithm(config()).crossover(
            [batch("A"), batch("B")],
            [batch("A"), batch("C")],
        )


def test_fitness_rejects_negative_setup_cost() -> None:
    enterprise = create_enterprise({("A", "B"): -1.0})

    with pytest.raises(ValueError, match="неотрицательной"):
        GeneticAlgorithm(config()).calculate_fitness(
            enterprise,
            [batch("A"), batch("B")],
        )


def test_detailed_result_contains_metrics_history_and_final_consistency() -> None:
    enterprise = create_enterprise(
        {
            ("A", "B"): 10.0,
            ("B", "C"): 10.0,
        }
    )
    batches = [batch("A"), batch("B"), batch("C")]
    algorithm = GeneticAlgorithm(
        config(seed=123, generations=5)
    )

    first_result = algorithm.optimize_result(enterprise, batches)
    second_result = algorithm.optimize_result(enterprise, batches)

    assert first_result.sequence == second_result.sequence
    assert first_result.fitness == second_result.fitness
    assert first_result.generations_executed == second_result.generations_executed
    assert first_result.stopping_reason == second_result.stopping_reason
    assert isinstance(first_result.sequence, tuple)
    assert first_result.fitness == algorithm.calculate_fitness(
        enterprise,
        list(first_result.sequence),
    )
    assert first_result.generations_executed <= 5
    assert first_result.elapsed_seconds >= 0.0
    assert first_result.stopping_reason in {
        "generations_limit",
        "stagnation_limit",
    }
    assert len(first_result.history) == first_result.generations_executed
    assert all(
        generation.population_size == config().population_size
        for generation in first_result.history
    )
    assert first_result.initial_fitness <= first_result.fitness
    assert Counter(map(lambda item: (item.product_id, item.quantity), first_result.sequence)) == Counter(
        map(lambda item: (item.product_id, item.quantity), batches)
    )


def test_stagnation_limit_stops_when_fitness_does_not_improve() -> None:
    enterprise = create_enterprise()
    algorithm = GeneticAlgorithm(
        config(seed=9, generations=20, stagnation_limit=1)
    )

    result = algorithm.optimize_result(
        enterprise,
        [batch("A"), batch("B"), batch("C")],
    )

    assert result.generations_executed == 1
    assert result.stopping_reason == "stagnation_limit"
    assert len(result.history) == 1


def test_zero_stagnation_limit_stops_before_generations() -> None:
    enterprise = create_enterprise()
    algorithm = GeneticAlgorithm(
        config(seed=9, generations=20, stagnation_limit=0)
    )

    result = algorithm.optimize_result(
        enterprise,
        [batch("A"), batch("B"), batch("C")],
    )

    assert result.generations_executed == 0
    assert result.stopping_reason == "stagnation_limit"
    assert result.history == ()


@pytest.mark.parametrize("stagnation_limit", [-1, 1.5, True])
def test_config_rejects_invalid_stagnation_limit(
    stagnation_limit: object,
) -> None:
    with pytest.raises(ValueError, match="неотрицательным целым"):
        GeneticAlgorithmConfig(
            population_size=2,
            generations=1,
            crossover_rate=0.5,
            mutation_rate=0.5,
            stagnation_limit=stagnation_limit,
        )


def test_optimize_result_handles_empty_and_single_batches() -> None:
    algorithm = GeneticAlgorithm(config(seed=10))
    enterprise = create_enterprise()

    empty_result = algorithm.optimize_result(enterprise, [])
    single_result = algorithm.optimize_result(enterprise, [batch("A")])

    assert empty_result.sequence == ()
    assert empty_result.fitness == 0.0
    assert empty_result.generations_executed == 0
    assert empty_result.stopping_reason == "insufficient_batches"
    assert single_result.sequence == (batch("A"),)
    assert single_result.fitness == 0.0


def test_optimize_remains_compatible_with_detailed_result() -> None:
    enterprise = create_enterprise()
    batches = [batch("A"), batch("B"), batch("C")]
    algorithm = GeneticAlgorithm(config(seed=123, generations=4))

    sequence = algorithm.optimize(enterprise, batches)
    detailed = algorithm.optimize_result(enterprise, batches)

    assert tuple(sequence) == detailed.sequence
