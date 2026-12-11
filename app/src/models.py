"""Модели предметной области для планирования и оптимизации производства."""

from dataclasses import dataclass, field


@dataclass
class Product:
    """Продукция и параметры её производства и спроса."""

    id: str
    name: str
    unit_price: float
    unit_cost: float
    defect_rate: float
    resource_requirements: dict[str, float]
    demand_by_week: list[float]


@dataclass
class Resource:
    """Производственный ресурс и его недельная доступность."""

    id: str
    name: str
    weekly_capacity: float


@dataclass
class Equipment:
    """Производственное оборудование и затраты на переналадку."""

    id: str
    name: str
    weekly_capacity: float
    setup_costs: dict[tuple[str, str], float]


@dataclass
class Warehouse:
    """Вместимость складских помещений предприятия."""

    capacity: float


@dataclass
class Enterprise:
    """Параметры предприятия на плановом горизонте."""

    products: list[Product]
    resources: list[Resource]
    equipment: list[Equipment]
    warehouse: Warehouse
    planning_horizon: int = 12
    holding_costs: dict[str, float] = field(default_factory=dict)
    initial_inventory: dict[str, float] = field(default_factory=dict)


@dataclass
class ProductionBatch:
    """Партия продукции в производственной последовательности."""

    product_id: str
    quantity: float


@dataclass
class WeeklyProductionPlan:
    """Объёмы производства и расход ресурсов за неделю."""

    week: int
    quantities: dict[str, float]
    resource_usage: dict[str, float]
    profit: float
    batch_sequence: list[ProductionBatch] | None = None
    sales: dict[str, float] = field(default_factory=dict)
    revenue: float = 0.0
    production_cost: float = 0.0
    setup_cost: float = 0.0
    holding_cost: float = 0.0
    equipment_utilization_percent: float = 0.0
    defect_rates: dict[str, float] = field(default_factory=dict)


@dataclass
class OptimizationResult:
    """Сводные результаты производства, складских запасов и финансов."""

    weekly_plans: list[WeeklyProductionPlan]
    batch_sequence: list[ProductionBatch]
    inventories: dict[str, list[float]]
    total_profit: float
    total_cost: float
    elapsed_seconds: float = 0.0
    iterations: int = 0
    total_sales: dict[str, float] = field(default_factory=dict)
    total_revenue: float = 0.0
    total_production_cost: float = 0.0
    total_setup_cost: float = 0.0
    total_holding_cost: float = 0.0