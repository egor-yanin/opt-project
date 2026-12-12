"""Модели предметной области для планирования и оптимизации производства."""

from dataclasses import dataclass, field


@dataclass
class Product:
    """Продукт и параметры его выпуска, продаж и потребления ресурсов.

    Attributes:
        id: Уникальный идентификатор продукта.
        name: Отображаемое название продукта.
        unit_price: Цена продажи одной годной единицы.
        unit_cost: Себестоимость одной произведённой единицы.
        defect_rate: Доля брака от 0 до 1 включительно.
        resource_requirements: Расход каждого ресурса на единицу валового
            выпуска.
        demand_by_week: Недельный спрос в единицах продукции.
    """

    id: str
    name: str
    unit_price: float
    unit_cost: float
    defect_rate: float
    resource_requirements: dict[str, float]
    demand_by_week: list[float]


@dataclass
class Resource:
    """Ресурс с ограничением доступной мощности на каждую неделю.

    Attributes:
        id: Уникальный идентификатор ресурса.
        name: Отображаемое название ресурса.
        weekly_capacity: Доступное количество соответствующего ресурса за
            неделю.
    """

    id: str
    name: str
    weekly_capacity: float


@dataclass
class Equipment:
    """Оборудование, недельная мощность и стоимость смены продукта.

    Attributes:
        id: Уникальный идентификатор оборудования.
        name: Отображаемое название оборудования.
        weekly_capacity: Максимальный объём выпуска за неделю, в единицах
            продукции.
        setup_costs: Стоимость перехода между парами продуктов, в денежных
            единицах.
    """

    id: str
    name: str
    weekly_capacity: float
    setup_costs: dict[tuple[str, str], float]


@dataclass
class Warehouse:
    """Ограничение суммарного объёма хранимой продукции.

    Attributes:
        capacity: Максимальный суммарный запас продукции.
    """

    capacity: float


@dataclass
class Enterprise:
    """Полная модель предприятия на заданном плановом горизонте.

    Attributes:
        products: Выпускаемые продукты и их параметры.
        resources: Ограниченные производственные ресурсы.
        equipment: Оборудование и затраты на переналадку.
        warehouse: Ограничение вместимости склада.
        planning_horizon: Число недель планирования.
        holding_costs: Стоимость хранения единицы продукта за неделю.
        initial_inventory: Запасы продуктов перед первой неделей, в единицах.
    """

    products: list[Product]
    resources: list[Resource]
    equipment: list[Equipment]
    warehouse: Warehouse
    planning_horizon: int = 12
    holding_costs: dict[str, float] = field(default_factory=dict)
    initial_inventory: dict[str, float] = field(default_factory=dict)


@dataclass
class ProductionBatch:
    """Партия продукта в упорядоченном плане выпуска.

    Attributes:
        product_id: Идентификатор выпускаемого продукта.
        quantity: Валовый объём партии в единицах продукции.
    """

    product_id: str
    quantity: float


@dataclass
class WeeklyProductionPlan:
    """План выпуска, продаж и затрат на одну неделю.

    Attributes:
        week: Индекс недели, начиная с нуля.
        quantities: Валовый объём выпуска по продуктам, в единицах.
        resource_usage: Фактический расход ресурсов за неделю.
        profit: Чистая недельная прибыль.
        batch_sequence: Порядок партий; `None` означает порядок продуктов
            исходной модели.
        sales: Фактические продажи годной продукции, в единицах.
        revenue: Выручка за неделю.
        production_cost: Производственные затраты.
        setup_cost: Затраты на переналадку.
        holding_cost: Затраты на хранение остатков.
        equipment_utilization_percent: Агрегированная загрузка оборудования,
            в процентах.
        defect_rates: Доли брака по продуктам.
    """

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
    """Итоговые планы, запасы и финансовые показатели оптимизации.

    Attributes:
        weekly_plans: Выбранный производственный план для каждой недели.
        batch_sequence: Объединённый порядок партий на всём горизонте.
        inventories: Остатки каждого продукта после каждой недели, в единицах.
        total_profit: Суммарная чистая прибыль.
        total_cost: Сумма производственных затрат, переналадки и хранения.
        elapsed_seconds: Длительность оптимизации, в секундах.
        iterations: Число вычислительных итераций/состояний алгоритма.
        total_sales: Суммарные продажи по продуктам, в единицах.
        total_revenue: Суммарная выручка.
        total_production_cost: Суммарные производственные затраты.
        total_setup_cost: Суммарные затраты на переналадку.
        total_holding_cost: Суммарные затраты на хранение.
    """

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