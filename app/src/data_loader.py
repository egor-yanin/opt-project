"""Загрузка и валидация исходных данных предприятия."""

import json
from decimal import Decimal, InvalidOperation
from math import isfinite
from pathlib import Path

if __package__:
    from .models import Enterprise, Equipment, Product, Resource, Warehouse
else:
    from models import Enterprise, Equipment, Product, Resource, Warehouse


def load_enterprise(path: str) -> Enterprise:
    """Загрузить модель предприятия из проверенного JSON-файла.

    Десятичные значения сначала разбираются без потери точности, затем
    приводятся к `float` после проверки точности каждого параметра.

    Args:
        path: Путь к UTF-8 JSON-файлу с параметрами предприятия.

    Returns:
        Заполненная модель `Enterprise`.

    Raises:
        ValueError: Если файл недоступен, содержит некорректный JSON или
            параметры не соответствуют схеме и ограничениям.
    """
    try:
        raw_data = json.loads(
            Path(path).read_text(encoding="utf-8"),
            parse_float=Decimal,
            parse_constant=_reject_json_constant,
        )
    except OSError as error:
        raise ValueError(f"Не удалось прочитать файл исходных данных: {path}") from error
    except UnicodeDecodeError as error:
        raise ValueError("Файл исходных данных должен быть в кодировке UTF-8.") from error
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Файл исходных данных содержит некорректный JSON: {error.msg}."
        ) from error

    if not isinstance(raw_data, dict):
        raise ValueError("Корневой объект JSON должен быть объектом предприятия.")
    validate_enterprise_data(raw_data)

    products: list[Product] = []
    for index, raw_product in enumerate(_list(raw_data.get("products"), "products")):
        product = _object(raw_product, f"products[{index}]")
        requirements = _object(
            product.get("resource_requirements"),
            f"products[{index}].resource_requirements",
        )
        demand = _list(
            product.get("demand_by_week"),
            f"products[{index}].demand_by_week",
        )
        products.append(
            Product(
                id=_string(product.get("id"), f"products[{index}].id"),
                name=_string(product.get("name"), f"products[{index}].name"),
                unit_price=_number(product.get("unit_price"), "unit_price", 2),
                unit_cost=_number(product.get("unit_cost"), "unit_cost", 2),
                defect_rate=_number(product.get("defect_rate"), "defect_rate", 4),
                resource_requirements={
                    _string(resource_id, "resource id"): _number(
                        quantity,
                        "resource requirement",
                        4,
                    )
                    for resource_id, quantity in requirements.items()
                },
                demand_by_week=[
                    _integer_quantity(quantity, f"demand_by_week[{week}]")
                    for week, quantity in enumerate(demand)
                ],
            )
        )

    resources: list[Resource] = []
    for index, raw_resource in enumerate(_list(raw_data.get("resources"), "resources")):
        resource = _object(raw_resource, f"resources[{index}]")
        resources.append(
            Resource(
                id=_string(resource.get("id"), f"resources[{index}].id"),
                name=_string(resource.get("name"), f"resources[{index}].name"),
                weekly_capacity=_number(
                    resource.get("weekly_capacity"),
                    f"resources[{index}].weekly_capacity",
                    4,
                ),
            )
        )

    equipment: list[Equipment] = []
    for index, raw_machine in enumerate(_list(raw_data.get("equipment"), "equipment")):
        machine = _object(raw_machine, f"equipment[{index}]")
        setup_costs: dict[tuple[str, str], float] = {}
        for transition_index, raw_transition in enumerate(
            _list(machine.get("setup_costs"), f"equipment[{index}].setup_costs")
        ):
            transition = _object(
                raw_transition,
                f"equipment[{index}].setup_costs[{transition_index}]",
            )
            key = (
                _string(transition.get("from"), "setup transition from"),
                _string(transition.get("to"), "setup transition to"),
            )
            setup_costs[key] = _number(
                transition.get("cost"),
                "setup transition cost",
                2,
            )
        equipment.append(
            Equipment(
                id=_string(machine.get("id"), f"equipment[{index}].id"),
                name=_string(machine.get("name"), f"equipment[{index}].name"),
                weekly_capacity=_number(
                    machine.get("weekly_capacity"),
                    f"equipment[{index}].weekly_capacity",
                    4,
                ),
                setup_costs=setup_costs,
            )
        )

    warehouse_data = _object(raw_data.get("warehouse"), "warehouse")
    holding_costs = {
        product_id: _number(cost, f"holding_costs.{product_id}", 2)
        for product_id, cost in _object(
            raw_data.get("holding_costs", {}),
            "holding_costs",
        ).items()
    }
    initial_inventory = {
        product_id: _integer_quantity(quantity, f"initial_inventory.{product_id}")
        for product_id, quantity in _object(
            raw_data.get("initial_inventory", {}),
            "initial_inventory",
        ).items()
    }
    return Enterprise(
        products=products,
        resources=resources,
        equipment=equipment,
        warehouse=Warehouse(
            capacity=_number(warehouse_data.get("capacity"), "warehouse.capacity", 2)
        ),
        planning_horizon=_positive_int(raw_data.get("planning_horizon", 12)),
        holding_costs=holding_costs,
        initial_inventory=initial_inventory,
    )


def validate_enterprise_data(data: dict[str, object]) -> None:
    """Проверить структуру и значения входных данных предприятия.

    Проверяются обязательные поля, ссылки между сущностями, диапазоны чисел,
    допустимая десятичная точность и целочисленные количества.

    Args:
        data: Декодированный корневой JSON-объект предприятия.

    Raises:
        ValueError: Если структура или хотя бы одно значение недопустимы.
    """
    if not isinstance(data, dict):
        raise ValueError("Корневой объект JSON должен быть объектом предприятия.")
    horizon = _positive_int(data.get("planning_horizon", 12))

    products = _list(data.get("products"), "products")
    if not products:
        raise ValueError("products должен содержать хотя бы один продукт.")
    product_ids: set[str] = set()
    for index, value in enumerate(products):
        product = _object(value, f"products[{index}]")
        product_id = _string(product.get("id"), f"products[{index}].id")
        if product_id in product_ids:
            raise ValueError(f"Идентификаторы продуктов должны быть уникальными: {product_id}.")
        product_ids.add(product_id)
        _string(product.get("name"), f"products[{index}].name")
        unit_price = _number(product.get("unit_price"), f"products[{index}].unit_price", 2)
        unit_cost = _number(product.get("unit_cost"), f"products[{index}].unit_cost", 2)
        defect_rate = _number(
            product.get("defect_rate"),
            f"products[{index}].defect_rate",
            4,
        )
        if unit_price < 0 or unit_cost < 0:
            raise ValueError("Цена и себестоимость продукта должны быть неотрицательными.")
        if not 0 <= defect_rate <= 1:
            raise ValueError("defect_rate должен находиться в диапазоне от 0 до 1.")
        demand = _list(product.get("demand_by_week"), f"products[{index}].demand_by_week")
        if len(demand) < horizon:
            raise ValueError(
                f"Для продукта {product_id} спрос должен быть задан на весь горизонт."
            )
        for week, quantity in enumerate(demand):
            _integer_quantity(
                quantity,
                f"products[{index}].demand_by_week[{week}]",
            )
        requirements = _object(
            product.get("resource_requirements"),
            f"products[{index}].resource_requirements",
        )
        for resource_id, quantity in requirements.items():
            _string(resource_id, f"products[{index}].resource_requirements key")
            _number(quantity, f"resource_requirements.{resource_id}", 4)
            if quantity < 0:
                raise ValueError("Требования к ресурсам должны быть неотрицательными.")

    resources = _list(data.get("resources"), "resources")
    resource_ids: set[str] = set()
    for index, value in enumerate(resources):
        resource = _object(value, f"resources[{index}]")
        resource_id = _string(resource.get("id"), f"resources[{index}].id")
        if resource_id in resource_ids:
            raise ValueError(f"Идентификаторы ресурсов должны быть уникальными: {resource_id}.")
        resource_ids.add(resource_id)
        _string(resource.get("name"), f"resources[{index}].name")
        _nonnegative_number(
            resource.get("weekly_capacity"),
            f"resources[{index}].weekly_capacity",
            4,
        )

    for index, value in enumerate(products):
        requirements = _object(value.get("resource_requirements"), f"products[{index}].resource_requirements")
        unknown_resources = set(requirements) - resource_ids
        if unknown_resources:
            raise ValueError(
                f"Неизвестные ресурсы в продукте {value.get('id')}: "
                f"{sorted(unknown_resources)}."
            )

    equipment = _list(data.get("equipment"), "equipment")
    equipment_ids: set[str] = set()
    for index, value in enumerate(equipment):
        machine = _object(value, f"equipment[{index}]")
        machine_id = _string(machine.get("id"), f"equipment[{index}].id")
        if machine_id in equipment_ids:
            raise ValueError(f"Идентификаторы оборудования должны быть уникальными: {machine_id}.")
        equipment_ids.add(machine_id)
        _string(machine.get("name"), f"equipment[{index}].name")
        _nonnegative_number(
            machine.get("weekly_capacity"),
            f"equipment[{index}].weekly_capacity",
            4,
        )
        transitions = _list(
            machine.get("setup_costs"),
            f"equipment[{index}].setup_costs",
        )
        seen_transitions: set[tuple[str, str]] = set()
        for transition_index, raw_transition in enumerate(transitions):
            transition = _object(
                raw_transition,
                f"equipment[{index}].setup_costs[{transition_index}]",
            )
            previous = _string(transition.get("from"), "setup transition from")
            following = _string(transition.get("to"), "setup transition to")
            if previous not in product_ids or following not in product_ids:
                raise ValueError("Переналадка ссылается на неизвестный продукт.")
            key = (previous, following)
            if key in seen_transitions:
                raise ValueError(f"Для перехода {key} задана повторная стоимость.")
            seen_transitions.add(key)
            _nonnegative_number(transition.get("cost"), "setup transition cost", 2)

    warehouse = _object(data.get("warehouse"), "warehouse")
    warehouse_capacity = _nonnegative_number(
        warehouse.get("capacity"),
        "warehouse.capacity",
        2,
    )
    holding_costs = _object(data.get("holding_costs", {}), "holding_costs")
    for product_id, cost in holding_costs.items():
        if product_id not in product_ids:
            raise ValueError(f"Стоимость хранения задана для неизвестного продукта {product_id}.")
        _nonnegative_number(cost, f"holding_costs.{product_id}", 2)
    initial_inventory = _object(data.get("initial_inventory", {}), "initial_inventory")
    for product_id, quantity in initial_inventory.items():
        if product_id not in product_ids:
            raise ValueError(f"Начальный запас задан для неизвестного продукта {product_id}.")
        _integer_quantity(quantity, f"initial_inventory.{product_id}")
    if sum(
        _integer_quantity(quantity, f"initial_inventory.{product_id}")
        for product_id, quantity in initial_inventory.items()
    ) > warehouse_capacity:
        raise ValueError("Начальные запасы превышают вместимость склада.")


def _object(value: object, name: str) -> dict[str, object]:
    """Проверить, что значение является объектом JSON.

    Args:
        value: Проверяемое значение.
        name: Имя поля для сообщения об ошибке.

    Returns:
        Значение как словарь.

    Raises:
        ValueError: Если значение не является словарём.
    """
    if not isinstance(value, dict):
        raise ValueError(f"{name} должен быть объектом.")
    return value


def _list(value: object, name: str) -> list[object]:
    """Проверить, что значение является массивом JSON.

    Args:
        value: Проверяемое значение.
        name: Имя поля для сообщения об ошибке.

    Returns:
        Значение как список.

    Raises:
        ValueError: Если значение не является списком.
    """
    if not isinstance(value, list):
        raise ValueError(f"{name} должен быть списком.")
    return value


def _string(value: object, name: str) -> str:
    """Проверить непустую строку и вернуть её.

    Args:
        value: Проверяемое значение.
        name: Имя поля для сообщения об ошибке.

    Returns:
        Проверенная строка.

    Raises:
        ValueError: Если значение не является непустой строкой.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} должен быть непустой строкой.")
    return value


def _number(value: object, name: str, max_places: int | None = None) -> float:
    """Проверить конечное число и допустимую десятичную точность.

    Args:
        value: Числовое значение, не являющееся булевым.
        name: Имя поля для сообщения об ошибке.
        max_places: Максимальное число знаков после запятой.

    Returns:
        Проверенное число в формате `float`.

    Raises:
        ValueError: Если значение нечисловое, бесконечное или слишком точное.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, Decimal))
    ):
        raise ValueError(f"{name} должен быть конечным числом.")
    try:
        decimal = Decimal(str(value))
        value_as_float = float(decimal)
    except (InvalidOperation, ValueError, OverflowError) as error:
        raise ValueError(f"{name} должен быть конечным числом.") from error
    if not decimal.is_finite() or not isfinite(value_as_float):
        raise ValueError(f"{name} должен быть конечным числом.")
    if max_places is not None and max(0, -decimal.as_tuple().exponent) > max_places:
        raise ValueError(f"{name} допускает не более {max_places} знаков после запятой.")
    return float(decimal)


def _nonnegative_number(
    value: object,
    name: str,
    max_places: int | None = None,
) -> float:
    """Проверить число на конечность, точность и неотрицательность.

    Args:
        value: Проверяемое значение.
        name: Имя поля для сообщения об ошибке.
        max_places: Максимальное число знаков после запятой.

    Returns:
        Проверенное число в формате `float`.

    Raises:
        ValueError: Если значение отрицательное или не прошло числовую проверку.
    """
    number = _number(value, name, max_places)
    if number < 0:
        raise ValueError(f"{name} должен быть неотрицательным.")
    return number


def _integer_quantity(value: object, name: str) -> int:
    """Проверить неотрицательное целое количество, представимое как float64.

    Args:
        value: Проверяемое значение.
        name: Имя поля для сообщения об ошибке.

    Returns:
        Проверенное значение типа `int`.

    Raises:
        ValueError: Если значение дробное, отрицательное или нечисловое.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{name} должно быть целым числом.")
    try:
        decimal = Decimal(str(value))
    except (InvalidOperation, ValueError, OverflowError) as error:
        raise ValueError(f"{name} должно быть целым числом.") from error
    if not decimal.is_finite() or decimal < 0 or decimal != decimal.to_integral_value():
        raise ValueError(f"{name} должно быть неотрицательным целым числом.")
    try:
        finite_as_float = isfinite(float(decimal))
    except (OverflowError, ValueError):
        finite_as_float = False
    if not finite_as_float:
        raise ValueError(f"{name} должно быть конечным числом float64.")
    return int(decimal)


def _positive_int(value: object) -> int:
    """Проверить положительное целое значение горизонта планирования.

    Args:
        value: Проверяемое значение.

    Returns:
        Проверенный горизонт типа `int`.

    Raises:
        ValueError: Если значение не является положительным целым числом.
    """
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("planning_horizon должен быть положительным целым числом.")
    return value


def _reject_json_constant(value: str) -> None:
    """Отклонить нестандартный числовой литерал JSON.

    Args:
        value: Литерал `NaN` или бесконечности из JSON-парсера.

    Raises:
        ValueError: Всегда, поскольку такие значения запрещены проектом.
    """
    raise ValueError(f"Недопустимое числовое значение в JSON: {value}.")
