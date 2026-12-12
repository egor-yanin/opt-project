"""Общие допуски, проверки типов и политика точности числовых данных."""

from decimal import Decimal, InvalidOperation
from math import isfinite

if __package__:
    from .models import Enterprise
else:
    from models import Enterprise


FEASIBILITY_TOLERANCE = 1e-6
SIMPLEX_OPTIMALITY_TOLERANCE = 1e-8
OBJECTIVE_TOLERANCE = 1e-6


def decimal_value(value: object, name: str) -> Decimal:
    """Преобразовать числовое значение в Decimal без потери точности.

    Args:
        value: Число типа `int`, `float` или `Decimal`; строки и bool запрещены.
        name: Имя параметра для включения в сообщение об ошибке.

    Returns:
        Конечное значение `Decimal`, которое также представимо как float64.

    Raises:
        ValueError: Если тип значения недопустим или число не является конечным.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{name} должен быть числом.")
    try:
        converted = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError(f"{name} должен быть числом.") from error
    if not converted.is_finite():
        raise ValueError(f"{name} должен быть конечным числом.")
    try:
        finite_as_float = isfinite(float(converted))
    except (OverflowError, ValueError):
        finite_as_float = False
    if not finite_as_float:
        raise ValueError(f"{name} должен быть конечным числом float64.")
    return converted


def validate_decimal_places(
    value: object,
    max_places: int,
    name: str,
) -> None:
    """Проверить, что десятичная точность не превышает заданный предел.

    Args:
        value: Проверяемое числовое значение.
        max_places: Максимальное число знаков после запятой.
        name: Имя параметра для сообщения об ошибке.

    Raises:
        ValueError: Если значение не является допустимым числом или содержит
            больше знаков после запятой, чем разрешено.
    """
    converted = decimal_value(value, name)
    decimal_places = max(0, -converted.as_tuple().exponent)
    if decimal_places > max_places:
        raise ValueError(
            f"{name} допускает не более {max_places} знаков после запятой."
        )


def validate_integer_quantity(value: object, name: str) -> None:
    """Проверить конечное неотрицательное целое количество.

    Args:
        value: Проверяемое количество.
        name: Имя параметра для сообщения об ошибке.

    Raises:
        ValueError: Если значение отрицательное, дробное или не является
            конечным числом.
    """
    converted = decimal_value(value, name)
    if converted < 0:
        raise ValueError(f"{name} должно быть неотрицательным.")
    if converted != converted.to_integral_value():
        raise ValueError(f"{name} должно быть целым числом.")


def validate_enterprise_precision(enterprise: Enterprise) -> None:
    """Проверить точность входных параметров предприятия без округления.

    Для цен и денежных затрат разрешено до двух знаков, для доли брака,
    расходов и мощностей — до четырёх. Спрос и исходные запасы должны быть
    целыми неотрицательными числами. Результаты промежуточных вычислений эта
    функция не проверяет и не изменяет.

    Args:
        enterprise: Проверяемая модель производственной системы.

    Raises:
        ValueError: Если поле нарушает требование точности или целочисленности.
    """
    for product in enterprise.products:
        validate_decimal_places(product.unit_price, 2, f"Цена продукта {product.id}")
        validate_decimal_places(product.unit_cost, 2, f"Себестоимость продукта {product.id}")
        validate_decimal_places(product.defect_rate, 4, f"Доля брака продукта {product.id}")
        for week, demand in enumerate(product.demand_by_week):
            validate_integer_quantity(
                demand,
                f"Спрос продукта {product.id} на неделе {week}",
            )
        for resource_id, amount in product.resource_requirements.items():
            validate_decimal_places(
                amount,
                4,
                f"Расход ресурса {resource_id} для продукта {product.id}",
            )

    for resource in enterprise.resources:
        validate_decimal_places(
            resource.weekly_capacity,
            4,
            f"Доступное количество ресурса {resource.id}",
        )

    for equipment in enterprise.equipment:
        validate_decimal_places(
            equipment.weekly_capacity,
            4,
            f"Доступная мощность оборудования {equipment.id}",
        )
        for transition, cost in equipment.setup_costs.items():
            validate_decimal_places(
                cost,
                2,
                f"Стоимость перенастройки {transition}",
            )

    validate_decimal_places(enterprise.warehouse.capacity, 2, "Вместимость склада")
    for product_id, cost in enterprise.holding_costs.items():
        validate_decimal_places(cost, 2, f"Стоимость хранения продукта {product_id}")
    for product_id, quantity in enterprise.initial_inventory.items():
        validate_integer_quantity(
            quantity,
            f"Начальный запас продукта {product_id}",
        )
