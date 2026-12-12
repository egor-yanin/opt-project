# Данные и интерфейсы

## Модель данных

Основные dataclass-модели находятся в `app/src/models.py`:

- `Enterprise`;
- `Product`;
- `Resource`;
- `Equipment`;
- `Warehouse`;
- `ProductionBatch`;
- `WeeklyProductionPlan`;
- `OptimizationResult`.

Предприятие содержит продукты, ресурсы, оборудование и склад. Продукт содержит цену, себестоимость, долю брака, требования к ресурсам и спрос по неделям.

## Входной JSON

Корень должен быть объектом со следующими сущностями:

- `planning_horizon`;
- `products`;
- `resources`;
- `equipment`;
- `warehouse`;
- необязательные `holding_costs`;
- необязательные `initial_inventory`.

Пример объекта стоимости переналадки:

```json
"setup_costs": [
  {"from": "A", "to": "B", "cost": 120},
  {"from": "B", "to": "A", "cost": 100}
]
```

Полный рабочий пример: [`app/data/enterprise.json`](../../app/data/enterprise.json).

## Ограничения входа

- обязательные поля должны существовать;
- идентификаторы должны быть непустыми и уникальными;
- строки вместо чисел и булевы значения отклоняются;
- `NaN` и бесконечность отклоняются;
- спрос и начальный запас — целые неотрицательные числа;
- начальный запас не превышает вместимость склада;
- точность десятичных данных контролируется загрузчиком.

## CLI-интерфейс

```bash
python app/src/main.py app/data/enterprise.json --seed 42 --output app/results/optimization_results.json --plots app/results/plots
```

Аргументы:

| Аргумент | Назначение | По умолчанию |
|---|---|---|
| `input` | JSON предприятия | Обязательный |
| `--seed` | Seed ГА | `None` |
| `--output` | Путь JSON результата | `optimization_results.json` |
| `--plots` | Каталог PNG/CSV отчёта | Не задан |

## Выходной интерфейс

`OptimizationResult` включает:

- `weekly_plans`;
- `batch_sequence`;
- `inventories`;
- `total_profit`;
- `total_cost`;
- `elapsed_seconds`;
- `iterations`;
- `total_sales`;
- `total_revenue`;
- `total_production_cost`;
- `total_setup_cost`;
- `total_holding_cost`.

Экспорт округляет только копию для пользователя. Расчётные данные в памяти остаются непрерывными.

## Ошибки

`main.py` перехватывает `OSError` и `ValueError`, выводит префикс `Ошибка оптимизации:`, а завершение выполняется с кодом `2`.

