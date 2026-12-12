# План реализации

## Этапы

| Этап | Содержание | Результат |
|---|---|---|
| 1 | Анализ пользователей и требований | Замысел и FR/NFR |
| 2 | Модель данных и JSON-схема | `models.py`, `data_loader.py` |
| 3 | Реализация ЛП-решателя | `simplex.py` |
| 4 | Реализация ГА | `genetic.py` |
| 5 | Реализация Беллмана | `bellman.py` |
| 6 | Координация этапов | `optimizer.py` |
| 7 | CLI и отчётность | `main.py`, `visualization.py` |
| 8 | Модульные и интеграционные тесты | `app/tests/` |
| 9 | Дизайн-документ и диаграммы | `docs/design/` |
| 10 | Согласование и защита | Связанные документы и README |

## Разделение работы при команде

- разработка предметной модели;
- разработка и проверка методов;
- координация и интерфейс;
- тестирование и отчётность;
- проектная документация и защита.

Вклад фиксируется в commit-истории репозитория.

## Реализованные интерфейсы

```python
load_enterprise(path: str) -> Enterprise
SimplexOptimizer.solve(objective, constraints, bounds, constraint_signs) -> np.ndarray
SimplexOptimizer.optimize_week(...) -> WeeklyProductionPlan
GeneticAlgorithm.optimize(...) -> list[ProductionBatch]
GeneticAlgorithm.optimize_result(...) -> GeneticResult
DynamicProgrammingOptimizer.optimize(...) -> OptimizationResult
ProductionOptimizer.optimize(...) -> OptimizationResult
ProductionOptimizer.save_results(...) -> None
```

