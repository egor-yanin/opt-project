# Архитектура системы

## C4 уровень 1: System Context

![C4 System Context](diagrams/c4/context.drawio.png)

```mermaid
flowchart LR
    P[Производственный планировщик]
    A[Аналитик]
    M[Руководитель]
    S[Оптимизационный решатель]
    IN[(Входной JSON)]
    OUT[(JSON, PNG, CSV)]

    IN --> S
    P -->|Команда расчёта| S
    A -->|Параметры сценария| S
    M -->|Просмотр итогов| S
    S --> OUT
```

Система является локальным консольным приложением и не обращается к внешним серверам.

## C4 уровень 2: Containers

![C4 Containers](diagrams/c4/containers.drawio.png)

```mermaid
flowchart LR
    U[Пользователь]
    CLI[CLI контейнер: Python]
    CORE[Ядро расчёта]
    DATA[(enterprise.json)]
    RESULT[(optimization_results.json)]
    REPORT[(plots/*.png и *.csv)]

    U -->|Shell-команда| CLI
    DATA -->|Чтение| CLI
    CLI --> CORE
    CORE -->|OptimizationResult| CLI
    CLI --> RESULT
    CLI --> REPORT
```

Технологии: Python 3.11+, NumPy, pytest, Matplotlib.

## C4 уровень 3: Components

![C4 Components](diagrams/c4/components.drawio.png)

```mermaid
flowchart TD
    Main[main.py]
    Loader[data_loader.py]
    Models[models.py]
    Numeric[numeric.py]
    Simplex[simplex.py]
    GA[genetic.py]
    Bellman[bellman.py]
    Optimizer[optimizer.py]
    Visual[visualization.py]

    Main --> Loader
    Loader --> Models
    Main --> Optimizer
    Optimizer --> Simplex
    Optimizer --> GA
    Optimizer --> Bellman
    Simplex --> Numeric
    GA --> Numeric
    Bellman --> Numeric
    Optimizer --> Models
    Main --> Visual
```

`ProductionOptimizer` является оркестратором. Он формирует недельные план-кандидаты, запускает ГА, передаёт данные Беллману и повторно проверяет итог.

## C4 уровень 4: Code

![C4 Code](diagrams/c4/code.drawio.png)

Основные интерфейсы:

```python
load_enterprise(path: str) -> Enterprise
SimplexOptimizer.solve(...) -> np.ndarray
SimplexOptimizer.optimize_week(...) -> WeeklyProductionPlan
GeneticAlgorithm.optimize_result(...) -> GeneticResult
DynamicProgrammingOptimizer.optimize(...) -> OptimizationResult
ProductionOptimizer.optimize(...) -> OptimizationResult
ProductionOptimizer.save_results(...) -> None
```

Компоненты разделены по зависимостям ввода-вывода, предметной модели, числовой логике и результату. Эталонные названия согласованы с остальной документацией.

