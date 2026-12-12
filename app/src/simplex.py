"""Симплекс-метод для недельной оптимизации производства."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np

if __package__:
    from .calculation_journal import CalculationJournal
    from .models import Enterprise, WeeklyProductionPlan
    from .numeric import (
        FEASIBILITY_TOLERANCE,
        OBJECTIVE_TOLERANCE,
        SIMPLEX_OPTIMALITY_TOLERANCE,
        validate_enterprise_precision,
        validate_integer_quantity,
    )
else:
    from calculation_journal import CalculationJournal
    from models import Enterprise, WeeklyProductionPlan
    from numeric import (
        FEASIBILITY_TOLERANCE,
        OBJECTIVE_TOLERANCE,
        SIMPLEX_OPTIMALITY_TOLERANCE,
        validate_enterprise_precision,
        validate_integer_quantity,
    )


class SimplexError(Exception):
    """Базовая ошибка решения задачи симплекс-методом."""


class InvalidLinearProgramError(SimplexError, ValueError):
    """Задача линейного программирования задана некорректно."""


class UnboundedProblemError(SimplexError):
    """Целевая функция не ограничена сверху."""


class IterationLimitError(SimplexError):
    """Решение не найдено за отведённое число итераций."""


class InfeasibleProblemError(SimplexError):
    """Задача линейного программирования не имеет допустимого решения."""


@dataclass(frozen=True)
class SimplexIteration:
    """Снимок симплекс-таблицы после одного поворота.

    Attributes:
        number: Порядковый номер итерации.
        entering_variable: Индекс входящей переменной.
        leaving_variable: Индекс выходящей переменной.
        objective_value: Значение целевой функции после поворота.
        tableau: Копия таблицы на этой итерации.
    """

    number: int
    entering_variable: int
    leaving_variable: int
    objective_value: float
    tableau: np.ndarray


@dataclass(frozen=True)
class SimplexResult:
    """Решение задачи и метрики работы симплекс-метода.

    Attributes:
        solution: Значения исходных переменных как массив `float64`.
        objective_value: Значение целевой функции в найденном оптимуме.
        iterations: Общее число поворотов обеих фаз.
        elapsed_seconds: Время решения в секундах.
        status: Статус завершения; для успешного результата — `optimal`.
        history: Таблицы всех выполненных симплекс-поворотов.
    """

    solution: np.ndarray
    objective_value: float
    iterations: int
    elapsed_seconds: float
    status: str
    history: tuple[SimplexIteration, ...]


class SimplexOptimizer:
    """Решатель линейных задач и оптимизатор недельного выпуска предприятия.

    Решатель поддерживает задачу линейного программирования в стандартной для
    этого класса форме:

    .. math::

        \\max c^T x, \\qquad Ax \\leq b, \\qquad b \\geq 0, \\qquad x \\geq 0.

    Внутри строится симплекс-таблица с добавочными переменными. Для выбора
    входящей и выходящей переменных используется правило Бланда: оно
    обеспечивает детерминированный выбор при вырожденных вершинах и помогает
    избежать циклирования. Числовые вычисления выполняются с помощью NumPy.

    Помимо решения общей задачи, класс строит модель недельного производства
    по данным :class:`Enterprise`: учитывает себестоимость, цену, ожидаемый
    брак, спрос, складские запасы, производственные ресурсы и оборудование.
    Планирование ведётся для одной недели за вызов.

    Args:
        max_iterations: Максимальное число поворотов; исчерпание лимита
            вызывает `IterationLimitError`.
        tolerance: Устаревший общий допуск. Если задан, заменяет все
            отдельные допуски для совместимости.
        feasibility_tolerance: Допуск проверки допустимости ограничений.
        optimality_tolerance: Допуск проверки приведённых стоимостей.
        objective_tolerance: Допуск сравнения значений целевой функции.

    Raises:
        ValueError: Если лимит итераций или любой допуск недопустим.

    Attributes:
        max_iterations: Сохранённый предел итераций.
        feasibility_tolerance: Допуск проверки ограничений.
        optimality_tolerance: Допуск проверки оптимальности.
        objective_tolerance: Допуск сравнения целевой функции.
        tolerance: Совместимый псевдоним `feasibility_tolerance`.
    """

    def __init__(
        self,
        max_iterations: int = 10_000,
        tolerance: float | None = None,
        *,
        feasibility_tolerance: float = FEASIBILITY_TOLERANCE,
        optimality_tolerance: float = SIMPLEX_OPTIMALITY_TOLERANCE,
        objective_tolerance: float = OBJECTIVE_TOLERANCE,
    ) -> None:
        """Создать оптимизатор с заданными параметрами вычислений.

        Args:
            max_iterations: Верхняя граница числа шагов симплекс-метода;
                должна быть больше нуля.
            tolerance: Устаревший общий порог. Если задан, переопределяет
                отдельные допуски для совместимости.
            feasibility_tolerance: Допуск проверки ограничений.
            optimality_tolerance: Допуск проверки оптимальности.
            objective_tolerance: Допуск сравнения значений целевой функции.

        Raises:
            ValueError: Если число итераций или порог точности имеют
                недопустимое значение.
        """
        if (
            not isinstance(max_iterations, int)
            or isinstance(max_iterations, bool)
            or max_iterations <= 0
        ):
            raise ValueError(
                "Число итераций должно быть положительным целым числом."
            )
        if tolerance is not None:
            feasibility_tolerance = optimality_tolerance = objective_tolerance = tolerance
        tolerances = (
            feasibility_tolerance,
            optimality_tolerance,
            objective_tolerance,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0
            for value in tolerances
        ):
            raise ValueError("Точности должны быть положительными конечными числами.")

        self.max_iterations = max_iterations
        self.feasibility_tolerance = float(feasibility_tolerance)
        self.optimality_tolerance = float(optimality_tolerance)
        self.objective_tolerance = float(objective_tolerance)
        self.tolerance = self.feasibility_tolerance

    def solve(
        self,
        objective: Sequence[float],
        constraints: Sequence[Sequence[float]] | np.ndarray,
        bounds: Sequence[float],
        constraint_signs: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Найти решение задачи линейного программирования симплекс-методом.

        Решается задача ``max(c · x)`` при ограничениях ``A x <= b``,
        ``b >= 0`` и ``x >= 0``. Элементы ``objective`` задают коэффициенты
        вектора ``c``, строки ``constraints`` образуют матрицу ``A``, а
        ``bounds`` задаёт правые части ``b``. Для такой формы начальное
        допустимое решение получается добавлением slack-переменных.
        При задании ``constraint_signs`` также поддерживаются ограничения
        ``>=`` и ``=``; для них начальное допустимое решение строится
        двухфазным методом.

        При каждой итерации выбирается первая по индексу небазисная переменная
        с положительной приведённой стоимостью. Если минимальное отношение
        правой части к положительному элементу ведущего столбца достигается
        в нескольких строках, выбирается строка с наименьшим индексом
        базисной переменной (правило Бланда).

        Args:
            objective: Непустая конечная одномерная последовательность
                коэффициентов целевой функции.
            constraints: Конечная двумерная матрица коэффициентов ограничений.
                Число её столбцов должно совпадать с числом переменных.
                Допускается матрица без строк, если задача при этом ограничена.
            bounds: Конечная одномерная последовательность правых частей;
                по одному значению на каждое ограничение. Значения, которые
                отрицательны больше чем на ``tolerance``, не поддерживаются;
                незначительные отрицательные значения считаются нулём.
            constraint_signs: Знак (`<=`, `>=` или `=`) каждого ограничения.
                Если значение не задано, все ограничения считаются `<=`.

        Returns:
            NumPy-массив значений исходных переменных в оптимальном решении.
            Добавочные переменные в результат не включаются.

        Raises:
            InvalidLinearProgramError: Если входные данные имеют неверную
                размерность, содержат нечисловые или бесконечные значения,
                не согласованы по числу переменных и ограничений либо нарушают
                поддерживаемую форму задачи.
            InfeasibleProblemError: Если ограничения несовместны.
            UnboundedProblemError: Если целевая функция не ограничена сверху
                на допустимой области.
            IterationLimitError: Если для поиска оптимума исчерпан предел
                итераций, заданный при создании оптимизатора.

        Examples:
            >>> optimizer = SimplexOptimizer()
            >>> optimizer.solve(
            ...     objective=[3, 2],
            ...     constraints=[[1, 1], [1, 0], [0, 1]],
            ...     bounds=[4, 2, 3],
            ... )
            array([2., 2.])
        """
        return self.solve_result(
            objective,
            constraints,
            bounds,
            constraint_signs,
        ).solution

    def solve_result(
        self,
        objective: Sequence[float],
        constraints: Sequence[Sequence[float]] | np.ndarray,
        bounds: Sequence[float],
        constraint_signs: Sequence[str] | None = None,
        *,
        journal: CalculationJournal | None = None,
        week: int | None = None,
    ) -> SimplexResult:
        """Решить задачу и вернуть решение вместе с журналом итераций.

        Положительные и равенства-ограничения нормализуются для двухфазного
        симплекс-метода. Правило Бланда обеспечивает детерминированный выбор
        переменных. Все вычисления таблиц используют `float64`.

        Args:
            objective: Коэффициенты целевой функции максимизации.
            constraints: Матрица коэффициентов ограничений.
            bounds: Правая часть каждого ограничения.
            constraint_signs: Знаки ограничений (`<=`, `>=`, `=`); если
                `None`, все строки считаются `<=`.

        Returns:
            `SimplexResult` с оптимальным вектором, целевым значением, числом
            итераций, временем и снимками таблиц.

        Raises:
            InvalidLinearProgramError: Если входные данные имеют неверную
                форму или не соответствуют поддерживаемой постановке.
            InfeasibleProblemError: Если система ограничений несовместна.
            UnboundedProblemError: Если целевая функция не ограничена сверху.
            IterationLimitError: Если исчерпан лимит итераций.
        """
        started_at = perf_counter()
        c = self._as_vector(objective, "Коэффициенты целевой функции")
        if c.size == 0:
            raise InvalidLinearProgramError(
                "Целевая функция должна содержать хотя бы одну переменную."
            )

        try:
            matrix = np.asarray(constraints, dtype=np.float64)
            right_hand_side = np.asarray(bounds, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise InvalidLinearProgramError(
                "Матрица ограничений и правые части должны быть числовыми."
            ) from error

        if matrix.size == 0:
            matrix = np.empty((0, c.size), dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != c.size:
            raise InvalidLinearProgramError(
                "Число столбцов матрицы ограничений должно совпадать "
                "с числом переменных."
            )
        if right_hand_side.ndim != 1 or right_hand_side.size != matrix.shape[0]:
            raise InvalidLinearProgramError(
                "Для каждой строки ограничений должна быть задана правая часть."
            )
        if not np.all(np.isfinite(matrix)) or not np.all(
            np.isfinite(right_hand_side)
        ):
            raise InvalidLinearProgramError(
                "Ограничения должны содержать только конечные числа."
            )

        if constraint_signs is None:
            signs = ["<="] * matrix.shape[0]
        else:
            if len(constraint_signs) != matrix.shape[0]:
                raise InvalidLinearProgramError(
                    "Для каждого ограничения должен быть указан знак."
                )
            signs = []
            for sign in constraint_signs:
                normalized_sign = str(sign).strip()
                if normalized_sign not in {"<=", ">=", "="}:
                    raise InvalidLinearProgramError(
                        "Допустимые знаки ограничений: <=, >= и =."
                    )
                signs.append(normalized_sign)

        if np.any(right_hand_side < -self.feasibility_tolerance) and any(
            sign == "<=" for sign, bound in zip(signs, right_hand_side)
            if bound < -self.feasibility_tolerance
        ):
            raise InvalidLinearProgramError(
                "Для ограничений <= правые части должны быть неотрицательными."
            )

        normalized_matrix = matrix.copy()
        normalized_bounds = right_hand_side.copy()
        normalized_signs = signs.copy()
        for row_index, bound in enumerate(normalized_bounds):
            if bound < -self.feasibility_tolerance:
                continue
            if bound < 0:
                normalized_bounds[row_index] = 0.0
        for row_index in range(normalized_matrix.shape[0]):
            if normalized_bounds[row_index] < 0:
                normalized_matrix[row_index] *= -1.0
                normalized_bounds[row_index] *= -1.0
                normalized_signs[row_index] = {
                    "<=": ">=",
                    ">=": "<=",
                    "=": "=",
                }[normalized_signs[row_index]]

        if journal is not None:
            journal.record(
                "simplex",
                "problem_prepared",
                week=week,
                input_data={
                    "objective": c,
                    "constraints": normalized_matrix,
                    "bounds": normalized_bounds,
                    "constraint_signs": normalized_signs,
                },
            )

        variable_count = c.size
        constraint_count = normalized_matrix.shape[0]
        if constraint_count == 0:
            if np.any(c > self.optimality_tolerance):
                raise UnboundedProblemError(
                    "Без ограничений целевая функция не ограничена сверху."
                )
            solution = np.zeros(variable_count, dtype=np.float64)
            result = SimplexResult(
                solution=solution,
                objective_value=float(np.dot(c, solution)),
                iterations=0,
                elapsed_seconds=perf_counter() - started_at,
                status="optimal",
                history=(),
            )
            self._record_journal_result(result, journal, week)
            return result

        extra_columns: list[np.ndarray] = []
        artificial_columns: set[int] = set()
        basis = np.full(constraint_count, -1, dtype=int)
        next_extra_column = variable_count
        for row_index, sign in enumerate(normalized_signs):
            if sign == "<=":
                extra_columns.append(np.eye(constraint_count)[row_index])
                basis[row_index] = next_extra_column
                next_extra_column += 1
            elif sign == ">=":
                extra_columns.append(-np.eye(constraint_count)[row_index])
                extra_columns.append(np.eye(constraint_count)[row_index])
                artificial_columns.add(next_extra_column + 1)
                basis[row_index] = next_extra_column + 1
                next_extra_column += 2
            else:
                extra_columns.append(np.eye(constraint_count)[row_index])
                artificial_columns.add(next_extra_column)
                basis[row_index] = next_extra_column
                next_extra_column += 1

        augmented_column_count = variable_count + len(extra_columns)
        tableau = np.zeros(
            (constraint_count, augmented_column_count + 1),
            dtype=np.float64,
        )
        tableau[:, :variable_count] = normalized_matrix
        for extra_index, column in enumerate(extra_columns):
            tableau[:, variable_count + extra_index] = column
        tableau[:, -1] = normalized_bounds

        history: list[SimplexIteration] = []
        total_iterations = 0

        if artificial_columns:
            phase_one_costs = np.zeros(augmented_column_count, dtype=np.float64)
            phase_one_costs[list(artificial_columns)] = -1.0
            tableau, basis, phase_iterations, phase_history = self._run_simplex(
                tableau,
                basis,
                phase_one_costs,
                self.max_iterations,
                artificial_columns,
                detect_unbounded=False,
            )
            total_iterations += phase_iterations
            history.extend(phase_history)
            phase_one_solution = np.zeros(augmented_column_count, dtype=np.float64)
            phase_one_solution[basis[basis >= 0]] = tableau[
                np.flatnonzero(basis >= 0), -1
            ]
            phase_one_objective = float(
                np.dot(phase_one_costs, phase_one_solution)
            )
            if phase_one_objective < -self.feasibility_tolerance:
                raise InfeasibleProblemError(
                    "Задача линейного программирования несовместна."
                )

            artificial_in_basis = [
                row_index
                for row_index, column in enumerate(basis)
                if column in artificial_columns
            ]
            for row_index in artificial_in_basis:
                if abs(tableau[row_index, -1]) > self.feasibility_tolerance:
                    raise InfeasibleProblemError(
                        "Задача линейного программирования несовместна."
                    )
                eligible = [
                    column
                    for column in range(augmented_column_count)
                    if column not in artificial_columns
                    and column not in basis
                    and abs(tableau[row_index, column]) > self.feasibility_tolerance
                ]
                if eligible:
                    entering = eligible[0]
                    tableau, basis, pivot_iteration = self._pivot(
                        tableau,
                        basis,
                        row_index,
                        entering,
                        phase_one_costs,
                        total_iterations + 1,
                    )
                    total_iterations += 1
                    if total_iterations > self.max_iterations:
                        raise IterationLimitError(
                            f"Достигнут предел итераций ({self.max_iterations})."
                        )
                    history.append(pivot_iteration)

            if total_iterations >= self.max_iterations:
                raise IterationLimitError(
                    f"Достигнут предел итераций ({self.max_iterations})."
                )

        phase_two_costs = np.zeros(augmented_column_count, dtype=np.float64)
        phase_two_costs[:variable_count] = c
        tableau, basis, phase_iterations, phase_history = self._run_simplex(
            tableau,
            basis,
            phase_two_costs,
            self.max_iterations - total_iterations,
            artificial_columns,
            starting_iteration=total_iterations,
        )
        total_iterations += phase_iterations
        history.extend(phase_history)

        solution_augmented = np.zeros(augmented_column_count, dtype=np.float64)
        solution_augmented[basis[basis >= 0]] = tableau[
            np.flatnonzero(basis >= 0), -1
        ]
        solution = solution_augmented[:variable_count]
        solution[np.abs(solution) <= self.feasibility_tolerance] = 0.0

        self._validate_solution(
            solution,
            normalized_matrix,
            normalized_bounds,
            normalized_signs,
        )

        objective_value = float(np.dot(c, solution))
        result = SimplexResult(
            solution=solution,
            objective_value=objective_value,
            iterations=total_iterations,
            elapsed_seconds=perf_counter() - started_at,
            status="optimal",
            history=tuple(history),
        )
        self._record_journal_result(result, journal, week)
        return result

    @staticmethod
    def _record_journal_result(
        result: SimplexResult,
        journal: CalculationJournal | None,
        week: int | None,
    ) -> None:
        if journal is None:
            return
        for iteration in result.history:
            journal.record(
                "simplex",
                "pivot",
                week=week,
                input_data={"iteration": iteration.number},
                output_data={
                    "entering_variable": iteration.entering_variable,
                    "leaving_variable": iteration.leaving_variable,
                    "objective_value": iteration.objective_value,
                    "tableau": iteration.tableau,
                },
            )
        journal.record(
            "simplex",
            "completed",
            week=week,
            output_data={
                "solution": result.solution,
                "objective_value": result.objective_value,
                "iterations": result.iterations,
                "elapsed_seconds": result.elapsed_seconds,
                "status": result.status,
            },
        )

    def _run_simplex(
        self,
        tableau: np.ndarray,
        basis: np.ndarray,
        all_costs: np.ndarray,
        iteration_limit: int,
        excluded_columns: set[int] | None = None,
        *,
        starting_iteration: int = 0,
        detect_unbounded: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, int, list[SimplexIteration]]:
        """Выполнить повороты до оптимума или предела итераций.

        Args:
            tableau: Текущая симплекс-таблица.
            basis: Индексы базисных переменных по строкам.
            all_costs: Коэффициенты целевой функции для всех столбцов.
            iteration_limit: Максимальное число поворотов в этой фазе.
            excluded_columns: Индексы столбцов, которые запрещено выбирать.
            starting_iteration: Номер до начала текущей фазы.
            detect_unbounded: Нужно ли сигнализировать о неограниченности.

        Returns:
            Обновлённые таблицу и базис, число поворотов и историю фазы.

        Raises:
            UnboundedProblemError: Если разрешено обнаружение и задача
                не ограничена сверху.
            IterationLimitError: Если достигнут лимит поворотов.
        """
        excluded_columns = excluded_columns or set()
        history: list[SimplexIteration] = []
        iterations = 0

        while True:
            reduced_costs = all_costs - tableau[:, :-1].T @ all_costs[basis]
            is_basic = np.zeros(tableau.shape[1] - 1, dtype=bool)
            is_basic[basis] = True
            eligible = np.flatnonzero(
                (~is_basic)
                & np.array(
                    [column not in excluded_columns for column in range(tableau.shape[1] - 1)],
                    dtype=bool,
                )
                & (reduced_costs > self.optimality_tolerance)
            )
            if eligible.size == 0:
                break

            entering_column = int(eligible[0])
            pivot_column = tableau[:, entering_column]
            eligible_rows = np.flatnonzero(
                pivot_column > self.feasibility_tolerance
            )
            if eligible_rows.size == 0:
                if detect_unbounded:
                    raise UnboundedProblemError(
                        "Целевая функция не ограничена сверху."
                    )
                break

            if iterations >= iteration_limit:
                raise IterationLimitError(
                    f"Достигнут предел итераций ({self.max_iterations})."
                )

            ratios = tableau[eligible_rows, -1] / pivot_column[eligible_rows]
            minimum_ratio = float(np.min(ratios))
            ratio_tolerance = self.feasibility_tolerance * max(
                1.0,
                abs(minimum_ratio),
            )
            tied_rows = eligible_rows[
                np.abs(ratios - minimum_ratio) <= ratio_tolerance
            ]
            pivot_row = int(tied_rows[np.argmin(basis[tied_rows])])

            tableau, basis, pivot_iteration = self._pivot(
                tableau,
                basis,
                pivot_row,
                entering_column,
                all_costs,
                starting_iteration + iterations + 1,
            )
            iterations += 1
            history.append(pivot_iteration)

        return tableau, basis, iterations, history

    def _pivot(
        self,
        tableau: np.ndarray,
        basis: np.ndarray,
        pivot_row: int,
        entering_column: int,
        all_costs: np.ndarray | None = None,
        iteration_number: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, SimplexIteration]:
        """Нормализовать ведущую строку и обновить базис таблицы.

        Args:
            tableau: Таблица до поворота.
            basis: Текущие базисные переменные.
            pivot_row: Индекс строки ведущего элемента.
            entering_column: Индекс входящего столбца.
            all_costs: Коэффициенты целевой функции.
            iteration_number: Номер формируемой записи истории.

        Returns:
            Новые таблицу и базис, а также снимок выполненной итерации.

        Raises:
            SimplexError: Если ведущий элемент численно равен нулю.
        """
        pivot_value = tableau[pivot_row, entering_column]
        if abs(pivot_value) <= self.optimality_tolerance:
            raise SimplexError("Невозможно выполнить поворот с нулевым ведущим элементом.")

        normalized_pivot_row = tableau[pivot_row].copy() / pivot_value
        for row_index in range(tableau.shape[0]):
            if row_index != pivot_row:
                tableau[row_index] -= (
                    tableau[row_index, entering_column] * normalized_pivot_row
                )
        tableau[pivot_row] = normalized_pivot_row
        basis[pivot_row] = entering_column

        solution = np.zeros(tableau.shape[1] - 1, dtype=np.float64)
        solution[basis[basis >= 0]] = tableau[
            np.flatnonzero(basis >= 0), -1
        ]
        objective_value = (
            float(np.dot(all_costs, solution))
            if all_costs is not None
            else 0.0
        )
        return (
            tableau,
            basis,
            SimplexIteration(
                number=iteration_number,
                entering_variable=entering_column,
                leaving_variable=pivot_row,
                objective_value=objective_value,
                tableau=tableau.copy(),
            ),
        )

    def _validate_solution(
        self,
        solution: np.ndarray,
        matrix: np.ndarray,
        bounds: np.ndarray,
        signs: Sequence[str],
    ) -> None:
        """Проверить допустимость вектора решения относительно модели.

        Args:
            solution: Значения исходных переменных.
            matrix: Матрица ограничений.
            bounds: Правая часть ограничений.
            signs: Знаки строк матрицы.

        Raises:
            SimplexError: Если вектор нарушает неотрицательность или
                хотя бы одно ограничение с учётом допуска допустимости.
        """
        if np.any(solution < -self.feasibility_tolerance):
            raise SimplexError(
                "Полученное решение нарушает условие неотрицательности переменных."
            )

        left_hand_side = matrix @ solution
        for row_index, sign in enumerate(signs):
            if sign == "<=" and left_hand_side[row_index] > (
                bounds[row_index] + self.feasibility_tolerance
            ):
                raise SimplexError("Полученное решение нарушает ограничение <=.")
            if sign == ">=" and left_hand_side[row_index] < (
                bounds[row_index] - self.feasibility_tolerance
            ):
                raise SimplexError("Полученное решение нарушает ограничение >=.")
            if sign == "=" and abs(
                left_hand_side[row_index] - bounds[row_index]
            ) > self.feasibility_tolerance:
                raise SimplexError("Полученное решение нарушает ограничение равенства.")

    def optimize_week(
        self,
        enterprise: Enterprise,
        week: int,
        demand: Mapping[str, float] | None = None,
        available_inventory: Mapping[str, float] | None = None,
        *,
        journal: CalculationJournal | None = None,
    ) -> WeeklyProductionPlan:
        """Составить план производства с максимальной прибылью на одну неделю.

        По продуктам предприятия строится задача линейного программирования:
        целевая функция учитывает выручку от ожидаемого годного выпуска за
        вычетом производственной себестоимости, а ограничения — доступность
        ресурсов, суммарную мощность оборудования и спрос, ещё не покрытый
        запасами. Запасы считаются доступными для продажи в выбранную неделю:
        их выручка включается в итоговую прибыль, но их производство не
        планируется повторно.

        Args:
            enterprise: Предприятие с продукцией, ресурсами, оборудованием,
                вместимостью склада и плановым горизонтом.
            week: Индекс планируемой недели, начиная с нуля.
            demand: Необязательное соответствие идентификаторов продуктов
                недельному спросу. Для отсутствующих ключей берётся спрос
                продукта из ``enterprise`` на ``week``.
            available_inventory: Необязательное соответствие идентификаторов
                продуктов количеству запасов, доступных для продажи на этой
                неделе. Отсутствующие ключи считаются равными нулю.

        Returns:
            :class:`WeeklyProductionPlan` с планируемыми количествами выпуска
            по продуктам, расходом каждого ресурса и суммарной прибылью,
            включая выручку от продаваемых запасов.

        Raises:
            InvalidLinearProgramError: Если неделя вне горизонта, параметры
                предприятия или переданные значения спроса/запасов некорректны.
            UnboundedProblemError: Если построенная задача не ограничена
                сверху.
            IterationLimitError: Если симплекс-метод не завершился в пределах
                установленного числа итераций.
        """
        objective = self.build_objective(enterprise, week)
        if available_inventory is None:
            available_inventory = enterprise.initial_inventory
        constraints, bounds = self.build_constraints(
            enterprise, week, demand, available_inventory
        )
        detailed_result = self.solve_result(
            objective,
            constraints,
            bounds,
            journal=journal,
            week=week,
        )
        quantities = detailed_result.solution
        product_ids = [product.id for product in enterprise.products]
        quantity_by_product = dict(zip(product_ids, quantities.tolist()))
        resource_usage = {
            resource.id: sum(
                product.resource_requirements.get(resource.id, 0.0)
                * quantity_by_product[product.id]
                for product in enterprise.products
            )
            for resource in enterprise.resources
        }

        plan = WeeklyProductionPlan(
            week=week,
            quantities=quantity_by_product,
            resource_usage=resource_usage, # type: ignore
            profit=float(
                np.dot(objective, quantities)
                + sum(
                    min(
                        (demand or {}).get(
                            product.id, product.demand_by_week[week]
                        ),
                        available_inventory.get(product.id, 0.0),
                    )
                    * product.unit_price
                    for product in enterprise.products
                )
            ),
        )
        if journal is not None:
            journal.record(
                "simplex",
                "weekly_plan",
                week=week,
                input_data={
                    "demand": demand or {
                        product.id: product.demand_by_week[week]
                        for product in enterprise.products
                    },
                    "available_inventory": dict(available_inventory),
                },
                output_data=plan,
            )
        return plan

    def build_objective(self, enterprise: Enterprise, week: int) -> list[float]:
        """Построить коэффициенты целевой функции для недельного выпуска.

        Коэффициент каждого продукта равен ожидаемой выручке от одной
        произведённой единицы за вычетом её себестоимости:
        ``unit_price * (1 - defect_rate) - unit_cost``. Предполагается, что
        брак не приносит выручки, а себестоимость начисляется на весь валовый
        выпуск. Выручка от имеющихся запасов здесь не учитывается; она
        добавляется при формировании итогового плана в
        :meth:`optimize_week`.

        Args:
            enterprise: Предприятие, чьи продукты задают переменные модели.
            week: Индекс недели, для которой проверяются данные предприятия,
                начиная с нуля.

        Returns:
            Список коэффициентов целевой функции в том же порядке, в котором
            продукты перечислены в ``enterprise.products``.

        Raises:
            InvalidLinearProgramError: Если неделя недопустима либо данные
                предприятия не проходят проверку.
        """
        self._validate_enterprise(enterprise, week)
        return [
            product.unit_price * (1.0 - product.defect_rate) - product.unit_cost
            for product in enterprise.products
        ]

    def build_constraints(
        self,
        enterprise: Enterprise,
        week: int,
        demand: Mapping[str, float] | None = None,
        available_inventory: Mapping[str, float] | None = None,
    ) -> tuple[list[list[float]], list[float]]:
        """Построить матрицу ограничений недельной производственной модели.

        Ограничения возвращаются в форме ``A x <= b``. Для каждого ресурса
        добавляется строка с расходом ресурса на единицу каждого продукта и
        его недельной мощностью. Если у предприятия есть оборудование,
        добавляется ограничение на общий выпуск с правой частью, равной сумме
        недельных мощностей перечисленного оборудования. Для каждого продукта
        добавляется ограничение на ожидаемый годный выпуск:
        ``(1 - defect_rate) * x <= max(demand - inventory, 0)``.

        Запасы не уменьшают потребление ресурсов и не включаются в переменные
        выпуска. Общий объём переданных запасов проверяется на соответствие
        вместимости склада.

        Args:
            enterprise: Предприятие, для которого строятся ограничения.
            week: Индекс недели, начиная с нуля.
            demand: Необязательные значения спроса по идентификаторам продуктов.
                Для отсутствующих продуктов используется спрос предприятия
                на указанную неделю.
            available_inventory: Необязательные складские запасы по
                идентификаторам продуктов; отсутствующие значения считаются
                нулевыми.

        Returns:
            Пара ``(constraints, bounds)``, где ``constraints`` — список строк
            матрицы коэффициентов, а ``bounds`` — соответствующий список
            правых частей. Порядок переменных совпадает с порядком продуктов
            в ``enterprise.products``.

        Raises:
            InvalidLinearProgramError: Если неделя или данные предприятия
                недопустимы, переданы неизвестные идентификаторы продуктов,
                отрицательные/не конечные значения спроса или запасов либо
                общий запас превышает вместимость склада.
        """
        self._validate_enterprise(enterprise, week)
        product_ids = {product.id for product in enterprise.products}
        demand = demand or {}
        if available_inventory is None:
            available_inventory = enterprise.initial_inventory
        self._validate_product_values(demand, product_ids, "Спрос")
        self._validate_product_values(
            available_inventory, product_ids, "Складские запасы"
        )

        if sum(available_inventory.values()) > (
            enterprise.warehouse.capacity + self.feasibility_tolerance
        ):
            raise InvalidLinearProgramError(
                "Суммарные складские запасы превышают вместимость склада."
            )

        rows: list[list[float]] = []
        bounds: list[float] = []

        for resource in enterprise.resources:
            rows.append(
                [
                    product.resource_requirements.get(resource.id, 0.0)
                    for product in enterprise.products
                ]
            )
            bounds.append(resource.weekly_capacity)

        if enterprise.equipment:
            rows.append([1.0] * len(enterprise.products))
            bounds.append(
                sum(equipment.weekly_capacity for equipment in enterprise.equipment)
            )

        for product_index, product in enumerate(enterprise.products):
            weekly_demand = demand.get(product.id, product.demand_by_week[week])
            remaining_demand = max(
                0.0,
                weekly_demand - available_inventory.get(product.id, 0.0),
            )
            row = [0.0] * len(enterprise.products)
            row[product_index] = 1.0 - product.defect_rate
            rows.append(row)
            bounds.append(remaining_demand)

        return rows, bounds

    @staticmethod
    def _as_vector(values: Sequence[float], name: str) -> np.ndarray:
        """Преобразовать значения в конечный одномерный массив чисел.

        Args:
            values: Последовательность значений для преобразования.
            name: Название проверяемых данных для включения в текст ошибки.

        Returns:
            Одномерный массив NumPy с типом элементов ``float``.

        Raises:
            InvalidLinearProgramError: Если значения не преобразуются в числа,
                имеют размерность не один или содержат бесконечные значения
                либо ``NaN``.
        """
        try:
            vector = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise InvalidLinearProgramError(f"{name} должны быть числовыми.") from error
        if vector.ndim != 1 or not np.all(np.isfinite(vector)):
            raise InvalidLinearProgramError(
                f"{name} должны быть конечным одномерным массивом."
            )
        return vector

    def _validate_enterprise(self, enterprise: Enterprise, week: int) -> None:
        """Проверить данные предприятия, необходимые для модели выбранной недели.

        Проверяются индекс недели и горизонт планирования, наличие продуктов,
        уникальность идентификаторов продуктов и ресурсов, вместимость склада,
        наличие спроса для выбранной недели, а также конечность и допустимый
        диапазон цен, себестоимости, доли брака, спроса, расходов ресурсов
        и производственных мощностей. Дополнительно проверяется, что каждый
        указанный продуктом ресурс существует в модели предприятия.

        Args:
            enterprise: Проверяемая модель предприятия.
            week: Индекс недели, для которой валидируются данные.

        Raises:
            InvalidLinearProgramError: Если обнаружено некорректное значение
                или несогласованность в данных предприятия.
        """
        if not isinstance(enterprise, Enterprise):
            raise InvalidLinearProgramError(
                "enterprise должен быть экземпляром Enterprise."
            )
        try:
            validate_enterprise_precision(enterprise)
        except ValueError as error:
            raise InvalidLinearProgramError(str(error)) from error
        if not isinstance(week, int) or isinstance(week, bool):
            raise InvalidLinearProgramError("Номер недели должен быть целым числом.")
        if not 0 <= week < enterprise.planning_horizon:
            raise InvalidLinearProgramError(
                "Номер недели выходит за границы планового горизонта."
            )
        if not enterprise.products:
            raise InvalidLinearProgramError("Предприятие должно выпускать продукцию.")
        if len({product.id for product in enterprise.products}) != len(
            enterprise.products
        ):
            raise InvalidLinearProgramError("Идентификаторы продукции должны быть уникальны.")
        resource_ids = {resource.id for resource in enterprise.resources}
        if len(resource_ids) != len(enterprise.resources):
            raise InvalidLinearProgramError(
                "Идентификаторы производственных ресурсов должны быть уникальны."
            )

        if (
            not isfinite(enterprise.warehouse.capacity)
            or enterprise.warehouse.capacity < 0
        ):
            raise InvalidLinearProgramError(
                "Вместимость склада должна быть неотрицательной и конечной."
            )

        for product in enterprise.products:
            if len(product.demand_by_week) <= week:
                raise InvalidLinearProgramError(
                    f"Для продукта {product.id} не задан спрос на неделю {week}."
                )
            values = (
                product.unit_price,
                product.unit_cost,
                product.defect_rate,
                product.demand_by_week[week],
                *product.resource_requirements.values(),
            )
            if not all(isfinite(value) for value in values):
                raise InvalidLinearProgramError(
                    f"Параметры продукта {product.id} должны быть конечными числами."
                )
            if product.unit_price < 0 or product.unit_cost < 0:
                raise InvalidLinearProgramError(
                    f"Цена и себестоимость продукта {product.id} "
                    "должны быть неотрицательными."
                )
            if not 0 <= product.defect_rate <= 1:
                raise InvalidLinearProgramError(
                    f"Доля брака продукта {product.id} должна быть от 0 до 1."
                )
            if product.demand_by_week[week] < 0 or any(
                amount < 0 for amount in product.resource_requirements.values()
            ):
                raise InvalidLinearProgramError(
                    f"Спрос и расход ресурсов продукта {product.id} "
                    "должны быть неотрицательными."
                )
            unknown_resource_ids = (
                set(product.resource_requirements) - resource_ids
            )
            if unknown_resource_ids:
                raise InvalidLinearProgramError(
                    f"Для продукта {product.id} заданы неизвестные ресурсы "
                    f"{sorted(unknown_resource_ids)}."
                )

        for resource in enterprise.resources:
            if (
                not isfinite(resource.weekly_capacity)
                or resource.weekly_capacity < 0
            ):
                raise InvalidLinearProgramError(
                    f"Мощность ресурса {resource.id} должна быть "
                    "неотрицательной и конечной."
                )
        for equipment in enterprise.equipment:
            if (
                not isfinite(equipment.weekly_capacity)
                or equipment.weekly_capacity < 0
            ):
                raise InvalidLinearProgramError(
                    f"Мощность оборудования {equipment.id} должна быть "
                    "неотрицательной и конечной."
                )

    @staticmethod
    def _validate_product_values(
        values: Mapping[str, float],
        product_ids: set[str],
        name: str,
    ) -> None:
        """Проверить значения спроса или запасов, заданные по продуктам.

        Args:
            values: Соответствие идентификаторов продуктов проверяемым
                количественным значениям.
            product_ids: Множество допустимых идентификаторов продуктов.
            name: Название проверяемых значений для сообщения об ошибке.

        Raises:
            InvalidLinearProgramError: Если передан неизвестный идентификатор
                продукта либо значение отрицательно, бесконечно или равно
                ``NaN``.
        """
        unknown_ids = set(values) - product_ids
        if unknown_ids:
            raise InvalidLinearProgramError(
                f"{name}: неизвестные идентификаторы продукции "
                f"{sorted(unknown_ids)}."
            )
        for value in values.values():
            try:
                validate_integer_quantity(value, name)
            except ValueError as error:
                raise InvalidLinearProgramError(str(error)) from error
