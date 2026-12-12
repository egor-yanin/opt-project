"""Генетический алгоритм упорядочивания производственных партий."""

from collections import Counter
from dataclasses import dataclass
from math import isclose, isfinite
import random
from time import perf_counter

if __package__:
    from .calculation_journal import CalculationJournal
    from .models import Enterprise, ProductionBatch
    from .numeric import OBJECTIVE_TOLERANCE, validate_enterprise_precision
else:
    from calculation_journal import CalculationJournal
    from models import Enterprise, ProductionBatch
    from numeric import OBJECTIVE_TOLERANCE, validate_enterprise_precision


@dataclass
class GeneticAlgorithmConfig:
    """Параметры генетического поиска последовательности партий.

    Attributes:
        population_size: Количество особей в каждом поколении; должно быть
            положительным целым числом.
        generations: Число поколений, которые создаются после начальной
            популяции; допускается ноль.
        crossover_rate: Вероятность применения кроссовера к паре родителей,
            от 0 до 1 включительно.
        mutation_rate: Вероятность перестановки двух партий в потомке,
            от 0 до 1 включительно.
        seed: Начальное значение генератора случайных чисел или ``None``.
        stagnation_limit: Максимальное число последовательных поколений без
            улучшения до остановки; `None` отключает это условие, ноль
            останавливает поиск до создания поколений.
    """

    population_size: int
    generations: int
    crossover_rate: float
    mutation_rate: float
    seed: int | None = None
    stagnation_limit: int | None = None

    def __post_init__(self) -> None:
        """Проверить диапазоны конфигурации при её создании.

        Raises:
            ValueError: Если размер популяции, вероятности, seed или критерий
                остановки имеют недопустимое значение.
        """
        if (
            not isinstance(self.population_size, int)
            or isinstance(self.population_size, bool)
            or self.population_size <= 0
        ):
            raise ValueError("Размер популяции должен быть положительным целым числом.")
        if (
            not isinstance(self.generations, int)
            or isinstance(self.generations, bool)
            or self.generations < 0
        ):
            raise ValueError("Число поколений должно быть неотрицательным целым числом.")
        try:
            crossover_rate_is_valid = isfinite(self.crossover_rate)
            mutation_rate_is_valid = isfinite(self.mutation_rate)
        except TypeError as error:
            raise ValueError("Вероятности должны быть конечными числами.") from error
        if (
            isinstance(self.crossover_rate, bool)
            or not crossover_rate_is_valid
            or not 0 <= self.crossover_rate <= 1
        ):
            raise ValueError("Вероятность скрещивания должна находиться от 0 до 1.")
        if (
            isinstance(self.mutation_rate, bool)
            or not mutation_rate_is_valid
            or not 0 <= self.mutation_rate <= 1
        ):
            raise ValueError("Вероятность мутации должна находиться от 0 до 1.")
        if self.seed is not None and (
            not isinstance(self.seed, int) or isinstance(self.seed, bool)
        ):
            raise ValueError("Начальное значение генератора должно быть целым числом.")
        if self.stagnation_limit is not None and (
            not isinstance(self.stagnation_limit, int)
            or isinstance(self.stagnation_limit, bool)
            or self.stagnation_limit < 0
        ):
            raise ValueError(
                "Лимит поколений без улучшения должен быть неотрицательным целым числом."
            )


@dataclass(frozen=True)
class GeneticGenerationResult:
    """Метрики одного поколения генетического поиска.

    Attributes:
        generation: Порядковый номер поколения.
        best_fitness: Наилучший fitness поколения.
        best_sequence: Последовательность партий у лучшей особи поколения.
        population_size: Число особей в поколении.
        elapsed_seconds: Время формирования и оценки поколения, в секундах.
        average_fitness: Средний fitness популяции, если он рассчитан.
        worst_fitness: Наименьший fitness популяции, если он рассчитан.
    """

    generation: int
    best_fitness: float
    best_sequence: tuple[ProductionBatch, ...]
    population_size: int
    elapsed_seconds: float
    average_fitness: float | None = None
    worst_fitness: float | None = None


@dataclass(frozen=True)
class GeneticResult:
    """Лучшее решение и метрики завершённого генетического поиска.

    Attributes:
        sequence: Лучшая найденная последовательность партий.
        fitness: Fitness итоговой последовательности (отрицательная
            стоимость переналадки).
        generations_executed: Число обработанных поколений.
        elapsed_seconds: Полное время поиска, в секундах.
        stopping_reason: Причина остановки (`generations_limit`,
            `stagnation_limit` или `insufficient_batches`).
        initial_fitness: Лучший fitness начальной популяции.
        history: Метрики каждого обработанного поколения.
    """

    sequence: tuple[ProductionBatch, ...]
    fitness: float
    generations_executed: int
    elapsed_seconds: float
    stopping_reason: str
    initial_fitness: float
    history: tuple[GeneticGenerationResult, ...]


class GeneticAlgorithm:
    """Ищет выгодный порядок изготовления заданных производственных партий.

    Особь представляет собой перестановку исходного списка партий, поэтому
    алгоритм изменяет только порядок и не добавляет, не удаляет и не меняет
    партии. Целевая величина — суммарная стоимость переналадки оборудования
    между каждой парой соседних партий; начальное состояние оборудования
    не задано и не учитывается. Для перехода суммируются стоимости всех единиц
    оборудования, а отсутствующая запись в ``setup_costs`` означает нулевые
    затраты. Fitness равен отрицательной сумме затрат, чтобы большее значение
    соответствовало лучшему порядку.

    Начальная популяция включает исходный порядок. Для выбора родителей
    применяется турнирный отбор, для скрещивания — вариант упорядоченного
    кроссовера, сохраняющий состав перестановки, а мутация меняет местами
    две партии. Лучшее найденное решение переносится в следующее поколение
    без изменений. Генератор случайных чисел инициализируется из
    ``config.seed``; повторные вызовы :meth:`optimize` с одним экземпляром
    и теми же данными дают одинаковый результат при заданном seed.

    Attributes:
        config: Конфигурация параметров генетического поиска.

    Args:
        config: Проверенная конфигурация генетического алгоритма.

    Raises:
        TypeError: Если ``config`` не является экземпляром
            :class:`GeneticAlgorithmConfig`.
    """

    def __init__(self, config: GeneticAlgorithmConfig) -> None:
        """Создать алгоритм с проверенной конфигурацией.

        Args:
            config: Размер популяции, параметры операторов, seed и критерий
                остановки.

        Raises:
            TypeError: Если `config` не является `GeneticAlgorithmConfig`.
        """
        if not isinstance(config, GeneticAlgorithmConfig):
            raise TypeError("config должен быть GeneticAlgorithmConfig.")
        self.config = config
        self._random = random.Random(config.seed)

    def optimize(
        self,
        enterprise: Enterprise,
        batches: list[ProductionBatch],
    ) -> list[ProductionBatch]:
        """Найти последовательность заданных партий с минимальной переналадкой.

        Начальная популяция формируется перемешиванием входных партий, при
        этом исходный порядок обязательно включается как кандидат. Далее
        выполняются заданное число поколений. Лучший кандидат каждого
        поколения сохраняется без изменений; родители выбираются турниром,
        потомки создаются кроссовером с заданной вероятностью и подвергаются
        мутации с заданной вероятностью.

        Список на входе не изменяется. Пустой список возвращается пустым
        списком; для одного элемента возвращается его копия без случайных
        преобразований.

        Args:
            enterprise: Предприятие с перечнем продуктов и настройками
                оборудования.
            batches: Набор партий, порядок которых требуется оптимизировать.
                Каждая партия должна ссылаться на существующий продукт и
                иметь конечное неотрицательное количество.

        Returns:
            Новая последовательность, содержащая каждую входную партию ровно
            один раз с теми же значениями.

        Raises:
            ValueError: Если входные данные предприятия, партии или стоимости
                переналадки некорректны.
        """
        return list(self.optimize_result(enterprise, batches).sequence)

    def optimize_result(
        self,
        enterprise: Enterprise,
        batches: list[ProductionBatch],
        *,
        journal: CalculationJournal | None = None,
        week: int | None = None,
    ) -> GeneticResult:
        """Найти лучший порядок партий и вернуть метрики поколений.

        Args:
            enterprise: Предприятие с таблицами стоимости переналадок.
            batches: Партии, состав которых алгоритм сохраняет неизменным.

        Returns:
            Подробный результат с fitness, причиной остановки и историей.

        Raises:
            ValueError: Если модель предприятия или входные партии некорректны.
            RuntimeError: Если внутренние проверки итоговой последовательности
                или fitness обнаружат несогласованность.
        """
        self._validate_enterprise(enterprise)
        self._validate_sequence(enterprise, batches)
        self._random = random.Random(self.config.seed)
        started_at = perf_counter()
        if journal is not None:
            journal.record(
                "genetic",
                "search_started",
                week=week,
                input_data={
                    "batches": batches,
                    "config": self.config,
                },
            )

        if len(batches) < 2:
            sequence = tuple(batches.copy())
            fitness = self.calculate_fitness(enterprise, list(sequence))
            result = GeneticResult(
                sequence=sequence,
                fitness=fitness,
                generations_executed=0,
                elapsed_seconds=perf_counter() - started_at,
                stopping_reason="insufficient_batches",
                initial_fitness=fitness,
                history=(),
            )
            if journal is not None:
                journal.record(
                    "genetic",
                    "search_completed",
                    week=week,
                    output_data=result,
                )
            return result

        population = [batches.copy()]
        while len(population) < self.config.population_size:
            individual = batches.copy()
            self._random.shuffle(individual)
            population.append(individual)

        fitness_scores = [
            self.calculate_fitness(enterprise, individual)
            for individual in population
        ]
        best_index = max(
            range(len(population)),
            key=lambda index: fitness_scores[index],
        )
        best_sequence = population[best_index].copy()
        best_fitness = fitness_scores[best_index]
        initial_fitness = best_fitness
        history: list[GeneticGenerationResult] = []
        stagnation_count = 0
        stopping_reason = "generations_limit"
        if journal is not None:
            journal.record(
                "genetic",
                "initial_population_evaluated",
                week=week,
                output_data={
                    "population_size": len(population),
                    "best_fitness": best_fitness,
                    "average_fitness": sum(fitness_scores) / len(fitness_scores),
                    "worst_fitness": min(fitness_scores),
                    "best_sequence": best_sequence,
                },
            )

        if self.config.stagnation_limit == 0:
            stopping_reason = "stagnation_limit"
        else:
            for generation in range(1, self.config.generations + 1):
                generation_started_at = perf_counter()
                next_population = [best_sequence.copy()]
                while len(next_population) < self.config.population_size:
                    first_parent = self.select(population, fitness_scores)
                    second_parent = self.select(population, fitness_scores)
                    if self._random.random() < self.config.crossover_rate:
                        child = self.crossover(first_parent, second_parent)
                    else:
                        child = first_parent.copy()
                    next_population.append(self.mutate(child))

                population = next_population
                fitness_scores = [
                    self.calculate_fitness(enterprise, individual)
                    for individual in population
                ]
                generation_best_index = max(
                    range(len(population)),
                    key=lambda index: fitness_scores[index],
                )
                generation_best_fitness = fitness_scores[generation_best_index]
                generation_best_sequence = population[generation_best_index].copy()
                if generation_best_fitness > (
                    best_fitness + OBJECTIVE_TOLERANCE
                ):
                    best_sequence = generation_best_sequence
                    best_fitness = generation_best_fitness
                    stagnation_count = 0
                else:
                    stagnation_count += 1

                generation_result = GeneticGenerationResult(
                    generation=generation,
                    best_fitness=generation_best_fitness,
                    best_sequence=tuple(generation_best_sequence),
                    population_size=len(population),
                    elapsed_seconds=perf_counter() - generation_started_at,
                    average_fitness=sum(fitness_scores)
                    / len(fitness_scores),
                    worst_fitness=min(fitness_scores),
                )
                history.append(generation_result)
                if journal is not None:
                    journal.record(
                        "genetic",
                        "generation_completed",
                        week=week,
                        output_data=generation_result,
                    )

                if (
                    self.config.stagnation_limit is not None
                    and stagnation_count >= self.config.stagnation_limit
                ):
                    stopping_reason = "stagnation_limit"
                    break

        final_sequence = tuple(best_sequence)
        final_fitness = self.calculate_fitness(enterprise, list(final_sequence))
        self._validate_result_sequence(batches, final_sequence)
        if not self._fitness_matches(best_fitness, final_fitness):
            raise RuntimeError(
                "Внутренняя ошибка генетического алгоритма: "
                "fitness лучшей последовательности изменился."
            )

        result = GeneticResult(
            sequence=final_sequence,
            fitness=final_fitness,
            generations_executed=len(history),
            elapsed_seconds=perf_counter() - started_at,
            stopping_reason=stopping_reason,
            initial_fitness=initial_fitness,
            history=tuple(history),
        )
        if journal is not None:
            journal.record(
                "genetic",
                "search_completed",
                week=week,
                output_data=result,
            )
        return result

    def calculate_fitness(
        self,
        enterprise: Enterprise,
        sequence: list[ProductionBatch],
    ) -> float:
        """Оценить порядок как отрицательную суммарную стоимость переналадок.

        Для каждой пары соседних партий берётся стоимость перехода между
        ``product_id`` из ``setup_costs`` каждого оборудования. Стоимости
        оборудования складываются. Если переход не указан для конкретной
        единицы, его стоимость для неё равна нулю. Последовательность длины
        ноль или один не содержит переходов и имеет fitness ``0.0``.

        Args:
            enterprise: Предприятие, задающее стоимости переходов.
            sequence: Проверяемая последовательность партий.

        Returns:
            Отрицательная сумма стоимостей переходов. Чем ближе результат
            к нулю, тем дешевле переналадка и тем лучше решение.

        Raises:
            ValueError: Если предприятие, список партий или настройки
                переналадки некорректны.
        """
        self._validate_enterprise(enterprise)
        self._validate_sequence(enterprise, sequence)

        total_setup_cost = 0.0
        for previous_batch, next_batch in zip(sequence, sequence[1:]):
            transition = (previous_batch.product_id, next_batch.product_id)
            total_setup_cost += sum(
                float(equipment.setup_costs.get(transition, 0.0))
                for equipment in enterprise.equipment
            )
        return -total_setup_cost

    def select(
        self,
        population: list[list[ProductionBatch]],
        fitness_scores: list[float],
    ) -> list[ProductionBatch]:
        """Выбрать родителя турнирным отбором.

        Случайно выбираются до трёх различных особей; из них возвращается
        копия особи с наибольшим fitness. Этот способ напрямую работает
        с отрицательными значениями fitness, не требуя их масштабирования.

        Args:
            population: Непустая популяция кандидатов.
            fitness_scores: Значения fitness в том же порядке, что и особи.

        Returns:
            Копия выбранной последовательности, которую можно безопасно
            передавать генетическим операторам.

        Raises:
            ValueError: Если популяция пуста, длины списков не совпадают
                либо оценка содержит не конечное число.
        """
        if not population:
            raise ValueError("Популяция для отбора не должна быть пустой.")
        if len(population) != len(fitness_scores):
            raise ValueError(
                "Для каждой особи должно быть задано значение fitness."
            )
        try:
            scores_are_finite = all(isfinite(score) for score in fitness_scores)
        except TypeError as error:
            raise ValueError("Значения fitness должны быть числами.") from error
        if not scores_are_finite:
            raise ValueError("Значения fitness должны быть конечными числами.")

        tournament_size = min(3, len(population))
        candidates = self._random.sample(range(len(population)), tournament_size)
        winner_index = max(candidates, key=lambda index: fitness_scores[index])
        return population[winner_index].copy()

    def crossover(
        self,
        first_parent: list[ProductionBatch],
        second_parent: list[ProductionBatch],
    ) -> list[ProductionBatch]:
        """Создать потомка упорядоченным кроссовером двух перестановок.

        Случайный непрерывный фрагмент копируется от первого родителя.
        Оставшиеся позиции заполняются партиями второго родителя в исходном
        циклическом порядке. Учитывается количество одинаковых партий,
        поэтому потомок сохраняет мультимножество элементов родителей даже
        при наличии нескольких равных партий.

        Args:
            first_parent: Первая родительская перестановка.
            second_parent: Вторая родительская перестановка с тем же составом
                партий, что и первая.

        Returns:
            Новая перестановка родительских партий.

        Raises:
            ValueError: Если длины родителей или их наборы партий не совпадают,
                либо последовательности содержат некорректные партии.
        """
        self._validate_batch_values(first_parent)
        self._validate_batch_values(second_parent)
        if len(first_parent) != len(second_parent):
            raise ValueError("Длины родительских последовательностей должны совпадать.")
        if Counter(map(self._batch_key, first_parent)) != Counter(
            map(self._batch_key, second_parent)
        ):
            raise ValueError(
                "Родительские последовательности должны содержать одинаковые партии."
            )
        if len(first_parent) < 2:
            return first_parent.copy()

        left, right = sorted(self._random.sample(range(len(first_parent)), 2))
        child: list[ProductionBatch | None] = [None] * len(first_parent)
        child[left : right + 1] = first_parent[left : right + 1]

        remaining = Counter(map(self._batch_key, second_parent))
        for batch in child[left : right + 1]:
            if batch is not None:
                remaining[self._batch_key(batch)] -= 1

        child_index = (right + 1) % len(child)
        parent_index = child_index
        empty_slots = len(child) - (right - left + 1)
        while empty_slots:
            batch = second_parent[parent_index]
            key = self._batch_key(batch)
            if remaining[key] > 0:
                child[child_index] = batch
                remaining[key] -= 1
                child_index = (child_index + 1) % len(child)
                empty_slots -= 1
            parent_index = (parent_index + 1) % len(second_parent)

        result: list[ProductionBatch] = []
        for batch in child:
            if batch is None:
                raise RuntimeError("Кроссовер не заполнил все позиции потомка.")
            result.append(batch)
        return result

    def mutate(self, sequence: list[ProductionBatch]) -> list[ProductionBatch]:
        """С вероятностью мутации поменять местами две партии.

        Операция работает с копией входной последовательности и сохраняет
        количество и значения всех партий. При длине меньше двух либо если
        случайное значение превышает ``mutation_rate`` возвращается
        неизменённая копия.

        Args:
            sequence: Последовательность партий для мутации.

        Returns:
            Новая последовательность, возможно с двумя переставленными
            элементами.

        Raises:
            ValueError: Если последовательность содержит некорректную партию.
        """
        self._validate_batch_values(sequence)
        mutated = sequence.copy()
        if len(mutated) >= 2 and self._random.random() < self.config.mutation_rate:
            first_index, second_index = self._random.sample(range(len(mutated)), 2)
            mutated[first_index], mutated[second_index] = (
                mutated[second_index],
                mutated[first_index],
            )
        return mutated

    @staticmethod
    def _batch_key(batch: ProductionBatch) -> tuple[str, float]:
        """Получить ключ равенства партий по продукту и объёму.

        Args:
            batch: Партия для сравнения.

        Returns:
            Пара `(product_id, quantity)`.
        """
        return batch.product_id, batch.quantity

    @staticmethod
    def _validate_batch_values(sequence: list[ProductionBatch]) -> None:
        """Проверить тип, идентификатор и количество каждой партии.

        Args:
            sequence: Последовательность для проверки.

        Raises:
            ValueError: Если список или одна из партий некорректны.
        """
        if not isinstance(sequence, list):
            raise ValueError("Последовательность партий должна быть списком.")
        for batch in sequence:
            if not isinstance(batch, ProductionBatch):
                raise ValueError("Каждый элемент должен быть производственной партией.")
            try:
                quantity_is_finite = isfinite(batch.quantity)
            except TypeError as error:
                raise ValueError(
                    "Количество партии должно быть конечным числом."
                ) from error
            if (
                not isinstance(batch.product_id, str)
                or not batch.product_id
                or isinstance(batch.quantity, bool)
                or not quantity_is_finite
                or batch.quantity < 0
            ):
                raise ValueError(
                    "Партия должна иметь идентификатор продукта и "
                    "неотрицательное конечное количество."
                )

    def _validate_sequence(
        self,
        enterprise: Enterprise,
        sequence: list[ProductionBatch],
    ) -> None:
        """Проверить партии и наличие соответствующих им продуктов.

        Args:
            enterprise: Модель с перечнем допустимых продуктов.
            sequence: Проверяемая последовательность партий.

        Raises:
            ValueError: Если партия некорректна или ссылается на неизвестный
                продукт.
        """
        self._validate_batch_values(sequence)
        product_ids = {product.id for product in enterprise.products}
        unknown_ids = {batch.product_id for batch in sequence} - product_ids
        if unknown_ids:
            raise ValueError(
                f"Партии ссылаются на неизвестные продукты: {sorted(unknown_ids)}."
            )

    @staticmethod
    def _validate_enterprise(enterprise: Enterprise) -> None:
        """Проверить идентификаторы продуктов и стоимости переналадок.

        Args:
            enterprise: Проверяемая модель предприятия.

        Raises:
            ValueError: Если предприятие, продукты или таблицы переналадок
                некорректны.
        """
        if not isinstance(enterprise, Enterprise):
            raise ValueError("enterprise должен быть экземпляром Enterprise.")
        validate_enterprise_precision(enterprise)
        product_id_values = [product.id for product in enterprise.products]
        if any(
            not isinstance(product_id, str) or not product_id
            for product_id in product_id_values
        ):
            raise ValueError("Идентификаторы продуктов должны быть непустыми строками.")
        product_ids = set(product_id_values)
        if len(product_ids) != len(enterprise.products):
            raise ValueError("Идентификаторы продуктов предприятия должны быть уникальны.")

        for equipment in enterprise.equipment:
            for transition, raw_cost in equipment.setup_costs.items():
                if (
                    not isinstance(transition, tuple)
                    or len(transition) != 2
                    or any(
                        not isinstance(product_id, str)
                        for product_id in transition
                    )
                    or any(product_id not in product_ids for product_id in transition)
                ):
                    raise ValueError(
                        f"Оборудование {equipment.id} содержит некорректный переход "
                        f"{transition!r}."
                    )
                if isinstance(raw_cost, (str, bytes, bool)):
                    raise ValueError("Стоимость переналадки должна быть числом.")
                try:
                    setup_cost = float(raw_cost)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        "Стоимость переналадки должна быть числом."
                    ) from error
                if not isfinite(setup_cost) or setup_cost < 0:
                    raise ValueError(
                        "Стоимость переналадки должна быть конечной и неотрицательной."
                    )

    def _validate_result_sequence(
        self,
        batches: list[ProductionBatch],
        sequence: tuple[ProductionBatch, ...],
    ) -> None:
        """Проверить неизменность состава найденной последовательности.

        Args:
            batches: Исходный мультимножество партий.
            sequence: Финальная неизменяемая последовательность.

        Raises:
            RuntimeError: Если результат содержит другой состав или тип
                элементов.
        """
        if not isinstance(sequence, tuple):
            raise RuntimeError(
                "Внутренняя ошибка генетического алгоритма: "
                "результат не является неизменяемой последовательностью."
            )
        if Counter(map(self._batch_key, batches)) != Counter(
            map(self._batch_key, sequence)
        ):
            raise RuntimeError(
                "Внутренняя ошибка генетического алгоритма: "
                "финальная последовательность изменяет состав партий."
            )
        for batch in sequence:
            if not isinstance(batch, ProductionBatch):
                raise RuntimeError(
                    "Внутренняя ошибка генетического алгоритма: "
                    "в результате найден некорректный элемент."
                )

    @staticmethod
    def _fitness_matches(first: float, second: float) -> bool:
        """Сравнить fitness с учётом погрешности вычислений с плавающей точкой.

        Args:
            first: Первое значение fitness.
            second: Второе значение fitness.

        Returns:
            `True`, если значения совпадают в пределах общего допуска.
        """
        return isclose(
            first,
            second,
            rel_tol=OBJECTIVE_TOLERANCE,
            abs_tol=OBJECTIVE_TOLERANCE,
        )
