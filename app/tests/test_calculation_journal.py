"""Tests for the standalone intermediate-value journal."""

from dataclasses import dataclass
import json

import numpy as np
import pytest

from app.src.calculation_journal import CalculationJournal


@dataclass
class SamplePlan:
    quantities: dict[str, float]


def test_journal_writes_sequenced_jsonl_and_converts_values(tmp_path) -> None:
    log_path = tmp_path / "logs" / "calculation.jsonl"

    with CalculationJournal(log_path, run_id="run-1") as journal:
        first_sequence = journal.record(
            "simplex",
            "week_plan",
            week=0,
            input_data={"week": 0, "tableau": np.array([[1.0, 2.0]])},
            output_data=SamplePlan({"A": 2.5}),
        )
        second_sequence = journal.record(
            "bellman",
            "transition_selected",
            week=0,
            output_data={"profit": np.float64(7.25)},
        )

    entries = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]

    assert (first_sequence, second_sequence) == (1, 2)
    assert [entry["sequence"] for entry in entries] == [1, 2]
    assert all(entry["run_id"] == "run-1" for entry in entries)
    assert entries[0]["input"]["tableau"] == [[1.0, 2.0]]
    assert entries[0]["output"] == {"quantities": {"A": 2.5}}
    assert entries[1]["output"] == {"profit": 7.25}
    assert entries[0]["timestamp_utc"].endswith("Z")


def test_journal_rejects_non_finite_values_without_advancing_sequence(
    tmp_path,
) -> None:
    log_path = tmp_path / "calculation.jsonl"
    with CalculationJournal(log_path) as journal:
        with pytest.raises(ValueError, match="конечными числами"):
            journal.record("simplex", "pivot", output_data=float("nan"))

        assert journal.record("simplex", "pivot", output_data=1.0) == 1


def test_journal_rejects_non_string_mapping_keys(tmp_path) -> None:
    with CalculationJournal(tmp_path / "calculation.jsonl") as journal:
        with pytest.raises(TypeError, match="Ключи словарей"):
            journal.record("input", "loaded", output_data={(1, 2): "value"})


def test_journal_rejects_writes_after_close(tmp_path) -> None:
    journal = CalculationJournal(tmp_path / "calculation.jsonl")
    journal.close()

    with pytest.raises(ValueError, match="закрытый журнал"):
        journal.record("simplex", "pivot")
