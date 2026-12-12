"""Append-only JSONL journal for intermediate calculation values."""

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import math
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4


def _to_json_value(value: object) -> object:
    """Convert supported calculation values to strict JSON-compatible data."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Значения журнала должны быть конечными числами.")
        return value
    if isinstance(value, Enum):
        return _to_json_value(value.value)
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _to_json_value(asdict(value))
    if isinstance(value, Mapping):
        converted: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("Ключи словарей журнала должны быть строками.")
            converted[key] = _to_json_value(item)
        return converted
    if isinstance(value, (list, tuple)):
        return [_to_json_value(item) for item in value]

    if type(value).__module__.split(".", maxsplit=1)[0] == "numpy":
        if hasattr(value, "tolist"):
            return _to_json_value(value.tolist())
        if hasattr(value, "item"):
            return _to_json_value(value.item())

    raise TypeError(
        f"Тип {type(value).__name__} нельзя сохранить в журнале."
    )


class CalculationJournal:
    """Write sequenced calculation events to a UTF-8 JSON Lines file."""

    def __init__(
        self,
        path: str | Path,
        *,
        run_id: str | None = None,
        mode: Literal["w", "a"] = "w",
    ) -> None:
        if mode not in ("w", "a"):
            raise ValueError("Режим журнала должен быть 'w' или 'a'.")
        if run_id is not None and (
            not isinstance(run_id, str) or not run_id.strip()
        ):
            raise ValueError("run_id должен быть непустой строкой.")

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or uuid4().hex
        self._file = self.path.open(mode, encoding="utf-8", newline="\n")
        self._sequence = 0
        self._closed = False
        self._lock = Lock()

    def record(
        self,
        module: str,
        event: str,
        *,
        week: int | None = None,
        input_data: object = None,
        output_data: object = None,
        details: Mapping[str, object] | None = None,
    ) -> int:
        """Append one event and return its sequence number."""
        if not isinstance(module, str) or not module.strip():
            raise ValueError("module должен быть непустой строкой.")
        if not isinstance(event, str) or not event.strip():
            raise ValueError("event должен быть непустой строкой.")
        if week is not None and (
            not isinstance(week, int) or isinstance(week, bool) or week < 0
        ):
            raise ValueError("week должен быть неотрицательным целым числом.")
        if details is not None and not isinstance(details, Mapping):
            raise TypeError("details должен быть словарём или None.")

        with self._lock:
            if self._closed:
                raise ValueError("Нельзя записывать в закрытый журнал.")

            sequence = self._sequence + 1
            entry = {
                "run_id": self.run_id,
                "sequence": sequence,
                "timestamp_utc": datetime.now(timezone.utc)
                .isoformat(timespec="microseconds")
                .replace("+00:00", "Z"),
                "week": week,
                "module": module,
                "event": event,
                "input": _to_json_value(input_data),
                "output": _to_json_value(output_data),
                "details": _to_json_value(details or {}),
            }
            line = json.dumps(
                entry,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            self._file.write(line + "\n")
            self._file.flush()
            self._sequence = sequence
            return sequence

    def close(self) -> None:
        """Close the journal; repeated calls are safe."""
        with self._lock:
            if not self._closed:
                self._file.close()
                self._closed = True

    def __enter__(self) -> "CalculationJournal":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()
