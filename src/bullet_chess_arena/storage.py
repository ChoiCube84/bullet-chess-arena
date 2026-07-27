from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


class DuplicateGameError(ValueError):
    pass


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        return json_safe(value.item())
    return repr(value)


class JsonlGameStore:
    """Append-only game store with duplicate protection and process locking."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"invalid JSONL at {self.path}:{line_number}"
                    ) from exc
                if not isinstance(value, dict):
                    raise ValueError(
                        f"game record at {self.path}:{line_number} is not an object"
                    )
                records.append(value)
        return records

    def game_ids(self) -> set[str]:
        return {
            str(record["game_id"])
            for record in self.records()
            if "game_id" in record
        }

    def append(self, record: Mapping[str, Any]) -> None:
        game_id = str(record.get("game_id", "")).strip()
        if not game_id:
            raise ValueError("record must contain a non-empty game_id")
        payload = (
            json.dumps(json_safe(dict(record)), sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")

        import fcntl

        descriptor = os.open(
            self.path,
            os.O_APPEND | os.O_CREAT | os.O_RDWR,
            0o644,
        )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            with os.fdopen(os.dup(descriptor), "r", encoding="utf-8") as reader:
                for line in reader:
                    if not line.strip():
                        continue
                    existing = json.loads(line)
                    if existing.get("game_id") == game_id:
                        raise DuplicateGameError(f"game already exists: {game_id}")
            os.write(descriptor, payload)
            os.fsync(descriptor)
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def extend(self, records: Iterable[Mapping[str, Any]]) -> None:
        for record in records:
            self.append(record)
