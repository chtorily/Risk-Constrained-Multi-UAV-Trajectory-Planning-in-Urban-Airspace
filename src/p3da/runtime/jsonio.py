"""Read JSON objects and publish results atomically."""

from __future__ import annotations
import json
from typing import TypeAlias

JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
from pathlib import Path
import time
from typing import cast

def read_json_object(path: Path) -> dict[str, object]:
    """Load a JSON file whose top-level value is an object."""

    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected top-level JSON object at {path}")
    return cast(dict[str, object], value)


def _replace_with_retry(temporary: Path, path: Path) -> None:
    """Replace destination with brief backoff for Windows indexer/AV file locks."""

    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)


def write_json_atomic(path: Path, value: object) -> None:
    """Atomically write a JSON object to disk."""

    path.parent.mkdir(parents=True, exist_ok=True)
    import uuid
    temporary = path.with_name(uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    try:
        _replace_with_retry(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_json_once(path: Path, value: object) -> None:
    """Atomically publish a new immutable JSON object without overwriting existing files."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing object at {path}")
    import uuid
    temporary = path.with_name(uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    import os
    try:
        os.link(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)



read_object = read_json_object


publish_new_object = publish_json_once


write_object = write_json_atomic
