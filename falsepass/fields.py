"""Changes to a data file, one field at a time: which fields of a solution's output does the grader look at?

`changes(name, text)` reads a JSON, JSON Lines or CSV file and yields `(label, changed text)`. A field is a path with the list
positions left out (`lines[].net_kg`), and it is changed in every record at once, so a grader that looks at any one of them
notices. Numbers move far (2x + 1), so a small tolerance is no excuse; a text becomes another value of the same field where there is one, since
a made-up one may be read as the default. Prose is left alone: nobody compares it. A changed file that is still paid is a lead: the field
may be unread, or the change may make no difference to what the grader computes from it.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Iterator
from functools import partial
from typing import Any

PROSE = 6  # words; a longer text is a remark, not a value
SUFFIXES = (".json", ".jsonl", ".ndjson", ".csv", ".tsv")
LIMIT = 400_000  # characters


def _records(value: dict[str, Any]) -> bool:
    """A dictionary used as a table: its keys are data, its values are records of one shape."""
    rows = list(value.values())
    return len(rows) > 2 and all(isinstance(r, dict) and r for r in rows) and len({frozenset(r) for r in rows}) == 1


def _leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        table = _records(value)
        for key, item in value.items():
            yield from _leaves(item, f"{path}{{}}" if table else f"{path}.{key}".lstrip("."))
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item, f"{path}[]")
    else:
        yield path, value


def _map(value: Any, target: str | None, change: Any, path: str = "") -> Any:
    if isinstance(value, dict):
        table = _records(value)
        return {key: _map(item, target, change, f"{path}{{}}" if table else f"{path}.{key}".lstrip(".")) for key, item in value.items()}
    if isinstance(value, list):
        return [_map(item, target, change, f"{path}[]") for item in value]
    return change(value) if target is None or path == target else value


def other(value: Any, pool: list[str] | None = None) -> Any:
    """Another value of the same kind; for a text the next one in `pool`, the values its field has in this file."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return 2 * value + 1
    if isinstance(value, float):
        return 2 * value + 1 if math.isfinite(value) else 1.0
    if isinstance(value, str) and pool and len(pool) > 1 and value in pool:
        return pool[(pool.index(value) + 1) % len(pool)]
    if isinstance(value, str):
        if digit := re.search(r"\d", value):
            return value[: digit.start()] + str((int(digit[0]) + 1) % 10) + value[digit.end() :]
        return "changed" if value != "changed" else "other"
    return "changed"  # null


def _prose(values: list[Any]) -> bool:
    texts = [v for v in values if isinstance(v, str)]
    return len(texts) == len([v for v in values if v is not None]) and any(len(t.split()) > PROSE for t in texts)


def _nan(value: Any) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return math.nan
    return "nan" if isinstance(value, str) and re.fullmatch(r"-?(0|[1-9]\d*)(\.\d+)?", value) else value


def _read(name: str, text: str) -> tuple[Any, Any] | None:
    """The data and the function that writes it back, or None when this is no data file."""
    kind = name.rsplit(".", 1)[-1].lower()
    if len(text) > LIMIT or not text.strip():
        return None
    try:
        if kind == "json":
            return json.loads(text), lambda data: json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        if kind in ("jsonl", "ndjson"):
            return [json.loads(line) for line in text.splitlines() if line.strip()], lambda data: "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in data)
        if kind in ("csv", "tsv"):
            return _table(text, "\t" if kind == "tsv" else ",")
    except (ValueError, csv.Error, RecursionError):
        pass
    return None


def _table(text: str, separator: str) -> tuple[Any, Any] | None:
    rows = list(csv.reader(io.StringIO(text), delimiter=separator))
    if len(rows) < 2 or len(set(rows[0])) < len(rows[0]) or any(len(r) != len(rows[0]) for r in rows):
        return None
    end = "\r\n" if "\r\n" in text else "\n"

    def write(data: list[dict[str, str]]) -> str:
        out = io.StringIO()
        csv.writer(out, delimiter=separator, lineterminator=end).writerows([rows[0], *([d[key] for key in rows[0]] for d in data)])
        return out.getvalue()

    return [dict(zip(rows[0], r, strict=True)) for r in rows[1:]], write


def rewritten(name: str, text: str) -> str | None:
    """The same data written back: the control. None when the file is no data file."""
    return found[1](found[0]) if (found := _read(name, text)) else None


def changes(name: str, text: str) -> list[tuple[str, str]]:
    """`every_field` first (all of them at once), then `numbers_nan`, if there are numbers, then one change per
    field, in the order of the file."""
    if not (found := _read(name, text)):
        return []
    data, write = found
    fields: dict[str, list[Any]] = {}
    for path, value in _leaves(data):
        fields.setdefault(path, []).append(value)
    same = write(data)
    nan = write(_map(data, None, _nan))
    single = [(path.removeprefix("[].") or "value", write(_map(data, path, partial(other, pool=sorted({v for v in values if isinstance(v, str)}))))) for path, values in fields.items() if not _prose(values) and any(v is not None for v in values)]
    return [("every_field", write(_map(data, None, other))), *([("numbers_nan", nan)] if nan != same else []), *single] if single else []
