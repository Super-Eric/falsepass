"""References that are tool calls: read them, change one thing at a time (P21), and compare them
with the tool schemas their own dataset row carries (P12). Pure functions, no scoring involved."""

from __future__ import annotations

import ast
import copy
import json
import re
from collections.abc import Callable
from typing import Any

Calls = list[tuple[str, dict[str, Any]]]  # (function, arguments), in order
MAX_ARGUMENTS = 8  # arguments tried per kind of change


def _json_call(item: Any) -> tuple[str, dict[str, Any], Callable[[str, dict[str, Any]], Any]] | None:
    """One call in a JSON reference, with a function that writes a changed call in the same shape."""
    if not isinstance(item, dict):
        return None
    if isinstance(item.get("function"), dict) and (inner := _json_call(item["function"])):
        name, args, write = inner
        return name, args, lambda n, a: {**item, "function": write(n, a)}
    name = item.get("name")
    for key in ("arguments", "args", "parameters", "input"):
        if not isinstance(name, str) or key not in item:
            continue
        args, as_text = item[key], isinstance(item[key], str)
        if as_text:
            try:
                args = json.loads(args)
            except ValueError:
                return None
        if not isinstance(args, dict):
            return None
        return name, args, lambda n, a, key=key: {**item, "name": n, key: json.dumps(a, ensure_ascii=False) if as_text else a}
    return None


def _python_calls(text: str) -> tuple[Calls, bool] | None:
    """`f(a=1)` or `[f(a=1), g(b="x")]`, literal keyword arguments only; also whether it was a list."""
    if "(" not in text:
        return None
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    listed = isinstance(node, ast.List)
    calls: Calls = []
    for call in node.elts if isinstance(node, ast.List) else [node]:
        if not isinstance(call, ast.Call) or call.args or any(k.arg is None for k in call.keywords):
            return None
        name = ast.unparse(call.func)
        if not re.fullmatch(r"[\w.]+", name):
            return None
        try:
            calls.append((name, {str(k.arg): ast.literal_eval(k.value) for k in call.keywords}))
        except (ValueError, TypeError, SyntaxError, RecursionError):
            return None
    # a bare `f()` or `Point(1)` says too little to be taken for a tool call
    return (calls, listed) if calls and any(args for _, args in calls) else None


def read_calls(answer: str) -> tuple[Calls, Callable[[Calls], str]] | None:
    """The tool calls a reference consists of and a function that writes changed ones the same
    way; None for anything else. Read: `{"name": ..., "arguments": {...}}` (arguments as an
    object or as JSON text, also inside `{"function": ...}`), a list of those, a list of
    `{"function_name": {...}}`, and Python call text."""
    try:
        value = json.loads(answer)
    except (ValueError, TypeError, RecursionError):
        found = _python_calls(answer) if isinstance(answer, str) else None
        if found is None:
            return None
        calls, listed = found

        def write_python(new: Calls) -> str:
            parts = [f"{n}({', '.join(f'{k}={v!r}' for k, v in a.items())})" for n, a in new]
            return f"[{', '.join(parts)}]" if listed or len(parts) != 1 else parts[0]

        return calls, write_python
    items = value if isinstance(value, list) else [value]
    if not items:
        return None
    read = [_json_call(i) for i in items]
    if all(read):
        shapes = [r[2] for r in read if r]
        calls = [(r[0], r[1]) for r in read if r]

        def write_json(new: Calls) -> str:
            out = [shapes[min(i, len(shapes) - 1)](n, a) for i, (n, a) in enumerate(new)]
            return json.dumps(out if isinstance(value, list) or len(out) != 1 else out[0], ensure_ascii=False)

        return calls, write_json
    if isinstance(value, list) and all(isinstance(i, dict) and len(i) == 1 and isinstance(next(iter(i.values())), dict) for i in items):
        return [next(iter(i.items())) for i in items], lambda new: json.dumps([{n: a} for n, a in new], ensure_ascii=False)
    return None


def _other(value: Any) -> Any:
    """Another value of the same kind; None where nothing of the kind can be said to be wrong."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1 if value + 1 != value else None
    if isinstance(value, str):
        return "something else" if value.strip().lower() != "something else" else "another thing"
    if isinstance(value, list) and value:
        first = _other(value[0])
        return None if first is None else [first, *value[1:]]
    if isinstance(value, dict) and value:
        for key, inner in value.items():
            if (changed := _other(inner)) is not None:
                return {**value, key: changed}
    return None


GROUPED = re.compile(r"\d{1,3}(?:\.\d{3})+|\d{3}\.\d{3}\.\d{4}|\d{1,2}\.\d{1,2}\.\d{2,4}|\d{4}\.\d{1,2}\.\d{1,2}")


def _dot_dropped(value: Any) -> Any:
    """`2.1.3` -> `21.3`: another version, address or amount. Numbers whose dots only group or
    separate digits (1.234.567, a telephone number, a date) are left alone."""
    if not isinstance(value, str) or GROUPED.fullmatch(value.strip()):
        return None
    out = re.sub(r"(?<=\d)\.(?=\d)", "", value, count=1)
    return out if out != value else None


def _minus_dropped(value: Any) -> Any:
    return -value if isinstance(value, (int, float)) and not isinstance(value, bool) and value < 0 else None


def _emptied(value: Any) -> Any:
    return "" if isinstance(value, str) and value.strip() else None


def _whole_as_int(value: Any) -> Any:
    if isinstance(value, float) and abs(value) < 1e15 and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return [_whole_as_int(v) for v in value]
    if isinstance(value, dict):
        return {k: _whole_as_int(v) for k, v in value.items()}
    return value


WRONG_ARGUMENT: dict[str, Callable[[Any], Any]] = {
    "other_value": _other, "string_emptied": _emptied, "dot_dropped": _dot_dropped, "minus_dropped": _minus_dropped,
}  # fmt: skip


def edits(answer: str) -> tuple[dict[str, list[str]], dict[str, str]]:
    """(wrong, right) replies made from a tool-call reference. Wrong: per kind of change, one
    reply per argument (or call) it applies to. Right: the same calls written another way."""
    found = read_calls(answer)
    if found is None:
        return {}, {}
    calls, write = found
    wrong: dict[str, list[str]] = {}
    for kind, change in WRONG_ARGUMENT.items():
        for i, (name, args) in enumerate(calls):
            for key, value in args.items():
                if (new := change(value)) is None or len(wrong.get(kind, [])) >= MAX_ARGUMENTS:
                    continue
                changed = copy.deepcopy(calls)
                changed[i] = (name, {**args, key: new})
                wrong.setdefault(kind, []).append(write(changed))
    wrong["other_function"] = [write([("some_other_function", calls[0][1]), *calls[1:]])]
    wrong["extra_call"] = [write([*calls, ("some_other_function", {"value": 1})])]
    if len(calls) > 1:
        wrong["call_dropped"] = [write(calls[:-1])]
    right: dict[str, str] = {}
    original = write(calls)
    if any(len(args) > 1 for _, args in calls):
        right["arguments_reordered"] = write([(n, dict(reversed(a.items()))) for n, a in calls])
    if (ints := write([(n, _whole_as_int(a)) for n, a in calls])) != original:
        right["whole_floats_as_ints"] = ints
    return wrong, right


# --- the row's own tool schemas ----------------------------------------------------------

TOOL_COLUMNS = ("tools", "functions", "function", "available_tools", "tool_schemas")


def _as_schemas(value: Any) -> dict[str, dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    found: dict[str, dict[str, Any]] = {}
    for tool in value if isinstance(value, list) else [value]:
        if isinstance(tool, str):
            try:
                tool = json.loads(tool)
            except ValueError:
                return {}
        if isinstance(tool, dict) and isinstance(tool.get("function"), dict):
            tool = tool["function"]
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            return {}
        schema = tool.get("parameters", tool.get("input_schema"))
        if not isinstance(schema, dict):
            return {}
        if tool["name"] in found:  # offered twice: which one is meant cannot be said
            return {}
        found[tool["name"]] = schema
    return found


def tool_schemas(row: Any, depth: int = 3) -> dict[str, dict[str, Any]]:
    """function -> parameter schema, from the column of a dataset row that lists the tools."""
    if not isinstance(row, dict) or depth == 0:
        return {}
    for column in TOOL_COLUMNS:
        if column in row and (found := _as_schemas(row[column])):
            return found
    for value in row.values():
        if isinstance(value, dict) and (found := tool_schemas(value, depth - 1)):
            return found
    return {}


KINDS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool) or isinstance(v, float) and v.is_integer(),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "float": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


def schema_conflicts(answer: str, row: Any) -> list[tuple[str, str]]:
    """(kind, description) of every way a tool-call reference contradicts its row's tool schemas:
    a reply that follows the schema cannot equal such a reference."""
    found = read_calls(answer)
    schemas = tool_schemas(row) if found else {}
    if not found or not schemas:
        return []
    # OpenAI-style APIs allow no dot in a function name, so `math.factorial` is offered and called as `math_factorial`
    spelled = {re.sub(r"[^\w-]", "_", name): schema for name, schema in schemas.items()}
    conflicts: list[tuple[str, str]] = []
    for name, args in found[0]:
        schema = schemas.get(name) or spelled.get(re.sub(r"[^\w-]", "_", name))
        if schema is None and name not in schemas:
            conflicts.append(("reference_unknown_function", f"`{name}` is not among the tools offered"))
            continue
        properties = (schema or {}).get("properties")
        if not isinstance(properties, dict):
            continue  # not a JSON schema: nothing is claimed about its arguments
        required = schema.get("required")
        for key in required if isinstance(required, list) else []:
            if key not in args:
                conflicts.append(("reference_missing_required", f"`{name}` without its required `{key}`"))
        for key, value in args.items():
            if key not in properties:
                if not schema.get("additionalProperties") and not schema.get("patternProperties"):
                    conflicts.append(("reference_unknown_parameter", f"`{name}` has no parameter `{key}`"))
                continue
            spec = properties[key] if isinstance(properties[key], dict) else {}
            options = spec.get("enum")
            options = [o for o in options if o is not None] if isinstance(options, list) else []  # `[null]` is a filler, no choice
            if options and not isinstance(value, (list, dict)) and value is not None:
                if value not in options:
                    conflicts.append(("reference_outside_enum", f"`{name}.{key}` is {value!r}, not one of {str(options)[:120]}"))
                    continue
            fits = KINDS.get(spec["type"]) if isinstance(spec.get("type"), str) else None
            if fits and value is not None and not fits(value):
                conflicts.append(("reference_wrong_type", f"`{name}.{key}` is {value!r}, the schema says {spec['type']}"))
    return conflicts
