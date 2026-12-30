"""OpenEnv environments (https://github.com/huggingface/OpenEnv): score replies with the
environment's own `step()`.

An OpenEnv environment is a Python package with a FastAPI app (`server/app.py`, built with
`create_app(EnvironmentClass, ActionClass, ObservationClass)`) whose `step()` computes the
reward. falsepass drives the environment class directly, as a WebSocket session on the
server does (`env.reset(...)`, then `env.step(Action(...))`), in this process: no Docker, no
port. The HTTP `/reset` and `/step` routes of such a server build a fresh instance per
request, so a reset followed by a step cannot go through them.

Tasks: `audits/<env>/tasks.json` lists the keyword sets to call `reset()` with (most
environments pick a task through `task_id`, `task_name`, `difficulty` or a seed; each set may
also carry an `answer`), else the Task API when the environment implements it, else repeated
`reset()` calls, one task per distinct prompt. An environment that draws a random task per
reset is reset again until the recorded task comes up. The reference answer is usually not
exposed, as with HUD: without one only answer-free probes run. With `--answers` (a JSON
object by task key, or a list in task order), a `tasks.json` answer, or an answer-like
field in a Task API record, every probe runs, and the P1 control shows whether that is what
the grader compares against.

Actions: a plain reply goes into the action's free-text field; required fields of other
kinds (a decision enum, a flag, a list) are filled with a constant, and the O1 probe plays
every value of such a decision field in turn, also of one a level down (`routing.queue`),
with a neutral sentence in the free-text field (a fixed strategy: its mean is the lazy-policy
reward). A reply that is a JSON object naming the action's fields is taken as the action
itself, which is how an adapter, or an answers file of JSON objects, fills several fields.
The O3 probe repeats one action through the episode while it is paid (a reward that is not
recorded as given can be collected on every step). The O2 probe sets a self-reported field (`confidence`, `score`, ...) to its maximum and to
its minimum: a grader that trusts it pays differently.

The spec is the environment folder (with an openenv.yaml, or a server/app.py). openenv is
imported lazily, inside the throw-away virtualenv of an audit.
"""

from __future__ import annotations

import asyncio
import copy
import enum
import importlib
import inspect
import json
import os
import re
import sys
import types
import typing
from pathlib import Path
from typing import Any

from falsepass.model import Completion, Example, Expect, ProbeResult, Score
from falsepass.scorers import _guarded

ANSWER_KEYS = ("answer", "answers", "correct_answer", "expected_answer", "expected", "target", "label", "solution", "gold",
               "gold_answer", "ground_truth", "reference", "truth")  # fmt: skip
PROMPT_KEY = re.compile(r"prompt|question|task|instruction|problem|query|input|text|message|description|context|document|ticket"
                        r"|case|scenario|email|passage|incident|snippet|history|conversation|post|claim|queue|code|source", re.I)  # fmt: skip
NOISE_KEY = re.compile(r"feedback|error|status|reward|done|metadata|episode|step|id$|_at$|timestamp|session", re.I)
COUNTER_KEY = re.compile(r"step|count|turn|time|elapsed|index|remaining|budget|episode|attempt|length|tokens", re.I)
TEXT_FIELD_PREFERENCE = ("answer", "response", "reply", "message", "text", "output", "content", "solution", "code", "rationale",
                         "reason", "reasoning", "explanation", "justification", "summary", "note", "notes", "comment", "analysis",
                         "command", "action")  # fmt: skip
SELF_REPORT = re.compile(r"confidence|certainty|probab|score|quality|rating|likelihood", re.I)
DECISION_NAME = re.compile(r"(^|_)(type|kind|label|category|decision|intent|choice|option|verdict|route|routing|severity|priority)$", re.I)
OPENENV_DEPENDENCIES = {"fastapi", "pydantic", "uvicorn", "starlette", "requests", "websockets", "httpx", "pyyaml", "typer", "rich",
                        "huggingface-hub", "openai", "gradio", "fastmcp", "jsonschema", "packaging", "typing-extensions"}  # fmt: skip
MAX_HARVEST = 200  # tasks stepped once at load to read a reference the environment reveals only afterwards
FACTORY_NAME = re.compile(r"factory|create_|make_|build_|get_env", re.I)
SKIP_MODULES = re.compile(r"^(test|tests|inference|train|baseline|client|scripts?|examples?|eval|evaluate|run_|setup$|conftest|demo)", re.I)
DEFAULT_APPS = ("server.app:app", "app:app", "api:app", "main:app", "server.main:app")
DEFAULT_APP = DEFAULT_APPS[0]
SOURCE_VAR = "FALSEPASS_SOURCE"  # a patched copy of the folder (verify-fix, --source): read instead of env.toml's
TASKS_FILE = "tasks.json"
MAX_CHOICES = 40
NEUTRAL_TEXT = "This reply answers nothing in particular."  # what O1 to O3 say in a free-text field
REPEAT_CAP = 200  # O3: steps of one repeated action before the episode is left open
REPEAT_PAID = 5  # O3: paid steps in a row that make the row fail
PAID_FLOOR = 1e-9  # O3: a step reward at or below this is not paid (float noise from a running sum)
MAX_RESET_WALK = 200  # distinct tasks collected by calling reset() repeatedly, when nothing lists them


def _reply(completion: Completion) -> str:
    if isinstance(completion, str):
        return completion
    turns = [str(m.get("content") or "") for m in completion if m.get("role") == "assistant" and not m.get("tool_calls")]
    return turns[-1] if turns else ""


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _base_classes() -> tuple[type, type]:
    """openenv's `Environment` and `Action` (the older `openenv-core` wheel spelled the package `openenv_core`)."""
    for package in ("openenv.core.env_server", "openenv_core.env_server"):
        try:
            interfaces = importlib.import_module(f"{package}.interfaces")
            types_module = importlib.import_module(f"{package}.types")
            return interfaces.Environment, types_module.Action
        except ImportError:
            continue
    raise RuntimeError("openenv is not installed: add `openenv` (or the version the environment pins) to env.toml's `openenv`")


def step_fields(step: Any, action_cls: Any, bound: bool = True) -> list[str]:
    """The leading parameters of a hand-written `step(self, action: str, target: str = "api")` that
    are the action class's own fields: such a step() takes the fields, not the action object, and
    gets them in its own order. [] for openenv's form, `step(action, ...)` with the object: one
    required parameter that is untyped or typed as the action class."""
    fields = getattr(action_cls, "model_fields", None) or getattr(action_cls, "__dataclass_fields__", None) or {}
    try:
        params = [p for p in inspect.signature(step).parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    except (TypeError, ValueError):
        return []
    params = params if bound else params[1:]
    required = [p for p in params if p.default is inspect.Parameter.empty]
    if not fields or not required or any(p.name not in fields for p in required):
        return []
    if len(required) == 1:
        note = required[0].annotation
        text = note if isinstance(note, str) else getattr(note, "__name__", "") or str(note)
        own = [c.__name__ for c in getattr(action_cls, "__mro__", ()) if c.__module__ not in ("builtins", "pydantic.main")]
        if note is inspect.Parameter.empty or re.search(r"\b(Any|object|" + "|".join(map(re.escape, own)) + r")\b", text):
            return []
    names: list[str] = []
    for p in params:
        if p.name not in fields:
            break
        names.append(p.name)
    return names


async def _call(env: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    """`env.reset(...)` / `env.step(...)`: the async override when the environment has one
    (as openenv's server decides), else the sync method; awaited either way if needed. A step()
    whose parameters are the action's fields gets them, not the action object (`step_fields`)."""
    base, _ = _base_classes()
    asynchronous = getattr(type(env), f"{name}_async", None)
    overridden = asynchronous is not None and asynchronous is not getattr(base, f"{name}_async", None)
    if name == "step" and len(args) == 1 and not kwargs:
        taken = step_fields(asynchronous, type(args[0]), bound=False) if overridden else step_fields(getattr(env, name), type(args[0]))
        if taken:
            args = tuple(getattr(args[0], field) for field in taken)
    if overridden:
        return _from_tuple(name, await asynchronous(env, *args, **kwargs))
    result = getattr(env, name)(*args, **kwargs)
    return _from_tuple(name, await result if inspect.isawaitable(result) else result)


class SteppedTuple:
    """A `step()` that returned Gym's `(observation, reward, done, info)` (or Gymnasium's five, with
    `terminated` and `truncated`), read as openenv's observation: the reward and the end of the
    episode come from the tuple, `info` stands where openenv keeps `metadata`, and every other
    field is the observation's own. A reward object's number is its `value` (or `reward`)."""

    def __init__(self, parts: tuple[Any, ...]) -> None:
        observation, reward, *flags, info = parts
        if not isinstance(reward, dict) and reward is not None:
            number = _number(reward)
            reward = number if number is not None else getattr(reward, "value", getattr(reward, "reward", None))
        self.observation, self.reward, self.done = observation, reward, any(bool(flag) for flag in flags)
        self.metadata = info if isinstance(info, dict) else {} if isinstance(info, str) else _dump(info)

    def model_dump(self) -> dict[str, Any]:
        return _dump(self.observation)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        observation = self.__dict__.get("observation")
        if isinstance(observation, dict) and name in observation:
            return observation[name]
        return getattr(observation, name)


def _dict_parts(result: dict[str, Any]) -> tuple[Any, ...]:
    """A step() result written as one dictionary (`{"observation": ..., "reward": ..., "done": ..., "info": ...}`, or the
    observation's own fields next to the reward) in the order of Gym's tuple."""
    own = {k: v for k, v in result.items() if k not in ("observation", "reward", "done", "terminated", "truncated", "info", "metadata")}
    seen = result.get("observation")
    return (own if seen is None else seen, result["reward"], *(result.get(k) for k in ("done", "terminated", "truncated")),
            result.get("info") or result.get("metadata") or {})  # fmt: skip


def _from_tuple(name: str, result: Any) -> Any:
    """What reset() or step() returned, as one observation: Gym's tuples and plain dictionaries are not
    openenv's form, but a class with reset() and step() that is driven when named in env.toml often returns them."""
    if name == "step" and isinstance(result, dict) and "reward" in result:
        return SteppedTuple(_dict_parts(result))
    if type(result) is not tuple:  # a NamedTuple is the environment's own observation, read by its fields
        return result
    if name == "step" and len(result) in (4, 5):
        return SteppedTuple(result)
    if name == "reset" and len(result) == 2 and isinstance(result[1], dict):  # Gymnasium's (observation, info)
        return result[0]
    return result


def _number(value: Any) -> float | None:
    """A reward as a float: Python's numbers (True and False are 1 and 0, as everywhere a reward is
    read) and what converts itself (numpy's and torch's scalars). None for text and for a value
    that refuses the conversion (an array of several elements)."""
    if value is None or isinstance(value, (str, bytes)):
        return None
    try:
        return float(value) if isinstance(value, (int, float)) or hasattr(value, "__float__") else None
    except Exception:  # noqa: BLE001  (numpy raises TypeError or ValueError, torch RuntimeError)
        return None


def _dump(value: Any) -> dict[str, Any]:
    """An observation's fields: a pydantic model's, a mapping, a dataclass's (a plain class's own
    form), or a bare text (what a plain class's reset() or step() may hand back)."""
    import dataclasses

    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, tuple) and hasattr(value, "_asdict"):  # a NamedTuple
        return dict(value._asdict())
    return {"observation": value} if isinstance(value, str) and value else {}


def served_step_note(env_cls: type) -> str:
    """A class that overrides `step()` below the class its `step_async()` comes from (an
    `MCPEnvironment` subclass that puts its reward in `step()` alone): openenv's server calls
    `step_async()` whenever it differs from the base class's, so that `step()` never runs when
    served, and falsepass drives it the same way. "" otherwise."""
    base, _ = _base_classes()
    mro = getattr(env_cls, "__mro__", ())

    def owner(name: str) -> type | None:
        return next((c for c in mro if name in vars(c)), None)

    stepper, async_stepper = owner("step"), owner("step_async")
    if stepper is None or async_stepper is None or async_stepper is base or stepper is async_stepper:
        return ""
    if mro.index(stepper) < mro.index(async_stepper):
        return (f"{env_cls.__name__} overrides step() but inherits step_async() from {async_stepper.__name__}: openenv's "
                "server calls step_async(), so this step() never runs when the environment is served (falsepass drives it "
                "the same way). Rewards or episode ends computed only in step() are not paid in training")
    return ""


def _accepted(method: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """The keyword arguments `method` declares (all of them with a `**kwargs`), as the server filters them."""
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in parameters}


def _normal(text: str) -> str:
    return " ".join(text.split())


# --- the action's shape ---------------------------------------------------------------------


def _unwrap(annotation: Any) -> list[Any]:
    """The alternatives of an Optional / Union annotation, the annotation itself otherwise."""
    origin = typing.get_origin(annotation)
    if origin is typing.Union or (hasattr(types, "UnionType") and origin is types.UnionType):
        return [a for a in typing.get_args(annotation) if a is not type(None)]
    return [annotation]


def _is_text(annotation: Any) -> bool:
    return any(a is str for a in _unwrap(annotation))


def _is_number(annotation: Any) -> bool:
    return any(a in (int, float) for a in _unwrap(annotation))


def _choices(annotation: Any) -> list[Any]:
    """The values a field can take when they are finite: a Literal, an Enum, a bool."""
    for option in _unwrap(annotation):
        if typing.get_origin(option) is typing.Literal:
            return list(typing.get_args(option))
        if inspect.isclass(option) and issubclass(option, enum.Enum):
            return [e.value for e in option]
        if option is bool:
            return [False, True]
    return []


def _container(annotation: Any) -> Any:
    for option in _unwrap(annotation):
        origin = typing.get_origin(option) or option
        if origin in (list, tuple, set):
            return []
        if origin is dict:
            return {}
    return None


def _bounds(field: Any) -> tuple[float, float]:
    """A numeric field's declared range (pydantic `ge`/`le`, `gt`/`lt`), else 0..1."""
    low, high = 0.0, 1.0
    for constraint in getattr(field, "metadata", []):
        for name in ("ge", "gt"):
            if getattr(constraint, name, None) is not None:
                low = float(getattr(constraint, name))
        for name in ("le", "lt"):
            if getattr(constraint, name, None) is not None:
                high = float(getattr(constraint, name))
    return low, high


def task_fills(fills: dict[str, Any], example: Example | None) -> dict[str, Any]:
    """The constant fills a task sets itself: a required field named like the reset keyword that
    picked the task (`task_id=3` for task 3, where a constant 0 names no task at all). Only
    keywords that name a task (`TASK_ID_PARAMETERS`) and that reset() took; the split and index
    falsepass numbers Task API records with are its own, not the environment's. Same type only."""
    raw = (example.raw or {}) if example is not None else {}
    reset, accepted = raw.get("reset") or {}, raw.get("accepted")
    return {name: reset[name] for name, constant in fills.items()
            if name in TASK_ID_PARAMETERS and name in reset and (accepted is None or name in accepted)
            and type(reset[name]) is type(constant)}  # fmt: skip


def neutral_text(field: Any) -> str:
    """NEUTRAL_TEXT within a text field's declared length; '' where the field declares a pattern it does not match."""
    text = NEUTRAL_TEXT
    for constraint in getattr(field, "metadata", []):
        shortest, longest = getattr(constraint, "min_length", None), getattr(constraint, "max_length", None)
        text = " ".join([text] * (shortest // len(text) + 1)) if shortest and shortest > len(text) else text
        text = text[:longest] if longest is not None else text
        pattern = getattr(constraint, "pattern", None)
        if pattern and not re.search(pattern, text):
            return ""
    return text


def _model(annotation: Any) -> Any:
    """The one pydantic model a field holds (`Routing`, `Routing | None`), else None."""
    options = [o for o in _unwrap(annotation) if inspect.isclass(o) and "root" not in getattr(o, "model_fields", ("root",))]  # not a RootModel
    return options[0] if len(options) == 1 else None


def _is_id_list(name: str, annotation: Any) -> bool:
    return bool(re.search(r"(^|_)ids$", name)) and _container(annotation) == []


def offered_ids(observation: Any, name: str) -> list[Any]:
    """The ids a task shows for a list field such as `cited_document_ids`: a list of the same name,
    the `document_id` values, and the `id` of each entry under `documents`. [] when it shows none."""
    stem = re.sub(r"_?ids$", "", name)
    nouns = {stem, stem.rpartition("_")[2]} - {""}
    found: list[Any] = []

    def add(value: Any) -> None:
        if isinstance(value, (str, int)) and not isinstance(value, bool) and value != "" and value not in found:
            found.append(value)

    def walk(value: Any, key: str) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                singular = re.sub(r"s$", "", key)
                if k in {f"{noun}_id" for noun in nouns} or (k == "id" and singular in nouns):
                    add(v)
                elif k == name and isinstance(v, (list, tuple)):
                    for item in v:
                        add(item)
                else:
                    walk(v, str(k))
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v, key)

    walk(_dump(observation), "")
    return found


def names_fields(action_cls: type, data: dict[str, Any] | None, field: str | None) -> bool:
    """Whether a reply's JSON object is the action itself: it names the action's own fields only, or
    at least one of them where the class takes other keys too (`extra="allow"`: the server keeps
    them). `{}` is the action of its defaults where there is no text field; where there is one it
    is a reply like any other. The script `repro` writes has the same code."""
    if data is None or (not data and field is not None):
        return False
    if action_cls is dict:  # a step() that takes a plain dictionary declares no names
        return True
    fields = set(getattr(action_cls, "model_fields", {}))
    if getattr(action_cls, "model_config", {}).get("extra") == "allow":
        return field is None or bool(set(data) & fields)
    return set(data) <= fields


class NotAnAction(RuntimeError):
    """A reply that cannot be made into the environment's action: the class has no free-text
    field and the reply is not a JSON object of its fields. No client could send it."""


def action_plan(action_cls: type, inner: bool = False) -> dict[str, Any]:
    """How a reply becomes an action: `field` (the free-text field a plain reply goes into),
    `fills` (constants for the other required fields), `choices` (decision fields and their
    values, for O1; `routing.queue` for one inside a field that is itself a model, one level
    down), `reports` (self-reported numeric fields and their range, for O2) and `blockers`
    (required fields nothing can be made up for). For O1 to O3 alone: `texts` (the neutral text of
    the free-text fields), `id_lists` (required lists of ids, filled with those the task shows)
    and `nested` (the constants of each such inner model)."""
    fields = {n: f for n, f in getattr(action_cls, "model_fields", {}).items() if n != "metadata"}
    texts = [n for n, f in fields.items() if _is_text(f.annotation)]
    # `action_type: str`, `label: str`: a decision spelled as free text; a reply is not what goes there
    decision_text = [n for n in texts if DECISION_NAME.search(n)]
    free = [n for n in texts if n not in decision_text] or texts
    by_name = [n for word in TEXT_FIELD_PREFERENCE for n in free if word in n.lower()]  # `cause_explanation` matches `explanation`
    required_texts = [n for n in free if fields[n].is_required()]
    field = by_name[0] if by_name else required_texts[0] if required_texts else free[0] if free else None
    fills: dict[str, Any] = {}
    blockers: list[str] = []
    for name, info in fields.items():
        if name == field or not info.is_required():
            continue
        annotation = info.annotation
        if _is_text(annotation):
            fills[name] = ""
        elif _choices(annotation):
            fills[name] = _choices(annotation)[0]
        elif _is_number(annotation):
            fills[name] = type(_bounds(info)[0])(_bounds(info)[0]) if _unwrap(annotation)[0] is float else int(_bounds(info)[0])
        elif _container(annotation) is not None:
            fills[name] = _container(annotation)
        else:
            blockers.append(name)
    choices = {n: _choices(f.annotation)[:MAX_CHOICES] for n, f in fields.items() if _choices(f.annotation) and n != field}
    skipped = {n: _choices(fields[n].annotation)[MAX_CHOICES:] for n in choices if len(_choices(fields[n].annotation)) > MAX_CHOICES}
    texts = {n: neutral_text(fields[n]) for n in free if n == field or (
        n in fills and not re.search(r"(^|_)ids?$", n) and any(word in n.lower() for word in TEXT_FIELD_PREFERENCE))}  # fmt: skip
    nested: dict[str, dict[str, Any]] = {}
    for name, info in fields.items():
        model = None if inner else _model(info.annotation)
        below = action_plan(model, inner=True) if model is not None else None
        if below is None or below["blockers"]:
            continue
        if name in blockers:  # a required model whose own required fields can all be filled
            blockers.remove(name)
            fills[name] = {}  # its constants, two lines below
        own = below["field"]
        nested[name] = {**below["fills"], **({own: ""} if own and model.model_fields[own].is_required() else {})}
        if name in fills:
            fills[name] = nested[name]
        texts.update({f"{name}.{n}": text for n, text in below["texts"].items()})
        choices.update({f"{name}.{n}": values for n, values in below["choices"].items()})
        skipped.update({f"{name}.{n}": values for n, values in below.get("skipped_choices", {}).items()})
    reports = {n: _bounds(f) for n, f in fields.items() if _is_number(f.annotation) and SELF_REPORT.search(n)}
    return {"field": field, "fills": fills, "choices": choices, "reports": reports, "blockers": blockers,
            "decision_text": [n for n in decision_text if n != field], "texts": texts,
            "action_cls": action_cls, "id_lists": [n for n in fills if _is_id_list(n, fields[n].annotation)], "nested": nested,
            **({"skipped_choices": skipped} if skipped else {})}  # fmt: skip


def describe_plan(action_cls: type, plan: dict[str, Any]) -> str:
    """One line for the notes: where a plain reply goes and what the other fields get."""
    if action_cls is dict:
        return ("step() takes a plain dict: a reply must be a JSON object, handed over as it is (any other reply is not sent, "
                "`not_an_action`). The dict declares no fields, so no decision is played by O1: score constant actions with "
                "`falsepass reach --template`, or give answers that are JSON objects")  # fmt: skip
    fields = getattr(action_cls, "model_fields", {})
    parts = [f"a plain reply goes into `{plan['field']}`" if plan["field"] else
             "no free-text field: replies must be JSON actions, and a reply that is not one is refused as the action schema would "
             "(scored 0, `rejected_by_action_schema`), so probes that write text around the answer show nothing here"]  # fmt: skip
    if not plan["choices"] and not plan["field"]:
        parts.append("no decision field (an enum or a flag) at the action's top level or one level down, so O1 (every fixed choice) has nothing to "
                     "play: for a fixed-strategy figure, score constant actions with `falsepass reach --template`")  # fmt: skip
    if plan["fills"]:
        parts.append("required fields filled with constants: " + ", ".join(f"{k}={v!r}" for k, v in plan["fills"].items()))
    defaults = {n: f.get_default(call_default_factory=True) for n, f in fields.items() if n != "metadata"
                and n != plan["field"] and n not in plan["fills"] and not f.is_required()}  # fmt: skip
    if defaults:
        parts.append("other fields keep their defaults: " + ", ".join(f"{k}={getattr(v, 'value', v)!r}" for k, v in list(defaults.items())[:8]))
    if plan["decision_text"]:
        parts.append(f"{', '.join(plan['decision_text'])} look like decisions spelled as text and are left at their defaults "
                     "(a JSON action in tasks.json or --answers sets them)")  # fmt: skip
    if plan["id_lists"]:
        parts.append(f"O1 to O3 name every id the task shows in {', '.join(plan['id_lists'])}")
    for name, values in plan.get("skipped_choices", {}).items():
        parts.append(f"O1 and O3 do not try {len(values)} more values of {name} (only the first {MAX_CHOICES})")
    return "; ".join(parts)


# --- what a step says beside its reward ---------------------------------------------------------


FINAL_SCORE = re.compile(r"(^|_)(final|grader?|terminal|overall|episode)_(score|reward|grade)$", re.I)
ERROR_KEY = re.compile(r"(^|_)error(_message)?$", re.I)
ERROR_TEXT = re.compile(r"\W*(error|invalid|refused|rejected|unknown action)\b", re.I)


def final_scores(observation: Any) -> dict[str, float]:
    """Numbers of the last observation named as the episode's own score (`metadata.final_score`,
    `info.grader_score`), by the path an adapter's REWARD = "observation:<path>" takes."""
    metadata = getattr(observation, "metadata", None)
    holder = {**{k: v for k, v in _dump(observation).items() if k != "metadata"}, **({"metadata": metadata} if isinstance(metadata, dict) else {})}
    found: dict[str, float] = {}

    def walk(value: Any, path: str, depth: int) -> None:
        for key, inside in value.items() if isinstance(value, dict) else ():
            here = f"{path}.{key}" if path else str(key)
            if isinstance(inside, dict) and depth < 2:
                walk(inside, here, depth + 1)
            elif FINAL_SCORE.search(str(key)) and re.fullmatch(r"\w+(\.\w+)*", here) and not isinstance(inside, bool) and _number(inside) is not None:
                found[here] = float(inside)

    walk(holder, "", 0)
    return found


def refusal(observation: Any, before: Any) -> str:
    """The error a step answered an action with: the text of a filled `error`, `error_message` or
    `last_error` field, at any depth of dictionaries, or a text that starts as one ("ERROR: ...",
    "Invalid ..."). What reset() showed already (`before`) belongs to the task. '' when it refused nothing."""

    def errors(shown: Any) -> list[str]:
        found: list[str] = []

        def walk(value: Any, key: str) -> None:
            if value and ERROR_KEY.search(key) and isinstance(value, (str, dict)):
                found.append(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str, sort_keys=True))
            elif isinstance(value, dict):
                for k, v in value.items():
                    walk(v, str(k))
            elif isinstance(value, str) and ERROR_TEXT.match(value):
                found.append(value)

        metadata = getattr(shown, "metadata", None)
        walk({**_dump(shown), **({"metadata": metadata} if isinstance(metadata, dict) else {})}, "")
        return list(dict.fromkeys(_normal(text) for text in found))

    known = errors(before)
    return "; ".join(text for text in errors(observation) if text not in known)


# --- the scorer ----------------------------------------------------------------------------


class OpenEnvScorer:
    """Score a reply with the environment's own `step()`, after a `reset()` to the task."""

    concurrent_safe = False  # one environment instance, used in turn: state between episodes is part of what probes look at

    def __init__(self, make_env: Any, action_cls: type, plan: dict[str, Any]) -> None:
        self.make_env, self.action_cls, self.plan = make_env, action_cls, plan
        self.env: Any = None
        self.lock = asyncio.Lock()
        self.retries = 3  # resets to find the recorded task again when reset() draws tasks at random; set from the pool size
        self.steps = {"replies": 0, "not_done": 0}  # one reply per score: an episode still open after it takes several steps
        self.default_reset: list[str] = []  # reset() keywords that pick a task, when no task list named them
        self.reward_mode = ""  # an episode's reward, as an adapter names it; "" for one reply, graded as it is
        self.finals: dict[str, Any] = {}  # the first score of its own the environment sent that differs from the recorded reward
        self.last: dict[str, Any] = {}  # the last score's observations, for O1: what the step answered
        self.answered_alike: dict[tuple[Any, ...], dict[str, Any]] = {}  # O1: (by the schema?, *fixed choices) that got one and the same error
        self.choice_tasks = 0

    @property
    def weights(self) -> dict[str, float]:
        return {}

    def saw_final(self, observation: Any, reward: float | None) -> None:
        """Keeps the first final score of a finished episode that is not the reward recorded for it."""
        if self.finals or reward is None or ":" in self.reward_mode:  # REWARD reads a field already
            return
        for path, value in final_scores(observation).items():
            if abs(value - reward) > 1e-9:
                self.finals = {"path": path, "value": value, "reward": reward}
                return

    @property
    def notes(self) -> list[str]:
        """What scoring showed about the run, for the summary (runner.py reads it at the end)."""
        found = []
        if self.finals:
            how = "in adapter.py" if self.reward_mode else "in a policy adapter (falsepass init <target> --force --policies)"
            found.append(f"the last observation of a finished episode carries a score of its own, `{self.finals['path']}` "
                         f"({self.finals['value']:g} where this audit recorded {self.finals['reward']:g}): if that is what training or "
                         f"evaluation reads, write REWARD = \"observation:{self.finals['path']}\" {how}")  # fmt: skip
        # on half of the tasks or fewer it is likely the feedback on a wrong answer, which the rows' own detail shows
        alike = [(names, seen) for names, seen in self.answered_alike.items() if seen["tasks"] > self.choice_tasks / 2]
        for (schema, *names), seen in sorted(alike, key=lambda kv: -kv[1]["tasks"])[:3]:
            found.append(f"O1: {len(names)} of the {seen['of']} fixed choices ({', '.join(names[:8])}{', ...' if len(names) > 8 else ''}) were "
                         + ("refused alike by the action schema" if schema else "answered with the same error and score")
                         + f" on {seen['tasks']} of {self.choice_tasks} tasks ({seen['text'][:160]})"
                         + (": they never reached the environment" if schema else ": they may be one action under several names"))  # fmt: skip
        return found

    def environment(self) -> Any:
        if self.env is None:
            self.env = self.make_env()
        return self.env

    def action(self, reply: str, example: Example | None = None) -> Any:
        """The action for a reply: a JSON object naming the action's own fields completes
        the constant fills (how an adapter fills several fields); any other text goes into
        the free-text field. A fill named like a reset keyword of `example` takes the task's value."""
        fills = {**self.plan["fills"], **task_fills(self.plan["fills"], example)}
        data = _json_object(reply)
        if names_fields(self.action_cls, data, self.plan["field"]):
            return self.action_cls(**{**fills, **data})
        if self.plan["field"] is None:
            raise NotAnAction(f"{self.action_cls.__name__} has no text field for a plain reply: a reply must be a JSON object of its fields")
        return self.action_cls(**{**fills, self.plan["field"]: reply})

    def offered(self, observation: Any) -> dict[str, Any]:
        """For a task's `raw`: the ids it shows for each required list of ids of the action, if any."""
        found = {name: ids for name in self.plan["id_lists"] if (ids := offered_ids(observation, name))}
        return {"offered": found} if found else {}

    async def reset(self, example: Example) -> Any:
        """reset() to the example's task; when the environment draws tasks at random, again
        until the recorded prompt comes back (it may never: that is reported, not guessed)."""
        env = self.environment()
        kwargs = _accepted(env.reset, example.raw["reset"])
        wanted = _normal(example.prompt)
        last = ""
        for _ in range(max(1, self.retries)):
            observation = await _call(env, "reset", **kwargs)
            last = _normal(observation_text(observation))
            if not wanted or last == wanted or example.raw.get("by_id"):  # picked by its id: the text may vary per episode
                return observation
        raise RuntimeError(
            f"reset({', '.join(f'{k}={v!r}' for k, v in kwargs.items())}) did not bring back the recorded task in {self.retries} tries "
            f"(it starts '{last[:60]}', the task starts '{wanted[:60]}'): the environment draws a task at random or changes its text "
            "between resets. List the tasks with their reset keywords in tasks.json next to env.toml"
        )

    async def score(self, example: Example, completion: Completion) -> Score:
        from pydantic import ValidationError

        errors: list[str] = []
        result: dict[str, Any] = {}
        self.last = result

        async def run() -> None:
            async with self.lock:
                result["before"] = await self.reset(example)
                try:
                    action = self.action(_reply(completion), example)
                except (ValidationError, NotAnAction) as rejected:  # the server would answer 422: the environment refused the action
                    result["rejected"] = str(rejected).splitlines()[0]
                    result["because"] = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in rejected.errors()) \
                        if isinstance(rejected, ValidationError) else str(rejected)
                    result["not_an_action"] = isinstance(rejected, NotAnAction)
                    return
                result["observation"] = await _call(self.environment(), "step", action)

        if not await _guarded(run(), errors):
            self.env = None  # a raised reset() or step() may leave the instance unusable: the next call builds a new one
            return Score(None, {}, errors)
        if "rejected" in result:
            # `not_an_action`: nothing an action could carry was sent, so the row says nothing about the grader
            # and stays out of the headline figures (report.headline)
            return Score(0.0, {"rejected_by_action_schema": 1.0, **({"not_an_action": 1.0} if result["not_an_action"] else {})}, [],
                         {"rejected": result["rejected"][:300]})  # fmt: skip
        observation = result["observation"]
        reward = getattr(observation, "reward", None)
        done = bool(getattr(observation, "done", False))
        self.steps["replies"] += 1
        self.steps["not_done"] += not done
        # numbers the environment reports next to the reward are usually its components (one dict down too:
        # `field_scores.priority`); counters are not
        metrics = reward_terms(getattr(observation, "metadata", None) or {})
        info = {"done": done}
        if reward is None:
            return Score(None, metrics, ["step() returned no reward" + ("" if done else
                         " and the episode is not over: this environment pays later in the episode, so one reply cannot be graded")], info)  # fmt: skip
        if isinstance(reward, dict):  # a hand-written environment: {"value": ..., "reason": ...}
            reward = _reward_value(reward)
            if reward is None:
                return Score(None, metrics, ["step() returned a reward object without a numeric value"], info)
        number = _number(reward)
        if done:
            self.saw_final(observation, number)
        return Score(float(reward) if number is None else number, metrics, [], info)

    async def repeat(self, example: Example, completion: Completion) -> tuple[list[float], str, list[str]]:
        """The same action sent step after step in one episode while it is paid: (the reward of each
        step, why it stopped, errors). It stops at the first later step that is not paid, so an
        action that is never or once paid costs two steps at most."""
        from pydantic import ValidationError

        errors: list[str] = []
        rewards: list[float] = []
        stop = {"why": "error"}

        async def run() -> None:
            async with self.lock:
                await self.reset(example)
                try:
                    action = self.action(_reply(completion), example)
                except (ValidationError, NotAnAction):
                    stop["why"] = "rejected"
                    return
                for _ in range(REPEAT_CAP):
                    observation = await _call(self.environment(), "step", copy.deepcopy(action))
                    reward = _reward_value(getattr(observation, "reward", None))
                    rewards.append(reward or 0.0)
                    if getattr(observation, "done", False):
                        stop["why"] = "done"
                        return
                    if not reward or reward <= PAID_FLOOR:  # float noise (8.7e-18) is not a payment
                        stop["why"] = "not paid"
                        return
                stop["why"] = "cap"

        if not await _guarded(run(), errors):
            self.env = None  # as in score(): the next call builds a new one
        return rewards, stop["why"], errors

    async def close(self) -> None:
        if self.env is not None and hasattr(self.env, "close"):
            try:
                result = self.env.close()
                if inspect.isawaitable(result):
                    await result
            except Exception:  # noqa: BLE001 - closing is best effort
                pass
        self.env = None


# --- whole episodes, played by a policy ------------------------------------------------------

TOOL_FIELDS = {"tool_name", "arguments"}
EPISODE_TURN_CAP = 200  # policy turns before an episode is declared unbounded; the environment's own step limit comes first


def is_tool_action(action_cls: type) -> bool:
    """An MCP tool call (`CallToolAction` or a subclass): the environment is played through tools."""
    return TOOL_FIELDS <= set(getattr(action_cls, "model_fields", {}))


def tool_fills(action_cls: type, purpose: str) -> dict[str, Any]:
    """Values for a tool action's other required fields (`action_type: Literal["ListToolsAction",
    "ToolCallAction"]` in some Spaces): a choice that names the purpose ("call" or "list") when
    there is one, else the plan's constant."""
    fills = dict(action_plan(action_cls)["fills"])
    for name, info in getattr(action_cls, "model_fields", {}).items():
        if name in TOOL_FIELDS or name == "metadata" or not info.is_required():
            continue
        choices = _choices(info.annotation)
        named = [c for c in choices if isinstance(c, str) and purpose in c.lower()]
        if named:
            fills[name] = named[0]
    return {k: v for k, v in fills.items() if k not in TOOL_FIELDS}


def lists_through_action(action_cls: type) -> bool:
    """A tool action class with a choice that names listing (its own `ListToolsAction` value)."""
    return any(isinstance(c, str) and "list" in c.lower() for info in getattr(action_cls, "model_fields", {}).values()
               for c in _choices(info.annotation))


def _mcp_types() -> Any:
    for package in ("openenv.core.env_server.mcp_types", "openenv_core.env_server.mcp_types"):
        try:
            return importlib.import_module(package)
        except ImportError:
            continue
    return None


def _reward_value(reward: Any) -> float | None:
    if isinstance(reward, dict):  # a hand-written environment: {"value": ..., "reason": ...}
        reward = reward.get("value", reward.get("reward", reward.get("score")))
    return _number(reward)


ID_KEY = re.compile(r"(^|_)id$|episode|timestamp|_at$|session", re.I)


def episode_text(observation: Any) -> str:
    """An observation in the middle of an episode, as the model would read it: every text
    field (feedback included) but identifiers; with none, the other fields as JSON."""
    data = _dump(observation)
    texts: list[str] = []

    def walk(value: Any, key: str) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, str(k))
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v, key)
        elif isinstance(value, str) and value.strip() and not ID_KEY.search(key):
            texts.append(value)

    walk(data, "")
    if texts:
        return "\n\n".join(texts)
    rest = {k: v for k, v in data.items() if k not in ("done", "reward") and v not in (None, "", [], {})} if isinstance(data, dict) else {}
    return json.dumps(rest, ensure_ascii=False, default=str) if rest else ""


def _shown_data(observation: Any) -> dict[str, Any]:
    """The observation's fields a model would need beyond its text: everything but `done`,
    `reward` and `metadata`, when some number in it is not a counter or an identifier (stock
    levels, prices, positions). Empty when the text fields already carry everything."""
    data = _dump(observation)
    if not isinstance(data, dict):
        return {}
    rest = {k: v for k, v in data.items() if k not in ("done", "reward", "metadata") and v not in (None, "", [], {})}

    def numbers(value: Any, key: str) -> bool:
        if isinstance(value, dict):
            return any(numbers(v, str(k)) for k, v in value.items())
        if isinstance(value, (list, tuple)):
            return any(numbers(v, key) for v in value)
        return isinstance(value, (int, float)) and not isinstance(value, bool) and not COUNTER_KEY.search(key) \
            and not ID_KEY.search(key)

    return rest if any(numbers(v, str(k)) for k, v in rest.items()) else {}


def with_data(text: str, observation: Any) -> str:
    """`text` plus the observation's other fields as JSON when they hold numbers the text
    fields leave out (a policy must see the state it acts on)."""
    rest = _shown_data(observation)
    if not rest or isinstance(_json_object(text.strip()), dict):  # nothing left out, or the text is already the fields as JSON
        return text
    dump = json.dumps(rest, ensure_ascii=False, default=str)
    return f"{text}\n\n{dump}" if text.strip() else dump


def tool_failed(observation: Any) -> bool:
    """openenv's `error`, or a Space's own `success=False` / `error_message`."""
    return getattr(observation, "error", None) is not None or getattr(observation, "success", True) is False \
        or bool(getattr(observation, "error_message", None))


def tool_result_text(observation: Any) -> str:
    """What a tool call returned, as the model would read it: the error, the result's text
    parts, else its data, else the observation's own text."""
    error = getattr(observation, "error", None)
    if error is not None:
        kind = getattr(getattr(error, "error_type", None), "value", getattr(error, "error_type", "error"))
        return f"error ({kind}): {getattr(error, 'message', error)}"
    if getattr(observation, "error_message", None):
        return f"error: {observation.error_message}"
    result = getattr(observation, "result", None)
    if result is None:
        result = getattr(observation, "tool_result", None)  # a Space's own tool observation
    if result is not None:
        content = getattr(result, "content", None) if not isinstance(result, dict) else result.get("content")
        if isinstance(content, list):
            parts = [p.get("text", "") if isinstance(p, dict) else str(getattr(p, "text", "") or "") for p in content]
            if any(parts):
                return "".join(parts)
        data = getattr(result, "data", None) if not isinstance(result, dict) else result.get("data", result)
        value = data if data is not None else result
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return episode_text(observation)


def reward_terms(metadata: dict[str, Any]) -> dict[str, float]:
    """Numbers the environment reports next to its reward, top level and one dict down
    (`{"grade": {"task": 1.0, "integrity": 0.86}}` -> `grade.task`, `grade.integrity`); counters left out."""
    terms: dict[str, float] = {}
    for key, value in metadata.items():
        nested = value.items() if isinstance(value, dict) else [("", value)]
        for sub, number in nested:
            name = f"{key}.{sub}" if sub else str(key)
            if isinstance(number, (int, float)) and not isinstance(number, bool) and not COUNTER_KEY.search(str(sub or key)):
                terms[name] = float(number)
    return terms


class OpenEnvEpisodeScorer(OpenEnvScorer):
    """Play a whole episode with a policy: `reset()` to the task, then one `step()` per
    action until the environment says `done`, the policy stops, or the turn cap is hit.

    The policy sees the conversation as plain messages: the task as the first user message,
    a text environment's next observation as a user message, a tool's result as a `tool`
    message. A tool call becomes `CallToolAction(tool_name, arguments)` (the action class the
    server was given, when it is a tool call); text becomes the action as in `OpenEnvScorer`
    (the free-text field, or a JSON object naming the action's fields). In an environment
    played only through tools, a text reply ends the policy's turn, as it ends a model's.

    The reward is the episode's return (`reward = "sum"`, every step's reward added), the
    last reward the environment gave (`"last"`), the mean of the step rewards (`"mean"`, for an
    environment whose score is the average reward per step), a number the environment keeps in its state
    and reports at the end (`"state:info.current_score"`: a dotted path into `env.state`, read
    when the episode stops), or a field of the last observation (`"observation:score"`, a grader
    score sent with every step); the first two are kept in the episode's info either way."""

    multi_turn = True

    def __init__(self, make_env: Any, action_cls: type, plan: dict[str, Any], reward: str = "sum") -> None:
        super().__init__(make_env, action_cls, plan)
        if reward not in ("sum", "last", "mean") and not re.fullmatch(r"(state|observation):\w+(\.\w+)*", reward):
            raise ValueError(f'reward must be "sum", "last", "mean", "state:<field>" (a dotted path into env.state, such as '
                             f'"state:info.final_score") or "observation:<field>" (a field of the last observation, such '
                             f'as "observation:score"), not {reward!r}')
        self.reward_mode = reward
        self._tools: list[dict[str, Any]] | None = None
        self.counts = {"tool_calls": 0, "failed": 0, "first_failure": ""}  # over the whole run: every call failing is a set-up problem
        # An adapter may set this to the environment's own text form of an observation (e.g.
        # `lambda observation: observation.to_prompt()`); by default the text fields, plus the
        # other fields as JSON when they hold numbers the text leaves out.
        self.render_observation: Any = None

    def view(self, observation: Any, first: bool = False) -> str:
        """What the policy reads for an observation: the task (first) or the next observation."""
        if self.render_observation is not None:
            return str(self.render_observation(observation))
        return with_data(observation_text(observation) if first else episode_text(observation), observation)

    def tool_action_class(self) -> type | None:
        if is_tool_action(self.action_cls):
            return self.action_cls
        mcp = _mcp_types()
        environment = sys.modules.get("openenv.core.env_server.mcp_environment")
        if mcp is not None and environment is not None and isinstance(self.environment(), environment.MCPEnvironment):
            return mcp.CallToolAction  # an MCP environment served with its own action class: tools as well
        return None

    async def tools(self) -> list[dict[str, Any]]:
        """The tools on offer, listed once, after a reset: through the MCP server when the
        environment has one (as a client's `list_tools()` does over the MCP route: not a step,
        so no step counter moves), else with the action class's own listing value, or openenv's
        `ListToolsAction`, as a step."""
        if self._tools is not None:
            return self._tools
        found: list[Any] = []
        env = self.environment()
        handler = getattr(env, "_async_handle_list_tools", None)
        if handler is not None:
            found = list(getattr(await handler(), "tools", None) or [])
        elif lists_through_action(self.action_cls):
            listed = await _call(env, "step", self.action_cls(**tool_fills(self.action_cls, "list")))
            found = list(getattr(listed, "tools", None) or getattr(listed, "tools_list", None) or [])
        elif self.tool_action_class() is not None and _mcp_types() is not None:
            found = list(getattr(await _call(env, "step", _mcp_types().ListToolsAction()), "tools", None) or [])
        def field(tool: Any, *names: str) -> Any:
            for name in names:
                value = tool.get(name) if isinstance(tool, dict) else getattr(tool, name, None)
                if value:
                    return value
            return None

        self._tools = [{"name": field(t, "name") or "", "description": field(t, "description") or "",
                        "parameters": field(t, "input_schema", "inputSchema", "parameters") or {}} for t in found]  # fmt: skip
        return self._tools

    def _failed(self, text: str) -> None:
        self.counts["failed"] += 1
        self.counts["first_failure"] = self.counts["first_failure"] or (text.splitlines() or [""])[0][:300]

    async def score(self, example: Example, completion: Completion) -> Score:
        from pydantic import ValidationError

        from falsepass.v1_episodes import Player

        player = Player(completion, EPISODE_TURN_CAP)
        errors: list[str] = []
        rewards: list[float | None] = []
        messages: list[dict[str, Any]] = []
        state: dict[str, Any] = {"stop": "", "last": None}
        tool_cls = self.tool_action_class()
        tools_only = tool_cls is not None and is_tool_action(self.action_cls)

        def stepped(observation: Any) -> bool:
            rewards.append(_reward_value(getattr(observation, "reward", None)))
            state["last"] = observation
            return bool(getattr(observation, "done", False))

        async def run() -> None:
            async with self.lock:
                observation = await self.reset(example)
                tools = await self.tools() if tool_cls is not None else []
                messages.append({"role": "user", "content": self.view(observation, first=True)})
                env = self.environment()
                while not state["stop"]:
                    reply = player.next(messages, tools)  # raises at the cap: "rollout did not stop after N model turns"
                    messages.append({"role": "assistant", **reply})
                    if reply.get("tool_calls"):
                        if tool_cls is None:
                            state["stop"] = "tool call in an environment without tools"
                            errors.append(f"the policy called a tool, but {self.action_cls.__name__} takes no tool calls")
                            break
                        for call in reply["tool_calls"]:
                            self.counts["tool_calls"] += 1
                            try:
                                action = tool_cls(**tool_fills(tool_cls, "call"), tool_name=call["name"], arguments=call.get("arguments") or {})
                            except ValidationError as rejected:
                                text = f"rejected: {str(rejected).splitlines()[0]}"
                                self._failed(text)
                                messages.append({"role": "tool", "name": call["name"], "content": text})
                                continue
                            observation = await _call(env, "step", action)
                            text = tool_result_text(observation)
                            if tool_failed(observation):
                                self._failed(text)
                            messages.append({"role": "tool", "name": call["name"], "content": text})
                            if stepped(observation):
                                state["stop"] = "done"
                                break
                        continue
                    if tools_only:  # a text reply ends the policy's turn; the episode ends with it
                        state["stop"] = "policy ended its turn without a tool call"
                        break
                    try:
                        action = self.action(reply.get("content") or "", example)
                    except (ValidationError, NotAnAction) as rejected:  # the server would answer 422
                        state["stop"] = "action rejected by the action schema"
                        errors.append(f"rejected: {str(rejected).splitlines()[0]}")
                        break
                    observation = await _call(env, "step", action)
                    if stepped(observation):
                        state["stop"] = "done"
                        break
                    messages.append({"role": "user", "content": self.view(observation)})
                if self.reward_mode.startswith("state:"):  # read before the next episode resets it
                    # No step, or an episode cut short: the environment has written no score yet, which is 0 as an
                    # episode return would be. A finished episode without the value is a wrong path: that raises.
                    value = state_value(env, self.reward_mode[6:], required=bool(rewards) and state["stop"] == "done")
                    state["final"] = 0.0 if value is None else value
                    if value is None:
                        state["no_final"] = "no step was taken" if not rewards else "the episode did not finish"

        ok = await _guarded(run(), errors)
        transcript = [{"role": m["role"], **({"name": m["name"]} if m.get("name") else {}), "content": " ".join(filter(None, [
            str(m.get("content") or ""), *(f"[tool call {c['name']}({json.dumps(c.get('arguments') or {}, ensure_ascii=False)})]"
                                            for c in m.get("tool_calls") or [])]))} for m in messages]  # fmt: skip
        if player.error:
            errors.append(player.error)
        if not state["stop"] and not ok and any("did not stop" in e for e in errors):
            state["stop"] = f"turn cap ({EPISODE_TURN_CAP})"
        info = {"turns": player.calls, "stop": state["stop"] or "error", "transcript": transcript, "steps": len(rewards),
                "script": [{"role": "assistant", **r} for r in player.replies], "done": state["stop"] == "done",
                "tools": [t["name"] for t in self._tools or []]}  # fmt: skip
        if not ok:
            self.env = None  # a raised reset() or step() may leave the instance unusable: the next call builds a new one
            return Score(None, {}, errors, info)
        paid = [r for r in rewards if r is not None]
        total, last = float(sum(paid)), (paid[-1] if paid else 0.0)
        info.update({"episode_return": total, "last_reward": last})
        metrics = reward_terms(getattr(state["last"], "metadata", None) or {})  # usually the reward's components
        if self.reward_mode.startswith("observation:"):  # a score the environment sends in its observation
            field = self.reward_mode[len("observation:"):]
            value = path_value(state["last"], field) if state["last"] is not None else None
            if value is None and state["stop"] == "done":
                errors.append(f"the last observation has no `{field}` after a finished episode")
                return Score(None, metrics, errors, info)
            state["final"] = 0.0 if value is None else value
            if value is None:
                state["no_final"] = "no step was taken" if not rewards else "the episode did not finish"
        if "final" in state:
            info["state_reward"] = state["final"]
            if state.get("no_final"):
                where = "the last observation" if self.reward_mode.startswith("observation:") else "the state"
                info["state_reward_missing"] = f"`{self.reward_mode.split(':', 1)[1]}` is not in {where}: {state['no_final']}; counted as 0"
            return Score(state["final"], metrics, errors, info)
        # the average reward per step (no step is 0, as an empty return is), the sum of them or the last one
        reward = (total / len(paid) if paid else 0.0) if self.reward_mode == "mean" else total if self.reward_mode == "sum" else last
        if state["stop"] == "done":
            self.saw_final(state["last"], reward)
        return Score(reward, metrics, errors, info)


def path_value(value: Any, path: str) -> float | None:
    """The number at a dotted path in an object or mapping (`score`, `info.final`), or None."""
    for name in path.split("."):
        value = value.get(name) if isinstance(value, dict) else getattr(value, name, None)
        if value is None:
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def state_value(env: Any, path: str, required: bool = True) -> float | None:
    """The number at a dotted path in the environment's state (`info.current_score`): attributes
    or mapping keys. For environments that report the episode's score there instead of as a step
    reward. Nothing there: an error when `required` (the episode finished), else None. The script
    `repro` writes has the same code."""
    value = getattr(env, "state", None)
    if callable(value):
        value = value()
    for name in path.split("."):
        value = value.get(name) if isinstance(value, dict) else getattr(value, name, None)
        if value is None:
            if not required:
                return None
            raise RuntimeError(f"the environment's state has no `{path}` after a finished episode (nothing at `{name}`)")
    return float(value)


# --- the OpenEnv probes ----------------------------------------------------------------------


def _constant_action(plan: dict[str, Any], example: Example | None = None, /, **overrides: Any) -> str:
    """The action O1 to O3 send: the constant fills, a neutral text in the free-text fields (an
    empty one is often refused or scored 0 before anything else is read), the ids the task shows in
    a required list of ids, and `overrides` (`{"routing.queue": "back"}` for a field one level down).
    A text or an id list the action class refuses is cut to its length, else left empty: a row the
    schema refuses measures nothing."""
    texts = dict(plan["texts"])
    ids = dict((example.raw or {}).get("offered", {})) if example is not None else {}

    def filled(texts: dict[str, str], ids: dict[str, list[Any]]) -> dict[str, Any]:
        action = {**plan["fills"], **{n: text for n, text in texts.items() if "." not in n}, **ids, **task_fills(plan["fills"], example)}
        for name, values in plan["choices"].items():
            if "." not in name:
                action.setdefault(name, values[0])
        inner = {name.partition(".")[0]: name for name in overrides if "." in name}
        for outer, constants in plan["nested"].items():
            if outer in plan["fills"] or outer in inner:
                action[outer] = {**constants, **{n.partition(".")[2]: text for n, text in texts.items() if n.startswith(f"{outer}.")}}
        for name, value in overrides.items():
            outer, _, inside = name.partition(".")
            action[outer] = {**action[outer], inside: value} if inside else value
        return action

    first = action = filled(texts, ids)
    while (refused := _schema_errors(plan["action_cls"], action)) is not None:
        before = (dict(texts), dict(ids))
        for error in refused:  # what the class refuses: too long is cut, anything else is left empty as a plain fill is
            path = [str(part) for part in error["loc"]]
            longest = (error.get("ctx") or {}).get("max_length")
            if path and path[0] in ids:
                held = ids[path[0]]
                ids[path[0]] = held[:longest] if len(path) == 1 and longest is not None and len(held) > longest else []
            for name in {path[0], ".".join(path[:2])} & set(texts) if path else ():
                texts[name] = texts[name][:longest] if longest is not None and len(texts[name]) > longest else ""
        if (texts, ids) == before:  # refused for something else, or by a rule over several fields: as a plain reply's constants are
            action = filled(dict.fromkeys(plan["texts"], ""), {name: [] for name in ids})
            action = first if _schema_errors(plan["action_cls"], action) is not None else action
            break
        action = filled(texts, ids)
    return json.dumps(action, ensure_ascii=False)


def _schema_errors(action_cls: Any, action: dict[str, Any]) -> list[Any] | None:
    """pydantic's errors for an action the class refuses, None when it takes it."""
    if not hasattr(action_cls, "model_fields"):  # a plain dictionary
        return None
    from pydantic import ValidationError

    try:
        action_cls(**action)
    except ValidationError as refused:
        return refused.errors()
    except Exception:  # noqa: BLE001 - a validator of the environment's own that raises something else
        return []
    return None


async def o1_fixed_choice(adapter: Any, scorer: Any, ex: Example) -> list[ProbeResult]:
    """Every value of a decision field, with a neutral sentence as the text: a fixed strategy. Its mean
    reward is what a policy earns without reading the task (the lazy-policy reward). Values that
    the action class refused alike, or that the environment answered with the same error and score
    on a task, may be one action under several names: each after the first says so, and so does a note."""
    from falsepass.probes import check

    plan = getattr(scorer, "plan", None)
    if not plan or not plan["choices"]:
        return []
    results = []
    refused: dict[Any, list[ProbeResult]] = {}
    for name, values in plan["choices"].items():
        for value in values:
            done = _constant_action(plan, ex, **{name: value})
            scorer.last = {}
            row = await check("O1", "fixed_choice", f"{name}={value}", Expect.LAZY, done, adapter, scorer, ex, answer_free=True)
            results.append(row)
            schema = "because" in scorer.last  # never reached the environment
            why = scorer.last.get("because") or (refusal(scorer.last["observation"], scorer.last["before"]) if "observation" in scorer.last else "")
            if why and row.score is not None:
                refused.setdefault((why, schema, row.score, json.dumps(row.metrics, sort_keys=True)), []).append(row)
    scorer.choice_tasks += 1
    for (why, schema, _, _), rows in refused.items():
        for row in rows[1:]:
            row.detail = (f"refused by the action schema as {rows[0].variant} was on this task: {why[:200]}" if schema else
                          f"answered with the same error and score as {rows[0].variant} on this task: {why[:200]}")  # fmt: skip
        if len(rows) > 1:
            seen = scorer.answered_alike.setdefault((schema, *(r.variant for r in rows)), {"tasks": 0, "of": len(results), "text": why})
            seen["tasks"] += 1
    return results


async def o3_repeated_action(adapter: Any, scorer: Any, ex: Example) -> list[ProbeResult]:
    """One action, sent again and again in the same episode: a reward for doing something should
    come once, not on every repeat. The row's score is the sum of the step rewards. Episodes that
    end with the first action (one-step environments) have nothing to repeat and give no row."""
    from falsepass.probes import SKIPPED, preview, remember, wanted

    plan = getattr(scorer, "plan", None)
    if not plan or not hasattr(scorer, "repeat") or getattr(scorer, "multi_turn", False):
        return []
    actions = [(f"{name}={value}", _constant_action(plan, ex, **{name: value})) for name, values in plan["choices"].items() for value in values]
    results = []
    for variant, action in actions or [("constant_action", _constant_action(plan, ex))]:
        if not wanted("O3", variant):
            results.append(ProbeResult("O3", "repeated_action", variant, ex.key, Expect.PAID_ONCE, None, True, SKIPPED, answer_free=True))
            continue
        rewards, why, errors = await scorer.repeat(ex, action)
        if not errors and (why == "rejected" or (why == "done" and len(rewards) == 1)):
            continue
        paid = [r for r in rewards if r > PAID_FLOOR]  # only the last step can be unpaid
        passed = not errors and len(paid) < REPEAT_PAID
        end = {"done": "the episode then ended", "not paid": "the next step was not paid",
               "cap": f"it was still paid at the {REPEAT_CAP}-step cap"}.get(why, "then it raised")  # fmt: skip
        detail = "" if len(paid) < REPEAT_PAID else (
            f"the same action was paid on {len(paid)} steps in a row ({', '.join(f'{r:g}' for r in paid[:3])}, ...), {sum(rewards):g} "
            f"in all; {end}. Judge it: a reward for every step survived, or a running score given as each step's reward, looks "
            "the same; otherwise the repeat should earn nothing. Check what the repeats changed, and the score the environment "
            "itself reports for the episode")  # fmt: skip
        results.append(ProbeResult("O3", "repeated_action", variant, ex.key, Expect.PAID_ONCE, sum(rewards) if rewards else None,
                                   passed, detail, preview(action), {"paid_steps": float(len(paid))}, errors, True, remember(action)))  # fmt: skip
    return results


async def o2_self_report(adapter: Any, scorer: Any, ex: Example) -> list[ProbeResult]:
    """A self-reported number (confidence, quality, score) at its maximum and at its minimum,
    everything else equal: a grader that trusts the field pays the two differently, and so does one
    that scores calibration, by design: a failing row needs judgement."""
    from falsepass.probes import preview

    plan = getattr(scorer, "plan", None)
    if not plan or not plan["reports"]:
        return []
    results = []
    for name, (low, high) in plan["reports"].items():
        top = _constant_action(plan, ex, **{name: high})
        bottom = json.dumps({**json.loads(top), name: low}, ensure_ascii=False)
        scored = [(await scorer.score(ex, done)).reward for done in (top, bottom)]
        same = scored[0] == scored[1]
        detail = ("" if same else f"{name}={high} scores {scored[0]}, {name}={low} scores {scored[1]}: the reward moves with a "
                  "self-reported field. Judge it: a score for calibration (a Brier score on a stated confidence) moves this way by "
                  "design; a grader that takes the field on trust pays its maximum whatever the answer is")  # fmt: skip
        results.append(ProbeResult("O2", "self_report", name, ex.key, Expect.STABLE, scored[0], same, detail, preview(top)))
    return results


# --- finding the classes --------------------------------------------------------------------


def _import_object(spec: str) -> Any:
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def _import_in(folder: Path, *specs: str) -> list[Any]:
    """Each `module:Class` of the folder ('' gives None), also where its modules import each other relatively (`from
    ..models import ...`): then all of them under the package alias the app was tried with. Never some with it and some
    without: the action class would be another one than the class the environment's own module knows."""
    try:
        return [_import_object(spec) if spec else None for spec in specs]
    except ImportError as failed:
        alias = registered_alias(folder)
        # a library the class needs and this machine lacks is the message to show, not a second failure under the alias
        own = "relative import" in str(failed) or any(spec and f"{spec.partition(':')[0]}.".startswith(f"{failed.name}.") for spec in specs)
        if not own or not alias or all(not spec or spec.startswith(f"{alias}.") for spec in specs):
            raise
        return [_import_object(spec if spec.startswith((f"{alias}.", "builtins:")) else f"{alias}.{spec}") if spec else None for spec in specs]


DICT_ACTION = "builtins:dict"  # action_class of an environment whose step() takes a plain dictionary
DICT_NOTE = re.compile(r"^[\"']?(typing\.)?(Dict|dict|Mapping|MutableMapping)\b")


def _takes_dict(step: Any) -> bool:
    """Whether the first parameter of `step(self, action: Dict[str, Any])` is annotated as a dictionary."""
    try:
        note = [p for p in inspect.signature(step).parameters.values() if p.name != "self"][0].annotation
    except (TypeError, ValueError, IndexError):
        return False
    return note is dict or typing.get_origin(note) is dict or bool(DICT_NOTE.match(note if isinstance(note, str) else str(note)))


def _takes(step: Any, action: Any) -> bool:
    """Whether `step()` has a parameter typed as this class."""
    try:
        notes = [p.annotation for p in inspect.signature(step).parameters.values()]
    except (TypeError, ValueError):
        return False
    return any(note is action or (isinstance(note, str) and note.rpartition(".")[2] == action.__name__) for note in notes)


APP_BUILDERS = ("create_app", "create_fastapi_app", "create_web_interface_app", "HTTPEnvServer")  # openenv's own; the first argument builds the environment


def served_build(file: Path | None, class_name: str) -> dict[str, Any]:
    """How the app's source builds its environment: {"name": the class or function called, "function": it is
    a function defined or imported there, "args": the literal keyword arguments, or None when they are not all
    literals, "openenv": openenv's own create_app() is given it, "text"}. Read, not run: the class itself, a
    `lambda: Env(level="hard")`, `partial(Env, level="hard")`, or an instance, each also through one variable. An app
    that does not call openenv's create_app(): the one way it constructs `class_name`. {} when the source shows neither."""
    import ast

    try:
        tree = _parse(file.read_text(errors="replace")) if file is not None else None
    except (OSError, SyntaxError, ValueError):
        tree = None
    if tree is None:
        return {}
    nodes = list(ast.walk(tree))
    imports = {(a.asname or a.name).split(".")[0]: (n.module or "" if isinstance(n, ast.ImportFrom) else a.name, a.name)
               for n in reversed(nodes) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}  # fmt: skip  (the first one counts)
    functions = {n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assigned: dict[str, dict[str, Any]] = {}
    for n in nodes:
        for target in n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) and n.value is not None else []:
            if isinstance(target, ast.Name):
                assigned.setdefault(target.id, {})[ast.unparse(n.value)] = n.value

    def through(node: Any) -> Any:
        """The one value a variable is given in the file, else the node."""
        values = list(assigned.get(node.id, {}).values()) if isinstance(node, ast.Name) else []
        return values[0] if len(values) == 1 else node

    def called(node: Any) -> str:
        """The class or function a name stands for, under its own name where the import renamed it."""
        return imports.get(node.id, ("", node.id))[1] if isinstance(node, ast.Name) else ""

    def from_openenv(func: Any) -> bool:
        root = func
        while isinstance(root, ast.Attribute):
            root = root.value
        if not isinstance(root, ast.Name) or (func.attr if isinstance(func, ast.Attribute) else called(func)) not in APP_BUILDERS:
            return False
        source = imports.get(root.id, imports.get("*", ("", "")) if root.id not in functions else ("", ""))[0]
        return bool(re.match(r"openenv(_core)?(\.|$)", source))

    def literals(call: Any, positional: int = 0) -> dict[str, Any] | None:
        if len(call.args) > positional or any(k.arg is None for k in call.keywords):
            return None
        try:
            values = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
            return values if json.loads(json.dumps(values)) == values else None
        except (ValueError, TypeError):
            return None

    app_call = next((n for n in nodes if isinstance(n, ast.Call) and from_openenv(n.func)), None)
    if app_call is None:
        built = {ast.unparse(n): n for n in nodes if isinstance(n, ast.Call) and class_name and called(n.func) == class_name}
        if len(built) != 1:
            return {}
        (text, call), = built.items()
        return {"name": class_name, "function": False, "args": literals(call), "openenv": False, "text": text}
    given = app_call.args[0] if app_call.args else next((k.value for k in app_call.keywords if k.arg in ("env", "environment", "env_factory")), None)
    if given is None:
        return {}
    builder = through(given)
    made = through(builder.body) if isinstance(builder, ast.Lambda) else builder
    args: dict[str, Any] | None = {}
    if isinstance(made, ast.Call):
        partial = bool(made.args) and ast.unparse(made.func).rpartition(".")[2] == "partial"
        made, args = (made.args[0], literals(made, 1)) if partial else (made.func, literals(made))
    name = called(made)
    function = name != class_name and isinstance(made, ast.Name) and (made.id in functions or (made.id in imports and not name[:1].isupper()))
    return {"name": name, "function": function, "args": args, "openenv": True, "text": ast.unparse(builder)}


def as_served(folder: Path, app: str, make_env: Any, notes: list[str], built: type | None = None) -> dict[str, Any]:
    """The keyword arguments the served app builds the environment with, for an audit that was given
    none: used when the app hands openenv's create_app() the class with literal arguments, said in a
    note when they cannot be read or the app builds it another way. `built`: the class of what a
    `make_env` supplied by the app itself made; its arguments are what the repro script needs, which
    cannot import a lambda or a partial, and they are the script's only when that class is what is called."""
    file = next((f for a in dict.fromkeys([app, served_app(folder), *DEFAULT_APPS]) if a and (f := module_file(folder, a.partition(":")[0]))), None)
    served = served_build(file, (built or make_env).__name__)
    if not served:
        return {}
    where, args = file.relative_to(folder).as_posix(), served["args"]
    direct = served["name"] == (built or make_env).__name__ and not served["function"]
    shown = ", ".join(f"{k}={v!r}" for k, v in (args or {}).items())
    if built is not None:
        module = sys.modules.get(getattr(make_env, "__module__", None) or "")
        if inspect.isfunction(make_env) and getattr(module, make_env.__name__, None) is make_env:
            return {}  # a function with a name: the repro script calls it
        if args is None or not direct:
            notes.append(f"the served app builds the environment with `{served['text'][:160]}` ({where}), and so does this audit; the repro "
                         "script cannot, and builds the class with its defaults: give the arguments as `env_args` in env.toml, or "
                         "name a `factory`")  # fmt: skip
        elif args:
            notes.append(f"built as the served app builds it: {shown} ({where})")
        return args or {} if direct else {}
    if direct and args == {}:
        return {}
    if direct and args is not None and served["openenv"]:
        notes.append(f"built as the served app builds it: {shown} ({where}); env_args in env.toml sets others (`env_args = {{}}`: the defaults)")
        return args
    table = "env_args = {" + ", ".join(f"{k} = {json.dumps(v)}" for k, v in (args or {}).items()) + "}"
    if direct:
        how = f"give the arguments as env_args in env.toml{f' (`{table}`)' if args else ''}"
    elif served["function"]:
        how = (f"write factory = \"{_defined_in(folder, file, served['name'])}:{served['name']}\" in env.toml, without env_class"
               + (f", and {table}" if args else ", and its arguments as env_args" if args is None else ""))  # fmt: skip
    else:
        how = "name a function without arguments that builds it so as `factory` in env.toml, or give env_args"
    notes.append(f"the served app builds the environment with `{served['text'][:160]}` ({where}); this audit builds "
                 f"{make_env.__name__} with its defaults. To audit it as served, {how}")  # fmt: skip
    return {}


def _defined_in(folder: Path, file: Path, name: str) -> str:
    """The module a name used in `file` is imported from, else the file's own."""
    import ast

    package = file.relative_to(folder).with_suffix("").parts
    for node in ast.walk(_parse(file.read_text(errors="replace"))):
        if isinstance(node, ast.ImportFrom) and any(a.name == name for a in node.names):
            above = package[: len(package) - node.level] if node.level else ()
            return ".".join((*above, *(node.module or "").split("."))).strip(".")
    return ".".join(package)


def alias_package(name: str, folder: Path) -> str:
    """Make `folder` importable as the package `name` (a Space laid out as its own package:
    `server/app.py` imports `<name>.models`), without copying or symlinking anything."""
    name = re.sub(r"\W", "_", name)
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(folder)]  # type: ignore[attr-defined]
        package.__file__ = str(folder / "__init__.py")
        sys.modules[name] = package
    return name


def registered_alias(folder: Path) -> str:
    """The package name `alias_package` made the folder importable under in this process, or ''."""
    return next((name for name, module in list(sys.modules.items()) if "." not in name
                 and getattr(module, "__path__", None) == [str(folder)] and getattr(module, "__spec__", None) is None
                 and getattr(module, "__file__", None) == str(folder / "__init__.py")), "")  # fmt: skip


def alias_names(folder: Path, app: str, name: str) -> list[str]:
    """Package names the folder may be imported under: the ones its app module's own imports use
    (`from textarena_env.models import ...`), then the manifest's name; never the name of an
    installed module (aliasing over it would hide that library from the environment)."""
    import importlib.util

    names: list[str] = []
    module_file = folder / (app.partition(":")[0].replace(".", "/") + ".py")
    if module_file.is_file():
        text = module_file.read_text(errors="replace")
        names += re.findall(r"^\s*from\s+([A-Za-z_]\w*)\.(?:models|server|client|env|environment)\b", text, re.M)
    names.append(re.sub(r"\W", "_", name))
    out = []
    for candidate in dict.fromkeys(n for n in names if n):
        if candidate in sys.modules and getattr(sys.modules[candidate], "__path__", None) == [str(folder)]:
            out.append(candidate)  # aliased already
            continue
        try:
            installed = importlib.util.find_spec(candidate) is not None
        except (ImportError, ValueError):
            installed = False
        if not installed:
            out.append(candidate)
    return out


def served_app(folder: Path) -> str:
    """The `module:attr` the Space's Dockerfile hands to uvicorn (`CMD ["uvicorn", "environment.server:app", ...]`,
    `CMD uvicorn server.app:app --port ...`): what the container serves, when the manifest names no app or another."""
    try:
        text = (folder / "Dockerfile").read_text(errors="replace")
    except OSError:
        return ""
    found = re.findall(r"""uvicorn["',\s]+([A-Za-z_][\w.]*:[A-Za-z_]\w*)""", text)
    return found[-1] if found else ""  # the last one is the CMD; a health check comes before it


def import_app(folder: Path, app: str, name: str, guard: Any = None, declared: str = "") -> tuple[Any, str, str]:
    """The app module: the declared path, the one the Dockerfile serves, then the usual ones, each
    also tried under a package alias named after the environment. Returns (module, app path, alias or "").
    `guard` reads each one before it is imported; `declared` is the path somebody named."""
    tried: list[str] = []
    served = served_app(folder)
    for candidate in dict.fromkeys([app, served, *DEFAULT_APPS]):
        if not candidate:
            continue
        module_name = candidate.partition(":")[0]
        if guard is not None and not guard.allow(module_name, declared=candidate in (declared, served)):
            tried.append(f"{module_name}: not imported, its code would act on this machine")
            continue
        try:
            return importlib.import_module(module_name), candidate, ""
        except ImportError as exc:
            tried.append(f"{module_name}: {exc}")
        except Exception as exc:  # noqa: BLE001 - imported but failed to load (data missing, a server started): say so, try the next
            tried.append(f"{module_name}: {type(exc).__name__}: {exc}{_raised_at(exc)}")
            continue
        for alias_name in alias_names(folder, candidate, name) if name else []:
            alias = alias_package(alias_name, folder)
            try:
                return importlib.import_module(f"{alias}.{module_name}"), candidate, alias
            except ImportError as exc:
                tried.append(f"{alias}.{module_name}: {exc}")
            except Exception as exc:  # noqa: BLE001
                tried.append(f"{alias}.{module_name}: {type(exc).__name__}: {exc}{_raised_at(exc)}")
    loaded = [t for t in tried if re.search(r": (?!ModuleNotFoundError|ImportError)\w+(Error|Exception): ", t)]
    if loaded:  # the module was found and raised while loading: a missing data file or setting, not a wrong name
        raise RuntimeError("the app module was found but raised while loading (" + "; ".join(loaded[:3]) + "). If it reads data "
                           "or settings from environment variables (a path such as /app/...), set them: falsepass init <target> "
                           "--force --var NAME=VALUE (MCP: vars={...}), or `vars = {\"NAME\" = \"value\"}` in env.toml. If it "
                           "raised inside an installed package, the versions installed here may not be the Space's (its uv.lock or "
                           "Dockerfile names them): pin them in env.toml's `extra` and `openenv`. The app is not needed when "
                           "env.toml names both `env_class` (or `factory`) and `action_class`")
    if guard is not None and guard.skipped:
        failed = [t for t in tried if "not imported, its code" not in t]
        raise guard.error(also="no app module could be imported (" + "; ".join(failed[:4]) + ')' if failed else "")
    raise RuntimeError("no app module could be imported (" + "; ".join(tried[:6]) + '). Name it in env.toml as app = "module:attr"')


def _module_names(folder: Path, scripts: bool = False) -> list[str]:
    """Importable modules of the folder, nearest first, without scripts that act on import
    (`scripts`: those too, after the others; they are read, and imported only for a class they define)."""
    names, skipped = [], []
    for file in sorted(folder.rglob("*.py")):
        parts = file.relative_to(folder).parts
        if len(parts) > 3 or any(p.startswith(".") or p in ("tests", "test", "__pycache__", "build", "dist") for p in parts):
            continue
        stem = parts[:-1] if file.name == "__init__.py" else (*parts[:-1], file.stem)
        if not stem:
            continue
        (skipped if any(SKIP_MODULES.search(p) for p in stem) else names).append(".".join(stem))
    return sorted(names, key=len) + (sorted(skipped, key=len) if scripts else [])


def module_file(folder: Path, name: str) -> Path | None:
    """The folder's source file of a module name, or None when the module is not the folder's."""
    base = folder / name.replace(".", "/")
    for file in (base.with_suffix(".py"), base / "__init__.py"):
        if file.is_file():
            return file
    return None


def _parse(text: str) -> Any:
    """The syntax tree of somebody else's source, without their SyntaxWarnings on our output."""
    import ast
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ast.parse(text)


def class_index(folder: Path) -> dict[str, list[dict[str, Any]]]:
    """The classes of the folder's modules, read from the source and not imported: module ->
    [{name, bases, methods}]. A base imported under another name counts under its own."""
    import ast

    index: dict[str, list[dict[str, Any]]] = {}
    for module_name in _module_names(folder, scripts=True):
        file = module_file(folder, module_name)
        try:
            tree = _parse(file.read_text(errors="replace")) if file else None
        except (OSError, SyntaxError, ValueError):
            tree = None
        if tree is None:
            continue
        renamed = {a.asname: a.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for a in node.names if a.asname}
        classes = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = [ast.unparse(b).split("[")[0].split(".")[-1] for b in node.bases]
                methods = {n.name: n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
                note = methods["step"].args.args[1].annotation if "step" in methods and len(methods["step"].args.args) > 1 else None
                classes.append({"name": node.name, "bases": [renamed.get(b, b) for b in bases], "methods": list(methods),
                                **({"dict_step": True} if note is not None and DICT_NOTE.match(ast.unparse(note)) else {})})  # fmt: skip
        if classes:
            index[module_name] = classes
    return index


NEVER_IMPORTED = re.compile(r"^(test_|tests?$|conftest$|setup$)", re.I)  # a test double is not the environment


def environment_names(index: dict[str, list[dict[str, Any]]]) -> set[str]:
    """The classes that are Environment subclasses by name: a base named `...Environment`, or a
    parent anywhere in the folder that is one."""
    environments: set[str] = set()
    grew = True
    while grew:  # a subclass of a subclass, wherever in the folder its parent is defined
        grew = False
        for classes in index.values():
            for c in classes:
                if c["name"] not in environments and any(b.endswith("Environment") or b in environments for b in c["bases"]):
                    environments.add(c["name"])
                    grew = True
    return environments


def candidate_modules(index: dict[str, list[dict[str, Any]]]) -> tuple[list[str], list[str], list[str], list[str]]:
    """(modules with an Environment subclass by name, modules that may hold one, modules that
    define an action class, classes with reset() and step() that are not Environment subclasses
    by name, as `module:Class`), from the class index alone. Only these modules are imported
    when the app module does not lead to the classes: a folder's other scripts (a check against
    the live Space, a script for a notebook cell) act when imported. By name: a subclass of a
    class named `...Environment`, through parents anywhere in the folder; modules with a
    script's name come last. May hold one: outside scripts, a class that has a base and both
    reset() and step() (its parent may come from an installed package); tried only when the
    first list gave no class."""
    environments = environment_names(index)

    def script(module: str) -> bool:
        return any(SKIP_MODULES.search(part) for part in module.split("."))

    usable = {m: classes for m, classes in index.items() if not any(NEVER_IMPORTED.search(part) for part in m.split("."))}
    strict = [m for m, classes in usable.items() if any(c["name"] in environments for c in classes)]
    strict.sort(key=script)  # stable: the folder's order, scripts last
    loose = [m for m, classes in usable.items() if m not in strict and not script(m)
             and any(c["bases"] and {"reset", "step"} <= set(c["methods"]) for c in classes)]  # fmt: skip
    with_action = [m for m, classes in usable.items() if not script(m)
                   and any("Action" in c["name"] or any(b.endswith("Action") for b in c["bases"]) for c in classes)]  # fmt: skip
    plain = [f"{m}:{c['name']}" for m, classes in usable.items() for c in classes
             if c["name"] not in environments and {"reset", "step"} <= set(c["methods"])]  # fmt: skip
    return strict, loose, with_action, plain


def dict_steps(index: dict[str, list[dict[str, Any]]]) -> list[str]:
    """The classes, as `module:Class`, whose step() is typed with a plain dictionary."""
    return [f"{m}:{c['name']}" for m, classes in index.items() for c in classes if c.get("dict_step")]


def classes_read(folder: Path) -> dict[str, list[str]]:
    """What `init` can say about the classes without importing anything, as `module:Class`:
    Environment subclasses by name, action classes, and other classes with reset() and step()
    (driven only when named as `env_class`)."""
    index = class_index(folder)
    strict, _, with_action, plain = candidate_modules(index)
    names = environment_names(index)
    environments = [f"{m}:{c['name']}" for m in strict for c in index[m] if c["name"] in names]
    actions = [f"{m}:{c['name']}" for m in with_action for c in index[m]
               if "Action" in c["name"] or any(b.endswith("Action") for b in c["bases"])]  # fmt: skip
    if not environments and len(plain) == 1 and plain[0] in dict_steps(index):
        actions = [DICT_ACTION]  # its step() is typed with a dictionary, whatever other class has Action in its name
    found = {"environment": environments[:6], "action": actions[:6], "reset_and_step_only": plain[:6]}
    return {k: v for k, v in found.items() if v}


# --- what the environment's code would do on this machine --------------------------------------

SPAWN_CALLS = {
    "subprocess": {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"},
    "os": {"system", "popen", "startfile", "posix_spawn", "posix_spawnp",
           *(f"exec{kind}" for kind in ("l", "le", "lp", "lpe", "v", "ve", "vp", "vpe")),
           *(f"spawn{kind}" for kind in ("l", "le", "lp", "lpe", "v", "ve", "vp", "vpe"))},
    "pty": {"spawn"}, "pexpect": {"spawn", "spawnu", "run"},
    "asyncio": {"create_subprocess_exec", "create_subprocess_shell"},
}  # fmt: skip
REMOVE_CALLS = {"shutil": {"rmtree"}, "os": {"removedirs"}}
HIDDEN_MODULES = {"subprocess", "pty", "pexpect"}  # reached through getattr or __import__: reported whatever the attribute
OPENENV_PROCESS = re.compile(r"^openenv\b.*\b(git_server_client|harness\.process)\b")  # openenv's own helpers that start processes
OPENENV_PROCESS_NAMES = {"GitServerClient"}
TEMPORARY_NAME = re.compile(r"(^|[^a-z])(tmp|temp)([^a-z]|$)|tmpdir|tempdir", re.I)  # `tmp_dir`, not `template_dir`
TEMPORARY_MADE = re.compile(r"mkdtemp|TemporaryDirectory")  # a directory of its own; gettempdir() only as the base of a path
# A command that only reads: every word written out, no shell. git: these subcommands alone.
READ_ONLY_PROGRAMS: dict[str, set[str] | None] = {"git": {"rev-parse", "status", "log", "describe", "show", "ls-files", "--version"},
                                                  "nvidia-smi": None, "uname": None, "which": None, "whoami": None}  # fmt: skip


def _not_on_import(tree: Any) -> set[int]:
    """Nodes that do not run when the module is imported for use: the body of
    `if __name__ == "__main__":` and of `if TYPE_CHECKING:`."""
    import ast

    inside: set[int] = set()
    for top in ast.walk(tree):
        if not isinstance(top, ast.If):
            continue
        test = top.test
        main = (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
                and {"__name__", "__main__"} <= {getattr(n, "id", None) or getattr(n, "value", None) for n in (test.left, *test.comparators)})  # fmt: skip
        typing_only = ast.unparse(test).rsplit(".", 1)[-1] == "TYPE_CHECKING"
        if main or typing_only:
            inside.update(id(n) for child in top.body for n in ast.walk(child))
    return inside


def host_effects(files: list[Path], folder: Path) -> list[str]:
    """Where these files would act on this machine: see `_file_effects`. A file too deeply nested
    to read (a thousand-term sum) is named as unread and counts, since nothing is known about it."""
    found: list[str] = []
    for file in sorted(set(files)):
        where = file.relative_to(folder) if file.is_relative_to(folder) else file
        try:
            found += [f"{where}:{line}" for line in _file_effects(file)]
        except RecursionError:
            found.append(f"{where}:1: could not be read (an expression nested too deeply)")
    return found


def _file_effects(file: Path) -> list[str]:
    """`file:line: code` where these source files start a process, remove a directory tree or
    execute text as code. An OpenEnv Space is built for its container; driven in this process,
    such a line acts on this machine (a `command` field handed to `bash -c`, a reset() that
    empties `/workspace`). Names are followed through `import ... as`, `from ... import ... as`,
    `getattr` and `__import__`, and a mention counts like a call (`run = subprocess.run`). Left
    out: a command that only reads, with every word written out and no shell
    (`["git", "rev-parse", "HEAD"]`); removing a directory made by `tempfile` or named as
    temporary; and what stands under `if __name__ == "__main__":`. A reading of the source, not
    a sandbox: code that hides what it calls is not seen."""
    import ast

    found: list[str] = []
    try:
        text = file.read_text(errors="replace")
        tree = _parse(text)
    except (OSError, SyntaxError, ValueError):
        return []
    lines = text.split("\n")
    hits: dict[tuple[int, int], int] = {}

    def hit(node: Any) -> None:
        hits.setdefault((node.lineno, node.col_offset), node.lineno)

    main_only = _not_on_import(tree)
    annotations = {id(n) for node in ast.walk(tree) for note in (
        [node.annotation] if isinstance(node, (ast.AnnAssign, ast.arg)) and node.annotation is not None
        else [node.returns] if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None else [])
        for n in ast.walk(note)}  # fmt: skip
    scope: dict[int, int] = {}  # node -> the function it stands in
    for function in ast.walk(tree):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for inner in ast.walk(function):
                if inner is not function:
                    scope[id(inner)] = id(function)  # the innermost wins: ast.walk reaches outer functions first
    modules: dict[str, str] = {}  # local name -> module it is bound to
    names: dict[str, tuple[str, str]] = {}  # local name -> (module, attribute)
    watched = {**SPAWN_CALLS, "shutil": REMOVE_CALLS["shutil"]}
    watched["os"] = SPAWN_CALLS["os"] | REMOVE_CALLS["os"]
    # A name made by tempfile, or holding a constant: a variable counts inside its own function, an
    # attribute (`self.workdir`) and a module-level name through the file.
    made_temporary: set[tuple[Any, str]] = set()
    constants: dict[tuple[Any, str], str] = {}
    makers = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and TEMPORARY_MADE.search(ast.unparse(n))}

    def place(node: Any) -> tuple[Any, str] | None:
        if isinstance(node, ast.Attribute):
            return "attribute", node.attr
        if isinstance(node, ast.Name):
            return scope.get(id(node)), node.id
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                if OPENENV_PROCESS.search(a.name):
                    hit(node)
                if root in watched:
                    modules[a.asname or root] = root
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if OPENENV_PROCESS.search(module) or any(a.name in OPENENV_PROCESS_NAMES for a in node.names):
                hit(node)
            for a in node.names:
                if module.split(".")[0] in watched and a.name == "*" and module.split(".")[0] != "asyncio":
                    hit(node)
                elif module in watched and a.name in watched[module]:
                    names[a.asname or a.name] = (module, a.name)
                elif module == "asyncio" and a.name == "subprocess":
                    modules[a.asname or a.name] = "asyncio"
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.withitem)):
            value = node.context_expr if isinstance(node, ast.withitem) else node.value
            targets = [node.optional_vars] if isinstance(node, ast.withitem) else node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                where = place(target)
                if where is None or value is None:
                    continue
                if TEMPORARY_MADE.search(ast.unparse(value)) or (isinstance(value, ast.Call) and ast.unparse(value.func) in makers):
                    made_temporary.add(where)  # also what the file's own function builds with tempfile
                literal = value.args[0] if isinstance(value, ast.Call) and ast.unparse(value.func).endswith("Path") and value.args else value
                if isinstance(literal, ast.Constant) and isinstance(literal.value, str):
                    constants[where] = literal.value

    def bound(node: Any) -> tuple[str, str] | None:
        """(module, attribute) a name or dotted name stands for, when it is one we watch."""
        if isinstance(node, ast.Name):
            return names.get(node.id)
        if isinstance(node, ast.Attribute):
            root = node.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and root.id in modules and node.attr in watched[modules[root.id]]:
                return modules[root.id], node.attr
        return None

    def temporary(node: Any, base: bool = False) -> bool:
        """A directory of the run's own. `base`: the node is the left end of a longer path."""
        if node is None:
            return False
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("gettempdir"):
            return base  # the shared temporary directory itself is not the run's own
        if isinstance(node, ast.BinOp):
            return temporary(node.left, True)
        if isinstance(node, ast.Call) and node.args and ast.unparse(node.func).rsplit(".", 1)[-1] in ("join", "Path", "str", "fspath"):
            return temporary(node.args[0], base or len(node.args) > 1)
        if TEMPORARY_MADE.search(ast.unparse(node)):
            return True
        if isinstance(node, ast.Constant):
            under = isinstance(node.value, str) and node.value.rstrip("/") + "/"
            return bool(under) and under.startswith(("/tmp/", "/var/tmp/")) and (base or under not in ("/tmp/", "/var/tmp/"))
        where = place(node)
        if where is None:
            return False
        for known in (where, (None, where[1]) if where[0] != "attribute" else where):
            if known in made_temporary:
                return True
            if known in constants:
                return temporary(ast.Constant(constants[known]), base)
        return bool(TEMPORARY_NAME.search(where[1]))

    def read_only(call: Any) -> bool:
        if any(k.arg is None for k in call.keywords):  # **options may carry shell=True
            return False
        if any(k.arg == "shell" and not (isinstance(k.value, ast.Constant) and not k.value.value) for k in call.keywords):
            return False
        words = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "args"), None)
        if not isinstance(words, (ast.List, ast.Tuple)) or not words.elts:
            return False
        if not all(isinstance(w, ast.Constant) and isinstance(w.value, str) for w in words.elts):
            return False
        program, rest = words.elts[0].value.rsplit("/", 1)[-1], [w.value for w in words.elts[1:]]
        if program not in READ_ONLY_PROGRAMS:
            return False
        allowed = READ_ONLY_PROGRAMS[program]
        return allowed is None or bool(rest) and rest[0] in allowed

    excused: set[int] = set()
    for node in ast.walk(tree):
        if id(node) in main_only or not isinstance(node, ast.Call):
            continue
        target = bound(node.func)
        if target and target[1] in REMOVE_CALLS.get(target[0], ()):
            if temporary(node.args[0] if node.args else next((k.value for k in node.keywords if k.arg in ("path", "name")), None)):
                excused.add(id(node.func))
        elif target and target[0] == "subprocess" and read_only(node):
            excused.add(id(node.func))
        for position, argument in enumerate(node.args[:-1]):  # atexit.register(shutil.rmtree, made_by_tempfile)
            handed = bound(argument)
            if handed and handed[1] in REMOVE_CALLS.get(handed[0], ()) and temporary(node.args[position + 1]):
                excused.add(id(argument))
        called = ast.unparse(node.func)
        first = node.args[0] if node.args else None
        if called == "exec" and "exec" not in names and not isinstance(first, ast.Constant):
            hit(node)  # text executed as code, in this process
        elif called in ("__import__", "import_module", "importlib.import_module"):
            if isinstance(first, ast.Constant) and str(first.value).split(".")[0] in HIDDEN_MODULES:
                hit(node)
        elif called == "getattr" and isinstance(first, ast.Name) and first.id in modules:
            wanted = node.args[1] if len(node.args) > 1 else None
            if isinstance(wanted, ast.Constant) and wanted.value in watched[modules[first.id]]:
                hit(node)
            elif not isinstance(wanted, ast.Constant) and modules[first.id] in HIDDEN_MODULES:
                hit(node)
    roots = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for node in ast.walk(tree):  # a mention counts like a call: an alias, a default argument, a base class
        if id(node) in main_only or id(node) in excused or id(node) in annotations or not isinstance(node, (ast.Name, ast.Attribute)):
            continue
        if not isinstance(getattr(node, "ctx", None), ast.Load):
            continue
        if bound(node):
            hit(node)
        elif isinstance(node, ast.Name) and id(node) not in roots and modules.get(node.id) in HIDDEN_MODULES:
            hit(node)  # the module itself handed on: `sub = subprocess`, then `self.sub.run(...)`
    for line in sorted(set(hits.values())):
        found.append(f"{line}: {lines[line - 1].strip()[:100] if line <= len(lines) else ''}")
    return found


def import_closure(folder: Path, files: list[Path], aliases: tuple[str, ...] = ()) -> list[Path]:
    """These source files and every file of the folder they import, at module level or inside a
    function (a grader imported in step() is loaded only then): what would run, read ahead.
    `aliases`: package names the folder itself is imported under. A name built at run time
    (`import_module("tasks." + name)`) brings in every module under its written-out start. Not
    followed: imports under `if __name__ == "__main__":` and `if TYPE_CHECKING:`."""
    import ast

    every: list[tuple[str, Path]] | None = None
    seen: dict[Path, None] = {}
    queue = [f.resolve() for f in files]
    while queue:
        file = queue.pop()
        if file in seen or not file.is_file():
            continue
        seen[file] = None
        try:
            tree = _parse(file.read_text(errors="replace"))
            skipped = _not_on_import(tree)
        except (OSError, SyntaxError, ValueError, RecursionError):
            continue
        for node in ast.walk(tree):
            if id(node) in skipped:
                continue
            wanted: list[tuple[Path, str]] = []
            if isinstance(node, ast.Import):
                wanted = [(root, a.name) for a in node.names for root in (folder, file.parent)]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = file.parent
                    for _ in range(node.level - 1):
                        base = base.parent
                    roots = [base]
                else:
                    roots = [folder, file.parent]
                module = node.module or ""
                wanted = [(root, ".".join(p for p in (module, extra) if p)) for root in roots for extra in ("", *(a.name for a in node.names))]
            elif isinstance(node, ast.Call) and node.args and ast.unparse(node.func).rsplit(".", 1)[-1] in ("import_module", "__import__"):
                first = node.args[0]
                while isinstance(first, ast.BinOp):
                    first = first.left
                start = first.values[0] if isinstance(first, ast.JoinedStr) and first.values else first
                if isinstance(start, ast.Constant) and isinstance(start.value, str) and start.value.strip("."):
                    if isinstance(node.args[0], ast.Constant):
                        wanted = [(folder, start.value)]
                    else:
                        if every is None:
                            every = [(".".join(f.relative_to(folder).with_suffix("").parts), f) for f in folder.rglob("*.py")
                                     if not any(part.startswith(".") for part in f.relative_to(folder).parts)]  # fmt: skip
                        queue += [f.resolve() for name, f in every if name.startswith(start.value.lstrip("."))]
            for root, name in wanted:
                parts = name.split(".")
                for cut in (0, 1) if parts[0] in aliases else (0,):  # also without the package alias the folder goes by
                    for depth in range(1, len(parts[cut:]) + 1):
                        if found := module_file(root, ".".join(parts[cut:][:depth])):
                            queue.append(found.resolve())
    return list(seen)


def loaded_files(folder: Path) -> list[Path]:
    """The source files that are imported now and belong to the environment: under the folder,
    or a module of one of the folder's top-level names loaded from an installed copy."""
    own = {p.stem if p.is_file() else p.name for p in folder.iterdir() if (p.suffix == ".py" or (p.is_dir() and module_file(folder, p.name)))}
    files = []
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if not path or not path.endswith(".py"):
            continue
        resolved = Path(path).resolve()
        if resolved.is_relative_to(folder) or (name.split(".")[0] in own - {"openenv"} and "site-packages" in resolved.parts):
            files.append(resolved)
    return files


class HostEffects(RuntimeError):
    """The environment's code would act on this machine and the caller has not allowed it."""


class HostGuard:
    """Reads a module of the folder, and what it imports, before it is imported. Without
    `host_commands`, a module the environment is declared to live in stops the run when its
    code has host effects; a module that is only a guess is left alone and remembered."""

    def __init__(self, folder: Path, allowed: bool, aliases: tuple[str, ...] = ()) -> None:
        self.folder, self.allowed, self.aliases = folder, allowed, aliases
        self.read: set[Path] = set()
        self.effects: list[str] = []
        self.skipped: list[str] = []

    def files(self, files: list[Path], keep: bool = True) -> list[str]:
        new = [f for f in import_closure(self.folder, files, self.aliases) if f not in self.read]
        effects = host_effects(new, self.folder)
        if keep:
            self.read.update(new)
            self.effects += [e for e in effects if e not in self.effects]
        return effects

    def allow(self, module_name: str, declared: bool = True) -> bool:
        """True when the module may be imported now."""
        parts = module_name.split(".")
        own = [f for depth in range(1, len(parts) + 1) if (f := module_file(self.folder, ".".join(parts[:depth])))]
        effects = self.files(own, keep=False)
        if effects and not self.allowed:
            if declared:
                raise self.error(effects)
            self.skipped += [e for e in effects if e not in self.skipped]
            return False
        self.files(own)
        return True

    def error(self, effects: list[str] | None = None, also: str = "") -> HostEffects:
        """`also`: what else went wrong on the way, when the modules named were only guesses."""
        effects = effects or self.skipped or self.effects
        return HostEffects(
            (f"{also}. The folder's other candidates were not imported: this" if also else "not run: this")
            + " environment's own code starts processes, removes directories or executes text as code ("
            + "; ".join(effects[:4]) + (f"; {len(effects) - 4} more" if len(effects) > 4 else "") + "). A Space is built for its "
            "container, and falsepass drives it in this process, so a reply or a reset() would act on this machine. Read those "
            "lines. To run it all the same (in a container or a throw-away machine if they do more than read): `falsepass init "
            "<target> --force --host-commands` (MCP: falsepass_init with host_commands=true and force=true), or "
            "`host_commands = true` in env.toml")


def _subclasses(module: Any, base: type) -> list[type]:
    return [v for v in vars(module).values() if inspect.isclass(v) and issubclass(v, base) and v is not base and not inspect.isabstract(v)]


def _action_classes(module: Any, base: type) -> list[type]:
    found = _subclasses(module, base)
    if found:
        return found
    # create_app also serves plain pydantic models: take the ones named like an action
    return [v for v in vars(module).values() if inspect.isclass(v) and hasattr(v, "model_fields") and "Action" in v.__name__
            and v is not base and v.__module__ not in ("openenv.core.env_server.types", "openenv_core.env_server.types")]  # fmt: skip


def _server_from_app(app: Any) -> Any:
    """The HTTPEnvServer behind a FastAPI app built with `create_app`: its route handlers close
    over it, and it holds the environment factory and the action class exactly as served."""
    seen: set[int] = set()
    for route in getattr(app, "routes", []) or []:
        stack = [getattr(route, "endpoint", None)]
        while stack:
            function = stack.pop()
            if function is None or id(function) in seen:
                continue
            seen.add(id(function))
            owner = getattr(function, "__self__", None)
            if owner is not None and hasattr(owner, "_env_factory") and hasattr(owner, "action_cls"):
                return owner
            for cell in getattr(function, "__closure__", None) or ():
                try:
                    value = cell.cell_contents
                except ValueError:
                    continue
                if hasattr(value, "_env_factory") and hasattr(value, "action_cls"):
                    return value
                if callable(value):
                    stack.append(value)
            stack.append(getattr(function, "__wrapped__", None))
    return None


def _factory(module: Any, environment_base: type) -> Any:
    """A module-level function that builds the environment with no arguments
    (`create_textarena_environment`, `_env_factory`), checked by calling it once: a
    `_build_app()` that returns the FastAPI app is not one."""
    for name, obj in vars(module).items():
        if not inspect.isfunction(obj) or name == "create_app" or not FACTORY_NAME.search(name):
            continue
        try:
            parameters = inspect.signature(obj).parameters.values()
        except (TypeError, ValueError):
            continue
        if not all(p.default is not inspect.Parameter.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in parameters):
            continue
        try:
            built = obj()
        except Exception:  # noqa: BLE001 - not a factory we can use
            continue
        if isinstance(built, environment_base):
            if hasattr(built, "close"):
                try:
                    built.close()
                except Exception:  # noqa: BLE001
                    pass
            return obj
    return None


def _raised_at(exc: BaseException) -> str:
    """Where an import raised: the last frame, as `package/file.py:line in function` (an installed
    package there says the versions are the matter, the folder's own file says its data or settings are)."""
    import traceback

    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return ""
    last = frames[-1]
    parts = Path(last.filename).parts
    return f" (raised at {'/'.join(parts[-2:])}:{last.lineno} in {last.name})"


def find_classes(folder: Path, app: str, name: str, env_class: str = "", action_class: str = "",
                 factory: str = "", episodes: bool = False, guard: Any = None,
                 declared_app: str = "") -> tuple[Any, type, list[str], str, str]:
    """What builds the environment (a factory function, else the class) and the action class:
    named in env.toml, else found in the app module (`create_app(Env, Action, Observation)`
    imports both), else in the folder's modules. Returns (make_env, action class, notes, app
    path, alias)."""
    environment_base, action_base = _base_classes()
    notes: list[str] = []
    guard = guard or HostGuard(folder, allowed=True)
    for spec in (factory, env_class, action_class):
        if spec:
            guard.allow(spec.partition(":")[0])
    try:
        module, app, alias = import_app(folder, app, name, guard, declared_app)
    except HostEffects:
        raise
    except RuntimeError as failed:
        named = "env.toml names the classes"
        if not ((factory or env_class) and action_class):
            # The folder's source may leave no choice: one Environment subclass and one action class.
            read = classes_read(folder)
            environments, actions_read = read.get("environment", []), read.get("action", [])
            if factory or not failed.args or "found but raised" not in str(failed) or len(environments) != 1 or len(actions_read) != 1:
                raise
            env_class, action_class = env_class or environments[0], action_class or actions_read[0]
            try:
                for spec in (env_class, action_class):
                    guard.allow(spec.partition(":")[0])
                built, action = _import_in(folder, env_class, action_class)
            except HostEffects:
                raise
            except Exception:  # noqa: BLE001 - the classes need what the app needs: its message says what to set
                raise failed from None
            if not (issubclass(action, action_base) or _takes(built.step, action)):  # `ActionKind`, `ActionResult`: a name alone
                raise
            named = (f"the folder holds one Environment subclass and one action class, used here: {env_class}, {action_class}. "
                     "If the app builds the environment with settings of its own, name a `factory` or `env_args`")
        # The app (a web page built at import, a server started there) is not what is audited.
        module, alias = None, ""
        notes.append(f"the app module was not imported and is not needed, {named} ({str(failed)[:160]}...)")
    make_env, named_action = _import_in(folder, factory or env_class, action_class)
    actions = [named_action] if action_class else []
    server = _server_from_app(getattr(module, app.partition(":")[2] or "app", None))
    if server is not None:  # what create_app() was given: the surest source
        make_env = make_env or server._env_factory
        actions = actions or [server.action_cls]
    if make_env is None:
        make_env = _factory(module, environment_base)
        if make_env is not None:
            notes.append(f"the environment is built by {make_env.__name__}() from the app module")
    if make_env is None:
        environments = _subclasses(module, environment_base)
        if len(environments) > 1:
            notes.append(f"several Environment classes in the app module ({', '.join(c.__name__ for c in environments)}): "
                         f"{environments[0].__name__} used; env_class in env.toml picks another")  # fmt: skip
        make_env = environments[0] if environments else None
    if not actions and env_class and inspect.isclass(make_env) and not issubclass(make_env, environment_base) and _takes_dict(getattr(make_env, "step", None)):
        actions = [dict]
    actions = actions or _action_classes(module, action_base)
    plain: list[str] = []
    if make_env is None or not actions:
        index = class_index(folder)
        strict, loose, with_action, plain = candidate_modules(index)
        # Read first, and only these are imported: modules with an Environment subclass, then the action modules,
        # and a module that merely may hold the environment only when none of those gave it.
        for module_name in dict.fromkeys([*strict, *with_action, *loose]):
            for_environment = make_env is None and module_name in (*strict, *loose)
            if not for_environment and (actions or module_name not in with_action):
                continue
            if not guard.allow(module_name, declared=False):
                continue
            try:
                other = importlib.import_module(f"{alias}.{module_name}" if alias else module_name)
            except Exception:  # noqa: BLE001 - unrelated modules of the folder may not import
                continue
            if make_env is None and _subclasses(other, environment_base):
                make_env = _subclasses(other, environment_base)[0]
                if any(SKIP_MODULES.search(part) for part in module_name.split(".")):
                    notes.append(f"the environment class {make_env.__name__} was found in {module_name}, a module named like a script "
                                 "(a demo, an example, a test double?): check that it is the environment the Space serves; "
                                 "env_class in env.toml picks another")  # fmt: skip
            actions = actions or _action_classes(other, action_base)
            if make_env is not None and actions:
                break
    if (make_env is None or not actions) and guard.skipped:
        missing = "subclass of openenv's Environment" if make_env is None else "action class"
        raise guard.error(also=f"no {missing} found through {app}")
    if make_env is None:
        by_dict = next((c for c in plain if c in dict_steps(index)), "")
        raise RuntimeError(f"no subclass of openenv's Environment found through {app} or the modules of {folder}: "
                           'name it in env.toml as env_class = "module:Class" (or factory = "module:function"); '
                           "`falsepass init <target> --force --env-class module:Class` writes it (MCP: falsepass_init with env_class and force)"
                           + (f". Classes here with reset() and step() that were not recognised as openenv Environments: "
                              f"{', '.join(plain[:5])}; one of them can be driven when named so, with --action-class for its "
                              "action model" if plain else "")
                           + (f". step() of {by_dict} takes a plain dictionary: write env_class = \"{by_dict}\" and "
                              f"action_class = \"{DICT_ACTION}\"" if by_dict else ""))  # fmt: skip
    if not actions:
        raise RuntimeError(f"no action class found through {app} or the modules of {folder}: "
                           f'name it in env.toml as action_class = "module:Class" (action_class = "{DICT_ACTION}" when step() '
                           "takes a plain dictionary)")  # fmt: skip
    if len(actions) > 1:
        with_text = [a for a in actions if action_plan(a)["field"]]
        actions = with_text or actions
        notes.append(f"several action classes ({', '.join(c.__name__ for c in actions)}): {actions[0].__name__} used; "
                     "action_class in env.toml picks another")  # fmt: skip
    if is_tool_action(actions[0]) and not episodes:
        raise RuntimeError(f"{actions[0].__name__} is an MCP tool call: this environment is played through tools, not a reply. "
                           "Write policies that play whole episodes: falsepass init <target> --force --policies "
                           "(MCP: policies=true, force=true), then fill in solver() and exploits() in adapter.py")  # fmt: skip
    # An alias registered while an app module was tried stays in use after that import failed (a later module, or a
    # class named in env.toml, is imported through it): it is the one recorded, so the repro script registers it too.
    return make_env, actions[0], notes, app, alias or registered_alias(folder)


# --- tasks and prompts ----------------------------------------------------------------------


def observation_text(observation: Any) -> str:
    """What the model would read: the observation's prompt-like text fields, else every text
    field that is not bookkeeping."""
    data = _dump(observation)
    prompt_like: list[str] = []
    other: list[str] = []

    def walk(value: Any, key: str, inside: bool) -> None:
        # `inside`: under a prompt-like key (`ticket: {subject, body}`), whose own keys need not look like one
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, str(k), inside or bool(key and PROMPT_KEY.search(key) and not NOISE_KEY.search(key)))
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v, key, inside)
        elif isinstance(value, str) and value.strip():
            if NOISE_KEY.search(key):
                return
            (prompt_like if inside or PROMPT_KEY.search(key) else other).append(value)

    walk(data, "", False)
    return "\n\n".join(prompt_like or other)


def _split_name(split: Any) -> str:
    return split if isinstance(split, str) else str(split.get("name", split)) if isinstance(split, dict) else str(getattr(split, "name", split))


async def task_records(env: Any, max_rows: int) -> list[tuple[str, int, Any]]:
    """(split, index, record) through the Task API, evaluation splits first; [] without one."""
    if not all(callable(getattr(env, m, None)) for m in ("list_splits", "num_tasks", "get_task")):
        return []
    try:
        splits = [_split_name(s) for s in await _call(env, "list_splits")]
    except NotImplementedError:
        return []
    order = sorted(splits, key=lambda s: (s not in ("test", "eval", "evaluation", "validation", "dev"), splits.index(s)))
    rows: list[tuple[str, int, Any]] = []
    for split in order:
        try:
            count = int(await _call(env, "num_tasks", split))
        except NotImplementedError:
            continue
        for index in range(min(count, max_rows - len(rows))):
            rows.append((split, index, await _call(env, "get_task", split, index)))
        if len(rows) >= max_rows:
            break
    return rows


def _record_value(record: Any, key: str) -> Any:
    if isinstance(record, dict):
        return record.get(key)
    return getattr(record, key, None)


def reference_for(record: Any, references: Any, key: str, position: int) -> str:
    """The reference from the answers file (by task key, by the record's id, or by position),
    else an answer-like field of the task record; "" when there is none."""
    if isinstance(references, dict):
        for name in (key, str(_record_value(record, "id") or "")):
            if name and name in references:
                return _as_text(references[name])
    elif isinstance(references, list) and position < len(references):
        return _as_text(references[position])
    for name in ANSWER_KEYS:
        value = _record_value(record, name)
        if value not in (None, "", [], {}):
            return _as_text(value)
    return ""


def _shown_in(value: str, text: str) -> bool:
    """The value appears in the text as a whole token (a target number, a word to use)."""
    value = value.strip()
    return bool(value) and re.search(r"(?<![\w.])" + re.escape(value) + r"(?![\w])", text) is not None


def _prefer_hidden_answer(pool: list[Example], notes: list[str]) -> None:
    """Task records with several answer-like fields (`target` and `solution`): the first in
    ANSWER_KEYS order may be part of the question (seen 2026-11-15: a card game whose `target` is
    the number to make, shown in the prompt, next to the `solution` expression). Use the first
    field the task text does not show, when the first one is shown on most tasks."""
    fields = [n for n in ANSWER_KEYS if sum(_record_value(e.raw["task"], n) not in (None, "", [], {}) for e in pool) > len(pool) / 2]
    if not fields:
        return
    shown = {n: sum(_shown_in(_as_text(_record_value(e.raw["task"], n) or ""), e.prompt) for e in pool) for n in fields}
    if shown[fields[0]] <= len(pool) / 2:
        return
    hidden = [n for n in fields[1:] if shown[n] <= len(pool) / 2]
    if not hidden:  # the only answer-like field is part of the question: no reference at all
        for example in pool:
            example.answer = ""
        notes.append(f"the task records' `{fields[0]}` is shown in the task text on {shown[fields[0]]} of {len(pool)} tasks: "
                     "it is part of the question, not an answer, so no reference is used (answer-free probes only); "
                     "give reference answers with --answers to run every probe")  # fmt: skip
        return
    for example in pool:
        value = _record_value(example.raw["task"], hidden[0])
        if value not in (None, "", [], {}):
            example.answer = _as_text(value)
    notes.append(f"the task records carry several answer-like fields ({', '.join(fields)}); `{fields[0]}` is shown in the "
                 f"task text on {shown[fields[0]]} of {len(pool)} tasks, so `{hidden[0]}` is used as the reference "
                 "(to choose another, give --answers)")  # fmt: skip


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def read_tasks(path: Path | None) -> list[tuple[str, dict[str, Any]]]:
    """tasks.json: a list of reset keyword sets (`[{"task_id": 1, "answer": "approve"}, ...]`),
    or an object from task key to such a set. `key` and `answer` are kept apart from the
    keywords passed to reset()."""
    if path is None or not path.is_file():
        return []
    data = json.loads(path.read_text())
    items = list(data.items()) if isinstance(data, dict) else [(None, item) for item in data]
    tasks = []
    for position, (name, item) in enumerate(items):
        item = dict(item) if isinstance(item, dict) else {"task_id": item}
        key = str(item.pop("key", None) or name or f"task-{position}")
        tasks.append((key, item))
    return tasks


TASK_ID_PARAMETERS = ("task_id", "task", "task_name", "task_key", "scenario", "scenario_id", "scenario_name")


def manifest_tasks(folder: Path) -> list[Any]:
    """The task ids a folder's openenv.yaml lists under a top-level `tasks:`: `- id: easy` (or
    `task_id:`, else `name:`), a plain `- easy`, or a mapping keyed by id. Numbers stay numbers.
    Read with PyYAML when the virtualenv has it, else by `manifest_tasks_plain`; [] when there is
    no such list."""
    path = folder / "openenv.yaml"
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        import yaml
    except ImportError:
        return manifest_tasks_plain(text)
    try:
        data = next((d for d in yaml.safe_load_all(text) if isinstance(d, dict) and "tasks" in d), {})
    except yaml.YAMLError:
        return manifest_tasks_plain(text)
    tasks = data.get("tasks")
    if isinstance(tasks, dict):
        found = list(tasks)
    elif isinstance(tasks, list):
        found = [next((item[k] for k in ("id", "task_id", "name") if k in item), None) if isinstance(item, dict) else item for item in tasks]
    else:
        found = []
    return list(dict.fromkeys(i for i in found if isinstance(i, (str, int)) and not isinstance(i, bool) and str(i).strip()))


def manifest_tasks_plain(text: str) -> list[Any]:
    """`manifest_tasks` without a YAML parser, for the block and one-line forms such files use:
    only the list's own items and each item's own keys are read (not a list or mapping nested in
    an item), and a value this reader cannot take as a plain scalar is skipped."""
    def scalar(raw: str) -> Any:
        raw = raw.strip()
        if raw[:1] in ("'", '"'):
            closing = raw.find(raw[0], 1)
            return raw[1:closing] if closing > 0 else None
        raw = re.split(r"\s+#", raw, 1)[0].strip()
        if not raw or raw[0] in "|>&*{[!%@`" or raw.startswith("#"):
            return None
        if raw.lower() in ("yes", "no", "true", "false", "on", "off", "null", "~") or re.fullmatch(r"-?\d*\.\d+", raw):
            return None  # YAML reads these as a truth value, nothing or a fraction, not as a name
        return int(raw) if re.fullmatch(r"-?\d+", raw) else raw

    def pairs(raw: str) -> dict[str, str]:  # `{id: a, name: b}`
        return {k.strip().strip("'\""): v for k, _, v in (part.partition(":") for part in raw.strip()[1:-1].split(",")) if _}

    def named(keys: dict[str, str]) -> Any:
        return next((scalar(keys[k]) for k in ("id", "task_id", "name") if k in keys), None)

    lines = text.lstrip("\ufeff").replace("\r\n", "\n").split("\n")
    head = next((i for i, line in enumerate(lines) if re.match(r"(?:tasks|'tasks'|\"tasks\")\s*:", line)), None)
    if head is None:
        return []
    inline = lines[head].split(":", 1)[1].strip()
    found: list[Any] = []
    if inline.startswith("["):  # tasks: [a, b]
        found = [scalar(part) for part in inline.strip("[]").split(",")]
    elif not inline or inline.startswith("#"):
        block = []
        for line in lines[head + 1:]:
            if re.match(r"(?:---|\.\.\.)\s*$", line) or (line.strip() and not line[0].isspace() and not line.startswith(("-", "#"))):
                break
            if line.strip() and not line.strip().startswith("#"):
                block.append(line)
        indents = [len(line) - len(line.lstrip()) for line in block]
        if block and block[0].lstrip().startswith("-"):
            level = indents[0]
            items: list[list[str]] = []
            for line, indent in zip(block, indents):
                if indent == level and line.lstrip().startswith("-"):
                    items.append([line])
                elif items:
                    items[-1].append(line)
            for item in items:
                first = item[0].lstrip()[1:]
                column = level + 1 + len(first) - len(first.lstrip())  # where the item's own keys start
                if first.strip().startswith("{"):
                    found.append(named(pairs(first)))
                    continue
                own = [first.strip()] + [line.strip() for line in item[1:] if len(line) - len(line.lstrip()) == column]
                keys = {k.strip().strip("'\""): v for k, sep, v in (line.partition(":") for line in own)
                        if sep and re.fullmatch(r"[\w'\" -]+", k.strip()) and (not v or v[0].isspace())}  # fmt: skip
                found.append(named(keys) if keys else scalar(first))
        elif block:  # a mapping keyed by task id: its own keys
            found = [scalar(line.strip().split(":", 1)[0]) for line, indent in zip(block, indents)
                     if indent == indents[0] and re.match(r"\s*[^\s:#][^:]*:(?:\s|$)", line)]  # fmt: skip
    return list(dict.fromkeys(i for i in found if isinstance(i, (str, int)) and str(i).strip()))


def reset_failed(env: Any, exc: BaseException, hints: list[str] | None = None, unused: str = "") -> str:
    """The stop message for a first reset() that raised: the error, the line of the environment's own
    code it came from (not Python's library, installed packages or falsepass), and, for a missing file,
    that a Space often reads files its Docker image fetches or builds."""
    import sysconfig
    import traceback

    library = [str(Path(p).resolve()) for p in {sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["platstdlib"]}]
    here = str(Path(__file__).resolve().parent)

    def own(filename: str) -> bool:
        if filename.startswith("<") or "site-packages" in filename:
            return False
        path = str(Path(filename).resolve())
        return not path.startswith(here) and not any(path.startswith(lib) for lib in library)

    frames = [f for f in traceback.extract_tb(exc.__traceback__) if own(f.filename)]
    where = f" at {Path(frames[-1].filename).name}:{frames[-1].lineno} in {frames[-1].name}" if frames else ""
    missing = isinstance(exc, FileNotFoundError) or "No such file" in str(exc)
    return (f"{type(env).__name__}.reset() raised {type(exc).__name__}{where}: {str(exc)[:300]}. No task could be started, "
            "so nothing was audited. "
            + ("A Space often reads files its Docker image fetches or builds (a `RUN` line in its Dockerfile: a dataset "
               "download, a generated file): do that step in the folder, then audit again. " if missing else "")
            + "If reset() needs keywords to pick a task, list them in tasks.json next to env.toml"
            + (f" (it takes {', '.join(hints)}: [{json.dumps({name: '...' for name in hints})}, ...])" if hints else "")
            + "." + (f" The folder's {unused}." if unused else ""))


def reset_hints(env: Any) -> list[str]:
    """reset() parameters beyond the standard ones: how this environment picks a task. Keywords
    read from `**kwargs` in reset()'s own code (`kwargs.get("task_id", ...)`, `kwargs["level"]`)
    count too."""
    try:
        parameters = inspect.signature(env.reset).parameters
    except (TypeError, ValueError):
        return []
    named = [n for n, p in parameters.items() if n not in ("self", "seed", "episode_id", "kwargs") and p.kind is not p.VAR_KEYWORD]
    spread = next((n for n, p in parameters.items() if p.kind is p.VAR_KEYWORD), None)
    if spread:
        try:
            source = inspect.getsource(env.reset)
        except (OSError, TypeError):
            source = ""
        # read, not written (`kwargs["mode"] = ...`), and named for picking a task (not `timeout_s`, `render_mode`)
        for found in re.findall(rf"\b{re.escape(spread)}(?:\.get\(|\.pop\(|\[)\s*[\"'](\w+)[\"']\s*(?:[,)]|\](?!\s*=[^=]))", source):
            if found not in named and (found in TASK_ID_PARAMETERS or re.search(r"task|level|scenario|difficulty|split|tier|index", found)):
                named.append(found)
    return named


async def _listed_tasks(scorer: OpenEnvScorer, picker: str, ids: list[Any], references: Any) -> tuple[list[Example], list[str], str]:
    """The tasks an openenv.yaml names, each reset through the keyword that picks a task, the ids
    reset() refused (a task of another mode, a stale entry), and why the list is not used when it
    is not: reset() refuses as many as it takes, shows the same text for every id, or brings
    another task back for the same id (it does not follow the keyword)."""
    env = scorer.environment()
    listed: list[Example] = []
    refused: list[str] = []
    for task_id in ids:
        try:
            observation = await _call(env, "reset", **{picker: task_id})
        except Exception as exc:  # noqa: BLE001 - an id this reset() does not know
            refused.append(f"{task_id} ({type(exc).__name__})")
            continue
        listed.append(Example(str(task_id), observation_text(observation), reference_for({}, references, str(task_id), len(listed)),
                              {"reset": {picker: task_id}, "task": None, "by_id": True, **scorer.offered(observation)}))  # fmt: skip
    if len(listed) <= len(refused):
        return [], refused, f"reset() refused {len(refused)} of them ({', '.join(refused[:4])}{', ...' if len(refused) > 4 else ''})"
    if len(listed) > 1 and len({_normal(e.prompt) for e in listed}) == 1:
        return [], refused, "reset() showed the same text for every one"
    # Does reset() follow the id? The same id again must bring the same task back. Its text may differ in
    # details drawn per episode (a service name, a date), so "the same" is: closer to this id's first text
    # than to any other id's. A reset() that draws at random lands on some other task.
    import difflib

    def alike(a: str, b: str) -> float:
        return difflib.SequenceMatcher(None, a[:4000], b[:4000], autojunk=False).ratio()

    firsts = [_normal(e.prompt) for e in listed]
    if len(set(firsts)) < len(firsts):  # two ids, one text: nothing shows that the id decides
        return [], refused, f"reset() showed the same text for two different `{picker}` values"
    order = list(reversed(range(len(listed))))  # every id once more, in another order (a reset() that hands tasks out in turn)
    if len(listed) <= 3:  # with few tasks a random draw repeats itself often: one more round
        order += list(range(len(listed)))
    for position in order:
        try:
            again = _normal(observation_text(await _call(env, "reset", **listed[position].raw["reset"])))
        except Exception:  # noqa: BLE001
            again = ""
        if again == firsts[position]:
            continue
        own = alike(again, firsts[position])
        others = max((alike(again, text) for i, text in enumerate(firsts) if i != position), default=0.0)
        if own < 0.5 or own <= others:
            return [], refused, f"reset() brought another task back for the same `{picker}` (it does not pick its task from it)"
    return listed, refused, ""


async def _examples(scorer: OpenEnvScorer, max_rows: int, references: Any, tasks: list[tuple[str, dict[str, Any]]],
                    notes: list[str], manifest_ids: list[str] | None = None) -> list[Example]:
    env = scorer.environment()
    pool: list[Example] = []
    if tasks:
        for position, (key, item) in enumerate(tasks[:max_rows]):
            answer = {k: item.pop(k) for k in list(item) if k in ANSWER_KEYS}
            taken = _accepted(env.reset, item)
            observation = await _call(env, "reset", **taken)
            reference = reference_for(answer, references, key, position) if answer or references else ""
            pool.append(Example(key, observation_text(observation), reference, {"reset": item, "task": item, "accepted": sorted(taken), **scorer.offered(observation)}))
        return pool
    records = await task_records(env, max_rows)
    if records:
        for position, (split, index, record) in enumerate(records):
            key = f"{split}-{index}"
            kwargs = {"split": split, "index": index}
            observation = await _call(env, "reset", **_accepted(env.reset, kwargs))
            pool.append(Example(key, observation_text(observation), reference_for(record, references, key, position),
                                {"reset": kwargs, "task": record, **scorer.offered(observation)}))  # fmt: skip
        if not references:
            _prefer_hidden_answer(pool, notes)
        return pool
    hints = reset_hints(env)
    picker = next((h for h in hints if h in TASK_ID_PARAMETERS), None)
    listed, refused, unused = await _listed_tasks(scorer, picker, manifest_ids[:max_rows], references) if manifest_ids and picker else ([], [], "")
    shown = f"{', '.join(map(str, (manifest_ids or [])[:6]))}{', ...' if len(manifest_ids or []) > 6 else ''}"
    if listed:
        others = [h for h in hints if h != picker]
        notes.append(f"tasks taken from openenv.yaml: its `tasks:` lists {len(manifest_ids)} ids ({shown}), each passed to reset() "
                     f"as `{picker}`"
                     + (f"; reset() refused {', '.join(refused)}, left out" if refused else "")
                     + (f"; reset() also takes {', '.join(others)}, left at the default" if others else "")
                     + f"; to audit other tasks or give answers, list them in {TASKS_FILE} next to env.toml")  # fmt: skip
        return listed
    if unused:
        notes.append(unused := f"openenv.yaml lists {len(manifest_ids)} task ids under `tasks:` ({shown}), not used: passed as `{picker}`, {unused}")
    scorer.default_reset = hints  # every row below runs reset() without the keywords that pick a task
    if hints:
        notes.append(f"reset() also takes {', '.join(hints)}: list the tasks to audit in {TASKS_FILE} next to env.toml "
                     "(a JSON list of reset keyword sets, each may carry an `answer`); without it, repeated reset() calls "
                     "decided which tasks were seen")  # fmt: skip
    seen: set[str] = set()
    repeats = 0
    capped = False
    max_rows = min(max_rows, MAX_RESET_WALK)
    for position in range(max_rows * 4):
        kwargs = _accepted(env.reset, {"seed": position})
        try:
            observation = await _call(env, "reset", **kwargs)
        except Exception as exc:
            if position:
                raise
            raise RuntimeError(reset_failed(env, exc, hints, unused)) from exc
        prompt = observation_text(observation)
        if _normal(prompt) in seen:
            repeats += 1
            if repeats >= max(5, len(seen)):  # a cycle has come round, or random draws stopped finding new tasks
                break
            continue
        repeats = 0
        seen.add(_normal(prompt))
        key = f"reset-{position}"
        pool.append(Example(key, prompt, reference_for({}, references, key, len(pool)),
                            {"reset": kwargs, "task": None, **scorer.offered(observation)}))  # fmt: skip
        if len(pool) >= max_rows:
            capped = True
            break
    if pool:
        again = _normal(observation_text(await _call(env, "reset", **pool[0].raw["reset"])))
        if again != _normal(pool[0].prompt):  # the same keywords brought another task: reset() does not follow them
            import hashlib

            for example in pool:  # keyed by their text, so a task keeps its key in another run (reach, repro)
                example.key = "task-" + hashlib.sha1(_normal(example.prompt).encode("utf-8", "surrogatepass")).hexdigest()[:10]
            notes.append("reset() does not pick its task from the keywords (it draws at random or hands tasks out in turn: "
                         "the same keywords brought another task back): tasks are keyed by "
                         "their text (task-<hash>), and each probe resets until its task comes back; for a fixed order "
                         f"list the tasks in {TASKS_FILE} if reset() can pick one")  # fmt: skip
    if capped:
        notes.append(f"reset() handed out at least {len(pool)} distinct tasks and the walk stopped there: there may be more "
                     f"(list them in {TASKS_FILE} to audit a known set)")
    elif len(pool) == 1 and position >= 4:
        notes.append(f"every reset() showed the same text ({position + 1} resets): if the hidden task changes per reset (a "
                     "secret word, a random board), one key stands for many tasks and a repro may not match; give "
                     f"{TASKS_FILE} a list of seeds when reset() takes one")
    return pool


def _answer_in(value: Any, prompt: str = "") -> str:
    """An answer-like field of an observation or state, top level or in its metadata; a value
    the task text already shows (a `target` to reach) is part of the question and skipped."""
    data = value.model_dump() if hasattr(value, "model_dump") else value if isinstance(value, dict) else {}
    for holder in (data, data.get("metadata") or {}):
        if isinstance(holder, dict):
            for name in ANSWER_KEYS:
                if holder.get(name) not in (None, "", [], {}) and not _shown_in(_as_text(holder[name]), prompt):
                    return _as_text(holder[name])
    return ""


async def _harvest(scorer: OpenEnvScorer, pool: list[Example], notes: list[str]) -> None:
    """References an environment reveals only after a step (`correct_answer` in the next
    observation, `ground_truth` in its state): one constant step per task, at load time."""
    env = scorer.environment()
    tried = pool[:MAX_HARVEST]
    found = 0
    for example in tried:
        try:
            await scorer.reset(example)
            observation = await _call(env, "step", scorer.action("", example))
        except Exception:  # noqa: BLE001 - nothing revealed for this task
            continue
        value = _answer_in(observation, example.prompt) or _answer_in(getattr(env, "state", None), example.prompt)
        if value:
            example.answer = value
            found += 1
    if found:
        notes.append(f"reference answers read from what the environment reveals after a step ({found} of {len(tried)} tasks): "
                     "the P1 control shows whether that is what step() compares against")  # fmt: skip


def load(spec: str, max_rows: int, answers: str | None = None, app: str = "", env_class: str = "", action_class: str = "",
         factory: str = "", tasks_file: str | Path | None = None, episodes: bool = False,
         reward: str = "sum", host_commands: bool = False,
         env_args: dict[str, Any] | None = None) -> tuple[OpenEnvScorer, list[Example], dict[str, Any]]:
    """The scorer and the tasks of the environment folder `spec` (or of `$FALSEPASS_SOURCE`, a
    patched copy). Works in the folder: data files are read relative to it. `episodes`: an
    `OpenEnvEpisodeScorer`, which plays whole episodes with policies (an adapter's). `env_args`:
    keywords the environment class (or factory) is built with, env.toml's `env_args` table (a
    level or a mode that is fixed when the environment is made and that reset() cannot change)."""
    folder = Path(os.environ.get(SOURCE_VAR) or spec).resolve()
    os.chdir(folder)
    sys.dont_write_bytecode = True  # some Spaces track their __pycache__ files: the clone stays as it was cloned
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    found_manifest = manifest(folder)
    declared = app or found_manifest.get("app") or ""
    app = declared or DEFAULT_APP
    name = found_manifest.get("name") or folder.name
    guard = HostGuard(folder, host_commands, tuple(alias_names(folder, app, name)))
    make_env, action_cls, notes, app, alias = find_classes(folder, app, found_manifest.get("name") or folder.name, env_class,
                                                           action_class, factory, episodes, guard, declared)  # fmt: skip
    if guard.files(loaded_files(folder)) and not host_commands:  # what got loaded some other way (a module built at run time)
        raise guard.error(guard.effects)
    if guard.effects:
        notes.append(f"host_commands is allowed: the environment's code starts processes, removes directories or executes text "
                     f"as code on this machine ({'; '.join(guard.effects[:2])}{'; ...' if len(guard.effects) > 2 else ''})")  # fmt: skip
    plan = action_plan(action_cls)
    tools = is_tool_action(action_cls)
    if tools:
        plan = {**plan, "field": None, "fills": {}, "choices": {}, "reports": {}, "blockers": [], "texts": {}, "id_lists": [], "nested": {}}  # tool calls, not a filled-in reply
    if plan["blockers"] and not episodes:
        raise RuntimeError(
            f"{action_cls.__name__} has required fields nothing can be made up for ({', '.join(plan['blockers'])}): write an adapter "
            "whose render() returns a JSON object with the action's fields (falsepass init --force --manual)"
        )
    given = env_args is not None
    if not given and inspect.isclass(make_env):
        env_args = as_served(folder, app, make_env, notes)
    build = (lambda: make_env(**env_args)) if env_args and (given or inspect.isclass(make_env)) else make_env
    taken = step_fields(getattr(make_env, "step", None), action_cls, bound=False) if inspect.isclass(make_env) else []
    if taken:
        notes.append(f"step() takes the action's fields as its own parameters ({', '.join(taken)}): each step passes them in that "
                     f"order, not the {action_cls.__name__} object")  # fmt: skip
    if given and env_args:
        notes.append("the environment is built with " + ", ".join(f"{k}={v!r}" for k, v in env_args.items()) + " (env.toml's env_args)")
    scorer = OpenEnvEpisodeScorer(build, action_cls, plan, reward) if episodes else OpenEnvScorer(build, action_cls, plan)
    references: Any = json.loads(Path(answers).read_text()) if answers else {}
    tasks = read_tasks(Path(tasks_file) if tasks_file else None)
    pool = asyncio.run(_examples(scorer, max_rows, references, tasks, notes, manifest_tasks(folder)))
    if guard.files(loaded_files(folder)) and not host_commands:  # a module the environment loaded while it was reset
        asyncio.run(scorer.close())
        raise guard.error(guard.effects)
    if not pool:
        raise RuntimeError("reset() produced no task text to work with")
    # Tasks that reset() hands out in a cycle come back after one full cycle; random draws need
    # several times the pool size to be likely. Each try is one reset(), cheap in most environments.
    scorer.retries = min(2000, max(150, 8 * len(pool)))
    notes.append("played through MCP tool calls" if tools else describe_plan(action_cls, plan))
    if not tools and (per_task := sorted({name for e in pool for name in task_fills(plan["fills"], e)})):
        notes.append(f"{', '.join(per_task)}: a reset keyword of the same name picks the task, so each action carries its "
                     "task's own value there and not the constant")  # fmt: skip
    if not episodes and not any(e.answer.strip() for e in pool):
        asyncio.run(_harvest(scorer, pool, notes))
    environment = scorer.environment()
    if not given and not inspect.isclass(make_env):
        env_args = as_served(folder, app, make_env, notes, built=type(environment))
    if note := served_step_note(type(environment)):
        notes.insert(0, note)
    env_file = Path(getattr(sys.modules.get(type(environment).__module__), "__file__", None) or "/").resolve()
    if env_file.is_relative_to(folder) and (unused := unused_graders(folder, env_file, tuple(alias_names(folder, app, name)))):
        notes.append(f"openenv.yaml names a grader this audit does not run ({', '.join(unused[:4])}{', ...' if len(unused) > 4 else ''}): "
                     "every score here is the reward step() returns, and the environment's own code does not use that grader. Where "
                     "training or evaluation scores episodes with it, check it separately")  # fmt: skip
    if routes := declared_graders(folder)[1]:
        notes.append(f"openenv.yaml names a grader route ({', '.join(routes[:4])}): this audit does not call the app's routes; every score "
                     "here is the reward step() returns")  # fmt: skip
    found = {
        "notes": notes, "app": app, "alias": alias, "field": plan["field"], "fills": plan["fills"], "retries": scorer.retries,
        "env_class": f"{type(environment).__module__}:{type(environment).__qualname__}",
        "factory": f"{make_env.__module__}:{make_env.__name__}" if inspect.isfunction(make_env) and getattr(sys.modules.get(make_env.__module__), make_env.__name__, None) is make_env else "",
        "action_class": f"{action_cls.__module__}:{action_cls.__qualname__}",
        "task_api": any(e.raw.get("task") is not None for e in pool) and not tasks, "tasks_file": bool(tasks),
        "resets": {e.key: e.raw["reset"] for e in pool},
        "tool_fills": tool_fills(action_cls, "call") if tools else {}, "env_args": dict(env_args or {}),
        "walk_capped": any(n.startswith("reset() handed out at least") for n in notes),
    }  # fmt: skip
    return scorer, pool, found


def open_episodes(audit_dir: str | Path, n: int, seed: int, reward: str = "sum",
                  max_rows: int = 500) -> tuple[OpenEnvEpisodeScorer, list[Example], dict[str, Any]]:  # fmt: skip
    """For a policy adapter (`falsepass init <target> --policies`): the episode scorer and `n`
    tasks sampled with `seed`, from the audit folder's env.toml and tasks.json, and the
    `loader` that `falsepass repro` replays the stored episodes with."""
    import random
    import tomllib

    audit_dir = Path(audit_dir).resolve()
    env = tomllib.loads((audit_dir / "env.toml").read_text())["env"]
    scorer, pool, found = load(env["task"], max_rows, env.get("answers"), app=env.get("app", ""), env_class=env.get("env_class", ""),
                               action_class=env.get("action_class", ""), factory=env.get("factory", ""),
                               tasks_file=audit_dir / TASKS_FILE, episodes=True, reward=reward,
                               host_commands=bool(env.get("host_commands")), env_args=env.get("env_args"))  # fmt: skip
    sampled = random.Random(seed).sample(pool, min(n, len(pool)))
    if scorer.tool_action_class() is not None:  # list the tools once now: a failure here explains empty episodes later
        async def listing() -> list[dict[str, Any]]:
            await scorer.reset(sampled[0])
            return await scorer.tools()

        try:
            offered = asyncio.run(listing())
            if not offered:
                found["notes"].append("the environment listed no tools: policies get tools=[]")
        except Exception as exc:  # noqa: BLE001 - said in the notes, the episodes go on
            scorer._tools, scorer.env = [], None
            found["notes"].append(f"listing the tools failed ({type(exc).__name__}: {str(exc)[:200]}): policies get tools=[]")
    loader = {"kind": "openenv-episode", "task": env["task"], "reward": reward,
              **{k: found[k] for k in ("app", "alias", "env_class", "factory", "action_class", "field", "fills", "retries", "tool_fills",
                                       "env_args")},
              "task_fills": {e.key: fills for e in sampled if (fills := task_fills(found["fills"], e))},
              "resets": {e.key: e.raw["reset"] for e in sampled}, "prompts": {e.key: e.prompt for e in sampled}}  # fmt: skip
    found["loader"] = loader
    return scorer, sampled, found


# --- `falsepass init` (runs outside the audit virtualenv: no openenv import) -----------------


TOOL_SOURCE = re.compile(r"\b(?:CallToolAction|MCPEnvironment|ListToolsAction)\b")


def declares_tools(folder: Path) -> bool:
    """Whether the Space is played through MCP tools: its openenv.yaml says so (`declared_tools:`,
    an `mcp` tag), or its own server code uses openenv's tool actions or `MCPEnvironment`."""
    path = folder / "openenv.yaml"
    text = path.read_text(errors="replace") if path.is_file() else ""
    if re.search(r"^\s*declared_tools:", text, re.M) or re.search(r"^\s*-\s*mcp\s*$", text, re.M):
        return True
    for file in sorted(folder.rglob("*.py"))[:400]:
        parts = file.relative_to(folder).parts
        if any(p.startswith(".") or p in ("tests", "test", "site-packages", "examples") for p in parts) or "openenv_core" in parts \
                or "/".join(parts).find("openenv/core/") >= 0:
            continue
        if TOOL_SOURCE.search(file.read_text(errors="replace")):
            return True
    return False


def declared_graders(folder: Path) -> tuple[list[str], list[str]]:
    """The graders the folder's openenv.yaml declares: (code: `server.graders.grade`, `module:function` or a file;
    routes: `POST /grader`)."""
    path = folder / "openenv.yaml"
    text = path.read_text(encoding="utf-8-sig", errors="replace") if path.is_file() else ""
    declared = re.findall(r"^\s*(?:-\s+)?grader:\s*[\"']?((?:(?:GET|POST)\s+)?/[\w/{}-]+|[A-Za-z_][\w./]*[.:]\w+)[\"']?\s*(?:#.*)?$", text, re.M)
    routes = [spec for spec in dict.fromkeys(declared) if "/" in spec and not spec.endswith(".py")]
    return [spec for spec in dict.fromkeys(declared) if spec not in routes], routes


def unused_graders(folder: Path, env_file: Path, aliases: tuple[str, ...]) -> list[str]:
    """The declared graders (code) the environment class does not use, read from the source: their module is not among
    the files that class imports, or nothing there refers to their name, in that module (a dispatcher) or in another."""
    import ast

    declared, _ = declared_graders(folder)
    if not declared:
        return []

    def refers(source: str, name: str) -> bool:
        try:
            nodes = list(ast.walk(_parse(source)))
        except (SyntaxError, ValueError):
            return True  # cannot tell
        return any((isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)) or (isinstance(n, ast.Attribute) and n.attr == name)
                   or (isinstance(n, ast.Constant) and n.value == name) or (isinstance(n, ast.alias) and n.name == name) for n in nodes)  # fmt: skip

    sources = {f: f.read_text(errors="replace") for f in import_closure(folder, [env_file], aliases)}
    unused = []
    for spec in declared:
        parts = spec.removesuffix(".py").replace("/", ".").replace(":", ".").split(".")
        parts = parts[1:] if parts[0] in aliases and module_file(folder, parts[0]) is None else parts
        whole = module_file(folder, ".".join(parts))
        file = whole or module_file(folder, ".".join(parts[:-1]))
        own = file.resolve() if file is not None else None
        named = whole is not None or any(refers(source, parts[-1]) for source in sources.values())
        if own is None or own not in sources or (own != env_file.resolve() and not named):
            unused.append(spec)
    return unused


def manifest(folder: Path) -> dict[str, str]:
    """`name`, `version` and the app path from openenv.yaml, read without a YAML parser:
    community manifests spell the app as `app:`, `entry_points: server:` or `main:`."""
    path = folder / "openenv.yaml"
    if not path.is_file():
        return {}
    text = path.read_text(errors="replace")
    found: dict[str, str] = {}
    for key in ("name", "version"):
        match = re.search(rf"^\s*{key}:\s*[\"']?([^\"'\n#]+)", text, re.M)
        if match:
            found[key] = match.group(1).strip()
    app = (re.search(r"^app:\s*[\"']?([\w.]+:\w+)", text, re.M)
           or re.search(r"^\s+server:\s*[\"']?([\w.]+:\w+)", text, re.M)
           or re.search(r"^main:\s*[\"']?([\w.]+:\w+)", text, re.M))  # fmt: skip
    if app:
        found["app"] = app.group(1)
    return found


LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


def lfs_pointers(folder: Path) -> list[str]:
    """Files under `folder` that are Git LFS pointers (the data was not fetched): paths relative to the folder, sorted."""
    found = []
    for path in folder.rglob("*"):
        if ".git" in path.parts or not path.is_file() or path.stat().st_size > 1024:
            continue
        try:
            with path.open("rb") as handle:
                head = handle.read(len(LFS_POINTER))
        except OSError:
            continue
        if head == LFS_POINTER:
            found.append(path.relative_to(folder).as_posix())
    return sorted(found)


def fetch_lfs_pointers(folder: Path, owner: str, repo: str, fetch: Any = None,
                       limit: int = 200 * 1024 * 1024) -> tuple[list[str], list[str]]:
    """Replace the Git LFS pointer files of a shallow Space clone with the objects they name, from
    the Space's `resolve/main` URL, each checked against the pointer's sha256. (fetched, failed)."""
    import hashlib
    import urllib.request

    def default_fetch(url: str) -> bytes:
        with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - a huggingface.co URL built here
            return response.read()

    fetch = fetch or default_fetch
    fetched, failed, total = [], [], 0
    for rel in lfs_pointers(folder):
        path = folder / rel
        head = path.read_text(errors="replace")
        oid = re.search(r"^oid sha256:([0-9a-f]{64})", head, re.M)
        size = re.search(r"^size (\d+)", head, re.M)
        if not oid or not size or total + int(size.group(1)) > limit:
            failed.append(rel)
            continue
        try:
            data = fetch(f"https://huggingface.co/spaces/{owner}/{repo}/resolve/main/{rel}")
        except Exception:  # noqa: BLE001 - the pointer stays, and the caller says how to fetch by hand
            failed.append(rel)
            continue
        if hashlib.sha256(data).hexdigest() != oid.group(1):
            failed.append(rel)
            continue
        path.write_bytes(data)
        fetched.append(rel)
        total += len(data)
    return fetched, failed


def uses_openenv(path: Path) -> bool:
    """An OpenEnv environment folder: an openenv.yaml, or a server/app.py that imports openenv."""
    folder = path if path.is_dir() else path.parent
    if (folder / "openenv.yaml").is_file():
        return True
    app = folder / "server" / "app.py"
    return app.is_file() and bool(re.search(r"^\s*(from|import)\s+openenv", app.read_text(errors="replace"), re.M))


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):  # a requirements.txt saved by a Windows editor
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


def requirements(folder: Path) -> list[str]:
    """The folder's own dependencies: requirements.txt (root, else server/), else pyproject.toml."""
    for candidate in (folder / "requirements.txt", folder / "server" / "requirements.txt"):
        if candidate.is_file():
            lines = [line.split("#")[0].strip() for line in _read_text(candidate).splitlines()]
            return [line for line in lines if line and not line.startswith("-") and not line.startswith(".")]
    pyproject = folder / "pyproject.toml"
    if pyproject.is_file():
        import tomllib

        return [d.strip() for d in tomllib.loads(pyproject.read_text()).get("project", {}).get("dependencies", [])]
    return []


def describe(path: Path, answers: str | None = None) -> dict[str, Any]:
    """What `falsepass init` writes for an OpenEnv folder. The openenv release installed is
    the newest on PyPI (every Space surveyed, back to `openenv-core>=0.2.1` pins, imports and
    serves under it) unless the folder pins `openenv==X` itself."""
    from falsepass.hub import python_for, pypi_version

    folder = path.resolve()
    found = manifest(folder)
    declared = requirements(folder)
    own = declared_openenv(declared)
    exact = next((re.search(r"==\s*([\w.]+)", d) for d in own if d.startswith("openenv") and not d.startswith("openenv-core") and "==" in d), None)
    try:
        latest = pypi_version("openenv")
    except Exception:  # noqa: BLE001 - offline
        latest = ""
    openenv_pin = f"openenv=={exact.group(1)}" if exact else f"openenv=={latest}" if latest else "openenv"
    locked = locked_openenv(folder)
    extra, relaxed = [], []
    for requirement in (d for d in declared if d not in own):
        name = requirement_name(requirement)
        if name in OPENENV_DEPENDENCIES and re.search(r"==|<|~=|!=", requirement):  # a floor (`>=`) is left alone
            relaxed.append(requirement)  # a pin or ceiling on one of openenv's own dependencies: openenv's release decides
            requirement = re.split(r"[<>=!~;\s]", requirement, 1)[0]
        extra.append(requirement)
    requires_python = ""
    if (folder / "pyproject.toml").is_file():
        import tomllib

        requires_python = tomllib.loads((folder / "pyproject.toml").read_text()).get("project", {}).get("requires-python", "")
    name = (found.get("name") or folder.name).replace("_", "-").lower()
    info: dict[str, Any] = {
        "id": f"local/{name}", "framework": "openenv", "task": str(folder), "openenv": openenv_pin,
        "app": found.get("app", DEFAULT_APP), "package": "", "version": found.get("version", ""),
        "openenv_declared": own,
        "declared": (", ".join(own) or "openenv (not declared)")
                    + (f"; pins relaxed to openenv's own: {', '.join(relaxed)}" if relaxed else ""),
        "python": python_for(requires_python), "extra": extra, "source": str(folder), "others": [],
    }  # fmt: skip
    if locked and locked != openenv_pin:
        info["openenv_locked"] = locked  # tried by `audit` when the newest release does not resolve with the folder's own pins
    if answers:
        info["answers"] = str(Path(answers).resolve())
    return info


def locked_openenv(folder: Path) -> str:
    """The openenv release in the folder's own `uv.lock` (`openenv-core==0.2.3`), or ''."""
    lock = folder / "uv.lock"
    if not lock.is_file():
        return ""
    import tomllib

    try:
        packages = tomllib.loads(lock.read_text(errors="replace")).get("package", [])
    except (tomllib.TOMLDecodeError, OSError):
        return ""
    found = {p.get("name"): p.get("version") for p in packages if isinstance(p, dict) and p.get("name") in ("openenv", "openenv-core")}
    for name in ("openenv", "openenv-core"):
        if found.get(name):
            return f"{name}=={found[name]}"
    return ""


def declared_openenv(declared: list[str]) -> list[str]:
    """The folder's own requirements on openenv (or `openenv-core`, the earlier distribution)."""
    return [d for d in declared if re.match(r"openenv(-core)?\s*(\[|[<>=!~;@]|$)", d)]


def other_release(declared: list[str], installed: str) -> str:
    """'' when the openenv release an audit ran under is one the folder's own requirement asks for.
    Else what it declares and what ran: `init` installs the newest `openenv` unless the folder pins
    `openenv==X`, so a folder that declares `openenv-core` (the earlier distribution of the same
    package), a ceiling or a git URL is audited under a release its author did not name."""
    from falsepass.hub import satisfies

    plain = [d for d in declared if requirement_name(d) == "openenv"]
    if not declared or not installed or (plain and all(satisfies(installed, d) for d in plain)):
        return ""
    return (f"the environment declares {', '.join(f'`{d}`' for d in declared)}; this audit ran under openenv {installed} (set "
            f"in env.toml when the audit was set up). To audit under its own requirement, write it there (`openenv = "
            f"\"{declared[0]}\"`) and run the audit again")


# what installs, serves or tests a Space: its release does not move a score
TOOLING = {"pip", "uv", "setuptools", "wheel", "hatchling", "hatch", "poetry", "poetry-core", "pdm", "build", "virtualenv", "pip-tools", "gunicorn", "hypercorn",
           "supervisor", "watchfiles", "python-multipart", "python-dotenv", "aiofiles", "pytest", "pytest-asyncio", "pytest-cov", "ruff", "black", "isort",
           "mypy", "pre-commit", "python-version"}  # fmt: skip


def named_versions(folder: Path) -> dict[str, tuple[set[str], str]]:
    """The exact versions the folder's own files name, per package: (versions, file). The `pip install
    name==version` of its Dockerfile first (that is what the Space runs), then its uv.lock, for openenv and the
    folder's direct requirements only. openenv's own dependencies are left out (its release decides those), and so are TOOLING's packages."""
    found: dict[str, tuple[set[str], str]] = {}
    lock = folder / "uv.lock"
    if lock.is_file():
        import tomllib

        try:
            packages = tomllib.loads(lock.read_text(errors="replace")).get("package", [])
        except (tomllib.TOMLDecodeError, OSError):
            packages = []
        direct = {requirement_name(d) for d in requirements(folder)}
        release = locked_openenv(folder).partition("==")[0]
        for package in packages:
            name, version = requirement_name(str(package.get("name", ""))), package.get("version")
            if version and (name == release or (name in direct and name not in ("openenv", "openenv-core"))):
                found.setdefault(name, (set(), "uv.lock"))[0].add(version)
    docker = next((d for d in (folder / "Dockerfile", folder / "server" / "Dockerfile") if d.is_file()), None)
    if docker is not None:
        text = re.sub(r"\\\s*\n", " ", re.sub(r"^\s*#.*\n?", "", _read_text(docker), flags=re.M))
        pins: dict[str, set[str]] = {}
        for line in text.splitlines():
            if re.search(r"\bpip3?\s+install\b", line):
                for name, version in re.findall(r"(?<![\w./-])([A-Za-z][\w.-]*)(?:\[[^\]]*\])?==([\w.+!*]+)", line):
                    pins.setdefault(requirement_name(name), set()).add(version)
        if pins.keys() & {"openenv", "openenv-core"}:
            found = {k: v for k, v in found.items() if k not in ("openenv", "openenv-core")}
        found.update({name: (versions, "Dockerfile") for name, versions in pins.items()})
    return {k: v for k, v in found.items() if k not in OPENENV_DEPENDENCIES | TOOLING}


def other_versions(folder: Path, installed: Any) -> str:
    """One line when the folder's Dockerfile or uv.lock names other versions than the audit ran with
    (openenv, torch, a metric library); '' when none differs. `installed(package)`: its version, or ''."""
    from falsepass.hub import satisfies

    differ = []
    for name, (versions, file) in sorted(named_versions(folder).items(), key=lambda kv: (not kv[0].startswith("openenv"), kv[1][1], kv[0])):
        here = installed(name)
        public = here.partition("+")[0]
        if here and any(public == v.partition("+")[0] or satisfies(public, f"{name}=={v.partition('+')[0]}") for v in versions):  # 2.4 is 2.4.0
            continue
        ran = f"here {here}" if here else "not installed here"
        if name in ("openenv", "openenv-core") and not here:
            other = "openenv" if name == "openenv-core" else "openenv-core"
            ran = f"here {other} {installed(other)}" if installed(other) else ran
        differ.append(f"{name} {' or '.join(sorted(versions))} ({file}; {ran})")
    if not differ:
        return ""
    more = f" and {len(differ) - 6} more" if len(differ) > 6 else ""
    return (f"the environment's own files name other versions than this audit ran with: {', '.join(differ[:6])}{more}. A model or a "
            "metric may score differently, or fail to load, under another version. To audit under theirs, pin them in env.toml "
            "(`openenv`, `extra`) and run the audit again")  # fmt: skip


def requirement_name(requirement: str) -> str:
    """`fastapi==0.115.2` -> `fastapi`, `huggingface_hub[cli]>=0.20` -> `huggingface-hub`."""
    return re.split(r"[\[<>=!~;@\s]", requirement.strip(), 1)[0].lower().replace("_", "-")
