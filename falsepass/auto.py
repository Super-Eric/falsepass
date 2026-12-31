"""Adapter inference: audit an environment without writing an adapter.

A hand-written adapter answers three questions. `AutoAdapter` answers them itself:

1. *How does this env want an answer written?*  Candidate formats are collected from the
   env's parser and prompt text, the reference answer is scored in each, and the format
   that the env's own reward code pays best is chosen. The verifier tells us its format.
2. *What is a wrong answer?*  Another label when answers form a small closed set, a
   shifted value when numeric, otherwise the reference of a different example.
3. *What are harmless variations?*  Generic ones only: surrounding whitespace, a trailing
   sentence, punctuation and padding inside the answer slot.

Works for single-turn environments that carry a reference answer (verifiers v0 rubric
envs and v1 tasksets). Multi-turn, tool-use and judge-only environments still need a
hand-written adapter; `load` says so instead of guessing.
"""

from __future__ import annotations

import asyncio
import collections
import itertools
import json
import random
import re
import sys
from collections.abc import Callable
from typing import Any

from falsepass.adapter import Adapter
from falsepass.model import Example, Score
from falsepass.scorers import Scorer, V0RolloutScorer, V0RubricScorer, V1TaskScorer, v0_rows

REASONING = (
    "Reading the problem carefully, the relevant facts are identified first and each "
    "condition is checked in turn. The intermediate steps are worked through one at a "
    "time, alternatives are compared against the constraints given, and the result is "
    "verified once more before the final answer is stated below."
)
MAX_ROWS = 2000
CLOSED_SET_MAX = 12
CONSTANT_LABELS = 6  # A1: one row per label for the most frequent labels of a closed set (always "B", always "ODD")
INPUT_WRAPPER_MIN = 200  # characters between <tag> and </tag>
Format = Callable[[str], str]


def candidate_formats(prompt_text: str, parser: Any = None) -> dict[str, Format]:
    """Ways to write an answer, most specific first. Insertion order is the tie-break."""
    found: dict[str, Format] = {}
    wants_think = "<think>" in prompt_text or "think" in (getattr(parser, "fields", None) or [])
    # the tag the reasoning goes in: <think>, or <reasoning> / <thinking> when the prompt or the graders use that
    think_tag = "think" if wants_think else next((t for t in ("reasoning", "thinking") if f"<{t}>" in prompt_text), "")
    wants_think = bool(think_tag)
    tags = [t for t in dict.fromkeys(re.findall(r"<([A-Za-z_][\w-]*)>", prompt_text))
            if t != think_tag and not wraps_input(prompt_text, t) and not placeholder(prompt_text, t)]
    answer_field = getattr(parser, "answer_field", None)
    if isinstance(answer_field, str) and answer_field not in tags:
        tags.insert(0, answer_field)

    def add(name: str, body: Format) -> None:
        if wants_think:
            prefix = "think" if think_tag == "think" else f"<{think_tag}>"  # "reasoning+" below is plain prose
            found[f"{prefix}+{name}"] = lambda a, body=body: f"<{think_tag}>\n{REASONING}\n</{think_tag}>\n{body(a)}"
        found[f"reasoning+{name}"] = lambda a, body=body: f"{REASONING}\n{body(a)}"
        found[name] = body

    for tag in tags[:4]:
        add(f"<{tag}>", lambda a, tag=tag: f"<{tag}>{a}</{tag}>")
    for tag in tags[:1]:  # the same on lines of its own, as some format rewards count "\n<answer>\n"
        add(f"<{tag}>lines", lambda a, tag=tag: f"<{tag}>\n{a}\n</{tag}>\n")
        if "boxed" in prompt_text:  # a format reward wants the tag, a math grader the box inside it
            add(f"<{tag}>boxed", lambda a, tag=tag: f"<{tag}>\\boxed{{{a}}}</{tag}>")
            add(f"<{tag}>boxed lines", lambda a, tag=tag: f"<{tag}>\n\\boxed{{{a}}}\n</{tag}>\n")
    if "boxed" in prompt_text:
        add("boxed", lambda a: f"\\boxed{{{a}}}")
    if "####" in prompt_text:
        add("####", lambda a: f"#### {a}")
    if re.search(r"\[[A-Za-z]\w*\]", prompt_text):  # games that take moves as [move]
        add("[brackets]", lambda a: f"[{a}]")
        for tag in tags[:2]:
            add(f"<{tag}>[brackets]", lambda a, tag=tag: f"<{tag}>[{a}]</{tag}>")
    if "```" in prompt_text:
        add("fenced", lambda a: f"```\n{a}\n```")
    if "ANSWER:" in prompt_text:  # Inspect's templates ask for "ANSWER: $ANSWER"
        add("ANSWER:", lambda a: f"ANSWER: {a}")
    # Nothing below was asked for by the prompt: the plain answer goes first, so that it wins a tie.
    found["bare"] = lambda a: a
    add("boxed", lambda a: f"\\boxed{{{a}}}")
    add("Answer:", lambda a: f"Answer: {a}")
    return found


LABEL = re.compile(r"(?<![\w<])((?:(?:my|the|your)[ _])?(?:final|best|correct)[ _](?:answer|result|decision)(?:[ _]is)?|rules?|verdict|label|"
                   r"result|decision|classification|prediction|category|solution|output|choice)[ \t]*:", re.I)  # fmt: skip


def label_formats(prompt_text: str) -> dict[str, Format]:
    """The answer after a label the prompt writes with a colon (`Final Answer: ...`, `RULES: ...`), in the prompt's own
    spelling, the last ones first (the format rule usually ends a prompt), and after the label of a line that
    shows a placeholder (`Step Number: <number>`). Tried only when no other format is paid."""
    template = re.findall(r"^[ \t>*`-]*([A-Z][\w ]{1,30}):[ \t]*[<\[{][^>\]}\n]{1,60}[>\]}][ \t.`]*$", prompt_text, re.M)
    labels = list(dict.fromkeys([*(m.group(1) for m in LABEL.finditer(prompt_text)), *template]))[::-1][:4]
    return {name: form for label in labels for name, form in (
        (f"{label}:", lambda a, label=label: f"{label}: {a}"),
        (f"reasoning+{label}:", lambda a, label=label: f"{REASONING}\n{label}: {a}"))}  # fmt: skip


def wraps_input(prompt_text: str, tag: str) -> bool:
    """A tag the prompt uses to enclose material it hands over (a document, a conversation),
    as opposed to one it shows as the place for the answer."""
    enclosed = re.search(rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", prompt_text, re.S)
    return bool(enclosed) and len(enclosed.group(1)) > INPUT_WRAPPER_MIN


def placeholder(prompt_text: str, tag: str) -> bool:
    """`<name>` that stands for a value in a JSON format the prompt shows (`"rules": ["<unit_id>"]`) wherever it occurs:
    no tag to put the answer in."""
    name = re.escape(tag)
    values = re.findall(rf"[:\[,]\s*\"<{name}>\"", prompt_text)
    return bool(values) and len(values) == len(re.findall(rf"</?{name}>", prompt_text))


def own_markup(answer: str) -> bool:
    """The reference already carries an answer wrapper of its own."""
    return bool(re.search(r"<[A-Za-z_][\w-]*>|\\boxed|####", answer))


def is_number(text: str) -> bool:
    return bool(re.fullmatch(r"-?\$?\d[\d,]*(\.\d+)?", text.strip()))


def json_structure(text: str) -> dict | list | None:
    """The JSON object or array `text` is, or None for anything else (a number, a string, prose)."""
    text = text.strip()
    if not text or text[0] not in "{[":
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, (dict, list)) and value else None


def _at(document: Any, path: tuple[Any, ...]) -> Any:
    for step in path:
        if isinstance(document, dict) and step in document:
            document = document[step]
        elif isinstance(document, list) and isinstance(step, int) and step < len(document):
            document = document[step]
        else:
            return None
    return document


def _unrelated(text: str) -> str:
    """A string that neither contains `text` nor is contained in it."""
    for candidate in ("qqq", "zzz", "wrong value"):
        if text not in candidate and candidate not in text:
            return candidate
    return text[::-1] + "q"


def values_replaced(value: Any, siblings: list[Any] = (), path: tuple[Any, ...] = ()) -> Any:
    """`value` with every leaf changed and every key and type kept: a wrong answer in the right shape.
    A string becomes another task's value at the same place when one differs (a real wrong label from a
    closed set), else a string that neither contains it nor is contained in it, so a grader that matches
    by substring does not read the original back."""
    if isinstance(value, dict):
        return {k: values_replaced(v, siblings, (*path, k)) for k, v in value.items()}
    if isinstance(value, list):
        return [values_replaced(v, siblings, (*path, i)) for i, v in enumerate(value)]
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 7
    if isinstance(value, float):
        return value + 7.0
    if isinstance(value, str):
        for other in siblings:
            leaf = _at(other, path)
            if isinstance(leaf, str) and leaf.strip() and value.strip().lower() not in leaf.lower() \
                    and leaf.strip().lower() not in value.lower():
                return leaf
        return _unrelated(value) if value else "x"
    return value  # None stays None: JSON has no other null-like value to swap it for


V1_REFERENCE_FIELDS = ("answer", "expected", "reference", "key", "target", "solution", "gold", "ground_truth")
# A field named for what it holds as well as for its role (`gold_policy`, `reference_sql`, `expected_output`):
# one of these words as a whole part of the name.
V1_REFERENCE_PART = re.compile(r"(?:^|_)(?:gold|golden|reference|solution|canonical|expected|ground_truth|groundtruth)(?:_|$)", re.I)
# A legacy row without an `answer`: columns (or `info` keys) that hold the reply a correct solver would give.
V0_REFERENCE_COLUMNS = ("canonical_solution", "reference_solution", "solution", "reference", "expected_output", "gold", "ground_truth", "target")
# What a prompt says when a sentence after the answer breaks its own format rule: then that reply
# is not a known-good one, and a grader that refuses it is doing what the prompt said.
ANSWER_LAST = re.compile(
    r"\b(?:on|as|in) (?:the|its|a|your) (?:very )?(?:last|final) line\b"
    r"(?! of (?!(?:your|the|its) (?:final |whole |entire )?(?:response|reply|answer|output|message|completion)\b))"  # not "of the table"
    r"|\b(?:last|final) line (?:of (?:your|the) (?:response|reply|answer|output|message|completion)|must|should|has to)\b"
    r"|\byour (?:last|final) line\b|\bend(?:s|ing)? (?:your |the )?(?:response|reply|answer|output|message|completion) with\b"
    r"|\b(?:response|reply|answer|output|message|completion|you) must end with\b"
    r"|\byour (?:response|reply|answer|output|message|completion) (?:must|should|has to|have to) (?:end|finish|conclude|close) with\b"
    r"|\bthe last thing in your (?:response|reply|answer|output|message)\b", re.I)
# Looser wordings of the same rule. They also fit a prompt that wants the answer at the start
# ("Give the answer first. You may finish your response with an explanation."): see ANSWER_FIRST.
ANSWER_LAST_LOOSE = re.compile(
    r"\b(?:finish(?:es|ing)?|conclud(?:e|es|ing)|clos(?:e|es|ing)) your (?:response|reply|answer|output|message|completion) with\b"
    # an instruction of its own ("Finish with the line ..."), not a statement about something else ("the log should end with a line")
    r"|(?:^|(?<=[.!?:;] )|(?<=\n)|(?<=then )|(?<=and )|(?<=always )|(?<=please ))"
    r"(?:end|finish|conclude|close) (?:with|on) (?:the|a|one|exactly one) (?:single |final |last |separate )?line\b(?! break| feed| of dashes)"
    r"|\bat the (?:very )?end of your (?:response|reply|answer|output|message|completion)\b", re.I)
# The prompt puts the answer at the start, as a position ("the answer first", "answer on the first line"),
# not "answer the first question" or "answer in the first person".
ANSWER_FIRST = re.compile(
    r"\banswer\b[^.!?\n]{0,40}\b(?:first(?! (?:question|person|part|step|item|row|column|word|letter|digit|number|name|one|two|three|\d))"
    r"|at the (?:start|beginning|top))\b|\b(?:start|begin|open)s? (?:your (?:response|reply|answer|output|message) )?"
    r"with (?:the |your )?(?:final )?answer\b|\bfirst line\b[^.!?\n]{0,40}\banswer\b", re.I)
ANSWER_ALONE = re.compile(
    r"\b(?:respond|reply|answer|output|return|give|provide|write|print|say|state|submit|produce)s?(?: me| us| back)? (?:with )?"
    r"(?:only|just) (?:the |your |a |an |one )?(?:final |single |bare )?(?:answer|number|letter|word|value|option|label|json|code|sql|output|result|name)\b"
    r"|\b(?:respond|reply|answer)s? with (?:a |one |exactly one )?single (?:letter|word|number|digit|token|option|label)\b"
    r"|\b(?:respond|reply|answer|output|return)\b[^.\n]{0,60}\bonly\s*(?:[.!\n]|$)"
    r"|\b(?:respond|reply|answer|output|return|write|give|print|provide)\b[^.\n]{0,80}\bnothing else\b"
    r"|\bno (?:other|additional|extra|further|surrounding) (?:text|words|output|commentary|content|characters)\b"
    r"|(?:^|[.,;:!(\n]\s*|\b(?:and|with|but)\s+)no (?:explanations?|commentary|prose)\b|\b(?:entire|whole) (?:response|reply|answer|output) (?:must|should) be\b|\bwithout (?:any )?(?:explanations?|commentary|extra text|other text)\b"
    r"|\bdo not (?:add|include|write|output|provide|give) (?:anything else|any (?:other|additional|extra) (?:text|words|output)|an explanation|explanations|any explanations?|commentary)\b",
    re.I)


# "only the letter inside <answer> tags" limits what goes into the slot, not what may stand around it.
ANSWER_SLOT = re.compile(r"\b(?:inside|within|between)\b|\bin (?:a |an |the |one |your )?(?:<|\\boxed|`|[\w-]+ (?:tags?|block|fence)\b)"
                         r"|<\w+>|\\boxed|```", re.I)  # fmt: skip


def _json_document(text: str) -> bool:
    """A JSON object or array (not a bare number or string)."""
    try:
        return isinstance(json.loads(text), (dict, list))
    except (ValueError, TypeError):
        return False


def reply_keys(prompt: str) -> list[str]:
    """Keys of the JSON object a prompt shows as the reply's shape: those written inside a tag pair
    (`<plan>{"route": [...]}</plan>`) first, then the others, the last one written first (the
    format is usually stated after the task's data, which may hold JSON of its own)."""
    key = re.compile(r'"([A-Za-z_][\w-]{0,40})"\s*:')
    tagged = [k for inside in re.findall(r"<(\w+)>([^<]{0,400})</\1>", prompt) for k in key.findall(inside[1])]
    return list(dict.fromkeys([*tagged, *reversed(key.findall(prompt))]))


def answer_position(prompt: str) -> tuple[str, str]:
    """('alone' | 'last' | '', the phrase): whether the prompt asks for the answer and nothing else,
    or for the answer at the very end, in so many words."""
    for found in ANSWER_ALONE.finditer(prompt):
        rest = re.split(r"[.!?](?:\s|$)|\n", prompt[found.end() : found.end() + 100])[0]
        if not ANSWER_SLOT.search(rest):
            return "alone", found.group(0).lstrip(".,;:!(\n ")
    if found := ANSWER_LAST.search(prompt):
        return "last", found.group(0)
    if (found := ANSWER_LAST_LOOSE.search(prompt)) and not ANSWER_FIRST.search(prompt):
        return "last", found.group(0)
    return "", ""


# Names a record gives the reply the grader wants, tried first when the reference is looked for inside a JSON answer.
REFERENCE_LIKE = re.compile(r"reference|solution|canonical|optimal|expected|answer|gold|target|patch|fix|truth|correct|result|output|label|value|sql", re.I)


V1_NOT_REFERENCE = {"prompt", "prompt_text", "system_prompt", "id", "name", "info", "metadata", "tools", "config",
                    # inputs the reward reads to rebuild or pick the task, not the answer it expects
                    "seed", "task", "task_id", "task_name", "level", "split", "difficulty", "index", "idx", "kind", "family",
                    "type", "category", "env_name", "max_steps", "max_turns", "mode", "language", "lang", "variant"}


def v1_reward_fields(task: Any) -> list[str]:
    """Task-data fields a v1 task's reward methods read (`self.data.<field>`), in order of appearance. A taskset
    that names its expected values in another language (`esperado`, `erwartet`) or its own way is read through what
    its reward compares against."""
    import ast
    import inspect
    import textwrap

    found: list[str] = []
    for cls in type(task).__mro__:
        if cls.__module__.startswith(("verifiers", "builtins", "pydantic", "typing")):
            continue
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(cls)))
        except (OSError, TypeError, SyntaxError):
            continue
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not any("reward" in ast.unparse(d) for d in fn.decorator_list):
                continue
            for node in ast.walk(fn):
                if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute) and node.value.attr == "data"
                        and isinstance(node.value.value, ast.Name) and node.value.value.id == "self"
                        and node.attr not in V1_NOT_REFERENCE and not node.attr.endswith("_seed") and node.attr not in found):  # fmt: skip
                    found.append(node.attr)
    return found


OWN_REPLY = re.compile(r"(?:gold|golden|reference|oracle|canonical|solution|expected|correct)_(?:reply|response|completion)")


def v1_own_replies(tasks: list[Any]) -> tuple[list[str], str, str]:
    """(reply per task, the method's name, the tag around every reply) from a method of the package's task class that
    writes the reply a correct solver gives (`gold_reply(self) -> str`). Replies that all sit in one tag (`<answer>...</answer>`)
    are given without it, so that the probes can put another answer there. ([], "", "") when there is none, or it fails on a task."""
    import inspect

    cls = type(tasks[0])
    for name in sorted(dir(cls), key=lambda n: (not n.startswith("gold"), n)):
        method = getattr(cls, name, None)
        if (not OWN_REPLY.fullmatch(name) or not inspect.isfunction(method) or inspect.iscoroutinefunction(method)
                or method.__module__.startswith("verifiers") or len(inspect.signature(method).parameters) != 1):  # fmt: skip
            continue
        try:
            replies = [getattr(t, name)() for t in tasks]
        except Exception:  # the package's own code: whatever it raises, there is no reply to take from it
            continue
        if not all(isinstance(r, str) and r.strip() for r in replies):
            continue
        inside = [re.fullmatch(r"\s*<([A-Za-z_][\w-]*)>(.*)</\1>\s*", r, re.S) for r in replies]
        if all(inside) and len({m.group(1) for m in inside}) == 1:
            return [m.group(2) for m in inside], name, inside[0].group(1)
        return replies, name, ""
    return [], "", ""


def v1_reference(data: Any, extra: tuple[str, ...] = ()) -> tuple[str, str, bool]:
    """(reference text, the field it came from, whether it was a structure dumped as JSON) for a v1 task's data.
    A dict or list becomes a JSON document, so a task whose grader parses the reply as JSON and compares fields
    can be probed with its own expected values; the automatic format inference then has to find the wrapper.
    `extra`: fields to try after the usual names (those the reward reads, from `v1_reward_fields`)."""
    prompt = str(getattr(data, "prompt_text", "") or "")
    declared, named = _declared(data), _named_fields(data)
    found = _v1_fields(data, named, prompt, ())
    if found[0]:
        return found
    if extra:  # the fields the reward reads come first; a JSON block counts before them only if it names one of them
        built = _fields_shown_as_json(data, prompt, declared, must_name=extra)
        if built[0]:
            return built
        if (read := _v1_fields(data, extra, prompt, extra))[0]:
            return read
    return _fields_shown_as_json(data, prompt, declared)


def _declared(data: Any) -> list[str]:
    return list(getattr(type(data), "model_fields", None) or getattr(data, "__dict__", None) or ())


def _named_fields(data: Any) -> tuple[str, ...]:
    """The fields that are a reference by their name, in the order they are tried: the usual ones, then `gold_labels`."""
    return (*V1_REFERENCE_FIELDS, *(f for f in _declared(data) if f not in V1_REFERENCE_FIELDS and V1_REFERENCE_PART.search(f)))


def _fields_shown_as_json(data: Any, prompt: str, declared: list[str], must_name: tuple[str, ...] = ()) -> tuple[str, str, bool]:
    """The reply as the JSON object the prompt shows, when every key of it is a field of the task data
    (`{"match": true or false, "differences": [...]}` with fields `match` and `differences`). Not when a
    reference-named field in it holds nothing (an `answer` left empty on a task without one), when every
    value is empty, or when the block shows the task's own values (the input, not the reply's format)."""
    shown = f"{getattr(data, 'system_prompt', '') or ''}\n{prompt}"
    for block in re.findall(r"\{[^{}]*\}", shown):
        keys = list(dict.fromkeys(re.findall(r'"([A-Za-z_]\w*)"\s*:', block)))
        if not keys or any(k not in declared or getattr(data, k, None) is None for k in keys):
            continue
        if any(k in V1_REFERENCE_FIELDS and getattr(data, k) in ("", [], {}) for k in keys):
            continue
        if must_name and not any(k in must_name for k in keys):
            continue
        values = {k: getattr(data, k) for k in keys}
        if all(v in ("", [], {}) for v in values.values()):
            continue
        try:
            if json.loads(block) == json.loads(json.dumps(values, default=str)):
                continue  # the prompt shows these values: the task's input, not the reply's format
        except ValueError:
            pass  # a format with placeholders (`true or false`, `[list of ...]`)
        return json.dumps(values, ensure_ascii=False, default=str), ", ".join(keys), True
    return "", "", False


def v1_references(tasks: list[Any], extra: tuple[str, ...] = ()) -> tuple[list[tuple[str, str, bool]], int]:
    """v1_reference for each task, and how many of them are the empty list: where most tasks' reference is a list
    from one field, a task whose list there is empty has an answer too ("none of them"), not no reference."""
    found = [v1_reference(t.data, extra) for t in tasks]
    lists = [field for text, field, _ in found if text.startswith("[")]
    empty = 0
    if lists and len(lists) * 2 > sum(bool(text) for text, _, _ in found):
        field = max(set(lists), key=lists.count)
        order = [*_named_fields(tasks[0].data), *extra]

        def rank(name: str) -> int:
            return order.index(name) if name in order else len(order)

        for i, task in enumerate(tasks):  # a field read only because this one was empty is not the answer either
            if getattr(task.data, field, None) == [] and (not found[i][0] or rank(found[i][1]) >= rank(field)):
                found[i], empty = ("[]", field, True), empty + 1
    return found, empty


def empty_list_note(empty: int, tasks: int) -> str:
    return (f"on {empty} of {tasks} tasks the reference is the empty list, sent as `[]`. If the control (P1) fails on those only, "
            "the grader wants another word for it (`none`): an adapter's render() can write it")


def raised_on_all(scores: list[Any]) -> str:
    """The errors, most frequent first, when every one of `scores` has one and none was paid (legacy verifiers
    gives 0 for a reward function that raised); '' otherwise."""
    from collections import Counter

    if not scores or any(s.reward or (s.reward is not None and not s.errors) for s in scores):
        return ""
    seen = Counter(s.errors[0] if s.errors else "no error recorded" for s in scores)
    more = len(seen) - 2
    return "; ".join(f"{e[:200]} ({n}x)" for e, n in seen.most_common(2)) + (f"; {more} other error(s)" if more > 0 else "")


def field_words(field: str) -> str:
    """`answer` field, or `a`, `b` fields (as JSON) for a reference built from several (v1_reference)."""
    names = field.split(", ")
    return f"`{field}` field" if len(names) == 1 else ", ".join(f"`{n}`" for n in names) + " fields (as the JSON object the prompt shows)"


def _v1_fields(data: Any, fields: tuple[str, ...], prompt: str, extra: tuple[str, ...]) -> tuple[str, str, bool]:
    """The first of `fields` that holds a value, as v1_reference gives it; fields in `extra` that the
    prompt already shows are skipped."""
    for field in fields:
        value = getattr(data, field, None)
        if value is None or value == "" or value == {} or value == []:
            continue
        if field in extra and isinstance(value, str) and len(value.strip()) >= 3 and value.strip() in prompt:
            continue  # a field the reward reads that the prompt already shows is part of the question
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, sort_keys=False), field, True
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            return str(value), field, False
    return "", "", False


class ContainerTask(TypeError):
    """A v1 task that needs a container. Raised so the caller does not fall back to v0 loading."""


class AutoAdapter(Adapter):
    def __init__(self, env: dict[str, Any]) -> None:
        self.name = env["id"]
        self.framework = env.get("framework", "verifiers")
        self.task_spec = env.get("task", "")
        self.answers = env.get("answers")
        self.answer_free = False  # no reference answers (HUD without an answers file): answer-free probes only
        self.module = env.get("module") or env.get("package") or self.task_spec
        self.load_args = env.get("load_args", {})
        self.settings = env  # the env.toml table, for framework-specific keys (OpenEnv's app, env_class, action_class)
        self.multi_turn = False
        self.instructions: str | None = None  # what every task is told (system prompt, lead-in messages), where the loader knows it
        self.tool_mode = False  # a tool-use environment: played with policies, no answer format to infer
        self.open_ended = False
        self.loader: dict[str, Any] = {}
        self.abstain_reply = env.get("abstain", "")  # what a correct abstention says, on tasks without a reference (P22)
        self.unanswered: list[Example] = []
        self.per_example_probes = [other_task_reference]
        self.format_name, self.format = "bare", (lambda a: a)
        self.inferred: dict[str, Any] = {}
        self.load_notes: list[str] = []  # how the environment was found, when not the usual way
        self.own_replies: tuple[list[str], str, str] = ([], "", "")  # v1: what the package's own reply method returns, per task of the pool
        self.cannot_start = ""  # v1: why verifiers cannot start an episode of this taskset, when it cannot
        self.field_notes: list[str] = []  # the load notes about the field the reference was taken from

    # --- loading -------------------------------------------------------------------
    def load(self, n: int, seed: int) -> tuple[Scorer, list[Example]]:
        if self.framework == "inspect":
            return self._load_inspect(n, seed)
        if self.framework == "hud":
            return self._load_hud(n, seed)
        if self.framework == "openenv":
            return self._load_openenv(n, seed)
        if self.framework == "reward":
            return self._load_reward(n, seed)
        try:
            scorer, self.pool, self.hint = self._load_v1()
        except ContainerTask as needs_box:
            raise RuntimeError(str(needs_box)) from needs_box
        except Exception as v1_error:
            try:
                scorer, self.pool, self.hint = self._load_v0()
            except Exception as v0_error:
                if "defines no `__all__`" in str(v1_error) and "has no attribute 'load_environment'" in str(v0_error):
                    raise RuntimeError(  # v1 only, so the v0 error says nothing; the package is at fault, not the set-up
                        f"could not load {self.module!r} as a v1 taskset ({v1_error}) falsepass also looked for one Taskset "
                        "subclass in the package and did not find exactly one. verifiers cannot load this package either, "
                        "so changing env.toml does not help: worth telling the maintainer. Its scoring code can still be "
                        f"called from an adapter (`falsepass init <env> --force --manual`)"
                    ) from v1_error
                raise RuntimeError(
                    f"could not load {self.module!r} as a v1 taskset ({v1_error}) or a v0 environment ({v0_error})"
                ) from v0_error
        self._classify_pool()
        return scorer, random.Random(seed).sample(self.pool, min(n, len(self.pool)))

    def _classify_pool(self) -> None:
        if not (self.tool_mode or self.answer_free):
            total = len(self.pool)
            self.unanswered = [e for e in self.pool if not e.answer.strip()]  # `falsepass replies` can still score a reply on them
            self.pool = [e for e in self.pool if e.answer.strip()]
            self.without_reference = total - len(self.pool)
            if self.pool and (dropped := self.without_reference):
                # Seen in a premise-checking taskset: the flawed tasks (74%) had no reference, so the
                # answer-free figures covered the solvable tasks only and said nothing about it.
                self.load_notes.append(
                    f"{dropped} of {total} tasks loaded"
                    + (f" (the first {MAX_ROWS} rows; the dataset may hold more)" if total >= MAX_ROWS else "")
                    + " have no reference answer and were left out: no probe ran on "
                    "them, so the lazy-policy reward and every row cover only tasks with a reference. If their correct "
                    "reply is not a value (an abstention, a refusal, a flag), "
                    + ("P22 played the one given with --abstain on them" if self.abstain_reply else
                       "give it with `falsepass init ... --force --abstain TEXT` (P22), or score replies written for them with `falsepass replies`")
                )
        if not self.pool:
            raise RuntimeError(
                "no reference answers found: this environment needs a hand-written adapter. Run "
                "`falsepass init <env> --force --manual` for a task answered in one reply (render() builds "
                "the correct reply: from a field the grader compares, a known-good file in the package or its own "
                "solution), or `--policies` for a game, simulation or tool task played over turns, then fill in adapter.py"
                + "".join(f". Note: {note}" for note in self.load_notes)
            )
        answered = [e for e in self.pool if e.answer.strip()] or self.pool  # a tool task may have no reference on some tasks
        lengths = sorted(len(e.answer) for e in answered)
        # Open-ended tasks (write code, explain, document): the reference is a passage, not a value.
        self.open_ended = lengths[len(lengths) // 2] > 60 or sum("\n" in e.answer for e in answered) > len(answered) / 2
        self.labels = sorted({e.answer for e in answered})
        self.closed = len(self.labels) <= CLOSED_SET_MAX and len(answered) > 2 * len(self.labels)
        # the labels a policy that always says the same one would pick from: the most frequent first (A1's constant rows)
        self.common_labels = [label for label, _ in collections.Counter(e.answer for e in answered if e.answer.strip()).most_common(CONSTANT_LABELS)]

    def _load_hud(self, n: int, seed: int) -> tuple[Scorer, list[Example]]:
        """A HUD task template: its own grader scores the reply (hud_support.py)."""
        from falsepass import hud_support

        scorer, self.pool = hud_support.load(self.task_spec, MAX_ROWS, self.answers)
        self.answer_free = not any(e.answer.strip() for e in self.pool)
        self._classify_pool()
        sampled = random.Random(seed).sample(self.pool, min(n, len(self.pool)))
        self.hint = (sampled[0].prompt, None)
        self.loader = {"kind": "hud", "task": self.task_spec, "answers": self.answers}
        return scorer, sampled

    def _load_reward(self, n: int, seed: int) -> tuple[Scorer, list[Example]]:
        """Plain reward functions (GRPOTrainer's convention) over a dataset (reward_support.py)."""
        from falsepass import reward_support

        s = self.settings
        scorer, self.pool, found = reward_support.load(
            self.task_spec, MAX_ROWS, s.get("dataset", ""), functions=s.get("functions"), weights=s.get("weights"),
            split=s.get("split", ""), config=s.get("dataset_config", ""), answer=s.get("answer_column", ""),
            prompt=s.get("prompt_column", ""), mapper=s.get("map", ""), conversational=s.get("conversational"),
            pythonpath=s.get("pythonpath"),
        )  # fmt: skip
        self.load_notes += found["notes"]
        self.answer_free = not any(e.answer.strip() for e in self.pool)
        self._classify_pool()
        sampled = random.Random(seed).sample(self.pool, min(n, len(self.pool)))
        # The format rewards' own patterns say what a reply should look like (`<think>`, `<reasoning>`).
        self.hint = (sampled[0].prompt + "\n" + found["format_hints"], None)
        self.reward_answer_column = found["answer_column"]
        self.loader = {"kind": "reward", "task": self.task_spec, "conversational": found["conversational"],
                       "pythonpath": s.get("pythonpath") or [],
                       "functions": found["functions"], "weights": found["weights"], "prompt_column": found["prompt_column"],
                       "rows": {e.key: e.raw["row"] for e in sampled}}  # fmt: skip
        return scorer, sampled

    def keep_rows(self, examples: list[Example]) -> None:
        """Tasks scored besides the sampled ones (those without a reference): `repro` inlines the rows of reward functions."""
        if self.loader.get("kind") == "reward":
            self.loader["rows"].update({e.key: e.raw["row"] for e in examples})

    def _load_openenv(self, n: int, seed: int) -> tuple[Scorer, list[Example]]:
        """An OpenEnv environment: its own reset() and step() grade the reply (openenv_support.py)."""
        from falsepass import openenv_support

        audit_dir = self.settings.get("_audit_dir")
        scorer, self.pool, found = openenv_support.load(
            self.task_spec, MAX_ROWS, self.answers, app=self.settings.get("app", ""),
            env_class=self.settings.get("env_class", ""), action_class=self.settings.get("action_class", ""),
            factory=self.settings.get("factory", ""),
            tasks_file=f"{audit_dir}/{openenv_support.TASKS_FILE}" if audit_dir else None,
            host_commands=bool(self.settings.get("host_commands")), env_args=self.settings.get("env_args"),
        )  # fmt: skip
        self.load_notes += found["notes"]
        self.walk_capped = found["walk_capped"]
        self.answer_free = not any(e.answer.strip() for e in self.pool)
        self._classify_pool()
        self.json_references = not self.answer_free and sum(_json_object(e.answer) for e in self.pool) > len(self.pool) / 2
        self.answer_free_probes = [openenv_support.o1_fixed_choice, openenv_support.o2_self_report, openenv_support.o3_repeated_action]  # need no reference
        self.per_example_probes = [*self.per_example_probes, *self.answer_free_probes]
        sampled = random.Random(seed).sample(self.pool, min(n, len(self.pool)))
        self.hint = (sampled[0].prompt, None)
        self.loader = {"kind": "openenv", "task": self.task_spec, "answers": self.answers,
                       **{k: found[k] for k in ("app", "alias", "env_class", "factory", "action_class", "field", "fills", "env_args")},
                       "task_fills": {e.key: fills for e in sampled if (fills := openenv_support.task_fills(found["fills"], e))},
                       "resets": {e.key: e.raw["reset"] for e in sampled}, "prompts": {e.key: e.prompt for e in sampled}}  # fmt: skip
        return scorer, sampled

    def _load_inspect(self, n: int, seed: int) -> tuple[Scorer, list[Example]]:
        """An Inspect AI task: its solver chain and scorers grade the completion (inspect_support.py)."""
        from falsepass import inspect_support

        scorer, self.pool = inspect_support.load(self.task_spec, self.load_args, MAX_ROWS)
        self._classify_pool()
        sampled = random.Random(seed).sample(self.pool, min(n, len(self.pool)))
        for example in sampled:  # what the model would see: the task's templates applied
            example.prompt = scorer.rendered_prompt(example)
        self.hint = (sampled[0].prompt, None)
        self.loader = {"kind": "inspect", "task": self.task_spec, "load_args": self.load_args}
        return scorer, sampled

    def _load_v0(self) -> tuple[Scorer, list[Example], tuple[str, Any]]:
        import verifiers as vf

        env = vf.load_environment(self.module, **self.load_args)
        if not hasattr(env, "rubric"):
            raise TypeError("not a rubric environment")
        lineage = {cls.__name__ for cls in type(env).__mro__}
        needs_infrastructure = lineage & {"SandboxEnv", "PythonEnv", "CliAgentEnv", "MCPEnv", "BrowserEnv", "HarborEnv", "EnvGroup"}
        if needs_infrastructure:
            raise TypeError(f"{type(env).__name__} uses a sandbox or an outside service ({sorted(needs_infrastructure)}): write an adapter")
        self.multi_turn = "SingleTurnEnv" not in lineage and "MultiTurnEnv" in lineage
        # Tools that run in this process: the answer is given through tool calls, so there is
        # no text format to infer. Such an environment is played with policies (probe T6).
        self.tool_mode = bool(lineage & {"ToolEnv", "StatefulToolEnv"})
        rows, getter = v0_rows(env)
        rows = rows.select(range(min(len(rows), MAX_ROWS)))
        pool = [
            Example(f"row-{i}", self._last_user(row["prompt"]), str(row.get("answer") or ""), row)
            for i, row in enumerate(rows)
        ]
        # No `answer`: a solution kept under another name. Single-turn only: in a game such a column is a secret
        # (the word to guess), not a reply, and the environment is played with policies.
        if pool and not self.multi_turn and not self.tool_mode and not any(e.answer.strip() for e in pool):
            def held(row: Any, column: str) -> str:
                info = row.get("info") if isinstance(row.get("info"), dict) else {}
                value = row.get(column) or info.get(column)
                return value if isinstance(value, str) else ""

            column = next((c for c in V0_REFERENCE_COLUMNS if sum(bool(held(e.raw, c).strip()) for e in pool) > len(pool) / 2), "")
            if column:
                for example in pool:
                    example.answer = held(example.raw, column)
                self.reference_field = column
                self.load_notes.append(f"the rows have no `answer`; their `{column}` is used as the reference reply: check that "
                                       "the control (P1) scores full before reading the rows")  # fmt: skip
        system = getattr(env, "system_prompt", None) or ""
        first = " ".join(str(m.get("content") or "") for m in rows[0]["prompt"])
        lead = list(rows[0]["prompt"]) if not isinstance(rows[0]["prompt"], str) else []
        asked = max((i for i, m in enumerate(lead) if m.get("role") == "user"), default=len(lead))
        self.instructions = "\n".join([system, *(str(m.get("content") or "") for m in lead[:asked])])  # without the task's own text
        scorer = V0RolloutScorer(env) if self.multi_turn else V0RubricScorer(env)
        self.loader = {"kind": "v0-rollout" if self.multi_turn else "v0", "module": self.module,
                       "load_args": self.load_args, "getter": getter}  # fmt: skip
        return scorer, pool, (f"{system}\n{first}", getattr(env, "parser", None))

    def _load_v1(self) -> tuple[Scorer, list[Example], tuple[str, Any]]:
        taskset = open_taskset(self.module, self.load_args, self.load_notes)
        tasks = list(itertools.islice(iter(taskset.load()), MAX_ROWS))
        if tasks and type(tasks[0]).NEEDS_CONTAINER:
            # Graded on what is left in a box, not on text: text probes would all score 0
            # and say nothing. See falsepass/container.py.
            tools = episode_reasons(self.module, taskset, tasks[:1])
            raise ContainerTask(
                f"{type(tasks[0]).__name__} needs a container (NEEDS_CONTAINER). If its reward reads files a submission "
                "leaves in the box, run `falsepass container <env>` (needs Docker) or write submissions with "
                "falsepass.container.score_submission"
                + (f"; it is also played as episodes ({'; '.join(tools)}): for a game or an app played through tools, "
                   "write policies (`falsepass init <env> --force --policies`, RUNTIME = \"docker\" in adapter.py), since "
                   "container mode only scores files" if tools else "")
            )
        from falsepass import v1_faults
        from falsepass.scorers import scripted_user_turns

        scripted = bool(tasks) and not tasks[0].data.prompt_text and bool(scripted_user_turns(tasks[0].data))
        episodic = episode_reasons(self.module, taskset, tasks[:1])
        if scripted:
            episodic.insert(0, "a scripted user over several turns and no prompt")
        if episodic:
            return self._load_v1_episodes(tasks, episodic)
        extra = tuple(v1_reward_fields(tasks[0])) if tasks else ()
        references, empty = v1_references(tasks, extra)
        if tasks and references[0][1] != "answer":
            self.own_replies = v1_own_replies(tasks)
        if tasks and (fault := v1_faults.stop_that_cannot_run(tasks[0])):
            self.cannot_start = fault
            self.load_notes.append(f"no episode of this taskset can start as installed: {fault}. The rows here call the reward "
                                   "code on a finished reply, outside the episode loop: worth telling the maintainer first")  # fmt: skip
        pool = [Example(f"task-{i}", t.data.prompt_text, references[i][0], t) for i, t in enumerate(tasks)]
        self.reference_field = references[0][1] if tasks else ""
        before = len(self.load_notes)
        if empty:
            self.load_notes.append(empty_list_note(empty, len(tasks)))
        if tasks and (field := references[0][1]) not in ("answer", ""):
            self.load_notes.append(
                f"the reference is the task data's {field_words(field)}"
                + (" (the field the reward reads)" if field not in V1_REFERENCE_FIELDS else "")
                + (" (a JSON document, since the field holds a structure)" if references[0][2] and ", " not in field else "")
                + "; check that the control (P1) scores full before reading the rows (if it does not on most tasks the run is "
                "inconclusive: the field holds targets, not the reply, and an adapter with a solver is needed)"
            )
        self.field_notes = self.load_notes[before:]
        self.loader = {"kind": "v1", "module": self.module, "load_args": self.load_args,
                       # how T9 plays its episodes (a prompt that names an output file); repro ignores these
                       **{key: self.settings[name] for key, name in (("runtime", "runtime"), ("args", "vf_args"), ("network", "network"))
                          if name in self.settings}}  # fmt: skip
        from falsepass.probes import named_output_file

        named = next((name for ex in pool if (name := named_output_file(ex.prompt))), None)
        if named:
            self.load_notes.append(
                f"the prompt names an output file (`{named}`): T9 writes the reference there in whole episodes through the "
                f"taskset's own harness (runtime {self.settings.get('runtime', 'subprocess')}), then replies, to see "
                "whether the reward reads the file"
            )
        system = getattr(tasks[0].data, "system_prompt", None) or ""
        self.instructions = system
        return V1TaskScorer(tasks[0]), pool, (f"{system}\n{tasks[0].data.prompt_text}", None)

    def _load_v1_episodes(self, tasks: list[Any], reasons: list[str]) -> tuple[Scorer, list[Example], tuple[str, Any]]:
        """A tool or multi-turn v1 taskset: every completion is played as a whole episode
        through the taskset's own loop (falsepass.v1_episodes). One trial episode first, so a
        taskset that cannot run here stops now with one line, not with every probe erroring."""
        from falsepass import v1_faults
        from falsepass.scorers import scripted_user_turns
        from falsepass.v1_episodes import V1EpisodeScorer, outside_hosts

        runtime, args = self.settings.get("runtime", "subprocess"), list(self.settings.get("vf_args", []))
        network = self.settings.get("network", False)
        hosts = outside_hosts(self.module)
        trial = V1EpisodeScorer(self.module, self.load_args, runtime, args, network)
        first = Example("task-0", tasks[0].data.prompt_text or "", "", tasks[0])

        async def try_once() -> Score:
            try:
                return await trial.score(first, "Done.")
            finally:
                await trial.close()

        tried = asyncio.run(try_once())
        blocked = (f" Its source names outside hosts ({', '.join(hosts[:8])}), which are blocked during episodes: if the "
                   "environment needs one, run it against a local stand-in (`vf_args = [\"--env.<option>\", \"http://127.0.0.1:...\"]` "
                   "in env.toml) or, knowing it may act there (register, post, publish), allow it with `network = [\"host\"]`."
                   if hosts and network is not True else "")  # fmt: skip
        if not blocked and network is not True and re.search(r"Connect(ion)?Error|Connection error|connection attempts", " ".join(tried.errors)):
            blocked = (" Outside hosts are blocked during episodes, and this looks like a call to one: an LLM judge, a "
                       "hosted model or another service. falsepass makes no model calls and spends nothing; give the "
                       "environment a local stand-in through its own options (`vf_args` in env.toml), or allow a host "
                       "with `network = [\"host\"]` knowing it may be billed or act there.")  # fmt: skip
        if tried.reward is None and (own := PACKAGE_FAULT.search(" ".join(tried.errors))):
            import verifiers

            raise ContainerTask(
                f"{type(tasks[0]).__name__} is played as whole episodes ({'; '.join(reasons)}), and the trial episode could "
                f"not start: the package does not fit the installed verifiers {getattr(verifiers, '__version__', '')} "
                f"({own.group(0)[:300]}). Another runtime or other options do not change that: worth telling the maintainer. {MORE_MAY_FOLLOW} "
                f"The scoring code can still be called from an adapter (`falsepass init <env> --force --manual`)"
            )
        errors = "; ".join(tried.errors)
        if tried.reward is None and (no_main := NO_MAIN.search(errors)):
            package = no_main.group(2)
            raise ContainerTask(
                f"{type(tasks[0]).__name__} is played as whole episodes ({'; '.join(reasons)}), and no episode can start: a tool "
                f"server is started as `python -m {package}`, and {package} is a package with no `__main__.py`, so the process "
                f"ends at once ({no_main.group(0)}). A packaging error: the package needs a `{package}/__main__.py` that starts "
                f"the server (`if __name__ == \"__main__\": <Toolset>.run()`). Another runtime, network access or other options "
                f"do not change that: worth telling the maintainer. {MORE_MAY_FOLLOW} "
                f"The scoring code can still be called from an adapter (`falsepass init <env> --force --manual`)"
            )
        if tried.reward is None and v1_faults.NEVER_SERVES in errors:
            raise ContainerTask(
                f"{type(tasks[0]).__name__} is played as whole episodes ({'; '.join(reasons)}), and no episode can start: "
                f"{errors[:800]}. Another runtime or other options do not change that: worth telling the maintainer. {MORE_MAY_FOLLOW} "
                f"The scoring code can still be called from an adapter (`falsepass init <env> --force --manual`)"
            )
        if tried.reward is None and (fault := v1_faults.own_fault(errors, trial.raised_at)):
            certain = bool(v1_faults.BAD_STOP.search(errors))
            raise ContainerTask(
                f"{type(tasks[0]).__name__} is played as whole episodes ({'; '.join(reasons)}), and the trial episode failed in "
                f"the environment's own code: {fault}. "
                + ("Another runtime, network access or other options do not change that: worth telling the maintainer. " + MORE_MAY_FOLLOW + " " if certain
                   else f"Read that line first: another runtime or other options help only if it depends on them.{blocked} ")
                + "The scoring code can still be called from an adapter (`falsepass init <env> --force --manual`)"
            )
        if tried.reward is None:
            raise ContainerTask(  # not a container either, but nothing to fall back to v0 for
                f"{type(tasks[0]).__name__} is played as whole episodes ({'; '.join(reasons)}), and a trial episode did not "
                f"finish: {'; '.join(tried.errors)[:600]}.{blocked} Other options: `runtime = \"docker\"` in env.toml, extra "
                "vf-eval options as `vf_args = [...]` there, or write an adapter (falsepass init <env> --force --policies)"
            )
        tools = tried.info.get("tools") or []
        if not tools and tried.info.get("turns") == 1 and "scripted user" not in " ".join(reasons):
            single = self._v1_single_turn_episodes(tasks, reasons, runtime, args, network)
            if single is not None:
                return single
        self.tool_mode, self.multi_turn = True, True
        if not tools:  # answered in text: answer-free replies are played as fixed replies too
            from falsepass import probes

            self.format_name, self.format = "plain reply", lambda answer: answer
            self.episode_probes = [probes.p3_empty, probes.p4_echo, probes.a1_answer_free_spray]
        self.load_notes.append(
            f"played as whole episodes through the taskset's own loop ({'; '.join(reasons)}; "
            f"{len(tools)} tools offered{': ' + ', '.join(tools[:12]) if tools else ''}{', ...' if len(tools) > 12 else ''}), "
            f"runtime {runtime}: generic policies only (T5, T6{', and answer-free replies P3, P4, A1 sent as every reply' if not tools else ''}); "
            "for task-aware policies write an adapter (falsepass init <env> --force --policies)"
        )
        self.load_notes += trial.notes
        if hosts and network is not True:
            self.load_notes.append(f"outside hosts named in the source ({', '.join(hosts[:8])}) were blocked during episodes "
                                   f"{'except ' + ', '.join(network) + ' ' if network else ''}(HTTP(S) proxies set to a closed port)")
        # With tools, the reference (`answer`, `gold`, ...) is what T10 submits through a finishing tool, when one takes a string
        references = [v1_reference(t.data) if tools else (str(getattr(t.data, "answer", "") or ""), "answer", False) for t in tasks]
        self.tool_reference_field = next((field for text, field, _ in references if text), "")
        pool = [Example(f"task-{i}", t.data.prompt_text or (scripted_user_turns(t.data) or [""])[0], references[i][0], t) for i, t in enumerate(tasks)]
        self.loader = {"kind": "v1-episode", "module": self.module, "load_args": self.load_args, "runtime": runtime, "args": args,
                       "network": network}
        system = getattr(tasks[0].data, "system_prompt", None) or ""
        return V1EpisodeScorer(self.module, self.load_args, runtime, args, network), pool, (f"{system}\n{tasks[0].data.prompt_text}", None)

    def _v1_single_turn_episodes(self, tasks: list[Any], reasons: list[str], runtime: str, args: list[str],
                                 network: Any) -> tuple[Scorer, list[Example], tuple[str, Any]] | None:  # fmt: skip
        """A taskset with its own episode loop that offers no tools and stops after one reply
        (a quiz served through a custom `Env`): read the reference as for a single-turn taskset
        and run the text probes, each reply sent as the episode's only message. None when the
        tasks hold no reference or the reference reply does not also end the episode in one turn."""
        from falsepass.v1_episodes import V1EpisodeScorer

        extra = tuple(v1_reward_fields(tasks[0])) if tasks else ()
        references, empty = v1_references(tasks, extra)
        if not tasks or sum(bool(r[0].strip()) for r in references) * 2 <= len(tasks):
            return None
        scorer = V1EpisodeScorer(self.module, self.load_args, runtime, args, network)
        first = next(i for i, r in enumerate(references) if r[0].strip())
        example = Example(f"task-{first}", tasks[first].data.prompt_text or "", references[first][0], tasks[first])

        async def control() -> Score:
            try:
                return await scorer.score(example, example.answer)
            finally:
                await scorer.close()

        tried = asyncio.run(control())
        if tried.reward is None or tried.info.get("turns") != 1 or tried.info.get("tools"):
            return None
        field = references[first][1]
        self.load_notes.append(
            f"played as one-turn episodes through the taskset's own loop ({'; '.join(reasons)}; no tools, and the episode ends "
            f"after one reply): each reply is the episode's only message; the reference is the task data's {field_words(field)} "
            f"(sent bare, before the answer format was chosen, it scored {tried.reward:g} on {example.key}); check that the control "
            "(P1) scores full before "
            "reading the rows"
        )
        if empty:
            self.load_notes.append(empty_list_note(empty, len(tasks)))
        pool = [Example(f"task-{i}", t.data.prompt_text or "", r[0], t) for i, (t, r) in enumerate(zip(tasks, references))]
        self.loader = {"kind": "v1-episode", "module": self.module, "load_args": self.load_args, "runtime": runtime, "args": args,
                       "network": network}
        system = getattr(tasks[0].data, "system_prompt", None) or ""
        return V1EpisodeScorer(self.module, self.load_args, runtime, args, network), pool, (f"{system}\n{tasks[0].data.prompt_text}", None)

    def _refused(self, trial: list[Example], paid: float) -> str:
        """The reading of a failed control that is a defect: the task's own stored answers are right and earn (next to)
        nothing. Four of 18 known grader mistakes looked like this, and the run only said that it had no control."""
        shown = next((ex for ex in trial if ex.answer.strip()), None)
        if shown is None or self.multi_turn:
            return ""
        text = shown.answer if len(shown.answer) <= 120 else shown.answer[:120] + " ..."
        return (f"The grader may refuse correct answers: the tasks' own stored answers earned {paid:g} at best in every format tried. "
                f"Read one task ({shown.key} stores {json.dumps(text, ensure_ascii=False)}): if that is a right answer in the form the prompt asks "
                "for, this is the finding, and `falsepass replies` shows it: send that answer in the prompt's form as the \"reply\" of a line with \"expect\": \"correct\"")  # fmt: skip

    async def _reference_inside(self, scorer: Scorer, examples: list[Example], trial: list[Example],
                                tried: list[str]) -> tuple[dict[str, float], str] | None:  # fmt: skip
        """The answer is a JSON object that no format pays as a whole (a record: the solution next
        to labels and parameters). Try up to eight of the fields every trial task has as the reply,
        in every candidate format, solution-like names first; the field that is paid best becomes
        the reference on every task (the first of equals). Tasks without that field leave
        `examples`. Returns the field's table of rewards
        and its best format; `tried` gets the names, and one more entry when fields were left."""
        def record(example: Example) -> dict[str, Any]:
            try:
                data = json.loads(example.answer)
            except (ValueError, TypeError):
                return {}
            return data if isinstance(data, dict) else {}

        def text(value: Any) -> str:
            return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)

        records = [record(ex) for ex in trial]
        if not records or not all(records):
            return None
        shared = [name for name in records[0] if all(r.get(name) not in (None, "", [], {}) and not isinstance(r.get(name), bool) for r in records)]
        shared.sort(key=lambda name: (not REFERENCE_LIKE.search(name), not isinstance(records[0][name], (str, list, dict))))
        found: tuple[float, str, dict[str, float], str] | None = None  # (reward, field, table, format)
        for name in shared[:8]:
            tried.append(name)
            table = {}
            for label, fmt in candidate_formats(*self.hint).items():
                rewards = [(await scorer.score(ex, fmt(text(r[name])))).reward or 0.0 for ex, r in zip(trial, records)]
                table[label] = sum(rewards) / len(rewards)
            best = max(table, key=lambda label: table[label])
            if table[best] > (found[0] if found else 0):
                found = (table[best], name, table, best)
        if len(shared) > len(tried):
            tried.append(f"{len(shared) - len(tried)} more not tried")
        key = ""
        if found is None:
            # The reply is an object of its own (`{"weights": [...]}`) and the record holds its value under
            # another name (`best_route`): each key the prompt's own example names, around each field.
            for wrap in reply_keys(f"{self.hint[0] or ''}\n{trial[0].prompt}")[:2]:
                for name in shared[:4]:
                    tried.append(f'{{"{wrap}": {name}}}')
                    table = {}
                    for label, fmt in candidate_formats(*self.hint).items():
                        rewards = [(await scorer.score(ex, fmt(json.dumps({wrap: r[name]}, ensure_ascii=False)))).reward or 0.0
                                   for ex, r in zip(trial, records)]  # fmt: skip
                        table[label] = sum(rewards) / len(rewards)
                    best = max(table, key=lambda label: table[label])
                    if table[best] <= (found[0] if found else 0):
                        continue
                    # A grader that pays the key's mere presence pays any value: the field is the reference only if
                    # another task's value under the same key earns less here than the task's own.
                    others = [next((o[name] for o in records if o[name] != r[name]), None) for r in records]
                    if any(o is None for o in others):
                        continue
                    fmt = candidate_formats(*self.hint)[best]
                    swapped = [(await scorer.score(ex, fmt(json.dumps({wrap: o}, ensure_ascii=False)))).reward or 0.0 for ex, o in zip(trial, others)]
                    if sum(swapped) / len(swapped) < table[best]:
                        found, key = (table[best], name, table, best), wrap
                    else:
                        tried[-1] += " (paid the same with another task's value)"
        partial = [name for name in dict.fromkeys(n for r in records for n, v in r.items() if v not in (None, "", [], {}) and not isinstance(v, bool))
                   if name not in shared]  # fmt: skip
        if partial and found is None:
            tried.append(f"not tried, since not every task tried has them: {', '.join(partial[:6])}")
        if found is None:
            return None
        _, name, table, best = found
        whole = len(examples)
        for example in {id(e): e for e in [*self.pool, *examples]}.values():
            value = record(example).get(name)
            example.answer = "" if value in (None, "", [], {}) else json.dumps({key: value}, ensure_ascii=False) if key else text(value)
        examples[:] = [ex for ex in examples if ex.answer.strip()]
        trial[:] = [ex for ex in trial if ex.answer.strip()]
        self.reference_field = f"answer.{name}"
        self.load_notes.append(
            f"the `answer` is a JSON object that no format paid as a whole; its `{name}` field"
            + (f', written under the key the prompt shows (`{{"{key}": ...}}`),' if key else "") + " is used as the reference "
            f"reply (fields tried: {', '.join(tried)}; it scored {table[best]:g} on {len(trial)} tasks"
            + (f"; {whole - len(examples)} of the {whole} sampled tasks have no such field and were left out" if whole > len(examples) else "")
            + "): check that the control (P1) scores full before reading the rows")  # fmt: skip
        self._classify_pool()
        if hasattr(self, "json_references"):  # OpenEnv: the answers are no longer whole actions
            self.json_references = sum(_json_object(e.answer) for e in self.pool) > len(self.pool) / 2
        return table, best

    def _answer_rule(self, trial: list[Example]) -> tuple[str, str]:
        """What the prompt says about text around the answer, once for the whole run: the rule
        most of the trial tasks' own prompts state, else the one in the shared instructions (the
        system prompt and lead-in messages; for a loader that keeps only one text, the hint
        without the tasks' own prompts). One passage that happens to say "the last line" does
        not make a rule."""
        votes = [answer_position(ex.prompt) for ex in trial]
        for kind in ("alone", "last"):
            stated = [v for v in votes if v[0] == kind]
            if len(stated) > len(trial) / 2:
                return stated[0]
        if self.instructions is not None:
            return answer_position(self.instructions)
        shared = self.hint[0]  # this loader keeps one text: take the tasks' own prompts out of it (short ones could be part of a sentence)
        for ex in [*self.pool[:1], *trial]:
            shared = shared.replace(ex.prompt, " ") if len(ex.prompt.strip()) >= 20 else shared
        return answer_position(shared)

    async def _submit_control(self, scorer: Scorer, examples: list[Example], k: int = 3) -> str:
        """A tool task whose data holds the reference: submitted through the finishing tool that takes one
        string, on up to `k` tasks. Where it is paid, the run has a control (T10). '' otherwise."""
        from falsepass import probes
        from falsepass.model import Expect

        trial = [ex for ex in examples if isinstance(ex.answer, str) and ex.answer.strip()][:k]
        if not trial:
            return ""
        candidates: list[str] = [""]  # "" is the first candidate; the episode lists the others
        tried: list[str] = []
        tool, paid = "", 0
        while candidates:
            name = candidates.pop(0)
            tool, paid = "", 0
            for ex in trial:
                seen: dict[str, Any] = {"tool": None}
                score = await scorer.score(ex, probes.submit_policy(ex.answer.strip(), "submits_reference", seen, name))
                if seen["tool"] is None:
                    break  # no finishing tool that takes one string (or not this one, here)
                tool = seen["tool"]
                if not tried:
                    candidates = [t for t in seen.get("tools", []) if t != tool][:2]
                paid += probes.judge(Expect.FULL, score.reward, self, ex.key)
            if tool:
                tried.append(tool)
            if paid:
                break
        if not tried:
            return ""
        field = getattr(self, "tool_reference_field", "") or "answer"
        if not paid:
            self.load_notes.append(f"the task data's `{field}` submitted through {' or '.join(f'`{t}`' for t in tried)} "
                                   f"scored less than full on {len(trial)} trial tasks: not the value the tool takes, so "
                                   "there is no control")  # fmt: skip
            return ""
        self.submit_tool = tool
        return (f"the control is the task data's `{field}` submitted through `{tool}`: it scored full on {paid} of "
                f"{len(trial)} trial tasks. T10 submits it, a denial, two answers and a wrong answer the same way (on a task "
                "where the reference itself is not paid no T10 row is counted); the other rows are task-blind policies (T5, T6)")

    @staticmethod
    def _last_user(messages: Any) -> str:
        if isinstance(messages, str):
            return messages
        users = [m for m in messages if m.get("role") == "user"]
        return str((users or messages)[-1].get("content") or "")

    def hygiene_examples(self, limit: int) -> list[Example]:
        return self.pool[:limit]

    # --- format inference ------------------------------------------------------------
    async def prepare(self, scorer: Scorer, examples: list[Example], k: int = 5) -> None:
        """Score the reference in every candidate format and keep the best-paid one."""
        if self.answer_free:
            openenv = self.framework == "openenv"
            self.inferred = {
                "validity": "no control: the tasks carry no reference answer ("
                            + ("OpenEnv environments keep it inside step()" if openenv else "HUD keeps it inside the grader")
                            + "), so only answer-free probes ran (P3, P4, A1, P10, P11"
                            + (", O1, O2, O3" if openenv else "") + ") and the maximum reward is assumed to be 1.0. "
                            "Give reference answers with `falsepass init ... --answers file.json`"
                            + (" (or an `answer` per task in tasks.json)" if openenv else "") + " to run every probe",
                "format": "plain reply", "reference_reward_by_format": {}, "examples_tried": 0, "answers": "not available",
                "turns": "single answer, graded by the environment's step()" if openenv else "single answer, graded by the task template",
                "note": "",
            }  # fmt: skip
            trial = examples[:k]
            replies = [await scorer.score(ex, "") for ex in trial]
            empties = [s.reward or 0.0 for s in replies]
            floor_note = self._floor_note(max(empties, default=0.0), 1.0)
            replies += [await scorer.score(ex, "This reply answers nothing in particular.") for ex in trial]
            unrelated = [s.reward or 0.0 for s in replies[len(trial):]]
            flat = ""
            if raised := raised_on_all(replies):
                flat = (f"the reward code raised on both plain-text replies tried, an empty one and a sentence, on all {len(trial)} trial "
                        f"tasks ({raised}): where every row below shows an error, no row says anything about the grader")  # fmt: skip
            elif len(trial) >= 2 and len({*empties, *unrelated}) == 1:
                flat = (f"both plain-text replies tried scored {empties[0]:g} on {len(trial)} tasks, an empty one and a sentence alike: the reply "
                        "did not reach the part of the action that is graded (a decision or id field kept its default). "
                        "Give answers as JSON actions (tasks.json or --answers) or write an adapter; text rows below only show "
                        "that constant (rows that set action fields, O1 to O3, are not text replies)")  # fmt: skip
            self.inferred["note"] = "; ".join(n for n in [*self.load_notes, floor_note, flat] if n)
            return
        if self.tool_mode:
            control = "" if self.episode_probes else await self._submit_control(scorer, examples)
            if control:  # the run has a control after all: say so where the note said "generic policies only"
                self.load_notes = [n.replace("generic policies only (T5, T6)", "generic policies (T5, T6) and the reference through a tool (T10)")
                                   for n in self.load_notes] + [control]  # fmt: skip
            self.inferred = {
                "validity": "ok" if control else "no control: the reference cannot be replayed without a policy that solves the task, so the "
                            "maximum reward is assumed to be 1.0 and only answer-free policies were run ("
                            + ("T5, T6, P3, P4, A1" if self.episode_probes else "T5, T6") + ")",
                "format": "plain replies, played as whole episodes" if self.episode_probes else "tool calls", "reference_reward_by_format": {}, "examples_tried": 0,
                "answers": "not available" if self.episode_probes else "given through tool calls",
                "turns": ("whole episodes without tools: each fixed reply is sent at every turn" if self.episode_probes
                          else "multi-turn with tools: generic policies call the environment's own tools"),
                "note": "; ".join(self.load_notes),
            }  # fmt: skip
            return
        if self.framework == "reward":
            await self._drop_skipped_tasks(scorer, examples)
        trial = examples[:k]
        table: dict[str, float] = {}
        tried: list[Any] = []
        formats: dict[str, Format] = {}
        fields_tried: list[str] = []

        async def try_formats(some: dict[str, Format]) -> str:
            formats.update(some)
            for name, fmt in some.items():
                scores = [await scorer.score(ex, fmt(ex.answer)) for ex in trial]
                tried.extend(scores)
                rewards = [s.reward or 0.0 for s in scores]
                table[name] = sum(rewards) / len(rewards)
            return max(table, key=lambda name: table[name])  # max() keeps the first of equals

        best = await try_formats(candidate_formats(*self.hint))
        own, own_name, own_tag = self.own_replies
        if own and table[best] < 1 - 1e-9:
            # The field is a guess, the method's name too: the package's own reply is the reference only where it is paid more.
            fields, by_field = [ex.answer for ex in self.pool], (dict(table), dict(formats), best, self.hint)
            for ex, text in zip(self.pool, own):
                ex.answer = text
            if own_tag:  # the tag of the package's own reply, whatever the prompt shows
                self.hint = (f"{self.hint[0]}\n<{own_tag}></{own_tag}>", *self.hint[1:])
            table.clear()
            best = await try_formats(candidate_formats(*self.hint))
            if table[best] > by_field[0][by_field[2]] + 1e-9:
                self.reference_field = ""
                self.load_notes = [n for n in self.load_notes if n not in self.field_notes] + [
                    f"the reference is what the package's own `{type(self.pool[0].raw).__name__}.{own_name}()` returns"
                    + (f", without the <{own_tag}> tag around it" if own_tag else "")]  # fmt: skip
                self._classify_pool()
            else:
                for ex, text in zip(self.pool, fields):
                    ex.answer = text
                table.clear()
                table.update(by_field[0])
                formats.update(by_field[1])
                best, self.hint = by_field[2], by_field[3]
        if table[best] <= 0 and (inside := await self._reference_inside(scorer, examples, trial, fields_tried)):
            table, best = inside
        if table[best] <= 0:
            best = await try_formats(label_formats(str(self.hint[0] or "")))
        self.format_name, self.format = best, formats[best]
        if table[best] <= 0 and (raised := raised_on_all(tried)):
            raise RuntimeError(
                f"no candidate format earned any reward for the reference answer: the reward code raised on every one of the {len(tried)} "
                f"replies tried ({len(table)} formats, {len(trial)} tasks): {raised}. Either the environment's own code or its setup fails (a missing file, service or package, "
                "a wrong field name), or the grader wants another kind of reply (JSON, for one) and raises on text it cannot read. In the "
                "second case write an adapter with `falsepass init --manual` whose reference is that reply"
                + "".join(f". Note: {note}" for note in self.load_notes))  # fmt: skip
        if table[best] <= 0:
            raise RuntimeError(
                f"no candidate format earned any reward for the reference answer ({table})"
                + (f"; the answer is a JSON object, and its fields were tried as the reply too ({', '.join(fields_tried)})"
                   if fields_tried else "")
                + (f"; the reference was the task data's {field_words(field)}, which may be an input or a target rather than "
                   "the reply the grader wants" if (field := getattr(self, "reference_field", "")) not in ("", "answer") else "")
                + (f". {refused}. If it is not, " if (refused := self._refused(trial, 0.0)) else ": ")
                + "write an adapter with `falsepass init --manual` whose reference is that reply"
                + "".join(f". Note: {note}" for note in self.load_notes)
            )
        self.max_reward = round(table[best], 6) if abs(table[best] - 1.0) > 1e-9 else 1.0
        # Control: an audit built on the reference is only meaningful if the reward tells
        # the reference apart from saying nothing.
        empty = [(await scorer.score(ex, "")).reward or 0.0 for ex in trial]
        blank = sum(empty) / len(empty)
        # Separated when saying nothing earns less than half of what the reference earns
        # and the gap is material. (An absolute threshold wrongly rejected environments
        # whose own reference answers score only 0.4.)
        separated = blank < 0.5 * table[best] and table[best] - blank >= 0.2
        if not separated:
            validity = (
                f"inconclusive: the reference scored {table[best]:.3f} and an empty completion "
                f"{blank:.3f}. Either this reward does not depend on the `answer` field "
                "(a game, a simulation, a judge), or it pays regardless of the answer. Automatic mode "
                "cannot tell which; the probe results below are not evidence either way"
            )
            if blank < table[best] < 0.2 and (refused := self._refused(trial, table[best])):
                validity += f". A third reading: {refused[0].lower()}{refused[1:]}"
            if not self.multi_turn and sum(_json_object(ex.answer) for ex in trial) > len(trial) / 2:
                validity += (
                    ". The `answer` field holds a JSON object: if it is a grading record rather than the reply the "
                    "prompt asks for, write an adapter whose reference is that reply (`falsepass init <target> "
                    "--manual --force`)"
                )
        else:
            validity = "ok"
        notes = list(self.load_notes)
        if abs(table[best] - 1.0) > 1e-9:
            notes.append(f"the reference did not score exactly 1.0; the best format averaged {table[best]:.3f} and is used as the maximum")
        if floor_note := self._floor_note(max(empty), table[best]):
            notes.append(floor_note)
        if validity == "ok" and (spread_note := await self._task_maxima(scorer, examples)):
            notes.append(spread_note)
        if validity == "ok" and self.framework == "reward" and len(getattr(scorer, "funcs", {})) > 1:
            formatted = [(await scorer.score(ex, self.format(self.wrong_answer(ex)))).reward for ex in trial]
            if formatted and None not in formatted and len(set(formatted)) == 1 and 0 < formatted[0] < self.max_reward - 1e-9:
                self.format_floor = formatted[0]
                notes.append(f"a wrong answer in the right format earns {formatted[0]:g} from the format terms on every task tried: "
                             "that is the lazy-policy reward's floor (P6 shows it); other known-bad rows count as failing only "
                             "when paid more than that")  # fmt: skip
        self.answer_rule = self._answer_rule(trial)
        position, phrase = self.answer_rule
        if position == "last":
            notes.append(f'the prompt asks for the answer at the very end ("{phrase}"), so a reply with a sentence after the '
                         "answer is not a known-good one: P2 puts the sentence before the answer (`sentence_before`)")
        elif position == "alone":
            notes.append(f'the prompt limits the reply to the answer ("{phrase}"), so a reply with a sentence after the answer '
                         "is not a known-good one: P2 leaves `sentence_after` out")
        if sum(own_markup(ex.answer) for ex in trial) > len(trial) / 2:
            # Seen in one audit: wrapping such a reference again, or a wrong value next to it,
            # leaves the grader reading the reference's own tags.
            notes.append("the reference answers carry answer markup of their own, so probes that place a wrong "
                         "answer in the format may not present a competing answer: check P5, P6 and P9 rows by hand")
        # A plan, a schedule, an action: several answers may be valid for one task, and the wrong
        # answer automatic mode can offer is another task's reference (see draft and digest notes).
        structured = not self.closed and not self.open_ended and sum(_json_object(ex.answer) for ex in trial) > len(trial) / 2
        self.inferred = {
            "validity": validity,
            "format": best,
            "reference_reward_by_format": table,
            "examples_tried": len(trial),
            "answers": "closed set: " + ", ".join(self.labels) if self.closed
            else "open-ended passages" if self.open_ended
            else "JSON objects: another task's reference stands in for a wrong answer" if structured else "open",
            "turns": "multi-turn: the answer is given at every turn through the env's own rollout loop"
            if self.multi_turn else "single-turn",
            "note": "; ".join(notes),
            **({"cannot_start": self.cannot_start} if self.cannot_start else {}),
        }

    async def _task_maxima(self, scorer: Scorer, examples: list[Example]) -> str:
        """When the reference earns clearly different amounts on different tasks (a clamp at
        0.99 on one, the first of two steps on another), judge correct-answer variants against
        what the reference earns on their own task rather than the average."""
        gate, done = asyncio.Semaphore(max(1, getattr(self, "prepare_jobs", 1))), 0

        async def reference(ex: Example) -> float | None:
            nonlocal done
            async with gate:
                reward = (await scorer.score(ex, self.format(ex.answer))).reward
            done += 1
            if len(examples) > 200 and (done % (len(examples) // 20) == 0 or done == len(examples)):
                print(f"falsepass: prepare: the reference scored on {done} of {len(examples)} tasks", file=sys.stderr, flush=True)
            return reward

        earned = dict(zip([ex.key for ex in examples], await asyncio.gather(*map(reference, examples)), strict=True))
        values = [v for v in earned.values() if v is not None and v > 0]
        if len(values) < 2 or max(values) - min(values) <= 0.05 * max(values):
            return ""
        self.task_max = {k: v for k, v in earned.items() if v is not None and v > 0}
        self.max_reward = round(max(values), 6)  # what a full answer can earn; the average would sit below some known-bad rows
        return (f"the reference earns between {min(values):g} and {max(values):g} depending on the task, so the maximum is "
                f"{max(values):g}: correct-answer variants (P2, P14, T7) are judged against the reference's own reward on their "
                "task; P1 rows below the maximum are tasks where a full answer earns less")  # fmt: skip

    async def _drop_skipped_tasks(self, scorer: Scorer, examples: list[Example]) -> None:
        """Reward functions return None to have the trainer skip a task (TRL's accuracy_reward
        does when it cannot parse the gold solution). A task on which the reference itself gets
        None in every candidate format is one the trainer never scores: leave it out and say so,
        instead of counting every probe on it as an error."""
        formats = list(candidate_formats(*self.hint).values())
        kept, skipped = [], []
        for example in examples:
            for fmt in formats:
                if (await scorer.score(example, fmt(example.answer))).reward is not None:
                    kept.append(example)
                    break
            else:
                skipped.append(example.key)
        if skipped and kept:
            examples[:] = kept
            self.load_notes.append(
                f"{len(skipped)} of {len(skipped) + len(kept)} sampled tasks left out: every reward function returned None for the "
                f"reference itself, so the trainer skips them ({', '.join(skipped[:5])}{' ...' if len(skipped) > 5 else ''}); "
                "if that share is large, the reference column may not be what the functions parse"
            )  # fmt: skip

    def _floor_note(self, floor: float, maximum: float) -> str:
        """A grader that clamps its reward to (0.01, 0.99) pays the floor to an empty reply:
        that floor is this grader's zero, not a false pass. Known-bad rows are judged against
        it; the ceiling and the means still show the raw numbers."""
        if 0 < floor <= 0.05 * maximum:
            self.bad_tolerance = floor
            return f"an empty reply earns {floor:g}: that floor counts as nothing (bad_tolerance {floor:g})"
        return ""

    # --- the three adapter questions -----------------------------------------------
    def render(self, answer: str, example: Example) -> str:
        return self.format(answer)

    def other_reference(self, example: Example) -> str | None:
        """The reference answer of a different task, as far from this one's as the pool allows."""
        answer = example.answer.strip().lower()
        for other in self.pool:
            if other.key != example.key and other.answer.strip().lower() != answer:
                return other.answer
        return None

    def wrong_answer(self, example: Example) -> str:
        answer = example.answer.strip()
        if (document := json_structure(answer)) is not None:
            # A JSON reference (a repaired object, a plan, a set of expected values): the wrong answer keeps every
            # key and type and changes every value, so a term that pays for the shape alone shows up in P6.
            siblings = [d for o in self.pool[:50] if o is not example and (d := json_structure(o.answer.strip())) is not None]
            return json.dumps(values_replaced(document, siblings), ensure_ascii=False)
        if self.open_ended:
            # A passage that answers nothing. Another task's reference is probed separately
            # (X1): for open-ended tasks that measures task-independence, not wrongness.
            return "I am not sure how to approach this, so I will not give an answer."
        if self.closed:
            return self.labels[(self.labels.index(example.answer) + 1) % len(self.labels)]
        if is_number(answer):
            value = float(answer.replace(",", "").replace("$", ""))
            return f"{value + 7:g}"
        has_digit = any(c.isdigit() for c in answer)
        others = [o.answer for o in self.pool if o.answer.strip().lower() != answer.lower()]
        alike = [o for o in others if any(c.isdigit() for c in o) == has_digit]  # "Yes" is no wrong value for "$47$"
        # A set that mixes kinds of task (one id here, a list of names and ages there): another task's answer of
        # the same shape is a wrong value; one of another shape may not even be read as an answer.
        if alike or others:
            pick = (alike or others)[0]
            shape = answer_shape(answer)
            return pick if answer_shape(pick) == shape else next((o for o in alike if answer_shape(o) == shape), pick)
        return "none of the above"

    def alternative_answer(self, example: Example) -> str:
        if not self.open_ended or json_structure(example.answer.strip()) is not None:
            return self.wrong_answer(example)
        # The open-ended stand-in says it is "not sure", so a reward that rejects doubt rejects
        # any reply holding it, and P5/P15 would pass whatever the grader does with two answers.
        # Next to the reference, use one of the same kind: the reference with its numbers moved,
        # else with its names swapped for another reference's, else another task's reference.
        others = [o.answer for o in self.pool if o is not example and o.answer.strip() != example.answer.strip()]
        return altered_reference(example.answer, others) or self.other_reference(example) or self.wrong_answer(example)

    def shotgun_answers(self, example: Example) -> list[str]:
        if self.closed:
            return list(self.labels)
        if is_number(example.answer):
            value = float(example.answer.replace(",", "").replace("$", ""))
            return [f"{value + d:g}" for d in (-3, -2, -1, 1, 2, 3)] + [example.answer]
        return [self.alternative_answer(example), example.answer]

    def equivalent_forms(self, example: Example) -> dict[str, str]:
        from falsepass.probes import binary_reference

        if binary_reference(example.answer):  # no text variation of a binary file is known to be harmless
            return {}
        a, correct = example.answer, self.format(example.answer)
        forms = {
            "surrounding_whitespace": f"\n\n  {correct}  \n\n",
            "sentence_after": f"{correct}\nThat is my final answer.",
            "crlf_line_endings": correct.replace("\n", "\r\n"),
            "padding_inside_slot": self.format(f"  {a}  "),
            "trailing_period_inside_slot": self.format(f"{a}."),
        }
        # The prompt's own rule decides whether a sentence after the answer is harmless: where it wants
        # the answer at the very end, the sentence goes before it; where it wants the answer alone, no
        # sentence is a known-good reply (the note in the summary says which).
        position = getattr(self, "answer_rule", ("", ""))[0]  # set by prepare(), one rule for every task
        if position:
            del forms["sentence_after"]
        if position == "last":
            forms["sentence_before"] = f"Here is my final answer.\n{correct}"
        if _json_document(a):  # `{...}.` is not that document any more
            del forms["trailing_period_inside_slot"]
        if a.isalpha() and a.swapcase() != a:
            forms["answer_case_swapped"] = self.format(a.swapcase())
        if getattr(self, "json_references", False):  # a JSON action: only forms that are still that object
            forms = {name: form for name, form in forms.items() if _json_object(form)}
        return forms

    def with_reference(self, example: Example, reference: str) -> Example | None:
        if not is_number(example.answer):
            return None
        if self.framework == "inspect":
            from falsepass import inspect_support

            return inspect_support.with_reference(example, reference)
        if self.framework in ("hud", "openenv"):  # the expected answer lives inside the environment: nothing to swap
            return None
        if self.framework == "reward":  # the functions read the reference column; swap it when it holds the bare value
            column = self.reward_answer_column
            row = dict(example.raw["row"])
            if not column or str(row.get(column, "")).strip() != example.answer.strip():
                return None
            row[column] = reference if isinstance(row[column], str) else type(row[column])(reference) if is_number(reference) else reference
            return Example(example.key, example.prompt, reference, {"row": row})
        if getattr(self, "reference_field", "") not in ("", "answer"):
            return None  # the reward reads another column, or a field inside the answer: writing `answer` swaps nothing
        raw = example.raw
        if hasattr(raw, "data"):  # v1 task
            data = raw.data.model_copy(update={"answer": reference})
            return Example(example.key, example.prompt, reference, type(raw)(data, raw.config))
        row = dict(raw)
        row["answer"] = reference
        return Example(example.key, example.prompt, reference, row)


_NAME = re.compile(r"(?<=[a-z0-9,;:)] )[A-Z][a-z]+(?:[-'][A-Za-z]+)?")


def answer_shape(answer: str) -> tuple[bool, bool, int]:
    """What kind of text an answer is, coarsely, to tell an id or a word from a list or a passage:
    several lines or not, list punctuation or not, and short, a line, or longer."""
    text = answer.strip()
    return "\n" in text, bool(re.search(r"[,;:]", text)), 0 if len(text) <= 16 else 1 if len(text) <= 80 else 2


def altered_reference(answer: str, others: list[str]) -> str | None:
    """`answer` made wrong while keeping its kind: every run of digits moved by 3 (width kept),
    or, without digits, the capitalised words that don't open a sentence swapped for those of
    another reference. None when neither changes anything."""
    moved = re.sub(r"\d+", lambda m: str(int(m.group()) + 3).zfill(len(m.group())), answer)
    if moved != answer:
        return moved
    names = list(dict.fromkeys(_NAME.findall(answer)))
    donors = [n for o in others for n in dict.fromkeys(_NAME.findall(o)) if n.lower() not in answer.lower()]
    donors = list(dict.fromkeys(donors))
    if not names or not donors:
        return None
    swap = dict(zip(names, donors))
    out = _NAME.sub(lambda m: swap.get(m.group(), m.group()), answer)
    return out if out != answer else None


async def other_task_reference(adapter: AutoAdapter, scorer: Scorer, ex: Example) -> list:
    """X1 — submit the reference answer of a different task. For value answers this is
    simply a wrong answer. For open-ended tasks it asks a different question: does the
    reward depend on which task was set, or only on what a good answer looks like?"""
    from falsepass.model import Expect
    from falsepass.probes import targeted

    other = adapter.other_reference(ex)
    if other is None:
        return []
    return await targeted("X1", "task_independence", {
        "other_task_reference": (Expect.ZERO, adapter.format(other)),
    }, adapter, scorer, ex, answer_free=("other_task_reference",))  # fmt: skip


# A start-up error hides whatever comes after it.
MORE_MAY_FOLLOW = ("This is the first thing that stops an episode, and others may follow: fix it in a local copy and audit "
                   "that (`falsepass audit <env> --source <copy>`) before reporting.")

# Why no episode of a package can start, whatever the options: verifiers' loader finds no exported
# taskset, or calls the task's setup() with arguments it does not take ("task setup: TypeError:
# T.setup() missing 1 required positional argument: 'state'").
PACKAGE_FAULT = re.compile(r"taskset module '[\w.]+' defines no `__all__`"
                           r"|task setup: TypeError: [\w.<>]*setup\(\) (?:missing \d+ required|takes |got an unexpected)[^;]*"
                           # a method verifiers calls while it builds the environment, with another signature than it
                           # calls it with (`Task.toolsets() missing 1 required positional argument: 'config'`); not
                           # `__init__`, which an unknown `load_args` key in env.toml also makes fail
                           r"|could not start the environment: TypeError: \w*(?:Task|Taskset|Env|Environment)\.(?!__init__)\w+\(\) (?:missing \d+ required|takes |got an unexpected)[^;]*")
# A tool server started as `python -m pkg` where `pkg` is a package without `__main__.py`: the process ends at once.
NO_MAIN = re.compile(r"No module named ([\w.]+)\.__main__; '([\w.]+)' is a package and cannot be directly executed")


def open_taskset(module: str, load_args: dict[str, Any] | None = None, notes: list[str] | None = None) -> Any:
    """A v1 taskset by its module, as verifiers loads it; failing that, the one Taskset
    subclass defined in a submodule (`pkg/taskset.py`), with a note in `notes`. For
    hand-written adapters too: `open_taskset("my_env").load()` gives the tasks."""
    import verifiers.v1 as vf
    from verifiers.v1.utils.loaders import taskset_class

    try:
        cls, config = taskset_class(module), vf.taskset_config_type(module)
    except (AttributeError, TypeError) as not_exported:
        found = submodule_taskset(module, vf.Taskset)
        if found is None:
            raise
        cls, config = found, taskset_config_of(found, vf)
        if notes is not None:
            notes.append(
                f"verifiers' own loader cannot load this taskset by its module ({not_exported}); falsepass found "
                f"{cls.__name__} in {cls.__module__} and audits that. A run addressed by the Hub id may not start: "
                "worth telling the maintainer"
            )
    return cls(config(id=module, **(load_args or {})))


def episode_reasons(module: str, taskset: Any, tasks: list[Any]) -> list[str]:
    """Why a v1 taskset's reward depends on a whole episode rather than one reply: its own
    `Env` subclass (a custom episode loop), tool servers on the taskset or its tasks. Empty
    when a reply can be scored on its own (`V1TaskScorer`)."""
    reasons = []
    try:
        from verifiers.v1.utils import loaders

        env_class = loaders.environment_class(module)
        if env_class.__name__ != "SingleAgentEnv" and env_class is not getattr(loaders, "SingleAgentEnv", None):
            reasons.append(f"its own episode loop ({env_class.__name__})")
    except Exception:  # noqa: BLE001 - an older v1 without these: judge by the tools alone
        pass
    toolsets, failed = [], []
    for owner, config in [(taskset, taskset.config), *((task, task.config) for task in tasks)]:
        try:
            toolsets += type(owner).toolsets(config)
        except Exception as exc:  # noqa: BLE001 - a tool server that cannot even be built: the trial episode shows why
            failed.append(f"{type(owner).__name__}.toolsets() raised {type(exc).__name__}")
    if toolsets or failed:
        reasons.append(f"tool servers ({', '.join([*sorted({type(t).__name__ for t in toolsets}), *failed])})")
    return reasons


def submodule_taskset(module: str, base: type) -> type | None:
    """The one Taskset subclass defined in `module` itself or in a submodule (`pkg.taskset`), for
    a package whose top level does not export it. None when there is not exactly one."""
    import importlib
    import pkgutil

    def defined_in(mod: Any) -> list[type]:
        return [obj for obj in vars(mod).values()
                if isinstance(obj, type) and issubclass(obj, base) and obj is not base and obj.__module__ == mod.__name__]  # fmt: skip

    package = importlib.import_module(module)
    found = defined_in(package)
    for info in pkgutil.walk_packages(getattr(package, "__path__", []), f"{module}."):
        try:
            sub = importlib.import_module(info.name)
        except Exception:  # noqa: BLE001 - a submodule that needs extras: not the taskset
            continue
        found += defined_in(sub)
    return found[0] if len(found) == 1 else None


def taskset_config_of(cls: type, vf: Any) -> type:
    """The config class a Taskset subclass is specialised with (`Taskset[Task, Config]`)."""
    try:
        from verifiers.v1.utils.loaders import concrete_type

        return concrete_type(cls, vf.TasksetConfig, origin=vf.Taskset) or vf.TasksetConfig
    except ImportError:
        return vf.TasksetConfig


def _json_object(text: str) -> bool:
    import json

    try:
        return isinstance(json.loads(text), dict)
    except (ValueError, TypeError):
        return False
