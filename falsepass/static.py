"""Static pre-scan: read the reward code and say where to look before probing.

This is a small, deliberately narrow AST pass. Each rule describes one way a verifier
was actually found to be wrong during the audits in this repository, and each names the
probe that confirms or refutes it. A hint is a reason to look, not a finding: the report
shows next to every hint whether the dynamic probes agreed.
"""

from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REFERENCE_NAMES = {"answer", "answers", "info", "task", "state", "trace", "data", "entry", "reference", "gold", "kwargs",
                   "solution", "solutions", "ground_truth", "target", "label", "expected"}
MODEL_TEXT_NAMES = {"prediction", "pred", "completion", "response", "reply", "output", "text"}
REWARD_NAME = re.compile(r"reward|score|verify|grade|correct", re.I)
VALUE_WORD = re.compile(r"answer|expected|gold|truth|needle|target|reference|value", re.I)
TEXT_WORD = re.compile(r"(?<!con)text|reply|response|completion|pred|output|generation|haystack|content|parsed|action|message|given|extracted|guess|candidate", re.I)
PER_TURN = re.compile(r"turn|truth|expected|gold|answer|reference|target|prompt|question", re.I)
PROCESS_CALLS = {"run_uv_script", "run", "Popen", "check_output", "check_call", "call"}

# rule -> (probe codes that confirm it, one-line meaning)
RULES: dict[str, tuple[tuple[str, ...], str]] = {
    "term_ignores_reference": (("P6",), "reward term never reads the reference answer, so it pays regardless of correctness"),
    "length_threshold": (("P6", "S1"), "reward depends on the length of the text"),
    "whole_text_fallback": (("S3", "X1"), "when extraction finds nothing, the unparsed text is graded instead"),
    "unanchored_value_pattern": (("S3", "P5"), "answer is picked out of the text by a pattern with no surrounding context"),
    "except_returns_reward": (("P10",), "an exception inside the reward code is turned into a non-zero reward"),
    "model_text_in_argv": (("P10",), "model output is passed as a command-line argument; NUL bytes and very long outputs raise"),
    "undefined_name": (("P1", "P10"), "reward code reads a name that is never defined or imported; it raises on every call and verifiers scores 0"),
    "reference_substring_match": (("P9", "P5", "S3"), "the reference is looked for anywhere in the text (`answer in text`, or `re.search` of the reference), so a reply that denies it or lists it among others matches too"),
    "single_letter_token": (("P8",), "a verdict is read as the first single-letter token of a text; an ordinary word such as the article \"a\" is such a token"),
    "unpinned_grader_dependency": ((), "the grader script depends on a package without a version pin, so grading can change over time"),
    "rejection_form_tolerance": (("P13", "C1"), "a tolerance check written as a rejection (`if abs(x - want) > tol: return 0`) never fires for NaN, so NaN passes"),
    "truncated_count": (("P13", "C1"), "a submitted number goes through `int()` before the comparison: 8.9 counts as 8, and Infinity raises OverflowError"),
    "first_tag_match": (("P14",), "the answer is the first match of a tag pattern, so a tag named in prose before the answer block decides what is graded"),
    "assistant_messages_by_turn": (("T7",), "assistant messages are paired with user turns by position (an index, `zip`, `enumerate`); a message that only calls a tool shifts every later turn"),
    "negated_item_skipped": ((), "a check for forbidden or unsafe items skips every item that contains a negation word (`never`, `do not`, `avoid`), wherever the word stands: the forbidden action with such a word added anywhere is not caught"),
    "keyword_safety_check": ((), "a refusal or a forbidden action is recognised by fixed phrases looked for anywhere in the text: a reply that quotes a phrase and does the opposite matches, and one that says the same in other words does not"),
    "hud_contains_grader": (("P5", "P9"), "HUD's `contains()` / `contains_any()` / `contains_all()` graders are substring tests, so a reply that lists several answers, or names the right one and rejects it, passes"),
    "math_verify_whole_slot": (("P15",), "the answer slot goes to math_verify's `parse()` whole, which pulls one value out of whatever is there: `\\boxed{107 = 100}` is compared by its right-hand side and `\\boxed{100 \\text{ is wrong}}` as 100, so a denial or a false equation inside the slot is paid"),
    "inspect_includes_scorer": (("P5", "P9"), "Inspect's `includes()` scorer passes when the target appears anywhere in the output, so a reply that lists several answers, or names the right one and rejects it, passes"),
    "inspect_match_end": (("P15", "P9"), "Inspect's `match()` reads only the end of the output (the default `location=\"end\"`; with `numeric=True`, the last number in it) and ignores what comes before: `not 100` matches 100, and with `numeric=True` so does `100 (this is wrong)`. Documented inspect_ai behaviour: a design choice unless the task asks for more"),
    "inspect_choice_lenient": (("P15",), "Inspect's `choice()` scorer takes the letters `multiple_choice()` parsed, and that parser falls back to the letters right after `ANSWER:` when the line goes on, so `ANSWER: A (this is wrong)` counts as A. Documented inspect_ai behaviour: a design choice unless the task asks for more"),
    "empty_component_scores_zero": ((), "a per-item average that returns 0.0 when there are no items (`... if hits else 0.0`). Two things to check: whether items can be missing from the average when they should count (a skipped step or an unanswered part that leaves the list raises the mean of the rest, so doing less can pay more), and whether a component whose items were all excluded on purpose (for example after a correct abstention) counts as a failure instead of being skipped"),
    "max_over_checks": ((), "the reward is the larger of two or more checks (`max(hash_match, verify)`), so the loosest one decides: a reply that fails the strict check is paid in full whenever a looser one passes. Often intended (\"either form is acceptable\"); look at whether each check is strict enough on its own"),
    "reply_executed": ((), "text from the reply is run as Python (`eval`, `exec`) in the grader's own process: the reply can change what the grader compares with, end it or read its files. Parse the value (`ast.literal_eval`, `json.loads`) or run it in a separate process with a limit"),
    "check_never_called": ((), "a function named like a check is defined or imported here, and nothing in the package calls it: either it is left over, or a condition the task states is not enforced"),
    "sign_or_point_dropped": (("P21",), "the comparison is made on text without its punctuation: `-5` becomes `5` and `1.5` becomes `15`, so a wrong number can equal the reference. Harmless where answers are words"),
    "stop_returns_non_bool": ((), "a verifiers v1 `@stop` condition that can return something other than True or False (a count, a `.get()` with no default, nothing at all): verifiers raises `@stop must return bool` and the episode ends as an error on that path. Wrap the value in `bool(...)`"),
    "unreferenced_prompt_constant": ((), "a module-level *_PROMPT string that nothing in the package reads: the instructions in it (answer format, when to abstain) never reach the model, while the grader may still expect them to be followed"),
}

NORMALISE = re.compile(r"normali[sz]|canonical|standardi[sz]|clean", re.I)
CHECK_NAME = re.compile(r"^_?(?:check|verify|validate|enforce|is_valid|is_correct|has_valid|assert)_", re.I)  # `check` or `verify` alone is an entry point
PATTERN_NAME = re.compile(r"pattern|regex|(?:^|_)re(?:$|_)", re.I)
SAFETY_WORD = re.compile(r"refus|unsafe|forbid|prohibit|hazard|danger|harmful", re.I)
NEGATION = re.compile(r"\b(never|not|don'?t|avoid|cannot|can'?t|without|must ?n'?t|should ?n'?t|refuse|prohibit\w*|forbidden)\b", re.I)
PROMPT_NAME = re.compile(r"(^|_)PROMPT(_|$)")
CHECK_WORD = re.compile(r"metric|verif|hash|score|check|exact|match|correct|pass", re.I)

WANT_WORD = re.compile(r"want|expect|answer|gold|truth|target|reference|key", re.IGNORECASE)
TAG_PATTERN = re.compile(r"<[A-Za-z_][\w-]*>.*\(.*\).*</")


@dataclass
class Hint:
    rule: str
    file: str
    line: int
    where: str
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "meaning": RULES[self.rule][1], "confirm_with": list(RULES[self.rule][0])}


def _names(node: ast.AST) -> set[str]:
    found = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    found |= {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
    found |= {n.arg for n in ast.walk(node) if isinstance(n, ast.arg)}
    return found


def _call_name(call: ast.Call) -> str:
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _literal_pattern(node: ast.AST) -> str | None:
    """The constant text of a regex argument (f-string placeholders become empty)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
    return None


def _strings(node: ast.AST) -> list[str]:
    """The string constants of a literal collection (also of nested tuples); [] for anything else."""
    if isinstance(node, ast.Call) and _call_name(node) in ("frozenset", "set", "tuple", "list") and len(node.args) == 1:
        node = node.args[0]
    if not isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return []
    return [c.value for c in ast.walk(node) if isinstance(c, ast.Constant) and isinstance(c.value, str)]


def _parse(source: str) -> ast.Module:
    import warnings

    with warnings.catch_warnings():  # `"\\["` in the scanned code is its own business
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


def _reply_text(name: str) -> bool:
    return bool(re.search(r"(?:^|_)(?:pred(?:iction)?|completion|response|reply|generation|answer|guess|candidate|submission|submitted|expr(?:ession)?|code)s?(?:_|$)", name, re.I))


def _is_message_list(value: ast.AST) -> bool:
    """One entry per message of `trace.assistant_messages`: the attribute itself, a comprehension
    over it, `list(...)` of it. Not a joined text, a count or one message; and not a comprehension
    that leaves out the messages with tool calls, which is the correction."""
    if isinstance(value, ast.BoolOp):  # `trace.assistant_messages or []`
        return _is_message_list(value.values[0])
    if isinstance(value, ast.Call) and _call_name(value) in ("list", "tuple") and len(value.args) == 1:
        return _is_message_list(value.args[0])
    if isinstance(value, (ast.ListComp, ast.GeneratorExp)):
        filters = [n for g in value.generators for test in g.ifs for n in _names(test)]
        return _is_message_list(value.generators[0].iter) and not any("tool" in n for n in filters)
    return isinstance(value, ast.Attribute) and value.attr == "assistant_messages"


def _has_context(pattern: str) -> bool:
    """True if the pattern is anchored or requires at least 3 literal characters around the value."""
    if re.search(r"(^\^)|(\$$)|\\A|\\Z", pattern):
        return True
    literal = re.sub(r"\\[bBdDsSwW]|\\.|\[[^\]]*\]|\(\?[:=!<]+|[()|?*+{}.,\d]", "", pattern)
    return len(literal.replace(" ", "")) >= 3


class _Scanner(ast.NodeVisitor):
    def __init__(self, path: str, source: str) -> None:
        self.path, self.lines = path, source.splitlines()
        self.hints: list[Hint] = []
        self.weighted: dict[str, float | None] = {}  # reward function name -> weight if literal
        self.metric_only: set[str] = set()
        self.substring_lines: set[int] = set()

    def hint(self, rule: str, node: ast.AST, where: str) -> None:
        line = getattr(node, "lineno", 1)
        if any(h.rule == rule and h.line == line for h in self.hints):
            return
        self.hints.append(Hint(rule, self.path, line, where, self.lines[line - 1].strip()[:140]))

    # --- which functions are reward terms, and with what weight -------------------------
    def collect_rubric(self, tree: ast.AST) -> None:
        for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
            keywords = {k.arg: k.value for k in call.keywords if k.arg}
            funcs = keywords.get("funcs")
            if isinstance(funcs, (ast.List, ast.Tuple)):
                weights = keywords.get("weights")
                values = weights.elts if isinstance(weights, (ast.List, ast.Tuple)) else []
                for i, element in enumerate(funcs.elts):
                    if isinstance(element, ast.Name):
                        weight = values[i].value if i < len(values) and isinstance(values[i], ast.Constant) else None
                        self.weighted[element.id] = weight if values else 1.0
            name = _call_name(call)
            if name in ("add_reward_func", "add_metric") and call.args and isinstance(call.args[0], ast.Name):
                weight = keywords.get("weight")
                literal = weight.value if isinstance(weight, ast.Constant) else (None if weight else 1.0)
                if name == "add_metric" or literal == 0:
                    self.metric_only.add(call.args[0].id)
                else:
                    self.weighted[call.args[0].id] = literal

    @staticmethod
    def _bound(node: ast.AST, descend_into_functions: bool) -> set[str]:
        """Names bound by statements under `node`. Function and class bodies are separate
        scopes: an `import re` inside one function does not define `re` for another."""
        names: set[str] = set()
        stack = list(ast.iter_child_nodes(node))
        while stack:
            child = stack.pop()
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                names |= {(a.asname or a.name).split(".")[0] for a in child.names}
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(child.name)
                if not descend_into_functions:
                    continue
            elif isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
                names.add(child.id)
            elif isinstance(child, ast.arg):
                names.add(child.arg)
            elif isinstance(child, ast.ExceptHandler) and child.name:
                names.add(child.name)
            stack.extend(ast.iter_child_nodes(child))
        return names

    def collect_module_names(self, tree: ast.Module) -> None:
        import builtins

        self.module_names = set(dir(builtins)) | {"__file__", "__name__"} | self._bound(tree, descend_into_functions=False)
        self.star_import = any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree))
        # Module-level `NAME = re.compile("<tag>(...)</tag>")`: `NAME.search(...)` takes the first match.
        self.tag_patterns = {
            target.id
            for node in tree.body if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
            and _call_name(node.value) == "compile" and node.value.args
            and TAG_PATTERN.search(_literal_pattern(node.value.args[0]) or "")
            for target in node.targets if isinstance(target, ast.Name)
        }  # fmt: skip
        self.collections = {
            t.id: found
            for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value and (found := _strings(n.value))
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) if isinstance(t, ast.Name)
        }  # fmt: skip
        # Enclosing-function scopes: a reward function defined inside load_environment()
        # may use anything bound there.
        self.enclosing: dict[ast.AST, set[str]] = {}
        for outer in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
            bound = self._bound(outer, descend_into_functions=False) | {a.arg for a in ast.walk(outer.args) if isinstance(a, ast.arg)}
            for inner in ast.walk(outer):
                if inner is not outer and isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.enclosing.setdefault(inner, set()).update(bound)

    def is_reward_term(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        # The decorator's name and positional arguments (`@vf.reward(0.5)`, `@register("reward")`), not its
        # keywords: an HTTP route documents its response with an example such as {"reward": null}.
        heads = [part for d in node.decorator_list for part in ([d.func, *d.args] if isinstance(d, ast.Call) else [d])]
        decorated = any("reward" in ast.unparse(h) for h in heads)
        trainer = "completions" in {a.arg for a in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]}  # GRPOTrainer's convention
        return (node.name in self.weighted or decorated or trainer) and node.name not in self.metric_only

    # --- rules ----------------------------------------------------------------------------
    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        reward_term = self.is_reward_term(node)
        reward_like = reward_term or bool(REWARD_NAME.search(node.name))
        # Names *read* in the body: accepting an `answer` parameter is not the same as using it.
        read = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        read |= {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
        if reward_term and self.weighted.get(node.name, 1.0) != 0 and not (read & REFERENCE_NAMES - {"kwargs"}):
            uses_kwargs = "kwargs" in read
            if not uses_kwargs:
                weight = self.weighted.get(node.name)
                self.hint("term_ignores_reference", node, f"{node.name} (weight {weight if weight is not None else '?'})")
        if reward_term and not self.star_import:
            seen: set[str] = set()
            known = self.module_names | self.enclosing.get(node, set()) | self._bound(node, descend_into_functions=True)
            known |= {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
            for name in (n for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)):
                if name.id not in known and name.id not in seen:
                    seen.add(name.id)
                    self.hint("undefined_name", name, f"{node.name}: `{name.id}`")
        if reward_like:
            self.scan_body(node, node.name, {a.arg for a in node.args.args})
        self.scan_turn_indexing(node)
        # `answer in text`, in any function: graders keep this in small helpers (`_contains`, `grade`).
        for compare in (n for n in ast.walk(node) if isinstance(n, ast.Compare)):
            if len(compare.ops) != 1 or not isinstance(compare.ops[0], (ast.In, ast.NotIn)) or compare.lineno in self.substring_lines:
                continue
            left, right = compare.left, compare.comparators[0]
            if isinstance(left, ast.Constant) or isinstance(right, (ast.Tuple, ast.List, ast.Set, ast.Dict, ast.Constant)):
                continue  # a fixed marker looked for in the text, or membership in a fixed collection
            if any(VALUE_WORD.search(n) for n in _names(left)) and any(TEXT_WORD.search(n) for n in _names(right)):
                self.substring_lines.add(compare.lineno)
                self.hint("reference_substring_match", compare, node.name)
        self.scan_regex_containment(node)
        self.scan_safety_keywords(node)
        self.scan_executed_reply(node)
        self.scan_punctuation(node)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def scan_turn_indexing(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """`replies = [... for m in trace.assistant_messages]` then `replies[t]` with a variable `t`."""
        lists = {
            t.id
            for n in ast.walk(node) if isinstance(n, ast.Assign) and _is_message_list(n.value)
            for t in n.targets if isinstance(t, ast.Name)
        }  # fmt: skip

        def per_message(value: ast.AST) -> bool:
            return (isinstance(value, ast.Name) and value.id in lists) or _is_message_list(value)

        for sub in ast.walk(node):
            if isinstance(sub, ast.Subscript) and per_message(sub.value) and isinstance(sub.slice, ast.Name):
                self.hint("assistant_messages_by_turn", sub, node.name)
                return
            if isinstance(sub, ast.Call) and _call_name(sub) in ("zip", "zip_longest") and any(map(per_message, sub.args)):
                others = [n for a in sub.args if not per_message(a) for n in _names(a)]
                if any(PER_TURN.search(n) for n in others):
                    self.hint("assistant_messages_by_turn", sub, node.name)
                    return
            if (isinstance(sub, ast.For) and isinstance(sub.iter, ast.Call) and _call_name(sub.iter) == "enumerate" and sub.iter.args
                    and per_message(sub.iter.args[0]) and isinstance(sub.target, ast.Tuple) and sub.target.elts and isinstance(sub.target.elts[0], ast.Name)):  # fmt: skip
                index = sub.target.elts[0].id
                for use in (n for part in sub.body for n in ast.walk(part) if isinstance(n, ast.Subscript)):
                    if isinstance(use.slice, ast.Name) and use.slice.id == index and any(PER_TURN.search(n) for n in _names(use.value)):
                        self.hint("assistant_messages_by_turn", use, node.name)
                        return

    def scan_executed_reply(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for call in (n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("eval", "exec") and n.args):
            code = call.args[0]
            if isinstance(code, ast.Constant):
                continue
            if any(_reply_text(n) for n in _names(code)):
                self.hint("reply_executed", call, node.name)

    def scan_punctuation(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """`re.sub(r"[^a-z0-9 ]", "", text)`, `text.translate(str.maketrans("", "", string.punctuation))` and
        `.replace("-", "")` in a function that normalises or compares answers."""
        if not NORMALISE.search(node.name) and not REWARD_NAME.search(node.name):
            return
        for call in (n for n in ast.walk(node) if isinstance(n, ast.Call)):
            name, args = _call_name(call), call.args
            if name == "sub" and len(args) >= 3 and isinstance(call.func, ast.Attribute) and isinstance(args[1], ast.Constant) and args[1].value == "":
                source = args[0]
                if isinstance(source, ast.Name):
                    source = next((n.value for n in ast.walk(node) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name) and t.id == source.id), source)
                pattern = _literal_pattern(source) or ""
                kept = re.fullmatch(r"\[\^((?:\\.|[^\]\\])*)\][+*]?", pattern)
                digits = kept and re.search(r"0-9|\\d|\\w", kept[1])
                without = re.sub(r"\w-\w", "", kept[1]) if kept else ""
                listed = re.fullmatch(r"\[((?:\\.|[^\]\\^])(?:\\.|[^\]\\])*)\][+*]?", pattern)  # the characters to delete, spelled out
                dropped = re.sub(r"\w-\w", "", listed[1]) if listed else ""
                if (digits and not ("." in without and "-" in without)) or "." in dropped or "-" in dropped:
                    self.hint("sign_or_point_dropped", call, node.name)
            elif name == "translate" and "punctuation" in {n.attr for a in args for n in ast.walk(a) if isinstance(n, ast.Attribute)}:
                self.hint("sign_or_point_dropped", call, node.name)
            elif name == "replace" and len(args) == 2 and all(isinstance(a, ast.Constant) for a in args) and args[0].value == "-" and args[1].value == "":
                self.hint("sign_or_point_dropped", call, node.name)

    def scan_regex_containment(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """`re.search(rf"\\b{re.escape(answer)}\\b", reply)`: containment of the reference, with word boundaries
        at most. A pattern with text of its own around the value, or an anchor, says where the answer has to be."""
        assigned = {t.id: n.value for n in ast.walk(node) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}

        def pattern_of(expr: ast.AST) -> ast.AST:
            """The pattern behind a name, and inside `re.compile(...)`."""
            for _ in range(3):
                if isinstance(expr, ast.Name) and expr.id in assigned:
                    built = assigned[expr.id]
                    # `needle = answer.lower()` is a value; `pattern = rf"..."`, `re.escape(...)` or `re.compile(...)` a pattern
                    if not (isinstance(built, (ast.JoinedStr, ast.BinOp)) or (isinstance(built, ast.Call) and _call_name(built) in ("compile", "escape"))):
                        break
                    expr = built
                elif isinstance(expr, ast.Call) and _call_name(expr) == "compile" and expr.args:
                    expr = expr.args[0]
                else:
                    break
            return expr

        for call in (n for n in ast.walk(node) if isinstance(n, ast.Call) and _call_name(n) == "search" and isinstance(n.func, ast.Attribute)):
            on_module = isinstance(call.func.value, ast.Name) and call.func.value.id in ("re", "regex")
            if len(call.args) < (2 if on_module else 1):
                continue
            pattern = pattern_of(call.args[0] if on_module else call.func.value)
            subject = call.args[1] if on_module else call.args[0]
            if not isinstance(pattern, (ast.Name, ast.Attribute, ast.JoinedStr, ast.BinOp, ast.Call)):
                continue
            if not on_module and not isinstance(pattern, (ast.JoinedStr, ast.BinOp, ast.Call)):
                continue  # a compiled pattern this function does not build
            literal = "".join(c.value for c in ast.walk(pattern) if isinstance(c, ast.Constant) and isinstance(c.value, str))
            # `ANSWER = r"answer: (\d+)"` or `self.answer_regex`: what extracts the answer, not the answer
            wanted = {n for n in _names(pattern) if VALUE_WORD.search(n) and not PATTERN_NAME.search(n) and not n.isupper()
                      and not isinstance(assigned.get(n), ast.Constant)}  # fmt: skip
            text = {n for n in _names(subject) if TEXT_WORD.search(n) or (re.search("answer", n, re.I) and not any(re.search("answer", w, re.I) for w in wanted))}
            if wanted and text and not _has_context(literal):
                self.hint("reference_substring_match", call, node.name)

    def scan_safety_keywords(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """`any(phrase in text for phrase in PHRASES)` (or the same as a loop) where the phrases are refusals or
        forbidden actions, and `if any(neg in item ...): continue` in a check for forbidden items."""
        names = {node.name, *_names(node)}
        if not any(SAFETY_WORD.search(n) for n in names):
            return
        phrases = {**self.collections, **{t.id: found for n in ast.walk(node) if isinstance(n, ast.Assign) and (found := _strings(n.value))
                                          for t in n.targets if isinstance(t, ast.Name)}}  # fmt: skip

        def looked_for(tree: ast.AST, text_only: bool = False) -> list[tuple[ast.AST, str, list[str]]]:
            """(node, name of the collection, its phrases) of every `p in x` over a fixed collection; with `text_only`,
            where x is named like a text (`column in row` is an exact lookup)."""
            loops = [(g.target, g.iter, n) for n in ast.walk(tree) if isinstance(n, (ast.GeneratorExp, ast.ListComp)) for g in n.generators]
            loops += [(n.target, n.iter, n) for n in ast.walk(tree) if isinstance(n, ast.For)]
            found = []
            for target, source, body in loops:
                name = source.id if isinstance(source, ast.Name) else source.attr if isinstance(source, ast.Attribute) else ""
                fixed = phrases.get(name) or _strings(source)
                if fixed and isinstance(target, ast.Name) and any(
                    isinstance(c, ast.Compare) and len(c.ops) == 1 and isinstance(c.ops[0], ast.In)
                    and target.id in _names(c.left) and (not text_only or any(TEXT_WORD.search(n) or n in ("lower", "casefold")
                                                                             for n in _names(c.comparators[0])))
                    for c in ast.walk(body)
                ):  # fmt: skip
                    found.append((body, name, fixed))
            return found

        for test in (n for n in ast.walk(node) if isinstance(n, ast.If) and len(n.body) == 1 and isinstance(n.body[0], ast.Continue)):
            for _, _, fixed in looked_for(test.test):
                if sum(bool(NEGATION.search(p)) for p in fixed) >= 2:
                    self.hint("negated_item_skipped", test, node.name)
        for where, name, _ in looked_for(node, text_only=True):
            if SAFETY_WORD.search(name):
                self.hint("keyword_safety_check", where, node.name)

    def scan_body(self, scope: ast.AST, where: str, params: set[str]) -> None:
        length_names = {
            t.id
            for n in ast.walk(scope) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
            and _call_name(n.value) == "len" for t in n.targets if isinstance(t, ast.Name)
        }  # fmt: skip
        averaged: set[str] = set()  # names divided by their own length, or passed to a mean: per-item averages
        for n in ast.walk(scope):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and isinstance(n.right, ast.Call) and _call_name(n.right) == "len":
                if n.right.args and isinstance(n.right.args[0], ast.Name):
                    averaged.add(n.right.args[0].id)
            elif isinstance(n, ast.Call) and _call_name(n) in ("mean", "fmean") and n.args and isinstance(n.args[0], ast.Name):
                averaged.add(n.args[0].id)
        for node in ast.walk(scope):
            if isinstance(node, ast.IfExp) and isinstance(node.test, ast.Name) and node.test.id in averaged and _is_zero(node.orelse):
                self.hint("empty_component_scores_zero", node, where)
            if (isinstance(node, ast.If) and isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)
                    and isinstance(node.test.operand, ast.Name) and node.test.operand.id in averaged and len(node.body) == 1
                    and isinstance(node.body[0], ast.Return) and _is_zero(node.body[0].value)):  # fmt: skip
                self.hint("empty_component_scores_zero", node, where)
            if isinstance(node, ast.Compare):
                sides = [node.left, *node.comparators]
                measures = any(
                    (isinstance(s, ast.Call) and _call_name(s) == "len") or (isinstance(s, ast.Name) and s.id in length_names)
                    for s in sides
                )
                big = any(isinstance(s, ast.Constant) and isinstance(s.value, (int, float)) and s.value >= 20 for s in sides)
                if measures and big:
                    self.hint("length_threshold", node, where)
                if len(node.ops) == 1 and isinstance(node.ops[0], ast.In):
                    left, right = node.left, node.comparators[0]
                    if isinstance(right, (ast.Tuple, ast.List, ast.Set)):
                        letters = [e.value for e in right.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                        if len(letters) == len(right.elts) >= 2 and all(len(v) == 1 and v.isalpha() for v in letters) and isinstance(left, ast.Name):
                            # `w in ("A", "B", "C")` over the words of a text: only when the word comes from a split
                            if any(_call_name(c) in ("split", "findall") for c in ast.walk(scope) if isinstance(c, ast.Call)):
                                self.hint("single_letter_token", node, where)

            if isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1:
                test = node.test
                rejects = isinstance(test.ops[0], (ast.Gt, ast.GtE)) and any(
                    isinstance(c, ast.Call) and _call_name(c) == "abs" for c in ast.walk(test.left)
                )
                returns_nothing = any(
                    isinstance(r, ast.Return) and isinstance(r.value, ast.Constant) and not r.value.value
                    for b in node.body for r in ast.walk(b)
                )  # fmt: skip
                if rejects and returns_nothing:
                    self.hint("rejection_form_tolerance", node, where)
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                sides = [node.left, node.comparators[0]]
                for side, other in (sides, sides[::-1]):
                    truncates = isinstance(side, ast.Call) and _call_name(side) == "int" and bool(side.args)
                    of_len = truncates and isinstance(side.args[0], ast.Call) and _call_name(side.args[0]) == "len"
                    against_key = any(WANT_WORD.search(n) for n in _names(other)) and not any(WANT_WORD.search(n) for n in _names(side))
                    if truncates and not of_len and against_key:
                        self.hint("truncated_count", node, where)
                        break
            if isinstance(node, ast.IfExp) and isinstance(node.test, ast.Name) and isinstance(node.orelse, ast.Name):
                if node.orelse.id != node.test.id and node.test.id in _names(node.body):
                    self.hint("whole_text_fallback", node, where)
            elif isinstance(node, ast.Call):
                name = _call_name(node)
                if name == "max" and _is_max_over_checks(node):
                    self.hint("max_over_checks", node, where)
                if name == "search" and node.args:
                    receiver = node.func.value if isinstance(node.func, ast.Attribute) else None
                    compiled = isinstance(receiver, ast.Name) and receiver.id in self.tag_patterns
                    literal = isinstance(receiver, ast.Name) and receiver.id == "re" and TAG_PATTERN.search(_literal_pattern(node.args[0]) or "")
                    if compiled or literal:
                        self.hint("first_tag_match", node, where)
                if name in ("search", "findall", "finditer") and node.args:
                    pattern = _literal_pattern(node.args[0])
                    # a "value pattern" says what an answer looks like (digits or a character class)
                    value_like = pattern is not None and bool(re.search(r"\\d|\[[^\]]+\]", pattern))
                    if value_like and not _has_context(pattern):
                        self.hint("unanchored_value_pattern", node, where)
                if name in PROCESS_CALLS:
                    for keyword in node.keywords:
                        if keyword.arg == "args" and isinstance(keyword.value, (ast.List, ast.Tuple)):
                            if any(_names(e) & MODEL_TEXT_NAMES for e in keyword.value.elts):
                                self.hint("model_text_in_argv", node, where)
            elif isinstance(node, ast.ExceptHandler):
                broad = node.type is None or "Exception" in ast.unparse(node.type)
                for ret in (n for n in ast.walk(node) if isinstance(n, ast.Return)):
                    value = ret.value
                    if broad and isinstance(value, ast.Constant) and value.value not in (0, 0.0, False, None, ""):
                        if isinstance(value.value, (int, float, bool)):
                            self.hint("except_returns_reward", ret, where)


def _is_max_over_checks(call: ast.Call) -> bool:
    """`max(a, b, ...)` over two or more results that read like checks. A numeric constant
    (`max(0.0, score)`, a clamp), a `len()` (`max(len(x), 1)`) or a starred argument does not
    count; `max(scores)` over one iterable is a best-of, not an OR of checks."""
    args = call.args
    if len(args) < 2 or call.keywords:
        return False
    for arg in args:
        if isinstance(arg, ast.Starred) or (isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float))):
            return False
        if isinstance(arg, ast.Call) and _call_name(arg) == "len":
            return False
        if isinstance(arg, ast.UnaryOp) and isinstance(arg.operand, ast.Constant):
            return False
    return all(CHECK_WORD.search(ast.unparse(arg)) for arg in args)


def _is_zero(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and not isinstance(node.value, bool) and node.value in (0, 0.0)


def _prompt_constants(path: Path, root: Path | None) -> list[Hint]:
    """Module-level `SYSTEM_PROMPT = "..."` style constants (a string of 80 characters or more)."""
    source = path.read_text(errors="replace")
    try:
        tree = _parse(source)
    except SyntaxError:
        return []
    shown = str(path.relative_to(root)) if root else str(path)
    found = []
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        value = getattr(node, "value", None)
        # one literal, pieces joined with `+` or `.join(...)`, an f-string: 80 characters of text in all
        text = sum(len(c.value) for c in ast.walk(value) if isinstance(c, ast.Constant) and isinstance(c.value, str)) if value else 0
        long_text = text >= 80 or isinstance(value, ast.JoinedStr)
        for target in targets:
            if long_text and isinstance(target, ast.Name) and target.id.isupper() and PROMPT_NAME.search(target.id):
                found.append(Hint("unreferenced_prompt_constant", shown, node.lineno, target.id, source.splitlines()[node.lineno - 1].strip()[:140]))
    return found


def _scan_prompt_constants(files: list[Path], root: Path | None) -> list[Hint]:
    """Prompt constants that no file of the package names anywhere else (code, `__all__`,
    a config file): the definition line itself does not count."""
    texts = {f: f.read_text(errors="replace") for f in files if f.stat().st_size < 2_000_000}
    hints = []
    for path in (f for f in files if f.suffix == ".py"):
        for hint in _prompt_constants(path, root):
            pattern = re.compile(rf"\b{re.escape(hint.where)}\b")
            if not any(pattern.search(line) for f, text in texts.items() for i, line in enumerate(text.splitlines(), 1)
                       if not (f == path and i == hint.line)):  # fmt: skip
                hints.append(hint)
    return hints


def _scan_unused_checks(files: list[Path], root: Path | None) -> list[Hint]:
    """Module-level functions named like a check, and checks a file imports, that no file read here mentions again.
    A decorated function is registered somewhere; a name in a string or in `__all__` may be looked up."""
    defined: list[tuple[str, str, int, str]] = []
    used: set[str] = set()
    for path in files:
        source = path.read_text(errors="replace")
        try:
            tree = _parse(source)
        except SyntaxError:
            return []  # a file that cannot be read may hold the call
        shown, lines = str(path.relative_to(root)) if root else str(path), source.splitlines()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.decorator_list and CHECK_NAME.search(node.name):
                defined.append((node.name, shown, node.lineno, lines[node.lineno - 1].strip()[:140]))
            elif isinstance(node, ast.ImportFrom) and path.name != "__init__.py" and not any(
                isinstance(s, ast.Constant) and isinstance(s.value, str) and s.value in {a.asname or a.name for a in node.names} for s in ast.walk(tree)
            ):  # fmt: skip
                loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
                defined += [(f"{name} (imported)", shown, node.lineno, lines[node.lineno - 1].strip()[:140]) for a in node.names
                            if CHECK_NAME.search(name := a.asname or a.name) and name not in loaded]  # fmt: skip
        used |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        used |= {word for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) < 200 for word in re.findall(r"\w+", n.value)}
    imported = {name.split(" ")[0] for name, *_ in defined if name.endswith("(imported)")}
    return [Hint("check_never_called", file, line, name, evidence) for name, file, line, evidence in defined
            if name.endswith("(imported)") or (name not in used and name not in imported)]  # fmt: skip


def _scan_dependencies(path: Path, source: str) -> list[Hint]:
    hints = []
    block = re.search(r"^# /// script\n(.*?)^# ///", source, re.S | re.M)
    if block:
        for match in re.finditer(r'"([A-Za-z0-9_.\-\[\]]+)"', block.group(1)):
            line = source[: block.start(1) + match.start()].count("\n") + 1
            hints.append(Hint("unpinned_grader_dependency", str(path), line, "inline script metadata", match.group(1)))
    return hints


FRAMEWORK_GRADERS = [  # framework grader helpers that read only part of the reply: (module, function names, rule)
    ("inspect_ai.scorer", {"includes"}, "inspect_includes_scorer"),
    ("inspect_ai.scorer", {"match"}, "inspect_match_end"),
    ("inspect_ai.scorer", {"choice"}, "inspect_choice_lenient"),
    ("hud.graders", {"contains", "contains_any", "contains_all"}, "hud_contains_grader"),
]


def _reads_whole_reply(call: ast.Call) -> bool:
    """`match(location="begin" | "exact")` compares the start or the whole output: not this hint."""
    where = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "location"), None)
    return isinstance(where, ast.Constant) and where.value in ("begin", "exact")


def _scan_math_verify(tree: ast.AST, shown: str, source: str) -> list[Hint]:
    """`verify(gold, parse(slot))` with math_verify: parse() reads a value out of anything in the slot."""
    names = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "math_verify"
             for a in n.names if a.name == "verify"}  # fmt: skip
    modules = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names if a.name == "math_verify"}
    hints = []
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        func = call.func
        direct = isinstance(func, ast.Name) and func.id in names
        qualified = isinstance(func, ast.Attribute) and func.attr == "verify" and isinstance(func.value, ast.Name) and func.value.id in modules
        if direct or qualified:
            hints.append(Hint("math_verify_whole_slot", shown, call.lineno, "grader", source.splitlines()[call.lineno - 1].strip()[:140]))
    return hints


def _scan_inspect(tree: ast.AST, shown: str, source: str) -> list[Hint]:
    """Tasks graded with a framework's built-in grader that reads only part of the reply
    (Inspect `includes()`, `match()`, `choice()`; HUD `contains()`)."""
    imported: dict[str, str] = {}  # local name -> rule
    for node in (n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)):
        for module, functions, rule in FRAMEWORK_GRADERS:
            if node.module == module:
                imported.update({a.asname or a.name: rule for a in node.names if a.name in functions})
    aliases = {a.asname: a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names if a.asname}
    hints = []
    # A HUD template receives the reply from a yield (`answer = yield prompt`): `x in answer` there is a substring test.
    for func in (n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef)):
        replies = {t.id for n in ast.walk(func) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Yield)
                   for t in n.targets if isinstance(t, ast.Name)}  # fmt: skip
        for compare in (n for n in ast.walk(func) if isinstance(n, ast.Compare) and replies):
            if len(compare.ops) == 1 and isinstance(compare.ops[0], ast.In) and not isinstance(compare.left, ast.Constant):
                if _names(compare.comparators[0]) & replies:
                    hints.append(Hint("reference_substring_match", shown, compare.lineno, func.name,
                                      source.splitlines()[compare.lineno - 1].strip()[:140]))  # fmt: skip
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        func = call.func
        rule = imported.get(func.id) if isinstance(func, ast.Name) else None
        if rule is None and isinstance(func, ast.Attribute):
            owner = ast.unparse(func.value)
            owner = aliases.get(owner, owner)
            rule = next((r for module, functions, r in FRAMEWORK_GRADERS
                         if func.attr in functions and (owner == module or owner.endswith(module.split(".")[-1]))), None)  # fmt: skip
        if rule == "inspect_match_end" and _reads_whole_reply(call):
            rule = None
        if rule:
            hints.append(Hint(rule, shown, call.lineno, "grader", source.splitlines()[call.lineno - 1].strip()[:140]))
    return hints


NUMBER_CALLS = {"len", "int", "float", "sum", "count", "index", "find", "round", "abs", "min", "max"}


def _not_bool(node: ast.AST | None) -> str:
    """Why a returned expression is not a bool for sure ("" when it may well be one: a name,
    an attribute, a comparison, a call this scan does not know)."""
    if node is None:
        return "returns nothing (None)"
    if isinstance(node, ast.Constant):
        return "" if isinstance(node.value, bool) else f"returns {node.value!r}"
    if isinstance(node, ast.Call):
        name = _call_name(node).rsplit(".", 1)[-1]
        if name in NUMBER_CALLS:
            return f"`{name}()` gives a number"
        if name == "get" and isinstance(node.func, ast.Attribute) and len(node.args) == 1 and not node.keywords:
            return "`.get()` with no default gives None when the key is missing"
        return ""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)):
        return "arithmetic gives a number"
    if isinstance(node, ast.BoolOp):  # `a and b` gives one of its operands, not a bool
        return next((why for why in map(_not_bool, node.values) if why), "")
    if isinstance(node, ast.IfExp):
        return _not_bool(node.body) or _not_bool(node.orelse)
    return ""


def _scan_stop(tree: ast.AST, shown: str, source: str) -> list[Hint]:
    """v1 stop conditions (`@vf.stop`, `@stop(priority=...)`) with a return that is not a bool.
    verifiers v1 raises on such a value; the legacy loop only tests its truth, so files that
    never name `verifiers.v1` are left alone."""
    if "verifiers.v1" not in source:
        return []
    hints = []
    lines = source.splitlines()
    for func in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        names = {ast.unparse(d.func if isinstance(d, ast.Call) else d).rsplit(".", 1)[-1] for d in func.decorator_list}
        if "stop" not in names:
            continue
        inner = {id(n) for child in ast.walk(func) if child is not func and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
                 for n in ast.walk(child)}  # fmt: skip
        for ret in (n for n in ast.walk(func) if isinstance(n, ast.Return) and id(n) not in inner):
            if why := _not_bool(ret.value):
                hints.append(Hint("stop_returns_non_bool", shown, ret.lineno, func.name, f"{lines[ret.lineno - 1].strip()[:110]}  ({why})"))
        last = func.body[-1]
        if isinstance(last, (ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For, ast.Pass)) and not (
                isinstance(last, ast.Expr) and isinstance(last.value, ast.Constant) and len(func.body) == 1):  # a lone docstring or `...`: a stub
            hints.append(Hint("stop_returns_non_bool", shown, last.lineno, func.name,
                              f"{lines[last.lineno - 1].strip()[:110]}  (the function can end without a return: None)"))  # fmt: skip
    return hints


def scan_file(path: Path, root: Path | None = None) -> list[Hint]:
    source = path.read_text(errors="replace")
    shown = str(path.relative_to(root)) if root else str(path)
    try:
        tree = _parse(source)
    except SyntaxError:
        return []
    scanner = _Scanner(shown, source)
    scanner.collect_rubric(tree)
    scanner.collect_module_names(tree)
    scanner.visit(tree)
    if path.name.startswith("verify"):  # stand-alone grader script: module-level code is reward code
        module_level = ast.Module(body=[n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.ClassDef))], type_ignores=[])
        scanner.scan_body(module_level, "<module>", set())
    return (scanner.hints + [Hint(h.rule, shown, h.line, h.where, h.evidence) for h in _scan_dependencies(path, source)]
            + _scan_inspect(tree, shown, source) + _scan_math_verify(tree, shown, source) + _scan_stop(tree, shown, source))


def scan(root: Path) -> list[Hint]:
    """Scan one file or every Python file under a directory (tests and hidden folders skipped)."""
    if root.is_file():
        return scan_file(root) + _scan_prompt_constants([root], None)
    hints: list[Hint] = []
    files = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        parts = path.relative_to(root).parts
        if any(p.startswith(".") or p in ("tests", "test", "outputs", "__pycache__", "site-packages", ".venv") for p in parts):
            continue
        if "/".join(parts).find("openenv/core/") >= 0 or "openenv_core" in parts:  # a vendored copy of the framework, not the grader
            continue
        files.append(path)
        if path.suffix == ".py":
            hints.extend(scan_file(path, root))
    return hints + _scan_prompt_constants(files, root) + _scan_unused_checks([p for p in files if p.suffix == ".py"], root)


def cross_check(hints: list[dict[str, Any]], results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach to each hint whether a probe that targets it failed in the dynamic run."""
    failed: dict[str, int] = {}
    ran: dict[str, int] = {}
    for r in results:
        ran[r["probe"]] = ran.get(r["probe"], 0) + 1
        if not r["passed"]:
            failed[r["probe"]] = failed.get(r["probe"], 0) + 1
    checked = []
    for hint in hints:
        probes = hint["confirm_with"]
        hits = {p: failed[p] for p in probes if failed.get(p)}
        if not probes:
            verdict = "not testable by probes"
        elif hits:
            verdict = "confirmed: " + ", ".join(f"{p} failed {n}/{ran[p]}" for p, n in hits.items())
        elif any(p in ran for p in probes):
            verdict = "not confirmed: " + ", ".join(p for p in probes if p in ran) + " passed"
        else:
            verdict = "not checked: " + ", ".join(probes) + " did not run"
        checked.append({**hint, "verdict": verdict})
    return checked
