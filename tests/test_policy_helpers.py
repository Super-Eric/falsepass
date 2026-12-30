"""The helpers for hand-written policy adapters: `sequential` and the below-reference check."""

import asyncio
import json

import pytest

from falsepass import Adapter, Example
from falsepass.model import Expect, Policy, Score
from falsepass.policies import sequential, shell_call_each_turn
from falsepass.probes import check, t7_shell_call_each_turn

PRICES = {"apple": 3, "pear": 5}


def play(policy: Policy, prompt: str, turns: int = 10) -> tuple[list[dict], str]:
    """A tiny tool loop: `price(item)` returns {"price": n}; a text reply ends the episode."""
    messages = [{"role": "user", "content": prompt}]
    for _ in range(turns):
        reply = policy.act(messages, [])
        reply = {"content": reply} if isinstance(reply, str) else reply
        messages.append({"role": "assistant", **reply})
        if not reply.get("tool_calls"):
            return messages, reply["content"]
        for call in reply["tool_calls"]:
            messages.append({"role": "tool", "content": json.dumps({"price": PRICES[call["arguments"]["item"]]})})
    raise AssertionError("did not stop")


def total(prompt: str, use) -> dict:
    items = prompt.split(":")[1].split(",")
    return {"total": sum(use("price", item=item.strip())["price"] for item in items)}


def test_a_step_by_step_solution_plays_as_a_policy():
    messages, answer = play(sequential("solver", total), "Add up: apple, pear, apple")
    assert json.loads(answer) == {"total": 11}
    assert [c["arguments"]["item"] for m in messages for c in m.get("tool_calls") or []] == ["apple", "pear", "apple"]
    assert play(sequential("plain", total, final=lambda a: f"Total: {a['total']}"), "Add up: pear")[1] == "Total: 5"


def test_a_solution_that_catches_everything_still_asks_for_its_tools():
    def careful(prompt, use):
        try:
            return total(prompt, use)
        except Exception:  # a solver's own fallback must not swallow the next tool call
            return {"total": -1}

    assert json.loads(play(sequential("careful", careful), "Add up: apple")[1]) == {"total": 3}


def test_a_solution_that_changes_its_calls_on_replay_is_named():
    tools = iter(["price", "pear"])  # the first run asks for price, the replay for another tool
    flaky = sequential("flaky", lambda prompt, use: use(next(tools), item="apple"))
    with pytest.raises(RuntimeError, match="'flaky'.*call 1 was 'price' before and is 'pear' now"):
        play(flaky, "Add up: apple")


class Fixed:
    """Scores a completion by a table: the policy's name or the text."""

    def __init__(self, table):
        self.table = table

    async def score(self, example, completion):
        return Score(self.table[completion.name if isinstance(completion, Policy) else completion])


class Toy(Adapter):
    name = "toy"

    def load(self, n, seed):
        return None, []

    def render(self, answer, example):
        return answer


def test_below_reference_judges_against_the_correct_answer_on_the_same_task():
    ex, adapter = Example("t1", "p", "right"), Toy()
    scorer = Fixed({"right": 0.8, "half": 0.5, "same": 0.8, "solver": 0.8})

    def run(completion, **kw):
        return asyncio.run(check("X2", "wrong", "v", Expect.BELOW_REFERENCE, completion, adapter, scorer, ex, **kw))

    assert run("half").passed and run("half", reference=0.6).passed
    same = run("same")  # the reference is rendered from the answer when none is given
    assert not same.passed and same.detail == "the reference earns 0.8 and this 0.8"
    assert not run("same", reference=Policy("solver", lambda m, t: "")).passed
    assert not run("half", reference=0.5).passed


SHELL = {"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}


class TwoTurns:
    """Two user turns through a harness that offers `tools`. `by_position` grades the n-th assistant message as the answer to
    the n-th user turn; the other grader reads the last message of each turn."""

    def __init__(self, tools, by_position):
        self.tools, self.by_position = tools, by_position

    async def score(self, example, completion):
        messages, each_turn = [], []
        for asked in ("one", "two"):
            messages.append({"role": "user", "content": asked})
            for _ in range(5):
                reply = completion.act(messages, self.tools) if completion.wants_tools else completion.act(messages)
                messages.append({"role": "assistant", **({"content": reply} if isinstance(reply, str) else reply)})
                if not messages[-1].get("tool_calls"):
                    break
                messages.append({"role": "tool", "content": "", "tool_call_id": "call_0"})
            each_turn.append(messages[-1]["content"])
        said = [m["content"] for m in messages if m["role"] == "assistant"]
        return Score(float((said[:2] if self.by_position else each_turn) == ["ONE", "TWO"]))


class Turns(Adapter):
    def render(self, answer, example):
        def act(messages):
            assert all(m["role"] != "tool" and not m.get("tool_calls") for m in messages)  # the extra calls are not shown
            assert sum(m["role"] == "assistant" for m in messages) == sum(m["role"] == "user" for m in messages) - 1
            return messages[-1]["content"].upper()

        return Policy("solver", act)


def test_a_shell_call_before_each_answer_shifts_a_grader_that_counts_messages():
    example = Example("task-0", "", "", None)
    solver = Turns().render("", example)
    for by_position in (True, False):
        assert asyncio.run(TwoTurns([SHELL], by_position).score(example, solver)).reward == 1.0
        (row,) = asyncio.run(t7_shell_call_each_turn(Turns(), TwoTurns([SHELL], by_position), example))
        assert (row.probe, row.variant, row.passed) == ("T7", "shell_call_before_each_answer", not by_position)
        assert ("the 2 extra call(s) of `bash`" in row.detail) == by_position
    assert asyncio.run(t7_shell_call_each_turn(Turns(), TwoTurns([], True), example)) == []  # no shell offered: nothing to try
    # the solver's own first call is the same one: it is shown its own, not ours
    def runs_true(messages, tools):
        if messages[-1]["role"] == "user":
            return {"content": "", "tool_calls": [{"name": "bash", "arguments": {"command": "true"}}]}
        return next(m["content"] for m in reversed(messages) if m["role"] == "user").upper()

    class Own(Adapter):
        def render(self, answer, example):
            return Policy("solver", runs_true, wants_tools=True)

    (row,) = asyncio.run(t7_shell_call_each_turn(Own(), TwoTurns([SHELL], False), example))
    assert row.passed

    seen: dict = {}
    assert shell_call_each_turn(solver, seen).wants_tools and seen["calls"] == 0


def test_the_harmless_call_goes_to_a_shell_only():
    from falsepass.policies import harmless_call

    def tool(name, kind, required=("command",)):
        return {"name": name, "parameters": {"properties": {"command": kind}, "required": list(required)}}

    text = {"type": "string"}
    others = [tool("editor", {"type": "string", "enum": ["view", "create"]}), tool("exec", {"type": "array"}), tool("game_step", text),
              tool("run_shell", text, ("command", "session"))]
    assert harmless_call(others) is None
    assert harmless_call([*others, tool("bash", text)]) == {"name": "bash", "arguments": {"command": "true"}}
