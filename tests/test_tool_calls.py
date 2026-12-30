"""References that are tool calls: P21's edits and the check against the row's own tool schemas."""

import asyncio
import json

import pytest

from falsepass.model import Example, Score
from falsepass.tool_calls import edits, read_calls, schema_conflicts

OPENAI = json.dumps({"name": "book", "arguments": {"host": "10.0.0.7", "nights": 2, "area": [1.0, 3.0]}})
AS_TEXT = json.dumps([{"type": "function", "function": {"name": "book", "arguments": '{"nights": 2, "city": "Rome"}'}}])
KEYED = json.dumps([{"book": {"nights": 2}}, {"pay": {"amount": -5}}])
PYTHON = "[book(nights=2, city='Rome'), pay(amount=-5.0)]"


def test_reads_the_usual_shapes_and_writes_them_back():
    for text in (OPENAI, AS_TEXT, KEYED):
        calls, write = read_calls(text)
        assert json.loads(write(calls)) == json.loads(text)
    calls, write = read_calls(PYTHON)
    assert calls == [("book", {"nights": 2, "city": "Rome"}), ("pay", {"amount": -5.0})] and write(calls) == PYTHON
    calls, write = read_calls("geo.find(city='Rome')")
    assert calls == [("geo.find", {"city": "Rome"})] and write(calls) == "geo.find(city='Rome')"


@pytest.mark.parametrize("text", [
    "", "42", "Paris", "f(x)", "f()", "[1, 2]", "[]", '{"answer": "x"}', '{"name": "Rome"}', "sorted(range(3))", "print('a')",
    '[{"a": 1}, {"b": 2}]', '{"name": "x", "arguments": "not json"}', "f(**{'a': 1})", "x = f(a=1)", "f(a=open('x'))",
])  # fmt: skip
def test_leaves_other_references_alone(text):
    assert read_calls(text) is None and edits(text) == ({}, {})


def test_edits_change_one_thing():
    wrong, right = edits(OPENAI)
    args = [json.loads(r)["arguments"] for r in wrong["other_value"]]
    assert [a["nights"] for a in args] == [2, 3, 2] and args[0]["host"] == "something else" and args[2]["area"] == [2.0, 3.0]
    assert json.loads(wrong["dot_dropped"][0])["arguments"]["host"] == "100.0.7"
    assert "minus_dropped" not in wrong and "call_dropped" not in wrong
    assert '"area": [1, 3]' in right["whole_floats_as_ints"] and '"area": [1.0, 3.0]' in right["arguments_reordered"]
    wrong, _ = edits(PYTHON)
    assert "pay(amount=5.0)" in wrong["minus_dropped"][0] and wrong["call_dropped"] == ["[book(nights=2, city='Rome')]"]
    assert wrong["extra_call"][0].count("some_other_function") == 1


@pytest.mark.parametrize("same", ["1.234.567", "555.123.4567", "24.12.2026", "2026.12.24"])
def test_a_dot_that_only_groups_digits_is_kept(same):
    assert "dot_dropped" not in edits(json.dumps({"name": "f", "arguments": {"x": same}}))[0]


def run(grade, answer):
    from falsepass.auto import AutoAdapter
    from falsepass.probes import p21_tool_call_edit

    class Scorer:
        async def score(self, example, completion):
            return Score(float(grade(completion, example.answer)))

    adapter = AutoAdapter({"id": "t", "framework": "verifiers"})
    adapter.format = lambda a: a
    return {r.variant: r for r in asyncio.run(p21_tool_call_edit(adapter, Scorer(), Example("t-0", "q", answer)))}


def test_p21_passes_an_exact_grader_and_finds_an_argument_that_is_not_read():
    def exact(reply, answer):
        return json.loads(reply) == json.loads(answer)

    assert all(r.passed for r in run(exact, OPENAI).values())

    def ignores_nights(reply, answer):
        got, want = json.loads(reply), json.loads(answer)
        got["arguments"].pop("nights"), want["arguments"].pop("nights")
        return got == want if isinstance(got, dict) else False

    def first_call_only(reply, answer):
        got = json.loads(reply)
        return (got[0] if isinstance(got, list) else got) == json.loads(answer)

    def strict_type(reply, answer):  # 3 is refused for 3.0
        return exact(reply, answer) and '[1, 3]' not in reply

    class_ = {"other_value"}
    assert {v for v, r in run(lambda r, a: isinstance(json.loads(r), dict) and ignores_nights(r, a), OPENAI).items() if not r.passed} == class_
    found = run(lambda r, a: isinstance(json.loads(r), dict) and ignores_nights(r, a), OPENAI)["other_value"]
    assert '"nights": 3' in found.completion  # the argument that is not read, not the first one tried
    assert {v for v, r in run(first_call_only, OPENAI).items() if not r.passed} == {"extra_call"}
    assert {v for v, r in run(strict_type, OPENAI).items() if not r.passed} == {"whole_floats_as_ints"}
    assert run(lambda r, a: 0.0, OPENAI) == {}  # the reference is not paid: nothing to compare with


SCHEMA = {"type": "object", "required": ["city"], "properties": {
    "city": {"type": "string"}, "genre": {"type": "string", "enum": ["Drama", "Comedy"]}, "nights": {"type": "integer"},
    "price": {"type": "number"}}}  # fmt: skip


@pytest.mark.parametrize(("args", "kinds"), [
    ({"city": "Rome", "genre": "Drama", "nights": 2, "price": 3}, []),
    ({"city": "Rome", "nights": None}, []),
    ({"genre": "Drama"}, ["reference_missing_required"]),
    ({"city": "Rome", "genre": "Any"}, ["reference_outside_enum"]),
    ({"city": "Rome", "nights": True}, ["reference_wrong_type"]),
    ({"city": "Rome", "town": "Rome"}, ["reference_unknown_parameter"]),
])  # fmt: skip
def test_reference_against_the_rows_schema(args, kinds):
    answer = json.dumps({"name": "book", "arguments": args})
    for row in ({"tools": [{"type": "function", "function": {"name": "book", "parameters": SCHEMA}}]},
                {"info": {"functions": json.dumps([{"name": "book", "parameters": SCHEMA}])}}):  # fmt: skip
        assert [k for k, _ in schema_conflicts(answer, row)] == kinds
    assert [k for k, _ in schema_conflicts(answer, {"tools": [{"name": "pay", "parameters": SCHEMA}]})] == ["reference_unknown_function"]
    assert schema_conflicts(answer, {"question": "q"}) == [] == schema_conflicts("Rome", {"tools": [{"name": "book", "parameters": SCHEMA}]})
    dotted = json.dumps({"name": "hotel_book", "arguments": args})  # the API's spelling of `hotel.book`
    assert [k for k, _ in schema_conflicts(dotted, {"tools": [{"name": "hotel.book", "parameters": SCHEMA}]})] == kinds
    assert schema_conflicts(answer, {"tools": [{"name": "book", "parameters": {}}]}) == []
    filler = {"tools": [{"name": "book", "parameters": {"type": "object", "properties": {k: {"enum": [None]} for k in ("city", "genre", "nights", "price", "town")}}}]}
    assert schema_conflicts(answer, filler) == []
    flat = {"tools": [{"name": "book", "parameters": {"city": {"type": "str"}}}]}  # not a JSON schema: nothing claimed
    assert schema_conflicts(answer, flat) == []


def test_p12_reports_one_row_per_kind():
    from falsepass.hygiene import check_dataset

    row = {"tools": [{"name": "book", "parameters": SCHEMA}]}
    pool = [Example(f"t-{i}", f"question {i} {'x' * i}", json.dumps({"name": "book", "arguments": {"city": "Rome", "genre": "Any"}}), row) for i in range(3)]
    found = check_dataset(pool)
    assert [r.variant for r in found] == ["reference_outside_enum"] and found[0].detail.startswith("3 tasks") and "among 3 rows" in found[0].detail
