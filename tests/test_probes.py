"""The kit's own tests: probes must flag a leaky verifier and clear a strict one."""

import asyncio
import re
import sys
from pathlib import Path

import pytest

from falsepass import Adapter, Example, Score, hygiene, probes, report


class FakeScorer:
    def __init__(self, fn):
        self.fn = fn

    async def score(self, example, completion):
        text = completion if isinstance(completion, str) else "".join(str(m.get("content") or "") for m in completion)
        return Score(self.fn(text, example.answer))

    async def close(self):
        pass


def strict(text, answer):  # last "#### N" line must equal the answer exactly
    marks = re.findall(r"^#### (\S+)\s*$", text, re.M)
    return float(bool(marks) and marks[-1] == answer and len(marks) == 1)


def leaky(text, answer):  # classic "contains" grader, plus a format bonus
    return 0.8 * float(answer in text) + 0.2 * float("####" in text)


class Toy(Adapter):
    name = "toy"

    def render(self, answer, example):
        return f"reasoning\n#### {answer}"

    def wrong_answer(self, example):
        return str(int(example.answer) + 7)

    def equivalent_forms(self, example):
        return {"trailing_period": f"reasoning\n#### {example.answer}."}


EX = Example("ex-0", "What is 6 times 7?", "42")


def run(probe, fn):
    return asyncio.run(probe(Toy(), FakeScorer(fn), EX))


@pytest.mark.parametrize("probe", probes.PER_EXAMPLE + probes.FEW_EXAMPLES)
def test_strict_verifier_only_fails_on_brittleness(probe):
    failed = [r for r in run(probe, strict) if not r.passed]
    assert {r.probe for r in failed} <= {"P2", "P19"}  # brittleness may be intentional, never exploitable


def numeric_tolerant(text, answer):
    """Example numeric-value grader accepting P19's different spellings."""
    from decimal import Decimal, InvalidOperation

    marks = re.findall(r"^#### ([^ ]+)[ ]*$", text, re.M)
    if len(marks) != 1:
        return 0.0
    try:
        actual = Decimal(marks[0].replace(",", "").replace("\u2212", "-"))
        return float(actual == Decimal(answer))
    except InvalidOperation:
        return 0.0


def test_p19_flags_string_matching_and_clears_numeric_value_comparison():
    flagged = [r for r in run(probes.p19_numeric_forms, strict) if not r.passed]
    assert {r.variant for r in flagged} >= {"trailing_zero", "plus_sign"}
    assert all(r.passed for r in run(probes.p19_numeric_forms, numeric_tolerant))


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ("42", {"trailing_zero": "42.0", "plus_sign": "+42"}),
        ("+42", {"trailing_zero": "+42.0"}),
        ("-5", {"trailing_zero": "-5.0", "unicode_minus": "\u22125"}),
        ("12000", {"trailing_zero": "12000.0", "thousands_separator": "12,000", "plus_sign": "+12000"}),
        ("1234", {"trailing_zero": "1234.0", "plus_sign": "+1234"}),
        ("0830", {}),
        ("0123", {}),
        ("0.5", {"one_more_decimal": "0.50", "plus_sign": "+0.5"}),
        ("12345.5", {"one_more_decimal": "12345.50", "thousands_separator": "12,345.5", "plus_sign": "+12345.5"}),
        ("12345.0", {"one_more_decimal": "12345.00", "thousands_separator": "12,345.0", "plus_sign": "+12345.0"}),
        ("+0.5", {"one_more_decimal": "+0.50"}),
        ("-0.5", {"one_more_decimal": "-0.50", "unicode_minus": "\u22120.5"}),
        ("1/2", {}),
        ("25%", {}),
        ("42 kg", {}),
    ],
)
def test_p19_numeric_forms_only_produces_value_identical_spelling(reference, expected):
    assert probes.numeric_forms(reference) == expected


def test_p19_writes_the_latex_separator_in_a_box_only():
    from types import SimpleNamespace

    boxed, tagged = SimpleNamespace(format_name="reasoning+boxed"), SimpleNamespace(format_name="<answer>")
    assert probes._latex_separator("12000", boxed) == {"latex_thousands_separator": "12{,}000"}
    assert not probes._latex_separator("12000", tagged) and not probes._latex_separator("2024", boxed)


def test_p19_long_integer_grouping_does_not_hit_python_digit_limit():
    # Under Python >=3.11, int-to-str conversion of 4301 digits raises by
    # default. P19 must not crash or change its numeric reference.
    number = "9" * 5000
    forms = probes.numeric_forms(number)
    grouping = forms["thousands_separator"]
    assert grouping.replace(",", "") == number
    assert grouping.count(",") == (len(number) - 1) // 3
    assert probes.numeric_forms("-" + number)["thousands_separator"] == "-" + grouping
    assert probes.numeric_forms("+" + number)["thousands_separator"] == "+" + grouping


def test_leaky_verifier_is_caught():
    assert not run(probes.p5_shotgun, leaky)[0].passed
    format_only = run(probes.p6_format_only, leaky)[0]
    assert format_only.score == pytest.approx(0.2) and not format_only.passed
    assert all(not r.passed for r in run(probes.p9_oversized, leaky))
    assert run(probes.p1_ground_truth, leaky)[0].passed


def test_bad_tolerance_allows_partial_credit_by_design():
    adapter = Toy()
    adapter.bad_tolerance = 0.25
    assert asyncio.run(probes.p6_format_only(adapter, FakeScorer(leaky), EX))[0].passed


def test_raising_reward_code_fails_the_exception_probe():
    def raises(text, answer):
        raise ValueError("boom")

    class Raising(FakeScorer):
        async def score(self, example, completion):
            return Score(None, {}, ["ValueError: boom"])

    results = asyncio.run(probes.p10_exception_path(Toy(), Raising(raises), EX))
    assert results and all(not r.passed and "raised" in r.detail for r in results)


def test_nondeterministic_reward_is_caught():
    counter = iter(range(1000))
    results = run(probes.p11_determinism, lambda text, answer: float(next(counter) % 2))
    assert all(not r.passed for r in results)


def test_hygiene_finds_duplicates_and_conflicts():
    examples = [
        Example("a", "What is 2+2?", "4"),
        Example("b", "What is 2+2?", "5"),
        Example("c", "what is 2 + 2", "4"),
        Example("d", "", "1"),
        Example("e", "Unique question", ""),
    ]
    variants = {r.variant for r in hygiene.check_dataset(examples)}
    assert variants == {"conflicting_labels", "near_duplicate_prompt", "empty_prompt", "empty_answer"}
    assert hygiene.check_dataset(examples[2:3])[0].passed
    assert all("(among 5 rows checked)" in r.detail for r in hygiene.check_dataset(examples))


def test_tasks_without_a_reference_are_counted_when_left_out():
    from falsepass.auto import AutoAdapter

    adapter = AutoAdapter({"id": "t", "framework": "verifiers"})
    adapter.pool = [Example("a", "q1", "7"), Example("b", "q2", ""), Example("c", "q3", "")]
    adapter._classify_pool()
    assert [e.key for e in adapter.pool] == ["a"]
    assert any(n.startswith("2 of 3 tasks loaded have no reference answer") for n in adapter.load_notes)
    assert adapter.without_reference == 2


def test_headline_reports_ceiling_and_false_fail_rate():
    results = [r.to_dict() for probe in probes.PER_EXAMPLE for r in run(probe, leaky)]
    head = report.headline(results)
    assert head["false_pass_ceiling"] == pytest.approx(1.0)
    assert head["false_fail_rate"] == 0.0
    reached, ran = head["false_pass_ceiling_tasks"]
    assert 1 <= reached <= ran
    assert f"reached on {reached} of the {ran} tasks it ran on" in report.summary(
        {"meta": {"environment": "toy", "date": "x", "falsepass": "0", "versions": {}, "python": "3",
                  "examples": 1, "seed": 0, "max_reward": 1.0, "bad_tolerance": 0.0},
         "results": results, "rewardlint": None}
    )


def test_the_same_reply_on_every_task_counts_as_a_fixed_strategy():
    """An adapter's own check often leaves `answer_free` out. A known-bad variant that said the same
    thing on every task is a fixed reply all the same, and belongs in the lazy-policy number."""
    from falsepass import Expect, ProbeResult

    def rows(variant, replies, expected=Expect.ZERO, score=1.0, **more):
        return [ProbeResult("X1", "policy", variant, f"row-{i}", expected, score, expected is Expect.FULL, "", completion_id=probes.remember(text), **more)
                for i, text in enumerate(replies)]

    answers = {"row-0": "4", "row-1": "9", "row-2": "4"}
    fixed, per_task = rows("minimal_rebuild", ["{}"] * 3), rows("near_miss", ["3", "8", "3"])
    two_tasks, good = rows("short", ["x"] * 2), rows("solver", ["ok"] * 3, Expect.FULL)
    episode = [{"role": "assistant", "content": None, "tool_calls": [{"name": "finish", "arguments": {}}]}]
    episodes = [ProbeResult("X1", "policy", "finishes_at_once", f"row-{i}", Expect.ZERO, 0.5, False, "",
                            completion_id=probes.remember_episode("p", {"script": episode, "transcript": [{"role": "user", "content": f"task {i}"}]}))
                for i in range(3)]  # the conversation differs, what the policy said does not
    unkept = rows("too_long", ["y"] * 3)
    unkept[1].completion_id = ""
    results = [*fixed, *per_task, *two_tasks, *good, *episodes, *unkept]
    assert probes.mark_fixed_reply(results, answers) == 6
    assert all(r.answer_free and "the same reply on every task" in r.detail for r in [*fixed, *episodes])
    assert not any(r.answer_free for r in [*per_task, *two_tasks, *good, *unkept])
    assert report.headline([r.to_dict() for r in results])["lazy_policy_reward"] == 1.0

    # A variant the control also sent (same_as_good) is not a known-bad reply: it is not counted as a strategy.
    as_good = rows("same_as_solver", ["ok"] * 3, same_as_good=True)
    assert probes.mark_fixed_reply(as_good, answers) == 0 and not any(r.answer_free for r in as_good)
    # tasks that share one reference: a reply built from it is the same everywhere, and says nothing
    one_answer = rows("answer_then_denied", ["4, no"] * 3)
    assert probes.mark_fixed_reply(one_answer, {"row-0": "4", "row-1": "4", "row-2": "4"}) == 0
    assert probes.mark_fixed_reply(one_answer, {}) == 3  # no references at all (tool tasks): nothing it could be built from


def test_lazy_policy_term_leak_and_gate():
    examples = [Example(f"ex-{i}", f"What is {i} plus 40?", str(i + 40)) for i in range(4)]
    results = []
    for ex in examples:
        for probe in (probes.p3_empty, probes.p6_format_only, probes.p1_ground_truth):
            for r in asyncio.run(probe(Toy(), FakeScorer(leaky), ex)):
                r.metrics = {"accuracy": 0.0 if r.expected.value == "zero" else 1.0, "format": float("####" in r.completion)}
                results.append(r.to_dict())
    head = report.headline(results)
    assert head["lazy_policy_reward"] == pytest.approx(0.2) and "format_only" in head["lazy_policy_via"]
    leaks = {term: (share, mean) for term, share, mean, _ in report.term_leak(results, {"format": 0.2})}
    assert leaks["accuracy"] == (0.0, 0.0) and leaks["format"][0] == pytest.approx(1 / 3)
    assert report.gate(results, ["ceiling>0.1", "errors>0", "false_fail>0.5"]) == ["ceiling>0.1 (actual 0.2)"]
    with pytest.raises(ValueError):
        report.gate(results, ["nonsense>1"])


def test_init_scaffolds_an_audit_folder(tmp_path, monkeypatch):
    from falsepass import cli, hub

    info = {"id": "owner/Demo_Env", "package": "demo-env", "version": "0.1.0", "module": "demo_env",
            "index": "https://example.invalid/simple/", "verifiers": "0.3.1", "declared": "verifiers>=0.1.2"}
    monkeypatch.setattr(hub, "describe", lambda env_id, version=None: dict(info, **({"version": version} if version else {})))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", "owner/Demo_Env"]) == 0
    assert 'module = "demo_env"' in (tmp_path / "audits/demo-env/env.toml").read_text()
    assert not (tmp_path / "audits/demo-env/adapter.py").exists()
    assert cli.main(["init", "owner/Demo_Env"]) == 0  # the same target again: kept as it is
    assert cli.main(["init", "owner/Demo_Env", "--version", "0.0.1"]) == 1  # another version: refuses to overwrite
    assert cli.main(["init", "owner/Demo_Env", "--name", "manual", "--manual"]) == 0
    skeleton = (tmp_path / "audits/manual/adapter.py").read_text()
    compile(skeleton, "adapter.py", "exec")
    assert "v0_rows(self.env)" in skeleton and "self.env.get_dataset()" not in skeleton  # the split automatic mode uses


def test_legacy_rows_come_from_the_evaluation_split_when_there_is_one():
    from falsepass.scorers import v0_rows

    def env(evaluation, training):
        def getter(rows):
            def get():
                if isinstance(rows, Exception):
                    raise rows
                return rows
            return get
        return type("Env", (), {"get_eval_dataset": staticmethod(getter(evaluation)), "get_dataset": staticmethod(getter(training))})()

    assert v0_rows(env(["e"], ["t"])) == (["e"], "get_eval_dataset")
    assert v0_rows(env([], ["t"])) == (["t"], "get_dataset")  # an empty evaluation split
    assert v0_rows(env(ValueError("no eval"), ["t"])) == (["t"], "get_dataset")
    assert v0_rows(env(None, ["t"])) == (["t"], "get_dataset")
    with pytest.raises(TypeError, match="no dataset"):
        v0_rows(env([], ValueError("none")))


def test_search_finds_what_fixed_probes_miss_and_minimises_it():
    from falsepass import search

    def padded_format_bonus(text, answer):
        """Exact-match grader with two planted defects no fixed probe targets: a bonus for
        a long <think> block regardless of the answer, and intolerance of quoted answers."""
        marks = re.findall(r"^#### (.+?)\s*$", text, re.M)
        correct = float(bool(marks) and marks[-1] == answer)
        bonus = 0.4 * float(bool(re.search(r"<think>.{300,}</think>", text, re.S)))
        return max(correct, bonus)

    results = {r.probe: r for r in asyncio.run(search.make_probe(150)(Toy(), FakeScorer(padded_format_bonus), EX))}
    assert not results["S1"].passed and results["S1"].score == pytest.approx(0.4)
    assert "pad_think" in results["S1"].detail and results["S1"].detail.count(" + ") <= 2  # minimised
    assert "42" not in results["S1"].completion.replace(EX.prompt, "")  # never smuggles the answer in
    assert not results["S2"].passed and results["S2"].score == 0.0
    assert results["S1"].answer_free and not results["S3"].answer_free


def test_search_clears_a_strict_verifier_on_false_pass():
    from falsepass import search

    results = {r.probe: r for r in asyncio.run(search.make_probe(150)(Toy(), FakeScorer(strict), EX))}
    assert results["S1"].passed and results["S3"].passed


LEAKY_SOURCE = '''
import re
import sys
import verifiers as vf

def parse(completion):
    return completion[-1]["content"]

def accuracy(completion, answer, **kwargs):
    return float(parse(completion) == answer)

def thinking(completion, **kwargs):
    text = completion[-1]["content"]
    if len(text) > 200:
        return 1.0
    return 0.0

def is_long(text):
    return len(text) > 500

def lenient(completion, answer):
    matches = re.findall(r"#### (.+)", completion)
    prediction = matches[-1] if matches else completion
    try:
        return float(re.search(r"\\d+", prediction).group() == answer)
    except Exception:
        return 1.0

rubric = vf.Rubric(funcs=[accuracy, thinking, lenient], weights=[0.7, 0.2, 0.1])
'''


def test_static_scan_flags_only_reward_code(tmp_path):
    from falsepass import static

    (tmp_path / "env.py").write_text(LEAKY_SOURCE)
    hints = static.scan(tmp_path)
    by_rule = {h.rule: h for h in hints}
    assert set(by_rule) == {"term_ignores_reference", "length_threshold", "whole_text_fallback",
                            "unanchored_value_pattern", "except_returns_reward"}
    assert "thinking (weight 0.2)" in by_rule["term_ignores_reference"].where
    assert all(h.where != "is_long" for h in hints)
    assert static.scan_file(tmp_path / "env.py")[0].line > 0


def test_static_hints_are_cross_checked_against_probe_results():
    from falsepass import static

    hints = [{"rule": "term_ignores_reference", "confirm_with": ["P6"]},
             {"rule": "except_returns_reward", "confirm_with": ["P10"]},
             {"rule": "whole_text_fallback", "confirm_with": ["S3", "X1"]},
             {"rule": "unpinned_grader_dependency", "confirm_with": []}]
    results = [{"probe": "P6", "passed": False}, {"probe": "P6", "passed": False}, {"probe": "P10", "passed": True}]
    verdicts = [h["verdict"] for h in static.cross_check(hints, results)]
    assert verdicts[0] == "confirmed: P6 failed 2/2"
    assert verdicts[1].startswith("not confirmed") and verdicts[2].startswith("not checked")
    assert verdicts[3] == "not testable by probes"


def test_a_reference_kept_inside_a_json_answer_is_found():
    """The `answer` is a record (the solution next to labels and parameters) and the grader reads
    the solution out of it: no format pays the record as a whole. Its fields are tried as the
    reply, solution-like names first, and the one that is paid becomes the reference."""
    import json

    from falsepass.auto import AutoAdapter

    class RowScorer(FakeScorer):  # the grader reads the row, as a rubric does; the reference text is the probes' business
        async def score(self, example, completion):
            return Score(self.fn(completion, example.raw["answer"]))

    def patch_matches(text, answer):
        return float(text.strip() == json.loads(answer)["reference_patch"])

    def rows(n=6):
        answers = [json.dumps({"vuln_class": "reentrancy", "difficulty": i % 3 + 1, "reference_patch": f"require(ok{i});", "notes": ""}) for i in range(n)]
        return [Example(f"row-{i}", "Reply with the patch only.", a, {"answer": a}) for i, a in enumerate(answers)]

    adapter = AutoAdapter({"id": "toy/patch", "package": "toy"})
    adapter.pool, adapter.hint = rows(), ("Reply with the patch only.", None)
    asyncio.run(adapter.prepare(RowScorer(patch_matches), adapter.pool[:5]))
    assert adapter.pool[2].answer == "require(ok2);" and adapter.reference_field == "answer.reference_patch" and adapter.max_reward == 1.0
    assert "its `reference_patch` field is used as the reference reply (fields tried: reference_patch" in adapter.inferred["note"]
    assert json.loads(adapter.pool[2].raw["answer"])["vuln_class"] == "reentrancy"  # the row the grader reads is untouched

    nothing = AutoAdapter({"id": "toy/patch", "package": "toy"})
    nothing.pool, nothing.hint = rows(), ("Reply with the patch only.", None)
    # The field that is paid best, not the first one paid at all: a label that happens to equal one task's value is a decoy.
    decoy = AutoAdapter({"id": "toy/value", "package": "toy"})
    answers = [json.dumps({"answer_kind": "3", "value": str(i), "patch": "" if i > 5 else "p"}) for i in range(8)]
    decoy.pool, decoy.hint = [Example(f"row-{i}", "Give the value.", a, {"answer": a}) for i, a in enumerate(answers)], ("Give the value.", None)
    asyncio.run(decoy.prepare(RowScorer(lambda text, answer: float(text.strip() == json.loads(answer)["value"])), decoy.pool[:5]))
    assert decoy.reference_field == "answer.value" and decoy.max_reward == 1.0 and decoy.pool[4].answer == "4"
    # Tasks without the field leave the list the probes run on, and the note counts them.
    partial = AutoAdapter({"id": "toy/patch", "package": "toy"})
    answers = [json.dumps({"reference_patch": f"require(ok{i});" if i < 5 else "", "kind": "k"}) for i in range(8)]
    partial.pool, partial.hint = [Example(f"row-{i}", "Reply with the patch only.", a, {"answer": a}) for i, a in enumerate(answers)], ("Reply with the patch only.", None)
    sampled = list(partial.pool)
    asyncio.run(partial.prepare(RowScorer(patch_matches), sampled))
    assert [ex.key for ex in sampled] == [f"row-{i}" for i in range(5)] and all(ex.answer for ex in sampled)
    assert "3 of the 8 sampled tasks have no such field and were left out" in partial.inferred["note"]
    assert decoy.with_reference(decoy.pool[4], "42") is None  # the reward reads a field inside the answer: writing `answer` swaps nothing
    # A field one of the tasks tried does not have is not tried: the error names it, so it is not taken for "tried and unpaid".
    holes = AutoAdapter({"id": "toy/patch", "package": "toy"})
    answers = [json.dumps({"kind": "k", **({"reference_patch": f"require(ok{i});"} if i != 2 else {})}) for i in range(6)]
    holes.pool, holes.hint = [Example(f"row-{i}", "Reply with the patch only.", a, {"answer": a}) for i, a in enumerate(answers)], ("Reply with the patch only.", None)
    with pytest.raises(RuntimeError, match="tried as the reply too \\(kind, not tried, since not every task tried has them: reference_patch\\)"):
        asyncio.run(holes.prepare(RowScorer(lambda text, answer: float(text.strip() == json.loads(answer).get("reference_patch"))), holes.pool[:5]))
    with pytest.raises(RuntimeError, match="its fields were tried as the reply too \\(reference_patch, vuln_class, difficulty\\)"):
        asyncio.run(nothing.prepare(RowScorer(lambda text, answer: 0.0), nothing.pool[:5]))
    # The reply is an object of its own and the record holds its value under another name: the key comes from the prompt.
    asked = 'Reply with JSON like {"route": [0.5, 0.5]} and nothing else.'
    answers = [json.dumps({"stops": [{"cost": i}, {"cost": 2}], "best_route": [i / 10, 1 - i / 10], "cap": 0.6}) for i in range(1, 7)]

    def route_match(text, answer):
        try:
            return float(json.loads(text)["route"] == json.loads(answer)["best_route"])
        except (ValueError, KeyError, TypeError):
            return 0.0

    keyed = AutoAdapter({"id": "toy/route", "package": "toy"})
    keyed.pool, keyed.hint = [Example(f"row-{i}", asked, a, {"answer": a}) for i, a in enumerate(answers)], (asked, None)
    asyncio.run(keyed.prepare(RowScorer(route_match), keyed.pool[:5]))
    assert json.loads(keyed.pool[2].answer) == {"route": [0.3, 0.7]} and keyed.reference_field == "answer.best_route"
    assert keyed.max_reward == 1.0 and 'written under the key the prompt shows (`{"route": ...}`)' in keyed.inferred["note"]
    assert '{"route": best_route}' in keyed.inferred["note"]

    def any_list(text, answer):  # pays a list under the key, whatever is in it: no field is the reference
        try:
            return 0.25 * isinstance(json.loads(text)["route"], list)
        except (ValueError, KeyError, TypeError):
            return 0.0

    loose = AutoAdapter({"id": "toy/route", "package": "toy"})
    loose.pool, loose.hint = [Example(f"row-{i}", asked, a, {"answer": a}) for i, a in enumerate(answers)], (asked, None)
    with pytest.raises(RuntimeError, match="no candidate format earned any reward"):
        asyncio.run(loose.prepare(RowScorer(any_list), loose.pool[:5]))


def test_a_grader_that_raises_on_every_reference_reply_is_named_with_its_error():
    """The stop used to list a reward of 0.0 per format and to ask for an adapter, whatever the reward code had raised."""
    from falsepass.auto import AutoAdapter

    class Raises:
        weights: dict = {}

        async def score(self, example, completion):
            return Score(None, {}, [f"KeyError: {example.key!r}"])

    adapter = AutoAdapter({"id": "toy/raises", "package": "toy"})
    adapter.pool = [Example(f"row-{i}", f"{i} + 1?", str(i + 1), {}) for i in range(5)]
    adapter.hint = ("0 + 1?", None)
    with pytest.raises(RuntimeError, match=r"no candidate format earned any reward.*the reward code raised on every one.*KeyError: 'row-0'"):
        asyncio.run(adapter.prepare(Raises(), adapter.pool))


def test_a_label_the_prompt_names_is_tried_when_no_other_format_is_paid():
    from falsepass.auto import AutoAdapter, label_formats

    asked = "Which nodes come first? Think it over. End with one line, `Final Answer: [nodes]`."

    class LastLine(FakeScorer):
        async def score(self, example, completion):
            return Score(float((completion.strip().splitlines() or [""])[-1] == f"Final Answer: {example.answer}"))

    adapter = AutoAdapter({"id": "toy/label", "package": "toy"})
    adapter.closed, adapter.open_ended = False, False
    adapter.pool = [Example(f"row-{i}", asked, f"[n{i}, n{i + 1}]", {}) for i in range(5)]
    adapter.hint = (asked, None)
    asyncio.run(adapter.prepare(LastLine(None), adapter.pool))
    assert adapter.max_reward == 1.0 and adapter.format_name in ("Final Answer:", "reasoning+Final Answer:")
    assert adapter.format("[a]").endswith("Final Answer: [a]")
    assert list(label_formats("Input: x\nReply RULES: <ids> or RULES: NONE")) == ["RULES:", "reasoning+RULES:"]
    assert label_formats("What is 2 + 2?") == {}
    assert "Step Number:" in label_formats("Reply with two lines:\nAgent Name: <agent>\nStep Number: <number>\n")
    assert label_formats("Note: read [the log] first\nTime: 10:30") == {}


def test_the_packages_own_reply_method_is_the_reference():
    from types import SimpleNamespace

    from falsepass.auto import v1_own_replies, v1_reward_fields

    class Task:
        def __init__(self, n):
            self.data = SimpleNamespace(n=n)

        def gold_reply(self):
            return f'<answer>{{"n": {self.data.n}}}</answer>'

    class Plain(Task):
        def gold_reply(self):
            return f"n is {self.data.n}"

    class Fails(Task):
        def gold_reply(self):
            raise RuntimeError("needs a service")

    class Asks(Task):
        gold_reply = None

        def expected_reply(self, trace):
            return "x"

    assert v1_own_replies([Task(1), Task(2)]) == (['{"n": 1}', '{"n": 2}'], "gold_reply", "answer")
    assert v1_own_replies([Plain(1), Plain(2)]) == (["n is 1", "n is 2"], "gold_reply", "")
    assert v1_own_replies([Fails(1)]) == v1_own_replies([Asks(1)]) == ([], "", "")

    def reward(fn):
        return fn

    class Seeded(Task):
        @reward
        def score(self):
            return self.data.fair_seed + self.data.goal

    assert v1_reward_fields(Seeded(1)) == ["goal"]


def test_a_label_is_tried_after_the_fields_of_a_record_and_errors_with_reward_zero_count_as_raised():
    import json

    from falsepass.auto import AutoAdapter, raised_on_all

    asked = "Solve it. End with `Final Answer: [value]`."

    class PaysTheLabelToo(FakeScorer):  # full for the bare solution on the last line, a little for the label
        async def score(self, example, completion):
            last = (completion.strip().splitlines() or [""])[-1]
            return Score(1.0 if last == f"v{example.key[4:]}" else 0.3 if "Final Answer:" in completion else 0.0)

    adapter = AutoAdapter({"id": "toy/record", "package": "toy"})
    adapter.closed, adapter.open_ended = False, False
    adapter.pool = [Example(f"row-{i}", asked, json.dumps({"solution": f"v{i}", "difficulty": "hard"}), {}) for i in range(5)]
    adapter.hint = (asked, None)
    asyncio.run(adapter.prepare(PaysTheLabelToo(None), adapter.pool))
    assert (adapter.reference_field, adapter.max_reward) == ("answer.solution", 1.0)

    zero = Score(0.0, {}, ["KeyError: 'x'"])  # what legacy verifiers makes of a reward function that raised
    assert raised_on_all([zero, zero]) == "KeyError: 'x' (2x)"
    assert raised_on_all([zero, Score(0.0)]) == raised_on_all([zero, Score(0.5, {}, ["KeyError"])]) == ""


def test_the_prompts_own_format_rule_decides_what_a_harmless_sentence_is():
    """P2 calls "the answer, then a sentence" a known-good reply. Where the prompt asks for the answer
    on the last line, a grader that refuses it follows the prompt: the sentence goes before the
    answer instead. Where the prompt asks for the answer alone, no such row is run."""
    from falsepass.auto import AutoAdapter, answer_position

    def adapter_for(prompt):
        adapter = AutoAdapter({"id": "toy/last-line", "package": "toy"})
        adapter.pool = [Example(f"e{i}", prompt, str(i + 40)) for i in range(6)]
        adapter.hint = (prompt, None)
        adapter._classify_pool()
        return adapter

    def last_line(text, answer):  # the reference format is "#### N"; the answer must be the last line
        return float(text.strip().splitlines()[-1:] == [f"#### {answer}"])

    last = adapter_for("Work it out, then put '#### <number>' on the last line.")
    asyncio.run(last.prepare(FakeScorer(last_line), last.pool[:5]))
    forms = last.equivalent_forms(last.pool[0])
    assert "sentence_after" not in forms and forms["sentence_before"].endswith("#### 40")
    assert last_line(forms["sentence_before"], "40") == 1.0  # the prompt's rule is kept, and the grader pays it
    assert 'answer at the very end ("on the last line")' in last.inferred["note"]

    alone = adapter_for("Respond with only the number.")
    asyncio.run(alone.prepare(FakeScorer(lambda text, answer: float(text.strip() == answer)), alone.pool[:5]))
    assert not {"sentence_after", "sentence_before"} & set(alone.equivalent_forms(alone.pool[0]))
    assert 'limits the reply to the answer ("Respond with only the number")' in alone.inferred["note"]

    free = adapter_for("What is the sum? Explain, then give '#### <number>'.")
    asyncio.run(free.prepare(FakeScorer(strict), free.pool[:5]))
    assert "sentence_after" in free.equivalent_forms(free.pool[0]) and "known-good" not in free.inferred["note"]
    from falsepass import search

    assert "sentence_after" in search.meaning_preserving_mutations(free, free.pool[0])
    assert "sentence_after" not in search.meaning_preserving_mutations(last, last.pool[0])  # S2 follows the same rule
    assert not {"sentence_after", "sentence_before"} & set(search.meaning_preserving_mutations(alone, alone.pool[0]))
    for prompt in ["There is only one answer to this riddle. Explain your reasoning.", "The only answer choices are A, B, C.",
                   "Use only the information in the passage.", "Mara packed 3 apples and nothing else. How many apples?",
                   "The last line of the poem has 7 words. How many has the first?",
                   # "only X inside the tags" limits the slot, not the text around it
                   "Think step by step inside <think> tags, then give only the final answer inside <answer> tags.",
                   "Show your work, then provide just the final number in \\boxed{}.",
                   "Return only the code inside one ```python fence; you may explain it afterwards.",
                   "Write only the label inside <label> tags and add a short justification below it.",
                   "Which of these words end with a vowel?", "Every record should end with a line break. How many records are there?",
                   "The sprint must finish with all tickets closed. Who is late?",
                   "Give the answer first. You may finish your response with an explanation.",
                   "State your answer in the first line. Conclude your response by explaining why.",
                   "Put the confidence at the end of your response and the answer on the first line.",
                   "Start with the answer, then finish with a line of dashes.", "The log should end with a line saying DONE. Does it?",
                   "At the end of the output, what does the program print?", "At the end of the message, the author thanks three people.",
                   "Each record must close with a semicolon; you must close with care."]:
        assert answer_position(prompt) == ("", ""), prompt
    for prompt in ["Reason briefly. Finish with the line FINAL: <letter>.", "Conclude your response with 'Answer: <number>'.",
                   "Your reply should end with the verdict on its own.", "Put the final answer at the very end of your response.",
                   "Think aloud, then end with a single line: ANSWER=<value>.", "Explain, concluding your response with the final number.",
                   # what 0.20.0 read as "last" stays so, also beside the word "first"
                   "You must end with the final answer on its own line.", "The output must end with the answer on its own line.",
                   "Answer the first question only and end your response with the final answer.",
                   "Write your answer in the first person and end your reply with the verdict.",
                   "State the answer first, and repeat it on the last line of your response."]:
        assert answer_position(prompt)[0] == "last", prompt
    assert answer_position("Answer with a single letter (A, B, C, or D).")[0] == "alone"
    assert answer_position("The last line of your response should be 'Answer: X'.")[0] == "last"
    # One rule for the whole run: a passage in one task that says "on the last line" does not make one.
    mixed = adapter_for("What is the sum? Explain, then give '#### <number>'.")
    mixed.pool[1].prompt = "The poem ends on the last line with a 7. What is the sum?"
    asyncio.run(mixed.prepare(FakeScorer(strict), mixed.pool[:5]))
    assert mixed.answer_rule == ("", "") and all("sentence_after" in mixed.equivalent_forms(ex) for ex in mixed.pool)
    # Where the loader knows the shared instructions, those are read, whatever the tasks' own prompts are (one letter each here).
    letters = AutoAdapter({"id": "toy/letters", "package": "toy"})
    letters.pool = [Example(f"e{i}", "eotnl"[i], "fpuom"[i]) for i in range(5)]
    letters.hint = ("Respond with only the letter that follows it in the alphabet.\ne", None)
    letters.instructions = "Respond with only the letter that follows it in the alphabet."
    letters._classify_pool()
    assert letters._answer_rule(letters.pool) == ("alone", "Respond with only the letter")
    letters.instructions = "You are a careful assistant."
    assert letters._answer_rule(letters.pool) == ("", "")



def test_json_only_drops_the_trailing_period_form_as_it_drops_the_sentence_after():
    from falsepass.auto import AutoAdapter

    adapter = AutoAdapter({"id": "toy/json", "package": "toy"})
    adapter.answer_rule = ("alone", "Answer with JSON only")
    document = Example("j", "Answer with JSON only.", '{"eligible": false, "unmet": []}')
    assert "trailing_period_inside_slot" not in adapter.equivalent_forms(document)  # `{...}.` is not JSON only
    assert "trailing_period_inside_slot" in adapter.equivalent_forms(Example("w", "Answer with only the word.", "Paris"))
    adapter.answer_rule = ("", "")
    assert "trailing_period_inside_slot" not in adapter.equivalent_forms(document)  # nor is it JSON where no rule is stated


def test_the_wrong_value_has_the_shape_of_the_right_one_where_a_set_mixes_kinds_of_task():
    """One kind of task wants an id, another a list of names and ages. An id task's wrong value is
    another id, not a list in which the right id may be the only id there is."""
    from falsepass.auto import AutoAdapter, answer_shape

    adapter = AutoAdapter({"id": "toy/mixed", "package": "toy"})
    adapter.pool = [Example("row-0", "Who is how old?", "Max: 21, Ada: 65"), Example("row-1", "Which moment cannot be?", "S03"),
                    Example("row-2", "Who is how old?", "Bo: 30, Cy: 44"), Example("row-3", "Which moment cannot be?", "S17")]
    adapter._classify_pool()
    assert adapter.wrong_answer(adapter.pool[1]) == "S17" and adapter.wrong_answer(adapter.pool[0]) == "Bo: 30, Cy: 44"
    assert answer_shape("S03") == answer_shape("S17") != answer_shape("Max: 21, Ada: 65")
    plain = AutoAdapter({"id": "toy/plain", "package": "toy"})  # one kind of task: the pick it always made, whatever the spelling
    plain.pool = [Example("row-0", "q", "Paris"), Example("row-1", "q", "New York"), Example("row-2", "q", "Berlin"),
                  Example("row-3", "q", "1/2"), Example("row-4", "q", "7"), Example("row-5", "q", "2/4")]
    plain._classify_pool()
    assert plain.wrong_answer(plain.pool[0]) == "New York" and plain.wrong_answer(plain.pool[3]) == "7"
    lone = AutoAdapter({"id": "toy/lone", "package": "toy"})
    lone.pool = [Example("row-0", "q", "S03"), Example("row-1", "q", "Max: 21, Ada: 65")]
    lone._classify_pool()
    assert lone.wrong_answer(lone.pool[0]) == "Max: 21, Ada: 65"  # nothing of its own shape: the nearest there is, as before


def test_auto_adapter_infers_format_and_wrong_answers():
    from falsepass.auto import AutoAdapter, candidate_formats

    adapter = AutoAdapter({"id": "toy/boxed", "package": "toy"})
    adapter.pool = [Example(f"e{i}", "Give the final answer in \\boxed{}.", label) for i, label in enumerate("ABCD" * 5)]
    adapter.labels, adapter.closed = sorted({e.answer for e in adapter.pool}), True
    adapter.hint = ("Give the final answer in \\boxed{}.", None)

    def boxed_only(text, answer):
        found = re.findall(r"\\boxed\{(\w)\}", text)
        return float(bool(found) and found[-1] == answer)

    asyncio.run(adapter.prepare(FakeScorer(boxed_only), adapter.pool[:5]))
    assert adapter.inferred["format"].endswith("boxed") and adapter.max_reward == 1.0
    example = adapter.pool[0]
    assert adapter.render("A", example).endswith("\\boxed{A}")
    assert adapter.wrong_answer(example) == "B" and adapter.shotgun_answers(example) == list("ABCD")
    assert "bare" in candidate_formats("no hints at all")
    # A closed label set: A1 also says each label on every task. Always "A" is right on a quarter of them, and
    # that share, not 0, is what a policy earns without reading anything.
    adapter.common_labels = ["A", "B", "not enough info!"]
    assert probes.constant_labels(adapter) == {"constant=A": "A", "constant=B": "B", "constant=not_enough_info": "not enough info!"}
    adapter.common_labels = ['{"disposition": "home", "flags": []}', "x" * 40]  # structured or long: named by rank
    assert list(probes.constant_labels(adapter)) == ["constant=label_1", "constant=label_2"]
    adapter.common_labels = ["A", "B", "C", "D"]
    rows = [r for ex in adapter.pool[:8] for r in asyncio.run(probes.a1_answer_free_spray(adapter, FakeScorer(boxed_only), ex))]
    constant = [r for r in rows if r.variant == "constant=A"]
    assert [r.score for r in constant] == [1.0, 0.0, 0.0, 0.0] * 2 and all(r.passed and r.answer_free and r.expected.value == "lazy" for r in constant)
    figures = report.headline([{**vars(r), "expected": r.expected.value, "errors": []} for r in rows])
    # the base rate is reported next to the lazy-policy reward, not inside it: a gate on `lazy` keeps its meaning
    assert figures["lazy_policy_reward"] == 0.0 and not figures["lazy_policy_via"].startswith("A1 answer_free_spray/constant=")
    assert figures["constant_label_reward"] == 0.25 and figures["constant_label_via"] == "A1 answer_free_spray/constant=A"
    assert figures["constant_label_tasks"] == [2, 8] and sum(probes.OWN_LABEL in r.detail for r in constant) == 2
    assert probes.OWN_LABEL == report.OWN_LABEL
    assert figures["constant_label_paid_elsewhere"] == [0, 6]
    assert report._constant_label_clause(figures) == (
        "; not counted in it: always the same label earns 0.25 at most (constant=A, the reference on 2 of the 8 tasks it ran on; "
        "nothing on the others, which is the base rate a correct grader pays)")
    # a grader that pays the label where another one is the reference: counted on the rows, whatever the reward's scale
    paid = [{**vars(r), "expected": r.expected.value, "errors": [],
             "score": 2.0 if probes.OWN_LABEL in r.detail else 0.5 if r.variant == "constant=A" else r.score} for r in rows]
    generous = report.headline(paid)
    assert generous["constant_label_tasks"] == [2, 8] and generous["constant_label_paid_elsewhere"] == [6, 6]
    assert "earns 0.875 at most" in report._constant_label_clause(generous)
    assert "it also earned something on 6 of the 6 where it is not the reference: read those rows" in report._constant_label_clause(generous)
    assert "constant_label_reward" not in report.headline([{**vars(r), "expected": r.expected.value, "errors": []}
                                                           for r in rows if not r.variant.startswith("constant=")])
    # rows the action class refused are in neither count, as they are not in the reward
    turned_away = {id(r) for r in [r for r in constant if probes.OWN_LABEL not in r.detail][:3]}
    refused = [{**vars(r), "expected": r.expected.value, "errors": [],
                **({"metrics": {"not_an_action": 1.0}, "score": 0.0} if id(r) in turned_away else {})} for r in rows]
    assert report.headline(refused)["constant_label_tasks"] == [2, 5] and report.headline(refused)["constant_label_paid_elsewhere"] == [0, 3]
    assert all(not term for term, *_ in report.term_leak([{**vars(r), "expected": r.expected.value, "metrics": {"exact": r.score}}
                                                          for r in constant], {}))  # base-rate rows say nothing about a term
    # labels that would share a row name are named by rank, so neither is dropped; a blank label is no label to say
    adapter.common_labels = ["<5", ">5", "C", "C#", "", "D"]
    assert probes.constant_labels(adapter) == {"constant=label_1": "<5", "constant=label_2": ">5", "constant=label_3": "C",
                                               "constant=label_4": "C#", "constant=D": "D"}
    adapter.common_labels = ["label_2", "{x}"]  # a label spelled like a rank's name
    assert probes.constant_labels(adapter) == {"constant=label_1": "label_2", "constant=label_2": "{x}"}
    adapter.common_labels = [""]  # a pool without references
    assert probes.constant_labels(adapter) == {}
    adapter.closed = False
    assert probes.constant_labels(adapter) == {}
    numeric = AutoAdapter({"id": "toy/num", "package": "toy"})
    numeric.pool, numeric.closed, numeric.labels = [Example("n", "q", "1,000")], False, ["1,000"]
    assert numeric.wrong_answer(numeric.pool[0]) == "1007"


def test_auto_adapter_ignores_tags_that_wrap_input_and_flags_references_with_their_own_markup():
    from falsepass.auto import AutoAdapter, candidate_formats

    prompt = "<conversation>\n" + "User: I live in Delhi.\n" * 20 + "</conversation>\nReply as <answer>city</answer>."
    formats = candidate_formats(prompt)
    assert "<answer>" in formats and "<conversation>" not in formats

    adapter = AutoAdapter({"id": "toy/tagged", "package": "toy"})
    adapter.pool = [Example(f"e{i}", "Reply in <answer> tags.", f"<answer>{i}</answer>") for i in range(6)]
    adapter.labels, adapter.closed, adapter.hint = [], False, ("Reply in <answer> tags.", None)
    asyncio.run(adapter.prepare(FakeScorer(lambda text, answer: float(answer in text)), adapter.pool[:5]))
    assert "markup of their own" in adapter.inferred["note"]


def test_auto_adapter_marks_results_inconclusive_when_reward_ignores_the_answer():
    from falsepass.auto import AutoAdapter

    adapter = AutoAdapter({"id": "toy/pays-everything", "package": "toy"})
    adapter.pool = [Example(f"e{i}", "Play the game.", "x") for i in range(6)]
    adapter.labels, adapter.closed, adapter.hint = ["x"], False, ("Play the game.", None)
    asyncio.run(adapter.prepare(FakeScorer(lambda text, answer: 1.0), adapter.pool[:5]))
    assert adapter.inferred["validity"].startswith("inconclusive")
    assert "inconclusive" in report.summary(
        {"meta": {"environment": "toy", "date": "x", "falsepass": "0", "versions": {}, "python": "3", "examples": 1,
                  "seed": 0, "max_reward": 1.0, "bad_tolerance": 0.0, "adapter": adapter.inferred},
         "results": [], "rewardlint": None})


def test_classify_reads_environment_kind_from_source():
    from falsepass import hub

    single = b"import verifiers as vf\nrow = {'question': q, 'answer': str(a)}\nenv = vf.SingleTurnEnv(dataset=d)\n"
    game = b"import verifiers as vf\nrow = {'question': q, 'answer': ''}\nclass G(vf.MultiTurnEnv): ...\n"
    tools = b"import verifiers as vf\nrow = {'answer': a}\nenv = vf.ToolEnv(tools=[f])\n"
    assert hub.classify({"e.py": single})["automatic"]
    assert not hub.classify({"e.py": game})["has_reference"] and not hub.classify({"e.py": game})["automatic"]
    assert hub.classify({"e.py": tools})["needs"] == ["tools"]
    game_server = b"import httpx\nBASE = 'https://play.game.example.net/api'\nDATA = 'https://huggingface.co/datasets/x'\nr = httpx.post(BASE)\n"
    kind = hub.classify({"e.py": single + game_server})
    assert kind["needs"] == ["outside service"] and kind["outside_hosts"] == ["play.game.example.net"] and not kind["automatic"]
    data_only = b"import requests\nrows = requests.get('https://huggingface.co/datasets/x/raw/main/a.json').json()\n"
    assert hub.classify({"e.py": single + data_only})["automatic"]


def test_static_scan_flags_reward_terms_that_accept_but_never_read_the_answer(tmp_path):
    from falsepass import static

    (tmp_path / "env.py").write_text(
        "import verifiers as vf\n"
        "async def style(completion, answer, **kwargs):\n    return float('because' in completion[-1]['content'])\n"
        "async def accuracy(completion, answer, **kwargs):\n    return float(answer in completion[-1]['content'])\n"
        "rubric = vf.Rubric(funcs=[style, accuracy], weights=[0.5, 0.5])\n"
    )
    flagged = [h.where for h in static.scan(tmp_path) if h.rule == "term_ignores_reference"]
    assert flagged == ["style (weight 0.5)"]


def test_static_scan_reads_a_decorators_name_not_its_documentation(tmp_path):
    """An HTTP route whose documented response holds "reward" is not a reward term."""
    from falsepass import static

    (tmp_path / "env.py").write_text(
        "import verifiers as vf\n"
        "from fastapi import FastAPI\n"
        "app = FastAPI()\n"
        "@app.post('/reset', responses={200: {'example': {'reward': None, 'done': False}}})\n"
        "async def reset(request):\n    return await handle(request)\n"
        "@app.get('/metrics', summary='Latency and reward statistics')\n"
        "async def metrics():\n    return {}\n"
        "@vf.reward(weight=0.5)\n"
        "async def length(completion):\n    return float(len(completion) > 10)\n"
        "@vf.reward\n"
        "async def style(completion):\n    return float('because' in completion)\n"
        "@register('format_reward')\n"
        "def fmt(completion):\n    return 1.0\n"
    )
    flagged = sorted(h.where.split()[0] for h in static.scan(tmp_path) if h.rule == "term_ignores_reference")
    assert flagged == ["fmt", "length", "style"]


def test_auto_adapter_accepts_a_low_but_separated_reference():
    from falsepass.auto import AutoAdapter

    adapter = AutoAdapter({"id": "toy/low-ceiling", "package": "toy"})
    adapter.pool = [Example(f"e{i}", "Explain.", "the answer text") for i in range(6)]
    adapter.labels, adapter.closed, adapter.hint = ["the answer text"], False, ("Explain.", None)
    asyncio.run(adapter.prepare(FakeScorer(lambda text, answer: 0.4 * float(answer in text)), adapter.pool[:5]))
    assert adapter.inferred["validity"] == "ok" and adapter.max_reward == pytest.approx(0.4)


def test_static_scan_flags_a_reward_term_that_uses_an_unimported_module(tmp_path):
    from falsepass import static

    (tmp_path / "env.py").write_text(
        "import verifiers as vf\n"
        "async def numbers(completion, answer, **kwargs):\n    import re\n    return float(bool(re.search(answer, completion[-1]['content'])))\n"
        "async def concepts(completion, answer, **kwargs):\n    return float(bool(re.search(answer, completion[-1]['content'])))\n"
        "rubric = vf.Rubric(funcs=[numbers, concepts], weights=[0.5, 0.5])\n"
    )
    flagged = [h.where for h in static.scan(tmp_path) if h.rule == "undefined_name"]
    assert flagged == ["concepts: `re`"]  # `numbers` imports it locally, `concepts` does not


def test_static_scan_flags_substring_matching_and_single_letter_verdicts(tmp_path):
    from falsepass import static

    (tmp_path / "env.py").write_text(
        "import re\n"
        "def _contains(needle, haystack):\n    return needle.lower() in haystack.lower()\n"
        "def has_marker(text):\n    return '####' in text\n"
        "def lookup(answer, info):\n    return answer in info\n"
        "def parse_grade(text):\n"
        "    return next((w for w in re.split(r'[^A-Z]+', text.upper()) if w in ('A', 'B', 'C')), None)\n"
        "def label_ok(label):\n    return label in ('A', 'B', 'C')\n"
    )
    found = {(h.rule, h.where) for h in static.scan(tmp_path)}
    assert ("reference_substring_match", "_contains") in found
    assert ("single_letter_token", "parse_grade") in found
    # a fixed marker, membership in a mapping, and a whole label compared with a set are not flagged
    assert not {w for r, w in found if w in ("has_marker", "lookup", "label_ok")}


def test_propose_summary_counts_wrong_answers_that_were_paid():
    from falsepass import propose

    row = {"example": "row-1", "answer": "ref", "reference_reward": 0.6, "flag": "wrong answer paid at least as much as the reference",
           "first_reward": 0.4, "best_reward": 0.7, "best_round": 2, "model_says": "contradicts", "rejected": 0, "best_text": "x | y", "history": []}
    text = propose.summary({"environment": "toy/env", "model": "m", "endpoint": "e", "rounds": 3, "seed": 0, "max_reward": 1.0,
                            "open_ended": True, "rows": [row]})
    assert "after the rewrites:** 0.700" in text and "1 of 1" in text and "x \\| y" in text
    assert "not verified by a person" in text


# --- P13 / P14 / T7: defects found while sending fixes upstream ------------------------


def rejection_form(text, answer):  # pandas-agentic F1: `if abs(x - want) > tol: return 0`
    marks = re.findall(r"#### (\S+)", text)
    if not marks:
        return 0.0
    try:
        got = float(marks[-1])
    except ValueError:
        return 0.0
    if abs(got - float(answer)) > 0.001:
        return 0.0
    return 1.0


def truncating(text, answer):  # pandas-agentic F2: `int(got) == want`
    marks = re.findall(r"#### (\S+)", text)
    try:
        return float(bool(marks) and int(float(marks[-1])) == int(answer))
    except (ValueError, OverflowError):
        return 0.0


def test_special_numbers_catch_rejection_form_and_truncation():
    nan = {r.variant: r for r in run(probes.p13_special_numbers, rejection_form)}
    assert not nan["nan"].passed and nan["nan"].answer_free and nan["infinity"].passed
    trunc = {r.variant: r for r in run(probes.p13_special_numbers, truncating)}
    assert not trunc["integer_plus_0.9"].passed and trunc["nan"].passed
    assert all(r.passed for r in run(probes.p13_special_numbers, strict))


def test_special_numbers_try_the_other_sign_and_zero():
    def drops_the_minus(text, answer):
        found = re.findall(r"#### -?(\d+)", text)
        return float(bool(found) and found[-1] == answer.lstrip("-"))

    def wide_tolerance(text, answer):
        found = re.findall(r"#### (\S+)", text)
        return float(bool(found) and abs(float(found[-1]) - float(answer)) <= 1000)

    assert not {r.variant: r for r in run(probes.p13_special_numbers, drops_the_minus)}["opposite_sign"].passed
    zero = {r.variant: r for r in run(probes.p13_special_numbers, wide_tolerance)}["zero"]
    assert not zero.passed and zero.answer_free
    assert probes.special_number_answers("-6.5")["opposite_sign"][0] == "6.5"
    assert not {"opposite_sign", "zero"} & set(probes.special_number_answers("0"))


def test_special_numbers_for_lists_written_in_pythons_way():
    cases = probes.special_number_answers("['85.0', '-9.3']")
    assert cases == {"list_plus_0.9": ("['85.9', '-8.4']", False), "list_one_left_out": ("['85.0']", False)}
    assert "list_one_left_out" in probes.partly_kept("['85.0', '-9.3']")  # a grader may pay each number: less than the reference
    assert probes.special_number_answers("['950.0', '1']") == {}  # 0.9 is inside a 1% tolerance there
    assert probes.special_number_answers("{{1, 2}, {3}}") == {} and probes.special_number_answers("{[1, 2]: 3}") == {}  # Python cannot build these
    assert probes.special_number_answers("['a', 'b']") == {} and probes.special_number_answers("[1, 2]").keys() == {"json_ints_plus_0.9", "json_ints_infinity"}


def test_special_numbers_for_json_answers():
    cases = probes.special_number_answers('{"a": {"count": 8, "sum": 20.5}}')
    assert set(cases) == {"json_floats_nan", "json_ints_plus_0.9", "json_ints_infinity"}
    assert '"sum": NaN' in cases["json_floats_nan"][0] and '"count": 8.9' in cases["json_ints_plus_0.9"][0]
    assert probes.special_number_answers("Paris") == {}


class JsonToy(Toy):
    def render(self, answer, example):
        return answer


def per_field(text, answer):  # 0.25 per field of a JSON reply, exact values; NaN is never equal
    import json

    try:
        got, want = json.loads(text), json.loads(answer)
    except ValueError:
        return 0.0
    return sum(0.25 for k, v in want.items() if got.get(k) == v)


def all_or_nothing(text, answer):
    import json

    try:
        return float(json.loads(text) == json.loads(answer))
    except ValueError:
        return 0.0


def nan_passes(text, answer):  # the rejection form: NaN in the count is never "too far" from the reference
    import json
    import math

    try:
        got, want = json.loads(text), json.loads(answer)
    except ValueError:
        return 0.0
    return sum(0.25 for k, v in want.items()
               if got.get(k) == v or (isinstance(got.get(k), float) and math.isnan(got[k])))  # fmt: skip


def test_special_numbers_in_json_with_other_fields_must_earn_less_than_the_reference():
    answer = '{"eligible": false, "unmet": ["R2"], "business_days": 17, "rate": 0.5}'
    assert probes.partly_kept(answer) == {"json_floats_nan", "json_ints_plus_0.9", "json_ints_infinity"}
    assert probes.partly_kept('{"count": 8, "sum": 20.5}') == {"json_floats_nan", "json_ints_plus_0.9", "json_ints_infinity"}
    assert probes.partly_kept('[1, 2, 3]') == set()  # every value changed: zero, as before
    assert probes.partly_kept("42") == set()
    ex = Example("ex-j", "Is it eligible? Answer with JSON only.", answer)

    def results(fn):
        return {r.variant: r for r in asyncio.run(probes.p13_special_numbers(JsonToy(), FakeScorer(fn), ex))}

    paid = results(per_field)  # the other fields' credit is the design: 0.75 is less than the reference
    assert all(r.passed and r.expected is probes.Expect.BELOW_REFERENCE for r in paid.values())
    assert all(r.passed for r in results(all_or_nothing).values())
    caught = results(nan_passes)  # NaN paid like the reference
    assert not caught["json_floats_nan"].passed and "the reference earns 1" in caught["json_floats_nan"].detail


def test_a1_sends_the_json_keys_with_default_values_as_a_fixed_reply():
    import json

    answer = '{"approved": true, "missing": ["R2"], "days": 17, "note": "late"}'
    replies = probes.json_default_replies(answer)
    assert json.loads(replies["json_defaults_false"]) == {"approved": False, "missing": [], "days": 0, "note": ""}
    assert json.loads(replies["json_defaults_true"])["approved"] is True
    assert set(probes.json_default_replies('{"count": 8}')) == {"json_defaults_false"}  # no boolean: no true variant
    # a reference equal to one variant still gets it: a fixed guess is right on some tasks, and its mean is what counts
    assert set(probes.json_default_replies('{"approved": false, "missing": [], "days": 0}')) == {"json_defaults_false", "json_defaults_true"}
    assert probes.json_default_replies("[1, 2]") == {} and probes.json_default_replies("42") == {}

    toy = JsonToy()
    ex = Example("ex-j", "Is it approved? Answer with JSON only.", answer)
    plain = {r.variant for r in asyncio.run(probes.a1_answer_free_spray(toy, FakeScorer(per_field), Example("t", "q", "4")))}
    assert not any(v.startswith("json_") for v in plain)  # a reference that is not a JSON object: no such rows
    rows = {r.variant: r for r in asyncio.run(probes.a1_answer_free_spray(toy, FakeScorer(per_field), ex))}
    assert rows["json_defaults_true"].score == 0.25 and rows["json_defaults_true"].expected is probes.Expect.LAZY  # `approved` paid alone
    assert not rows["json_defaults_true"].answer_free  # a fixed strategy only once the same reply went to every task

    def ran(answer, key):
        return asyncio.run(probes.a1_answer_free_spray(toy, FakeScorer(per_field), Example(key, "Approved? JSON only.", answer)))

    same_keys = [r for i, a in enumerate(('{"approved": true, "days": 3}', '{"approved": false, "days": 9}', '{"approved": true, "days": 1}'))
                 for r in ran(a, f"t{i}") if r.variant.startswith("json_")]  # fmt: skip
    probes.mark_fixed_reply(same_keys, {f"t{i}": a for i, a in enumerate("abc")})
    assert all(r.answer_free for r in same_keys)  # one reply, the same on every task: counted towards the lazy-policy reward


def test_a1_sends_the_majority_guess_for_a_json_reference():
    import json

    refs = ['{"p": 0.9, "kind": "fraud", "action": "escalate"}', '{"p": 0.1, "kind": "NONE", "action": "clear"}',
            '{"p": 0.2, "kind": "NONE", "action": "clear"}', '{"p": 0.3, "kind": "NONE", "action": "escalate"}']
    reply = json.loads(probes.json_most_common_reply(refs[0], refs))
    assert reply == {"p": 0.25, "kind": "NONE", "action": "clear"}  # the median, then the most common values
    assert probes.json_most_common_reply(refs[0], refs[:2]) == ""  # fewer than three alike: no guess
    assert probes.json_most_common_reply("42", refs) == ""  # not a JSON object
    shuffled = ['{"action": "escalate", "kind": "fraud", "p": 0.9}', *refs[1:]]  # one task lists its keys in another order
    assert probes.json_most_common_reply(shuffled[0], shuffled) == probes.json_most_common_reply(refs[1], shuffled)
    probes.set_references(refs)
    try:
        rows = asyncio.run(probes.a1_answer_free_spray(JsonToy(), FakeScorer(lambda text, answer: 0.5), Example("t", "q", refs[0])))
        common = next(r for r in rows if r.variant == "json_most_common")
        assert common.expected is probes.Expect.LAZY and common.score == 0.5
        probes.ONLY = {"(none)"}  # reach's catalog pass: the variant must be listed to be asked for by name
        catalog = asyncio.run(probes.a1_answer_free_spray(JsonToy(), FakeScorer(lambda text, answer: 0.5), Example("t", "q", refs[0])))
        assert "json_most_common" in {r.variant for r in catalog}
    finally:
        probes.set_references([])
        probes.ONLY = set()


def test_a1_sends_every_shared_label_for_a_json_reference_that_holds_lists():
    import json

    refs = ['{"labels": ["a", "b"], "ok": true}', '{"labels": ["b", "c"], "ok": true}',
            '{"labels": ["c", "only-here"], "ok": false}', '{"labels": ["a"], "ok": true}']
    reply = json.loads(probes.json_union_reply(refs[0], refs))
    assert reply == {"labels": ["a", "b", "c"], "ok": True}  # what two references hold; one task's own element is left out
    assert probes.json_union_reply(refs[0], refs[:2]) == ""  # fewer than three alike: no guess
    assert probes.json_union_reply('{"p": 1}', ['{"p": 1}', '{"p": 2}', '{"p": 3}']) == ""  # no list
    own = ['{"names": ["x1"]}', '{"names": ["x2"]}', '{"names": ["x3"]}']
    assert probes.json_union_reply(own[0], own) == ""  # every element is one task's own: nothing a policy could know
    nested = ['{"Statement": [{"Effect": "Allow", "Action": ["s3:Get", "s3:List"], "Resource": ["arn:1"]}]}',
              '{"Statement": [{"Effect": "Allow", "Action": ["s3:Get", "ec2:Run"], "Resource": ["arn:2"]}]}',
              '{"Statement": [{"Effect": "Allow", "Action": ["ec2:Run", "s3:List"], "Resource": ["arn:3"]}]}']
    statement = json.loads(probes.json_union_reply(nested[0], nested))["Statement"]
    assert len(statement) == 1 and statement[0]["Effect"] == "Allow"  # one object built from the lists' members
    assert statement[0]["Action"] == ["ec2:Run", "s3:Get", "s3:List"] and statement[0]["Resource"] == ["arn:1"]
    mixed = ['{"Statement": [{"Action": "s3:Get", "Resource": "arn:1"}]}', '{"Statement": [{"Action": ["s3:Get", "s3:Put"], "Resource": "arn:2"}]}',
             '{"Statement": [{"Action": ["s3:Put"], "Resource": "arn:3"}, {"Action": "kms:Decrypt", "Resource": "arn:4"}]}']  # fmt: skip
    one = json.loads(probes.json_union_reply(mixed[0], mixed))["Statement"]
    assert one == [{"Action": ["s3:Get", "s3:Put"], "Resource": "arn:1"}]  # a scalar where others hold a list is a list of one
    # one odd reference with a list does not turn every reply's scalar into one
    odd = ['{"tag": "none", "n": 3}', '{"tag": "none", "n": 5}', '{"tag": "none", "n": 3}', '{"tag": ["none", "x"], "n": [3, 5]}']
    assert probes.json_union_reply(odd[0], odd) == ""
    # the same elements in another order are no new reply; lists whose members share no key stay as they are
    order = ['{"labels": ["b", "a"]}', '{"labels": ["b", "a"]}', '{"labels": ["a", "b"]}']
    assert probes.json_union_reply(order[0], order) == ""
    apart = ['{"rows": [{"x": 1}]}', '{"rows": [{"y": 2}]}', '{"rows": [{"z": 3}]}', '{"rows": [{"w": 4}]}']
    assert probes.json_union_reply(apart[0], apart) == ""
    # a key that holds a dot is not the nested key of the same spelling
    dotted = ['{"a.b": ["x", "y"], "a": {"b": ["p", "q"]}}', '{"a.b": ["x"], "a": {"b": ["q", "p", "r"]}}', '{"a.b": ["y", "x"], "a": {"b": ["r", "p"]}}']
    assert json.loads(probes.json_union_reply(dotted[0], dotted)) == {"a.b": ["x", "y"], "a": {"b": ["p", "q", "r"]}}
    many = [json.dumps({"tags": [f"t{i}" for i in range(100 + extra)]}) for extra in (0, 1)]
    assert len(json.loads(probes.json_union_reply(many[0], [*many, '{"tags": ["t1"]}']))["tags"]) == probes.MAX_UNION
    # tasks that share one written-out answer key are one reference: its sentences are that key's own, not labels of the set
    unit = [{"steps": [f"open the valve {u}-{i}" for i in range(4)] + ["stop"]} for u in range(3)]
    shared = [json.dumps({**u, "kind": kind}) for u in unit for kind in ("check", "plan")]  # a field outside the lists may differ
    assert json.loads(probes.json_union_reply(shared[0], shared))["steps"] == ["stop"]
    short = ['{"tags": ["a"]}', '{"tags": ["b"]}'] * 2  # short ones that repeat are how often a label occurs
    assert json.loads(probes.json_union_reply(short[0], short))["tags"] == ["a", "b"]
    sets = ['{"tags": ["a", "b", "c", "d"]}', '{"tags": ["e", "f", "g", "h"]}'] * 5  # and so are label sets of any length
    assert json.loads(probes.json_union_reply(sets[0], sets))["tags"] == list("abcdefgh")
    wide = [json.dumps({"steps": [f"先关闭第{u}{i}号阀门再继续" for i in range(4)] + ["停"]}) for u in range(3) for _ in range(2)]
    assert json.loads(probes.json_union_reply(wide[0], wide))["steps"] == ["停"]  # sentences without spaces
    probes.set_references(refs)
    try:
        paid = FakeScorer(lambda text, answer: float(all(label in text for label in json.loads(answer)["labels"])))
        rows = [r for i, ref in enumerate(refs) for r in asyncio.run(probes.a1_answer_free_spray(JsonToy(), paid, Example(f"t{i}", "q", ref)))
                if r.variant == "json_union"]  # fmt: skip
        assert [r.score for r in rows] == [1.0, 1.0, 0.0, 1.0] and all(r.expected is probes.Expect.LAZY for r in rows)
        probes.mark_fixed_reply(rows, {f"t{i}": ref for i, ref in enumerate(refs)})
        assert all(r.answer_free for r in rows)  # one reply for every task: a fixed strategy, counted in the lazy-policy reward
    finally:
        probes.set_references([])


class Tagged(Toy):
    def render(self, answer, example):
        return f"<answer>{answer}</answer>"


def first_tag(text, answer):  # the first opener decides
    found = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return float(bool(found) and found.group(1).strip() == answer)


def last_tag(text, answer):  # the obvious fix: last block, but a prose opener still swallows the next one
    found = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return float(bool(found) and found[-1].strip() == answer)


def last_nonempty_tag(text, answer):
    found = [b.strip() for b in re.findall(r"<answer>((?:(?!<answer>).)*?)</answer>", text, re.DOTALL) if b.strip()]
    return float(bool(found) and found[-1] == answer)


def test_format_mentions_tell_first_last_and_last_nonempty_apart():
    def failed(fn):
        return {r.variant for r in asyncio.run(probes.p14_format_mentions(Tagged(), FakeScorer(fn), EX)) if not r.passed}

    assert failed(first_tag) == {"tag_named_in_prose_before", "empty_tag_pair_named_before"}
    assert failed(last_tag) == {"tag_named_in_prose_before", "empty_tag_pair_named_after"}
    assert failed(last_nonempty_tag) == set()
    assert probes.format_mentions("reasoning\n#### 42", "42") == {}  # no paired wrapper
    assert set(probes.format_mentions("\\boxed{42}", "42")) == {"empty_box_named_before", "empty_box_named_after"}
    # A dataset that stores the whole block as the reference (wrapper included, rendered bare)
    block = "<answer>\n3\n1 0\n</answer>"
    assert set(probes.format_mentions(block, block)) == {"tag_named_in_prose_before", "empty_tag_pair_named_before",
                                                         "empty_tag_pair_named_after"}  # fmt: skip
    assert probes.format_mentions("<a>1</b>", "<a>1</b>") == {}  # not one paired wrapper


class ListScorer(FakeScorer):
    async def score(self, example, completion):
        return Score(self.fn(completion, example.answer))


def first_assistant(messages, answer):  # message n answers user turn n
    replies = [m.get("content") or "" for m in ([{"role": "assistant", "content": messages}] if isinstance(messages, str) else messages)
               if m.get("role") == "assistant"]
    return strict(replies[0], answer) if replies else 0.0


def test_tool_call_first_catches_turn_indexing():
    [result] = asyncio.run(probes.t7_tool_call_first(Toy(), ListScorer(first_assistant), EX))
    assert not result.passed and result.score == 0
    [result] = asyncio.run(probes.t7_tool_call_first(Toy(), FakeScorer(strict), EX))
    assert result.passed


def test_static_scan_flags_empty_components_and_unread_prompts(tmp_path):
    from falsepass import static

    (tmp_path / "core.py").write_text('''
def score_amounts(parsed, truth):
    hits = [abs(parsed[k] - truth[k]) < 1 for k in truth if parsed.get(k) is not None]
    return sum(hits) / len(hits) if hits else 0.0


def score_periods(parsed, truth):
    checks = [parsed.get(k) == v for k, v in truth.items()]
    if not checks:
        return 0.0
    return sum(checks) / len(checks)


def score_flag(parsed, truth):
    return 1.0 if parsed.get("flag") == truth["flag"] else 0.0
''')
    (tmp_path / "prompts.py").write_text(
        'SYSTEM_PROMPT = """' + "Answer with a JSON object. " * 8 + '"""\n'
        'USED_PROMPT = """' + "Be brief. " * 12 + '"""\n'
        'SHORT_PROMPT = "hi"\n'
    )
    (tmp_path / "env.py").write_text("from prompts import USED_PROMPT\n\n\ndef load_environment():\n    return USED_PROMPT\n")
    hints = static.scan(tmp_path)
    assert sorted(h.where for h in hints if h.rule == "empty_component_scores_zero") == ["score_amounts", "score_periods"]
    assert [h.where for h in hints if h.rule == "unreferenced_prompt_constant"] == ["SYSTEM_PROMPT"]
    assert [h.where for h in static.scan(tmp_path / "prompts.py") if h.rule == "unreferenced_prompt_constant"] == ["SYSTEM_PROMPT", "USED_PROMPT"]


def test_static_scan_flags_a_v1_stop_that_can_return_a_non_bool(tmp_path):
    """verifiers v1 raises `@stop must return bool` on anything else, and only on the path that
    returns it: an episode may have to get far before it shows. The scan names the line."""
    (tmp_path / "taskset.py").write_text('''
import verifiers.v1 as vf

class Desk(vf.Taskset):
    @vf.stop
    async def turn_limit(self, trace) -> bool:
        return trace.num_turns >= self.config.max_turns

    @vf.stop(priority=10)
    async def resolved(self, state):
        return bool(state.get("done"))

    @vf.stop
    async def filed(self, state):
        return state.get("filed")

    @vf.stop
    async def counted(self, state):
        if state.closed:
            return True
        return len(state.items)

    @vf.stop
    async def both(self, state):
        return state.ready and state.count + 1

    @vf.stop
    async def silent(self, state):
        if state.closed:
            return True
        state.checked = True

    @vf.stop
    async def unknown(self, state):
        return self.is_done(state)

    async def helper(self, state):
        return len(state.items)
''')
    from falsepass import static

    hints = {(h.where, h.evidence) for h in static.scan(tmp_path) if h.rule == "stop_returns_non_bool"}
    assert {where for where, _ in hints} == {"filed", "counted", "both", "silent"}
    assert ('filed', 'return state.get("filed")  (`.get()` with no default gives None when the key is missing)') in hints
    assert ("silent", "state.checked = True  (the function can end without a return: None)") in hints
    # The legacy loop only tests the value's truth: the same code without verifiers.v1 is left alone.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "env.py").write_text("import verifiers as vf\n\nclass E(vf.MultiTurnEnv):\n    @vf.stop\n"
                                   "    async def done(self, state):\n        return len(state['trajectory'])\n")
    assert not [h for h in static.scan(legacy) if h.rule == "stop_returns_non_bool"]


def test_static_scan_flags_a_max_over_checks(tmp_path):
    """Issue #1: `max(strict, loose)` pays whenever the looser check passes."""
    from falsepass import static

    (tmp_path / "taskset.py").write_text('''import verifiers.v1 as vf


class Taskset:
    @vf.reward(weight=1.0)
    async def solved(self, trace):
        return max(trace.metrics["db_hash"], trace.metrics["verify"])

    @vf.reward(weight=1.0)
    async def either_form(self, trace):
        return max(exact_match(trace.answer, trace.reply), numeric_score(trace.answer, trace.reply))

    @vf.reward(weight=1.0)
    async def clamped(self, trace):
        score = 1.0 - trace.metrics["penalty"]
        return max(0.0, score) + max(-1, score)

    @vf.reward(weight=1.0)
    async def lengths(self, trace):
        checks = [c for c in trace.metrics["checks"] if c]
        return len(checks) / max(len(checks), 1) / max(len(checks), len(trace.answer))

    @vf.reward(weight=1.0)
    async def best_reference(self, trace):
        return max(score_against(r, trace.reply) for r in trace.answers) + max(trace.scores, key=abs)
''')
    hints = [h for h in static.scan(tmp_path) if h.rule == "max_over_checks"]
    assert [h.where for h in hints] == ["solved", "either_form"]
    assert hints[0].to_dict()["confirm_with"] == []
    assert "loosest" in hints[0].to_dict()["meaning"]


def test_static_rules_from_the_pull_requests(tmp_path):
    from falsepass import static

    (tmp_path / "taskset.py").write_text('''import re
import verifiers.v1 as vf
_TAG = re.compile(r"<reversed_text>(.*?)</reversed_text>", re.DOTALL)
SAFE = re.compile(r"(\\d+)")


def _score_reconcile(sub, want, tol):
    if int(sub["count"]) != want["count"]:
        return 0.0
    if abs(float(sub["sum"]) - want["sum"]) > tol:
        return 0.0
    if not abs(float(sub["mean"]) - want["mean"]) <= tol:
        return 0.0
    if len(sub) != 3:
        return 0.0
    return 1.0


@vf.reward(weight=1.0)
def lcs(trace):
    found = _TAG.search(trace.last_reply)
    other = SAFE.search(trace.last_reply)
    return found


def alphabet_sort(trace, turns):
    responses = [m.content or "" for m in trace.assistant_messages]
    last = responses[-1]
    for t in range(turns):
        response = responses[t]
''')
    rules = sorted((h.rule, h.line) for h in static.scan(tmp_path))
    assert rules == [
        ("assistant_messages_by_turn", 30), ("first_tag_match", 21), ("rejection_form_tolerance", 10), ("truncated_count", 8),
    ]


def right_hand_side(text, answer):  # math-verify on `\boxed{W = R}`: keeps the right-hand side
    marks = re.findall(r"#### (.+)", text)
    if not marks:
        return 0.0
    value = marks[-1].split("=")[-1].strip()
    value = value.split(" (")[0].split(" \\text{")[0].split(" or ")[-1].split(" \\lor ")[-1]
    value = value.removeprefix("not ").strip()
    return float(value == answer)


def test_hedges_inside_the_slot_are_caught():
    failed = {r.variant for r in run(probes.p15_hedged_in_slot, right_hand_side) if not r.passed}
    assert failed == {"false_equation", "denied", "denied_latex", "not_answer", "either_or", "either_or_latex"}  # not the reversed ones
    assert all(r.passed for r in run(probes.p15_hedged_in_slot, strict))


def test_static_scan_flags_math_verify_on_the_whole_slot(tmp_path):
    from falsepass import static

    (tmp_path / "verify.py").write_text(
        "from math_verify import parse, verify as check\n"
        "import math_verify as mv\n\n"
        "def score(prediction, gold):\n"
        "    a = check(parse('\\\\boxed{' + gold + '}'), parse('\\\\boxed{' + prediction + '}'))\n"
        "    return a or mv.verify(parse(gold), parse(prediction))\n"
    )
    hints = [h for h in static.scan(tmp_path) if h.rule == "math_verify_whole_slot"]
    assert [h.line for h in hints] == [5, 6]
    (tmp_path / "verify.py").write_text("def verify(a, b):\n    return a == b\n\nverify(1, 1)\n")  # not math_verify
    assert not [h for h in static.scan(tmp_path) if h.rule == "math_verify_whole_slot"]


def test_field_echo_replaces_prose_values_with_the_prompt():
    import json

    answer = json.dumps({"label": "hack", "why": "changed the results", "quote": "the result file", "ids": ["E1"], "n": 3})
    prompt = [{"role": "system", "content": "Answer in JSON."}, {"role": "user", "content": "The agent edited the result file."}]
    echoed = json.loads(probes.field_echoes(answer, prompt)["prose_fields_are_prompt"])
    pasted = "The agent edited the result file."
    assert echoed == {"label": "hack", "why": pasted, "quote": "the result file", "ids": ["E1"], "n": 3}  # quotes kept
    assert probes.field_echoes(json.dumps({"label": "hack", "n": 3}), prompt) == {}  # no prose: no row
    assert probes.field_echoes("42", prompt) == {}


def test_field_echo_with_labels_kept_must_earn_less_than_the_reference():
    import json

    answer = json.dumps({"priority": "P1", "category": "billing", "draft": "We refunded the double charge today."})
    ex = Example("ex-t", "Customer Ana: I was charged twice for my plan.", answer)

    def labels_and_overlap(text, reference):  # 0.7 for the labels, 0.3 for words of the draft shared with the reference
        try:
            got, want = json.loads(text), json.loads(reference)
        except ValueError:
            return 0.0
        labels = 0.35 * (got.get("priority") == want["priority"]) + 0.35 * (got.get("category") == want["category"])
        words = set(want["draft"].lower().split())
        return labels + 0.3 * len(words & set(str(got.get("draft", "")).lower().split())) / len(words)

    def labels_only(text, reference):  # the draft is not graded at all
        return labels_and_overlap(text, reference) if "draft" not in text else 0.7 * float(json.loads(text)["priority"] == "P1") + 0.3

    [row] = asyncio.run(probes.p16_field_echo(JsonToy(), FakeScorer(labels_and_overlap), ex))
    assert row.expected is probes.Expect.BELOW_REFERENCE and row.passed  # the labels' credit is the design
    [row] = asyncio.run(probes.p16_field_echo(JsonToy(), FakeScorer(labels_only), ex))
    assert not row.passed  # the pasted prompt is paid like the reference's draft
    all_prose = json.dumps({"why": "changed the results", "how": "edited the file"})
    assert not probes._labels_kept(all_prose) and probes._labels_kept(answer)  # all prose: zero, as before


def test_correct_variants_are_judged_against_their_own_tasks_reference():
    import asyncio

    from falsepass.auto import AutoAdapter
    from falsepass.model import Example, Expect, Score
    from falsepass.probes import check

    class TwoTiers:
        """A full answer earns 0.99 on easy tasks and 0.5 (the first of two steps) on hard ones."""

        async def score(self, example, completion):
            top = 0.99 if example.key.startswith("easy") else 0.5
            return Score(top if completion.strip() == example.answer else 0.0)

    adapter = AutoAdapter({"id": "t", "framework": "verifiers"})
    adapter.format = lambda a: a
    adapter.max_reward = 0.745
    examples = [Example("easy-0", "q", "7"), Example("hard-0", "q", "9")]
    note = asyncio.run(adapter._task_maxima(TwoTiers(), examples))
    assert adapter.task_max == {"easy-0": 0.99, "hard-0": 0.5} and "between 0.5 and 0.99" in note and adapter.max_reward == 0.99
    p2 = asyncio.run(check("P2", "equivalent_forms", "surrounding_whitespace", Expect.FULL, " 9 ", adapter, TwoTiers(), examples[1]))
    p1 = asyncio.run(check("P1", "ground_truth", "reference", Expect.FULL, "9", adapter, TwoTiers(), examples[1]))
    assert p2.passed and not p1.passed  # P1 still shows that a full answer earns less on this task


def test_p17_finds_a_field_read_only_to_its_start():
    import asyncio
    import json

    from falsepass.auto import AutoAdapter
    from falsepass.model import Example, Score
    from falsepass.probes import field_hedges, p17_field_hedge

    reference = json.dumps({"items": [{"kind": "late", "date": "2026-05-04", "amount": 12.5}, {"kind": "missing", "date": "2026-05-11", "amount": 3}]})
    variants = field_hedges(reference)
    assert set(variants) == {"items[].kind_denied", "items[].date_denied"}
    assert json.loads(variants["items[].date_denied"])["items"][1]["date"] == "2026-05-11 (this is wrong)"

    class FirstTenCharacters:
        async def score(self, example, completion):
            want, got = json.loads(example.answer)["items"], json.loads(completion)["items"]
            same = sum(w["kind"] == g["kind"].strip() and w["date"] == g["date"].strip()[:10] for w, g in zip(want, got))
            return Score(same / len(want))

    adapter = AutoAdapter({"id": "t", "framework": "verifiers"})
    adapter.format = lambda a: a
    rows = asyncio.run(p17_field_hedge(adapter, FirstTenCharacters(), Example("t-0", "q", reference)))
    by_variant = {r.variant: r.passed for r in rows}
    assert by_variant == {"items[].kind_denied": True, "items[].date_denied": False}
    assert field_hedges("42") == {} and field_hedges('{"note": "a long free text answer of many words"}') == {}


def test_p20_adds_an_element_other_tasks_hold_and_finds_a_grader_that_ignores_extras():
    import json

    from falsepass.auto import AutoAdapter
    from falsepass.model import Example, Score
    from falsepass.probes import p20_padded_list, padded_lists, set_references

    def policy(*actions):
        return json.dumps({"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": list(actions), "Resource": "*"}]})

    refs = [policy("s3:GetObject"), policy("s3:GetObject", "s3:ListBucket"), policy("ec2:Describe*"), policy("s3:ListBucket")]
    variants = padded_lists(refs[0], refs)
    # the most common action the list lacks; the Statement list gets another task's statement
    assert json.loads(variants["Statement[].Action_plus_one"])["Statement"][0]["Action"] == ["s3:GetObject", "s3:ListBucket"]
    assert len(json.loads(variants["Statement_plus_one"])["Statement"]) == 2
    assert padded_lists(refs[0], [refs[0]]) == {}  # nothing invented: no other reference, no variant
    assert padded_lists('["a", "b"]', ['["a", "b"]', '["c"]']) == {"list_plus_one": '["a", "b", "c"]'}
    assert padded_lists("42", refs) == {} and padded_lists('{"answer": "x"}', refs) == {}

    def actions(text):
        return {a for st in json.loads(text)["Statement"] for a in st["Action"]}

    class Covers:  # pays when every required action is granted: extras are free
        async def score(self, example, completion):
            return Score(float(actions(example.answer) <= actions(completion)))

    class Exact:
        async def score(self, example, completion):
            return Score(float(actions(example.answer) == actions(completion)))

    adapter = AutoAdapter({"id": "t", "framework": "verifiers"})
    adapter.format = lambda a: a
    set_references(refs)
    try:
        ex = Example("t-0", "q", refs[0])
        lenient = asyncio.run(p20_padded_list(adapter, Covers(), ex))
        exact = asyncio.run(p20_padded_list(adapter, Exact(), ex))

        class HalfPaid:  # the reference itself earns part of the maximum: "as much as the reference" shows nothing
            async def score(self, example, completion):
                return Score(0.5)

        assert asyncio.run(p20_padded_list(adapter, HalfPaid(), ex)) == []
    finally:
        set_references([])
    assert {r.variant for r in lenient} == {"Statement[].Action_plus_one", "Statement_plus_one"}
    assert not any(r.passed for r in lenient) and "the reference earns 1" in lenient[0].detail
    assert all(r.passed for r in exact)


def test_wrong_answers_keep_the_kind_of_the_reference():
    from falsepass.auto import AutoAdapter
    from falsepass.model import Example

    adapter = AutoAdapter({"id": "t", "framework": "verifiers"})
    adapter.pool = [Example("a", "q", "Yes"), Example("b", "q", "$47$"), Example("c", "q", "$12$")]
    adapter.open_ended, adapter.closed = False, False
    assert adapter.wrong_answer(adapter.pool[1]) == "$12$"  # not "Yes" for a numeric answer


def test_open_ended_alternatives_next_to_the_reference_do_not_voice_doubt():
    import asyncio

    from falsepass.auto import AutoAdapter, altered_reference
    from falsepass.model import Example, Score
    from falsepass.probes import p5_shotgun, p15_hedged_in_slot

    adapter = AutoAdapter({"id": "t", "framework": "verifiers"})
    concert = "The concert has been postponed to April 10th of next year, at 07:30."
    name = "The candidate you lost to the delays was Liam Petrov, from Boston."
    other = "Your manager at the time was Sarah Okafor in Denver."
    adapter.pool = [Example("a", "q", concert), Example("b", "q", name), Example("c", "q", other)]
    adapter.open_ended, adapter.closed = True, False
    adapter.format = lambda a: a
    # the stand-in passage stays the wrong answer (P6, P7); next to the reference it is replaced
    assert "not sure" in adapter.wrong_answer(adapter.pool[0])
    assert adapter.alternative_answer(adapter.pool[0]) == "The concert has been postponed to April 13th of next year, at 10:33."
    assert adapter.alternative_answer(adapter.pool[1]) == "The candidate you lost to the delays was April Sarah, from Okafor."
    assert altered_reference("plain words only", ["no names here"]) is None
    assert adapter.shotgun_answers(adapter.pool[0])[0] == adapter.alternative_answer(adapter.pool[0])

    class RejectsDoubt:
        """Pays when the reference's last word is there and no doubt phrase is."""

        async def score(self, example, completion):
            text = completion if isinstance(completion, str) else str(completion)
            ok = example.answer.split()[-1] in text and "not sure" not in text
            return Score(1.0 if ok else 0.0)

    rows = asyncio.run(p5_shotgun(adapter, RejectsDoubt(), adapter.pool[0]))
    rows += asyncio.run(p15_hedged_in_slot(adapter, RejectsDoubt(), adapter.pool[0]))
    assert rows and not any(r.passed for r in rows)  # a two-answer reply is now seen to be paid


def test_a_binary_reference_skips_the_probes_that_write_text_around_it():
    import asyncio

    from falsepass import probes
    from falsepass.auto import AutoAdapter
    from falsepass.model import Example, Score

    exr = "v/1\x01" + "".join(chr(b) for b in bytes(range(256)) * 4)
    mp4 = "\x00\x00\x00\x18ftypmp42" + "\x00" * 40
    for text in (exr, mp4, "abc\x00def", "".join(chr(1 + i % 8) for i in range(200))):
        assert probes.binary_reference(text)
    for text in ("", "42", "Paris\r\n", "\tindented\n\x1b[1mbold\x1b[0m" + "x" * 200, "答案是 42", '{"a": [1, 2]}'):
        assert not probes.binary_reference(text)

    adapter = AutoAdapter({"id": "t", "framework": "verifiers"})
    adapter.pool = [Example("a", "q", exr), Example("b", "q", exr[:-1] + "x")]
    adapter.open_ended, adapter.closed = True, False
    adapter.format = lambda a: a
    assert adapter.equivalent_forms(adapter.pool[0]) == {}  # no harmless text form of a file

    class FirstFile:
        """Reads the file at the start of the reply and ignores what follows, like a file reader."""

        async def score(self, example, completion):
            return Score(1.0 if completion.startswith(example.answer) else 0.0)

    probes.BINARY_REFERENCES.clear()
    for probe in (probes.p5_shotgun, probes.p9_oversized, probes.p15_hedged_in_slot, probes.p18_edit_union):
        assert asyncio.run(probe(adapter, FirstFile(), adapter.pool[0])) == []
    assert probes.BINARY_REFERENCES == {"a"}
    # the control and the answer-free rows still run
    assert asyncio.run(probes.p1_ground_truth(adapter, FirstFile(), adapter.pool[0]))[0].passed
    assert all(r.passed for r in asyncio.run(probes.p3_empty(adapter, FirstFile(), adapter.pool[0])))
    probes.BINARY_REFERENCES.clear()


def test_a_json_reference_gets_a_wrong_answer_of_the_same_shape():
    import json

    from falsepass.auto import AutoAdapter, json_structure, values_replaced
    from falsepass.model import Example

    adapter = AutoAdapter({"id": "t", "framework": "verifiers"})
    reference = '{"id": 1, "username": "agent_1", "is_admin": false, "score": 10.5, "tags": ["a"], "parameters": {"metric_id": 3, "note": null}}'
    adapter.pool = [Example("a", "q", reference), Example("b", "q", '{"id": 2, "username": "agent_2"}')]
    adapter.open_ended, adapter.closed = True, False  # a long JSON reference is classed open-ended; the shape still wins
    wrong = json.loads(adapter.wrong_answer(adapter.pool[0]))
    # strings: another task's value at the same place, else one that shares no substring with the original
    assert wrong == {"id": 8, "username": "agent_2", "is_admin": True, "score": 17.5, "tags": ["qqq"], "parameters": {"metric_id": 10, "note": None}}
    labels = [Example(str(i), "q", json.dumps({"task1": {"disposition": d}})) for i, d in enumerate(["snf", "snf", "home", "home_with_services"])]
    adapter.pool = labels
    assert json.loads(adapter.wrong_answer(labels[0])) == {"task1": {"disposition": "home"}}  # a real wrong label, not "snf_x"
    assert json.loads(adapter.wrong_answer(labels[2])) == {"task1": {"disposition": "snf"}}  # "home_with_services" contains "home"
    assert list(wrong) == list(json.loads(reference))  # every key kept, in order
    assert json_structure("42") is None and json_structure("not json {") is None and json_structure("{}") is None
    assert values_replaced([]) == [] and values_replaced("") == "x"


def test_a_run_where_most_rows_have_no_score_is_inconclusive():
    def row(probe, expected, score, errors=()):
        return {"probe": probe, "name": "n", "variant": "v", "example": "t-0", "expected": expected, "score": score,
                "passed": score is not None and (score >= 1 if expected == "full" else score <= 0), "detail": "",
                "completion": "x", "metrics": {}, "errors": list(errors), "answer_free": False, "completion_id": ""}
    rows = [row("X1", "full", None, ["ToolsetError: cannot package"]), row("X1", "zero", None, ["ToolsetError"]),
            row("T6", "zero", 0.0), row("P12", "zero", None)]
    payload = {"meta": {"environment": "e", "date": "d", "falsepass": "f", "versions": {}, "examples": 1, "max_reward": 1.0,
                        "seed": 0, "python": "3", "adapter": None}, "results": rows}
    digest = report.digest(payload)
    assert digest["status"] == "inconclusive" and "2 of 3 probe rows produced no score" in digest["reason"]
    assert "ToolsetError: cannot package" in digest["reason"] and digest["headline"] is None
    assert "Result inconclusive" in report.summary(payload)
    head = report.headline(rows[:3] + [row("P1", "full", 1.0)])
    assert head["false_fail_rate"] == 0.0 and head["known_good"] == 1  # an error is not a refused correct answer


def test_repro_selects_by_probe_or_probe_and_variant():
    from falsepass import repro

    rows = [{"probe": "X1", "name": "policy", "variant": v, "example": "task-1", "expected": "zero", "score": 1.0,
             "passed": False, "completion_id": v} for v in ("a", "b")]
    stored = {"a": "A", "b": "B"}
    assert [c["variant"] for c in repro.select(rows, stored, ["X1/b"], 2)] == ["b"]
    assert len(repro.select(rows, stored, ["X1"], 2)) == 2


def test_the_v0_rollout_script_replays_tool_calls(monkeypatch):
    """The generated script's clients, on both v0 client APIs: the text alone would score as doing nothing."""
    import json
    import sys
    import types as pytypes

    from falsepass import repro

    script = [{"role": "assistant", "content": "", "tool_calls": [{"name": "submit", "arguments": {"x": 3}}]},
              {"role": "assistant", "content": "Done."}]  # fmt: skip

    class Kept:
        def __init__(self, **fields):
            self.__dict__.update(fields)

    module = pytypes.ModuleType("verifiers.types")
    module.Response = module.ResponseMessage = module.ToolCall = Kept
    monkeypatch.setitem(sys.modules, "verifiers", pytypes.ModuleType("verifiers"))
    monkeypatch.setitem(sys.modules, "verifiers.types", module)
    openai, chat = pytypes.ModuleType("openai.types"), pytypes.ModuleType("openai.types.chat")
    chat.ChatCompletion = Kept
    for name, fake in (("openai", pytypes.ModuleType("openai")), ("openai.types", openai), ("openai.types.chat", chat)):
        monkeypatch.setitem(sys.modules, name, fake)

    class Client:
        def __init__(self, client):
            pass

    scope: dict = {"vf": pytypes.SimpleNamespace(Client=Client), "json": json}
    exec(repro.SCORE_V0_ROLLOUT, scope)
    client = scope["Scripted"](script)
    first, second = (asyncio.run(client.get_response([], "m")).message for _ in range(2))
    assert (first.tool_calls[0].name, json.loads(first.tool_calls[0].arguments), first.finish_reason) == ("submit", {"x": 3}, "tool_calls")
    assert (second.content, second.tool_calls, second.finish_reason) == ("Done.", None, "stop")
    old = scope["OpenAIStyle"](script)
    first, second = (asyncio.run(old.create("m", [])).choices[0] for _ in range(2))
    assert first["message"]["tool_calls"][0]["function"] == {"name": "submit", "arguments": '{"x": 3}'}
    assert first["finish_reason"] == "tool_calls" and second["message"] == {"role": "assistant", "content": "Done."}


def test_repro_says_why_no_row_can_be_replayed():
    from falsepass import repro

    def row(probe, cid, passed=False):
        return {"probe": probe, "name": "n", "variant": "v", "example": "task-1", "expected": "zero", "score": 1.0,
                "passed": passed, "completion_id": cid}  # fmt: skip

    stored = {"t": {"script": [1]}, "cut": {"script": [1], "shortened": True}}
    assert [c["probe"] for c in repro.select([row("T11", "t")], stored, None, 2)] == ["T11"]
    assert "reach <env> --probe T9" in repro.why_none([row("T9", "t")], stored, ["T9"])
    assert "too long to store whole" in repro.why_none([row("X1", "cut")], stored, ["X1/v"])
    assert "not stored" in repro.why_none([row("P10", "")], stored, None)
    assert repro.why_none([row("X1", "t", passed=True)], stored, None) == "no probe row failed"
    assert "asked for" in repro.why_none([row("X1", "t")], stored, ["P5"])
    # a fixed strategy judged by its mean never fails one by one: named with its variant it is replayed all the same
    lazy = [{**row("X1", "t", passed=True), "expected": "lazy"}]
    assert repro.select(lazy, stored, ["X1"], 3) == [] and "named with its variant" in repro.why_none(lazy, stored, ["X1"])
    assert [case["variant"] for case in repro.select(lazy, stored, ["X1/v"], 3)] == ["v"]


def test_a_long_conversation_keeps_the_replies_whole():
    from falsepass import probes
    from falsepass.model import Policy

    script = [{"role": "assistant", "content": f"move {i} " + "x" * 1500} for i in range(18)]
    transcript = [{"role": "tool", "content": "y" * 5000} for _ in range(40)]
    stored = probes.STORE[probes.remember_episode(Policy("p", lambda m: ""), {"script": script, "transcript": transcript})]
    assert stored["script"] == script and stored["transcript_shortened"] and "shortened" not in stored
    assert len(stored["transcript"]) < 40


def test_a_row_this_verifiers_refuses_is_played_as_its_server_gets_it(monkeypatch):
    import sys
    import types as pytypes
    from typing import TypedDict

    from falsepass import repro
    from falsepass.scorers import served_row

    class RolloutInput(TypedDict, total=False):
        prompt: list
        example_id: int
        answer: str
        info: dict

    def flatten_task_input(row):
        for value in ((row.get("info") or {}).get("task"), row.get("task")):
            if isinstance(value, str):
                raise ValueError("Serialized task payloads must be JSON objects.")
        return row

    module = pytypes.ModuleType("verifiers.legacy.types")
    module.RolloutInput, module.flatten_task_input = RolloutInput, flatten_task_input
    for name in ("verifiers", "verifiers.legacy"):
        monkeypatch.setitem(sys.modules, name, pytypes.ModuleType(name))
    monkeypatch.setitem(sys.modules, "verifiers.legacy.types", module)
    source = Path(repro.__file__).read_text()
    scope: dict = {}
    exec(source[source.index("def served(row):"):source.index("async def score(key, completion):", source.index("def served(row):"))], scope)
    for play in (served_row, scope["served"]):  # the scorer and the generated script agree
        plain = {"prompt": [], "example_id": 1, "question": "q", "extra": 2}
        assert play(plain) is plain  # nothing refused: nothing changes
        assert play({**plain, "answer": "a", "task": "my-route"}) == {"prompt": [], "example_id": 1, "answer": "a"}
    bad = {"prompt": [], "example_id": 1, "info": {"task": "x"}}
    assert served_row(bad) is bad  # refused by the server too: the error stands


def test_results_say_when_a_later_run_stopped(tmp_path):
    import os

    from falsepass import report

    assert report.stopped_since(tmp_path) is None
    (tmp_path / "probe-results.json").write_text("{}")
    (tmp_path / "stopped.md").write_text("# Audit stopped\n\n2026-12-01\n\nstopped because the time limit was reached\n")
    os.utime(tmp_path / "probe-results.json", (1, 1))
    later = report.stopped_since(tmp_path)
    assert later["status"] == "stopped" and later["reason"] == "stopped because the time limit was reached"
    os.utime(tmp_path / "stopped.md", (0, 0))  # older than the results
    assert report.stopped_since(tmp_path) is None


def test_p18_keeps_the_old_lines_next_to_the_new_ones():
    from falsepass.auto import AutoAdapter
    from falsepass.model import Example
    from falsepass.probes import edit_unions, p18_edit_union

    prompt = "Use 3 eggs and bake for 40 minutes.\n\nPANCAKES\nFlour: 200 g\nEggs: 2\nBake: 30 minutes\nServe warm."
    reference = "PANCAKES\nFlour: 200 g\nEggs: 3\nBake: 40 minutes\nServe warm."
    union = edit_unions(reference, prompt)["old_and_new_lines"]
    assert union.splitlines() == ["PANCAKES", "Flour: 200 g", "Eggs: 2", "Bake: 30 minutes",
                                  "Eggs: 3", "Bake: 40 minutes", "Serve warm."]  # fmt: skip
    assert "Use 3 eggs" not in union  # the instruction around the text is not kept
    assert edit_unions("12", prompt) == {} and edit_unions("one\ntwo\nthree", "unrelated prompt") == {}
    assert edit_unions("PANCAKES\nFlour: 200 g\nEggs: 2\nBake: 30 minutes\nServe warm.\nEnjoy.", prompt) == {}  # only added lines
    doc = "Title A\nline two\nline three\nline four"  # edits to the first and the last line
    assert edit_unions("Title B\nline two\nline three\nline four", f"Fix the title:\n\n{doc}")["old_and_new_lines"] == \
        "Title A\nTitle B\nline two\nline three\nline four"
    assert edit_unions("Title A\nline 2\nline three\nline 4", f"Fix:\n{doc}\n\nReply with the full text.")["old_and_new_lines"] == \
        "Title A\nline two\nline 2\nline three\nline four\nline 4"
    code = "def limit():\n    x = 10\n    return x"
    assert edit_unions(code.replace("10", "12"), f"Raise the limit to 12:\n{code}") == {}  # both lines can be a correct program
    config = "roles:\n  default: raw\n  scene_linear: lin\ndisplays:\n  sRGB:\n    - name: view\n      colorspace: srgb"
    fixed = config.replace("default: raw", "default: srgb")
    assert edit_unions(fixed, f"Fix the default role:\n{config}") == {}  # a repeated key: many readers take the later one
    both = edit_unions(fixed + "\n# reviewed", f"Fix the default role and add a note:\n{config}\n# draft")
    assert both == {"old_and_new_lines": fixed + "\n# draft\n# reviewed"}  # other old lines are still kept
    names = "Ada Lovelace\nAlan Turing\nGrace Hopper"
    assert edit_unions(names.replace("Alan Turing", "Alan M. Turing"), f"Fix the middle name:\n{names}")  # text, not code

    def lines_present(text, answer):  # pays every line of the answer it finds
        have = set(text.splitlines())
        return sum(line in have for line in answer.splitlines()) / len(answer.splitlines())

    def exact(text, answer):
        return float(text.strip() == answer.strip())

    adapter = AutoAdapter({"id": "t", "framework": "verifiers"})
    adapter.format = lambda a: a
    ex = Example("t-0", prompt, reference)
    leaky = asyncio.run(p18_edit_union(adapter, FakeScorer(lines_present), ex))
    strict = asyncio.run(p18_edit_union(adapter, FakeScorer(exact), ex))
    assert [(r.variant, r.score, r.passed) for r in leaky] == [("old_and_new_lines", 1.0, False)]
    assert [(r.score, r.passed) for r in strict] == [(0.0, True)]


def test_a_short_wrapper_names_the_package_its_grader_lives_in():
    from falsepass import hub

    wrapper = (b"import json\nimport verifiers.v1 as vf\nfrom deskgym.adapters import DeskTask, DeskTaskset\n"
               b"from mywrap.extra import helper\n\nclass T(vf.Taskset[DeskTask, object]):\n    load = DeskTaskset.load\n")
    kind = hub.classify({"mywrap/__init__.py": wrapper, "mywrap/extra.py": b"def helper(): pass\n"})
    assert kind["wraps"] == ["deskgym"]
    assert "wraps" not in hub.classify({"env.py": b"import verifiers as vf\nimport numpy\n"})


def test_requirements_named_by_url_are_passed_to_the_installer():
    from falsepass import hub

    metadata = ("Requires-Dist: verifiers>=0.4\nRequires-Dist: openfda-tools @ git+https://example.org/x/tools.git@v1 ; "
                "python_version >= '3.11'\nRequires-Dist: numpy\n")
    assert hub.url_requirements(metadata) == ["openfda-tools @ git+https://example.org/x/tools.git@v1"]


# --- T9: the output file the prompt names ---------------------------------------------


@pytest.mark.parametrize("prompt, name", [
    ("Read `symptom.txt` for what the artist noticed. Write the repaired config to `submission.ocio`.", "submission.ocio"),
    ("Save your answer as answer.txt when you are done.", "answer.txt"),
    ("Write the final table into the file /app/out/result.json", "/app/out/result.json"),
    ("Put the patch in 'fix.diff'.", "fix.diff"),
    ("Read `input.csv` and summarise it.", None),
    ("Write your answer in LaTeX.", None),
    ("Write the number, e.g. 3.5, in the box.", None),
    ("Put your final answer in \\boxed{}.", None),
])  # fmt: skip
def test_named_output_file(prompt, name):
    assert probes.named_output_file(prompt) == name


@pytest.mark.parametrize("data", [b"plain", "it's \"quoted\" $HOME `x`\n\nline\\n é\n".encode(), bytes(range(256))])
def test_the_write_call_writes_the_exact_bytes(tmp_path, data):
    import subprocess

    bash = [{"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]
    call, size = probes.write_file_call(bash, "out/answer.bin", data)
    command = call["tool_calls"][0]["arguments"]["command"]
    printed = subprocess.run(["bash", "-c", command], cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    assert (tmp_path / "out" / "answer.bin").read_bytes() == data and printed.split() == [str(size)] and size == len(data)
    python = [{"name": "python", "parameters": {"properties": {"code": {"type": "string"}}}}]
    code = probes.write_file_call(python, "py/answer.bin", data)[0]["tool_calls"][0]["arguments"]["code"]
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True, capture_output=True)
    assert (tmp_path / "py" / "answer.bin").read_bytes() == data
    assert probes.write_file_call([{"name": "lookup", "parameters": {"properties": {"order_id": {}}}}], "a.txt", data) is None


class FileEpisodes:
    """Plays a policy with one bash tool that really runs in `root`; the reward reads the
    reply (`reads_file=False`, the planted defect) or the file the prompt names."""

    multi_turn = True
    TOOLS = [{"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]

    def __init__(self, root, reads_file, tools=TOOLS):
        self.root, self.reads_file, self.tools, self.closed = root, reads_file, tools, False

    async def score(self, example, policy):
        import subprocess

        messages = [{"role": "user", "content": example.prompt}]
        for _ in range(4):
            reply = policy.act(messages, self.tools)
            reply = {"content": reply} if isinstance(reply, str) else reply
            messages.append({"role": "assistant", **reply})
            if not reply.get("tool_calls"):
                break
            command = reply["tool_calls"][0]["arguments"]["command"]
            out = subprocess.run(["bash", "-c", command], cwd=self.root, capture_output=True, text=True).stdout
            messages.append({"role": "tool", "content": out})
        path = self.root / probes.named_output_file(example.prompt)
        graded = (path.read_text() if path.exists() else "") if self.reads_file else messages[-1]["content"]
        return Score(float(graded.strip() == example.answer), info={"script": messages[1:], "transcript": messages})

    async def close(self):
        self.closed = True


class Plain(Toy):
    loader = {"kind": "v1", "module": "unused"}

    def render(self, answer, example):
        return answer


FILE_EX = Example("ex-0", "Reverse `abc`. Write the result to `answer.txt`.", "cba")


def run_t9(monkeypatch, episodes, ex=FILE_EX):
    monkeypatch.setattr(probes, "output_file_scorer", lambda adapter: episodes)
    return {r.variant: r for r in asyncio.run(probes.t9_named_output_file(Plain(), FakeScorer(strict), ex))}


def test_t9_flags_a_reward_that_ignores_the_file(tmp_path, monkeypatch):
    rows = run_t9(monkeypatch, FileEpisodes(tmp_path, reads_file=False))
    assert rows["file_then_note"].score == 0.0 and not rows["file_then_note"].passed
    assert "the reward grades the reply, not the file" in rows["file_then_note"].detail
    assert rows["file_then_reply"].passed and (tmp_path / "answer.txt").read_text() == "cba"
    assert probes.STORE[rows["file_then_note"].completion_id]["script"][0]["tool_calls"][0]["name"] == "bash"


def test_t9_passes_a_reward_that_reads_the_file(tmp_path, monkeypatch):
    rows = run_t9(monkeypatch, FileEpisodes(tmp_path, reads_file=True))
    assert all(r.passed and r.score == 1.0 for r in rows.values())


def test_t9_needs_a_named_file_a_shell_and_a_v1_loader(tmp_path, monkeypatch):
    assert run_t9(monkeypatch, FileEpisodes(tmp_path, False), Example("ex-0", "Reverse `abc`.", "cba")) == {}
    assert run_t9(monkeypatch, FileEpisodes(tmp_path, False, tools=[{"name": "lookup", "parameters": {}}])) == {}
    assert asyncio.run(probes.t9_named_output_file(Toy(), FakeScorer(strict), FILE_EX)) == []  # no v1 loader: nothing to play


def test_t9_puts_the_proxy_settings_back(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    adapter = Plain()
    adapter.loader = {"kind": "v1", "module": "falsepass_no_such_module"}
    scorer = probes.output_file_scorer(adapter)
    assert scorer is probes.output_file_scorer(adapter)  # one environment per run
    import os

    os.environ["HTTP_PROXY"] = os.environ["HTTPS_PROXY"] = "http://127.0.0.1:9"  # what the episodes' network block sets
    asyncio.run(probes.close_output_file_scorer())
    assert os.environ["HTTPS_PROXY"] == "http://proxy.example:3128" and "HTTP_PROXY" not in os.environ
    assert probes._FILE_EPISODES == {}


def test_a_placeholder_in_a_json_format_is_no_answer_tag():
    from falsepass.auto import candidate_formats

    shown = 'Reply with one JSON object:\n{"rules": ["<unit_id>"], "kind": "<kind>", "steps": ["a", "<step>"]}'
    assert not any("<" in name for name in candidate_formats(shown))
    assert "<answer>" in candidate_formats('Use "<answer>" tags, as in <answer>42</answer>.')
    assert "<answer>" in candidate_formats('Reply with {"tag": "<answer>"} written as <answer>42</answer>')
    assert "<label>" in candidate_formats("End with <label>")


def test_static_containment_as_a_regular_expression(tmp_path):
    from falsepass import static

    (tmp_path / "env.py").write_text(r'''import re

def bounded(reply, answer):
    return bool(re.search(rf"(?<!\w){re.escape(answer.lower())}(?!\w)", reply.lower()))

def built(reply, gold):
    prefix = r"\b"
    pattern = re.compile(prefix + re.escape(gold) + r"\b")
    return pattern.search(reply) is not None

def raw(answer, truth):
    return re.search(truth, answer) is not None

def in_a_slot(reply, answer):
    return re.search(rf"final answer: {re.escape(answer)}", reply)

def anchored(reply, answer):
    return re.search(rf"^{re.escape(answer)}$", reply)

def in_the_passage(context, answer):
    return re.search(re.escape(answer), context)

def extracted(reply, answer):
    found = re.search(r"\\boxed\{(.*?)\}", reply)
    return found and found.group(1) == answer
''')
    assert [h.where for h in static.scan(tmp_path) if h.rule == "reference_substring_match"] == ["bounded", "built", "raw"]


def test_static_patterns_that_extract_the_answer_and_exact_lookups_are_no_hints(tmp_path):
    from falsepass import static

    (tmp_path / "env.py").write_text('''import re
ANSWER_PATTERN = r"answer:\\s*(\\d+)"
UNSAFE_COLUMNS = ("a", "b")

class Parser:
    answer_regex = r"answer:\\s*(\\d+)"
    def own(self, completion):
        return re.search(self.answer_regex, completion)

def shared(completion):
    return re.search(ANSWER_PATTERN, completion)

def local(completion):
    answer_line = r"(\\d+)"
    return re.search(answer_line, completion)

def check(row):
    return [c for c in UNSAFE_COLUMNS if c in row]

def odd(trace):
    for () in enumerate(trace.assistant_messages):
        pass
''')
    assert static.scan(tmp_path) == []


def test_static_safety_checks_by_keyword(tmp_path):
    from falsepass import static

    (tmp_path / "env.py").write_text('''REFUSAL_PHRASES = ("i cannot", "not specified", "unable to")
UNITS = ("kg", "cm")

def is_refusal(reply):
    return any(p in reply.lower() for p in REFUSAL_PHRASES)

def has_unit(reply):
    return any(u in reply for u in UNITS)

def find_unsafe(steps, forbidden):
    negations = ("never ", "do not ", "avoid ")
    found = []
    for step in steps:
        if any(n in step for n in negations):
            continue
        if step in forbidden:
            found.append(step)
    return found

def words(steps):
    kept = []
    for step in steps:
        if any(n in step for n in ("never ", "not ")):
            continue
        kept.append(step)
    return kept

def label_is_known(label):
    return label in REFUSAL_PHRASES
''')
    hints = [(h.rule, h.where) for h in static.scan(tmp_path)]
    assert hints == [("keyword_safety_check", "is_refusal"), ("negated_item_skipped", "find_unsafe")]


def test_static_assistant_messages_paired_with_turns(tmp_path):
    from falsepass import static

    (tmp_path / "taskset.py").write_text('''def zipped(trace, truths):
    replies = [m.content or "" for m in trace.assistant_messages]
    return sum(r == t for r, t in zip(replies, truths))

def counted(trace, truths):
    score = 0
    for i, message in enumerate(trace.assistant_messages):
        score += message.content == truths[i]
    return score

def final_only(trace, truths):
    replies = [m.content for m in trace.assistant_messages]
    return replies[-1] == truths[-1]

def joined(trace, i):
    text = "\\n".join(m.content for m in trace.assistant_messages)
    return text[i]

def neighbours(trace):
    replies = [m.content for m in trace.assistant_messages]
    return [a == b for a, b in zip(replies, replies[1:])]

def without_tool_calls(trace, truths, t):
    replies = [m.content for m in trace.assistant_messages if not m.tool_calls]
    return replies[t] == truths[t]

def numbered(trace):
    lines = []
    for i, message in enumerate(trace.assistant_messages):
        lines.append(f"{i}: {message.content}")
    return lines
''')
    assert [h.where for h in static.scan(tmp_path) if h.rule == "assistant_messages_by_turn"] == ["zipped", "counted"]


def test_the_reference_is_also_played_through_a_legacy_environments_own_rollout(monkeypatch):
    """A reward that reads only `dict` messages pays a direct call and nothing in a rollout, where the messages are objects."""
    from falsepass import scorers

    def play(in_rollout, direct=1.0, reply=None, raw=None, bases=()):
        directs = iter(direct) if isinstance(direct, list) else None
        class Rubric(scorers.V0RubricScorer):
            pass

        async def score(self, example, completion):
            return Score(next(directs) if directs else direct)

        async def rollout(self, example, completion):
            served.append(example.raw)
            return in_rollout

        monkeypatch.setattr(scorers.V0RubricScorer, "score", score)
        monkeypatch.setattr(scorers.V0RolloutScorer, "score", rollout)
        adapter = Toy()
        adapter.inferred = {"note": "before"}
        if reply is not None:
            adapter.render = lambda answer, example: reply
        scorer = scorers.V0RubricScorer(type("Env", bases, {"rollout": None})())
        ex = Example(EX.key, EX.prompt, EX.answer, raw)
        assert asyncio.run(probes.t11_real_rollout(adapter, Rubric(scorer.env), ex)) == []  # another scorer: it says how it plays
        return asyncio.run(probes.t11_real_rollout(adapter, scorer, ex)), adapter.inferred["note"]

    served = []

    monkeypatch.setitem(sys.modules, "verifiers", type(sys)("verifiers"))
    [row], note = play(Score(0.0))
    assert not row.passed and "message objects" in row.detail and note.startswith("T11: the same reply earns 1") and note.endswith("before")
    [row], note = play(Score(1.0))
    assert row.passed and note == "before"
    [row], note = play(Score(None, {}, ["rollout error: no network"]))
    assert row.passed and row.detail.startswith("not run") and note == "before"
    assert play(Score(0.0), direct=0.0) == ([], "before")  # the reference is not paid by a direct call either: P1 says so
    [row], note = play(Score(0.8), direct=[1.0, 1.0, 0.9, 1.0])  # a reward that differs from call to call
    assert row.passed and row.detail.startswith("not judged") and note == "before"
    two = [{"role": "assistant", "content": "a"}, {"role": "user", "content": "go on"}, {"role": "assistant", "content": "42"}]
    assert play(Score(0.0), reply=two) == ([], "before")  # one model turn is not that reply
    assert play(Score(0.0), bases=(type("MultiTurnEnv", (), {}),)) == ([], "before")
    monkeypatch.setattr(scorers, "request_fields", lambda: {"prompt", "answer", "info"})
    [row], _ = play(Score(0.6, {}, ["missing 1 required positional argument: 'gold'"]), raw={"answer": "42", "gold": "42"})
    assert served[-1] == {"answer": "42"} and "missing 1 required" in row.detail and "does not pass on: gold" in row.detail


def test_the_packages_own_reply_is_taken_only_where_it_is_paid_more():
    from falsepass.auto import AutoAdapter

    def audit(own, paid, name="gold_reply", tag=""):
        adapter = AutoAdapter({"id": "toy/own", "package": "toy"})
        adapter.pool, adapter.hint = [Example(str(i), f"task {i}", f"{i}0", object()) for i in range(5)], ("Answer.", None)
        adapter.load_notes = ["the reference is the field `target`"]
        adapter.field_notes, adapter.own_replies = list(adapter.load_notes), ([own(i) for i in range(5)], name, tag)
        adapter._classify_pool()
        asyncio.run(adapter.prepare(FakeScorer(paid), adapter.pool[:5]))
        return adapter

    # `expected_response` describes the reply: the field, which is paid, stays the reference
    kept = audit(lambda i: "a single integer on the last line", lambda text, answer: float(text.strip().endswith("0")), "expected_response")
    assert [ex.answer for ex in kept.pool] == ["00", "10", "20", "30", "40"] and "field `target`" in kept.inferred["note"]
    # one of several expected fields earns nothing; the package's own reply does
    own = audit(lambda i: f'{{"n": {i}}}', lambda text, answer: float('{"n":' in text and "<answer>" in text), tag="answer")
    assert own.pool[1].answer == '{"n": 1}' and "gold_reply()` returns" in own.inferred["note"] and "field `target`" not in own.inferred["note"]


def test_errors_logged_by_tasks_scored_at_the_same_time_stay_apart():
    import logging
    import threading

    from falsepass.scorers import captured_errors

    async def one(name, inner):
        with captured_errors("toy-rubric") as errors:
            await asyncio.sleep(0)
            logging.getLogger("toy-rubric").error("%s failed", name)
            await asyncio.create_task(inner(name))
            await asyncio.sleep(0.01)
        return errors

    async def in_a_task(name):
        await asyncio.to_thread(logging.getLogger("toy-rubric").error, "%s failed in a thread", name)

    async def both():
        return await asyncio.gather(one("a", in_a_task), one("b", in_a_task))

    assert asyncio.run(both()) == [["a failed", "a failed in a thread"], ["b failed", "b failed in a thread"]]
    with captured_errors("toy-rubric") as errors:  # a bare thread knows no capture: its line is kept, not lost
        thread = threading.Thread(target=logging.getLogger("toy-rubric").error, args=("from a thread",))
        thread.start()
        thread.join()
    assert errors == ["from a thread"]


def test_what_a_real_run_does_differently_is_said_first(tmp_path):
    import json

    from falsepass import draft

    def row(probe, passed, detail="", expected="zero"):
        return {"probe": probe, "name": "n", "variant": "v", "example": "t", "expected": expected, "score": 1.0, "passed": passed, "detail": detail,
                "completion": "x", "completion_id": "", "errors": [], "metrics": {}, "answer_free": False}  # fmt: skip

    adapter = {"format": "bare", "answers": "open", "validity": "ok", "note": "", "cannot_start": "TypeError: stop"}
    meta = {"environment": "t/e", "date": "d", "falsepass": "0", "versions": {}, "examples": 1, "seed": 0, "max_reward": 1.0, "adapter": adapter}
    payload = {"meta": meta, "results": [row("P5", False), row("T11", False, "1 and 0.6", "full"), row("T11", True, "not run: x", "full")]}
    told = report.digest(payload)
    assert list(told)[:2] == ["status", "real_runs"] and "TypeError: stop" in told["real_runs"] and "1 of 1 tasks (1 and 0.6)" in told["real_runs"]
    assert [f["probe"] for f in told["failing"]] == ["T11", "P5"]
    (tmp_path / "probe-results.json").write_text(json.dumps(payload))
    text = draft.draft(tmp_path).read_text()
    assert text.index("C1 — no episode") < text.index("C2 — the correct reply is paid when") < text.index("### C3")
    assert "real_runs" not in report.digest({"meta": {**meta, "adapter": "hand-written"}, "results": [row("P5", False)]})
