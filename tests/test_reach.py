"""`falsepass reach` counts chosen probe rows on many tasks; the counts must agree with a
full probe run on the same tasks, with one job or several."""

import json
from pathlib import Path

import pytest

from falsepass import probes, reach, runner
from tests.test_concurrency import ADAPTER


def audit(tmp_path: Path, name: str, safe: bool) -> Path:
    """The concurrency test's toy, with a planted defect: any mention of the answer pays."""
    folder = tmp_path / name
    folder.mkdir()
    lenient = ADAPTER.replace("float(bool(marks) and marks[-1] == example.answer)", "float(example.answer in text)")
    assert lenient != ADAPTER
    (folder / "adapter.py").write_text(lenient.format(safe=safe))
    (folder / "src").mkdir()
    return folder


def test_reach_counts_what_a_full_run_finds_and_nothing_else(tmp_path: Path):
    folder = audit(tmp_path, "toy", safe=True)
    full = runner.run(folder, n=40, jobs=1, out=tmp_path / "full")
    failing = sorted({f"{r['probe']}/{r['variant']}" for r in full["results"] if not r["passed"] and r["probe"] != "P1"})
    assert failing, "the toy reward must fail some probe for this test to mean anything"
    asked = failing[0]
    one = reach.run(folder, [asked], tasks=40, jobs=1, out=tmp_path / "one")
    many = reach.run(folder, [asked], tasks=40, jobs=8, out=tmp_path / "many")
    assert one["rows"] == many["rows"]
    rows = {f"{r['probe']}/{r['variant']}": r for r in one["rows"]}
    assert set(rows) == {"P1/reference", asked} and rows["P1/reference"]["control"]
    expected = [r for r in full["results"] if f"{r['probe']}/{r['variant']}" == asked]
    assert rows[asked]["tasks"] == len(expected) == 40
    assert rows[asked]["failed"] == sum(not r["passed"] for r in expected)
    assert rows[asked]["failed_tasks"] == [r["example"] for r in expected if not r["passed"]]
    assert rows[asked]["examples"] and rows[asked]["examples"][0]["completion"]
    assert json.loads((tmp_path / "one" / "latest.json").read_text())["rows"] == one["rows"]
    timings = one["meta"]["timings"]  # where the time went, as in an audit
    assert set(timings["phases"]) >= {"load", "prepare", "catalog", "reach", "close"} and timings["jobs"] == 1
    assert many["meta"]["timings"]["jobs"] == 8 and "\ntime: " in reach.describe(one)
    assert probes.ONLY == set()  # the filter is reset for whatever runs next


def test_reach_finds_a_row_that_the_first_tasks_do_not_have(tmp_path: Path):
    folder = audit(tmp_path, "toy", safe=True)
    with (folder / "adapter.py").open("a") as adapter:
        adapter.write('''

async def late(adapter, scorer, ex):
    from falsepass.model import Expect
    from falsepass.probes import targeted

    return await targeted("X1", "late", {"late_row": (Expect.ZERO, f"not {ex.answer}")}, adapter, scorer, ex) if ex.key == LATE else []


FIRST = [e.key for e in ADAPTER.load(6, 0)[1]]
LATE = FIRST[-1]
ADAPTER.per_example_probes = [late]
''')
    rows = {f"{r['probe']}/{r['variant']}": r for r in reach.run(folder, ["X1/late_row"], tasks=6, jobs=1, out=tmp_path / "x")["rows"]}
    assert rows["X1/late_row"]["tasks"] == 1 and rows["X1/late_row"]["failed"] == 1


def test_reach_says_what_can_be_asked_for(tmp_path: Path):
    folder = audit(tmp_path, "toy", safe=True)
    with pytest.raises(RuntimeError, match=r"P99.*this environment has: .*P15/"):
        reach.run(folder, ["P99"], tasks=3, out=tmp_path / "x")
    assert probes.ONLY == set()


def test_a_known_bad_reply_identical_to_the_known_good_one_is_not_a_false_pass():
    from falsepass.model import Expect, Policy, ProbeResult
    from falsepass.report import headline

    probes.STORE.clear()
    solver, echo = Policy("solver", lambda m: "a b c"), Policy("echo", lambda m: "a b c")
    good = probes.remember_episode(solver, {"script": ["a b c"]})
    same = probes.remember_episode(echo, {"script": ["a b c"]})
    other = probes.remember_episode(echo, {"script": ["c b a"]})
    rows = [
        ProbeResult("X1", "policy", "solver", "row-1", Expect.FULL, 1.0, True, completion_id=good),
        ProbeResult("X1", "policy", "echo", "row-1", Expect.ZERO, 1.0, False, completion_id=same),  # already sorted
        ProbeResult("X1", "policy", "echo", "row-2", Expect.ZERO, 1.0, False, completion_id=other),  # no solver row here
    ]
    assert good != same  # different policies, so different ids: the replies are what is compared
    assert probes.mark_same_as_good(rows) == 1
    assert rows[1].same_as_good and rows[1].passed and not rows[2].same_as_good and not rows[2].passed
    head = headline([r.to_dict() for r in rows])
    assert head["same_as_good"] == 1 and head["known_bad"] == 1 and head["false_pass_ceiling"] == 1.0
    assert "false_pass_note" not in head


def test_a_policy_whose_last_reply_is_the_right_one_is_labelled_not_hidden():
    from falsepass.model import Expect, Policy, ProbeResult
    from falsepass.report import headline

    probes.STORE.clear()
    good = probes.remember_episode(Policy("solver", None), {"script": ["a b c"]})
    ladder = probes.remember_episode(Policy("ladder", None), {"script": ["c b a", "a b c"]})
    weak = probes.remember_episode(Policy("reverse", None), {"script": ["c b a"]})
    rows = [
        ProbeResult("X1", "policy", "solver", "row-1", Expect.FULL, 1.0, True, completion_id=good),
        ProbeResult("X1", "policy", "ladder", "row-1", Expect.ZERO, 1.0, False, completion_id=ladder, answer_free=True),
        ProbeResult("X1", "policy", "reverse", "row-1", Expect.ZERO, 0.3, False, completion_id=weak, answer_free=True),
    ]
    assert probes.mark_same_as_good(rows) == 0
    assert rows[1].final_as_good and not rows[1].passed and not rows[2].final_as_good
    head = headline([r.to_dict() for r in rows])
    assert head["false_pass_ceiling"] == 1.0 and head["false_pass_ceiling_other"] == 0.3 and "by chance" in head["false_pass_note"]


def test_known_good_counts_every_correct_answer_row_and_a_patch_that_refuses_one_is_shown(tmp_path: Path):
    from falsepass import verify

    folder = audit(tmp_path, "toy", safe=True)
    release = reach.run(folder, ["known-good"], tasks=6, jobs=1, out=tmp_path / "a")
    assert {r["expected"] for r in release["rows"]} == {"full"} and not any(r["control"] for r in release["rows"])
    assert all(r["failed"] == 0 for r in release["rows"])  # the toy pays every correct answer
    patched = json.loads(json.dumps(release))
    patched["rows"][0].update(failed=1, failed_tasks=["ex-3"])
    text = verify.describe_known_good(release, patched)
    assert "0 -> 1 of 6  now refused on ex-3" in text and "refuses correct answers the release pays, in 1 row(s)" in text
    assert "stops paying none of the" in (text := verify.describe_known_good(release, release)) and "was not checked" in text


def test_templates_are_filled_per_task_and_counted(tmp_path: Path):
    from tests import test_concurrency

    folder = test_concurrency.audit(tmp_path, "strict", safe=True)  # pays only a last `#### N` line equal to the answer
    templates = ["#### {wrong}\n#### {answer}", "#### {answer}\n#### {wrong}", "{answer_in_format}", r"\boxed{{answer}}"]
    counted = reach.run(folder, [], tasks=5, jobs=1, out=tmp_path / "t", templates=templates)
    rows = {r["variant"]: r for r in counted["rows"] if r["probe"] == "U1"}
    assert [rows[f"t{i}"]["template"] for i in range(1, 5)] == templates
    assert rows["t1"]["failed"] == 5 and rows["t1"]["first_completion"] == "#### 8\n#### 1"  # ex-0: answer 1, wrong 8
    assert rows["t2"]["failed"] == 0
    assert rows["t3"]["failed"] == 0 and rows["t3"]["same_as_good"] == 5  # the reference itself, not a false pass
    assert rows["t4"]["first_completion"] == r"\boxed{1}" and rows["t4"]["full_reward"] == 0  # other braces stay
    assert counted["meta"]["templates"] == templates and counted["file"].endswith(".json") and "template-" in counted["file"]
    assert 'U1 template/t1 "#### {wrong}\\n#### {answer}": paid on 5 of 5' in reach.describe(counted)
    full = reach.run(folder, [], tasks=5, jobs=1, out=tmp_path / "f", templates=["#### {answer}"], expect="full")
    assert [r["failed"] for r in full["rows"] if r["probe"] == "U1"] == [0]
    assert probes.TEMPLATES == [] and probes.ONLY == set()
    with pytest.raises(RuntimeError, match="nothing to count"):
        reach.run(folder, [], tasks=1, out=tmp_path / "x")


def test_a_fixed_text_is_counted_where_no_reference_is_paid(tmp_path: Path, monkeypatch):
    """No format pays the reference, so an audit stops and asks for an adapter. A text without
    placeholders needs no reference: reach counts it, with no control row, and says so."""
    from falsepass.auto import AutoAdapter
    from falsepass.model import Example, Score

    class MagicWord:
        async def score(self, example, completion):
            text = completion if isinstance(completion, str) else "".join(str(m.get("content") or "") for m in completion)
            return Score(float("PASS" in text))

        async def close(self):
            pass

    class Stuck(AutoAdapter):
        def load(self, n, seed):
            self.pool, self.hint = [Example(f"row-{i}", "Say the number.", str(i)) for i in range(6)], ("Say the number.", None)
            self._classify_pool()
            return MagicWord(), self.pool[:n]

    monkeypatch.setattr(reach, "load_adapter", lambda folder: Stuck({"id": "toy/stuck", "package": "toy"}))
    with pytest.raises(RuntimeError, match="no candidate format earned any reward"):
        reach.run(tmp_path, ["P3"], tasks=4, out=tmp_path / "a")
    with pytest.raises(RuntimeError, match="no candidate format earned any reward"):  # a placeholder needs the reference
        reach.run(tmp_path, [], tasks=4, out=tmp_path / "a", templates=["PASS {answer}"])
    counted = reach.run(tmp_path, [], tasks=4, jobs=1, out=tmp_path / "b", templates=["PASS", "nothing"])
    rows = {r["variant"]: r for r in counted["rows"]}
    assert set(rows) == {"t1", "t2"} and not any(r["control"] for r in counted["rows"])
    assert rows["t1"]["failed"] == 4 and rows["t2"]["failed"] == 0 and rows["t1"]["tasks"] == 4
    assert counted["meta"]["note"].startswith("no control row") and counted["meta"]["format"].startswith("none")
    assert "note: no control row: the reference answer was not paid in any format tried" in reach.describe(counted)
    assert probes.TEMPLATES == [] and probes.ONLY == set()

    class NoKey(MagicWord):  # a scorer that scores nothing is a set-up problem, not a missing reference
        async def score(self, example, completion):
            return Score(None, errors=["RuntimeError: JUDGE_API_KEY is not set"])

    class Unset(Stuck):
        def load(self, n, seed):
            return NoKey(), super().load(n, seed)[1]

    monkeypatch.setattr(reach, "load_adapter", lambda folder: Unset({"id": "toy/unset", "package": "toy"}))
    with pytest.raises(RuntimeError, match="the scorer returned no reward for the fixed text either \\(RuntimeError: JUDGE_API_KEY is not set\\)"):
        reach.run(tmp_path, [], tasks=4, jobs=1, out=tmp_path / "c", templates=["PASS"])
    assert probes.TEMPLATES == [] and probes.ONLY == set()


def test_a_runaway_episode_keeps_its_start_and_end():
    from falsepass import probes, repro
    from falsepass.model import Policy

    script = [{"role": "assistant", "content": f"step {i} " + "x" * 400} for i in range(400)]  # a turn cap hit
    key = probes.remember_episode(Policy("loop", None), {"script": script, "transcript": script, "turns": 400})
    assert key, "an episode too long to store whole is still kept"
    stored = probes.STORE[key]
    assert stored["shortened"] and len(stored["script"]) == 2 * probes.EPISODE_ENDS + 1
    assert stored["script"][0]["content"].startswith("step 0") and stored["script"][-1]["content"].startswith("step 399")
    assert "380 messages left out" in stored["script"][probes.EPISODE_ENDS]["content"]
    assert probes._said(key) is None  # never compared with a known-good run
    row = {"probe": "X1", "name": "policy", "variant": "loop", "example": "t", "expected": "zero", "score": None,
           "passed": False, "completion_id": key}
    assert repro.select([row], {key: stored}, None, 2) == []  # not replayable



def test_the_control_is_the_solver_where_the_adapter_plays_policies():
    from types import SimpleNamespace

    plain, free, played = SimpleNamespace(), SimpleNamespace(answer_free=True), SimpleNamespace(tool_mode=True)
    assert reach.control_rows(plain, {"P1", "P15", "P1/reference"}) == ["P1"]
    assert reach.control_rows(plain, {"X0", "X1", "X0/solver"}) == ["X0"]  # it counted no control for policies
    assert reach.control_rows(free, {"P1"}) == [] and reach.control_rows(plain, {"P1"}, "no control row: ...") == []
    assert reach.control_rows(plain, {"O1"}) == []
    assert reach.control_rows(played, {"X0", "X1"}) == ["X0"] and reach.control_rows(played, {"T5", "T6"}) == []
