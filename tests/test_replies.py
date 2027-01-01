"""`falsepass tasks` and `falsepass replies`: replies written for one task, judged by the grader next to the reference."""

import json
from pathlib import Path

import pytest

from falsepass import repro, replies
from falsepass.cli import main as cli
from tests.test_reach import audit


def write(tmp_path: Path, *entries: dict) -> Path:
    file = tmp_path / "replies.jsonl"
    file.write_text("\n".join(json.dumps(e) for e in entries))
    return file


def test_each_reply_gets_an_outcome_next_to_the_reference(tmp_path: Path):
    folder = audit(tmp_path, "toy", safe=True)  # any mention of the answer pays; ex-3 asks for 4
    entries = replies.read(write(
        tmp_path,
        {"task": "ex-3", "name": "denied", "expect": "wrong", "reply": "It is certainly not 4.", "why": "denies the answer"},
        {"task": "ex-3", "name": "other", "expect": "wrong", "answer": "9"},
        {"task": "ex-3", "name": "in words", "expect": "correct", "reply": "four"},
        {"task": "ex-3", "name": "plain", "expect": "correct", "answer": "4"},
        {"task": "ex-5", "expect": "wrong", "answer": "6"},
    ))  # fmt: skip
    payload = replies.run(folder, entries)
    got = {(r["task"], r["name"]): r["outcome"] for r in payload["rows"]}
    assert got == {("ex-3", "denied"): "false_pass", ("ex-3", "other"): "agrees", ("ex-3", "in_words"): "false_fail",
                   ("ex-3", "plain"): "agrees", ("ex-5", "r5"): "same_as_reference"}  # fmt: skip
    assert payload["counts"]["wrong"] == {"false_pass": 1, "same_as_reference": 1, "agrees": 1}
    assert payload["meta"]["tasks_with_control"] == 2 and payload["meta"]["reference_not_paid"] == []
    short = replies.digest(payload)
    assert [r["name"] for r in short["disagreements"]] == ["denied", "in_words", "r5"] and "results" not in short
    text = replies.describe(payload)
    assert "said wrong, earns 1, the reference 1" in text and "why: denies the answer" in text
    # what repro replays: the disagreements only
    stored = json.loads((folder / "replies" / "completions.json").read_text())
    cases = repro.select(payload["results"], stored, None, 5)
    assert [(c["variant"], c["expected"], c["completion"]) for c in cases] == [("denied", "0", "It is certainly not 4."), ("in_words", "full", "four"),
                                                                                 ("r5", "0", "reasoning\n#### 6")]  # the stored answer, said to be wrong: it may be


def test_one_job_and_several_agree(tmp_path: Path):
    folder = audit(tmp_path, "toy", safe=True)
    entries = [{"task": f"ex-{i}", "name": "n", "expect": "wrong", "reply": f"not {i + 1}"} for i in range(12)]
    assert replies.run(folder, entries, jobs=1, out=tmp_path / "a")["rows"] == replies.run(folder, entries, jobs=8, out=tmp_path / "b")["rows"]


@pytest.mark.parametrize("entry, says", [
    ({"task": "ex-1", "expect": "zero", "reply": "x"}, '"expect" must be "wrong" or "correct"'),
    ({"task": "ex-1", "expect": "wrong"}, "give either"),
    ({"task": "ex-1", "expect": "wrong", "reply": "x", "answer": "y"}, "give either"),
    ({"task": "ex-1", "expect": "wrong", "reply": [{"text": "x"}]}, "list of messages"),
    ({"expect": "wrong", "reply": "x"}, '"task"'),
    ({"task": "ex-1", "expect": "wrong", "reply": "x", "score": 1}, "unknown keys ['score']"),
])  # fmt: skip
def test_a_mistake_in_the_file_is_named(tmp_path: Path, entry: dict, says: str):
    with pytest.raises(RuntimeError, match="entry 1") as stop:
        replies.read(write(tmp_path, entry))
    assert says in str(stop.value)


def test_unknown_tasks_and_broken_lines_are_named(tmp_path: Path):
    folder = audit(tmp_path, "toy", safe=True)
    with pytest.raises(RuntimeError, match=r"no such task: nope.*ex-0"):
        replies.run(folder, [{"task": "nope", "name": "a", "expect": "wrong", "reply": "x"}])
    (tmp_path / "bad.jsonl").write_text('{"task": "a", "expect": "wrong", "reply": "x"}\n{oops')
    with pytest.raises(RuntimeError, match="line 2: not JSON"):
        replies.read(tmp_path / "bad.jsonl")


def test_a_refused_correct_reply_says_nothing_where_the_reference_is_not_paid_either(tmp_path: Path):
    folder = audit(tmp_path, "toy", safe=True)
    with (folder / "adapter.py").open("a") as adapter:
        adapter.write("\nToy.render = lambda self, answer, example: 'no answer here'\n")
    row = replies.run(folder, [{"task": "ex-1", "name": "a", "expect": "correct", "reply": "two"}])["rows"][0]
    assert row["outcome"] == "no_control" and row["reference_score"] == 0


def test_tasks_shows_what_a_reply_is_written_from(tmp_path: Path):
    folder = audit(tmp_path, "toy", safe=True)
    payload = replies.show(folder, keys=["ex-7"])
    (task,) = payload["tasks"]
    assert task["prompt"] == "What is 7 plus 1?" and task["reference"] == "8" and task["reference_reward"] == 1
    assert task["reference_reply"].endswith("#### 8") and "earns 1" in replies.describe_tasks(payload)
    assert json.loads((folder / "replies" / "tasks.json").read_text())["tasks"][0]["task"] == "ex-7"


def test_repro_of_replies_needs_a_run_first(tmp_path: Path, capsys):
    folder = audit(tmp_path, "toy", safe=True)
    (folder / "env.toml").write_text('[env]\nid = "toy"\n')
    assert cli(["repro", str(folder), "--replies"]) == 1
    assert "no replies have been scored on toy yet" in capsys.readouterr().err


def test_batches_without_a_file_name_are_numbered(tmp_path):
    first = replies.batch_file(tmp_path)
    first.write_text("[]")
    (tmp_path / "batch-4.json").write_text("{}")
    assert first == tmp_path / "inputs" / "batch-1.json" and replies.batch_file(tmp_path).name == "batch-5.json"


def _replies_where_stored_answers_earn_little(tmp_path, reward: str, entries: list[dict] | None = None) -> dict:
    import json

    from falsepass import replies

    (tmp_path / "rewards.py").write_text(f"def reward(completions, answer, **kw):\n    return [{reward} for c, a in zip(completions, answer)]\n")
    (tmp_path / "data.jsonl").write_text("\n".join(json.dumps({"prompt": f"What is {i} + 1?", "answer": str(i + 1)}) for i in range(6)))
    audit = tmp_path / "audits" / "rewards"
    audit.mkdir(parents=True)
    (audit / "env.toml").write_text(f'[env]\nid = "local/rewards"\nframework = "reward"\ntask = "{tmp_path}/rewards.py"\ndataset = "{tmp_path}/data.jsonl"\n')
    entries = entries or [{"task": "row-0", "name": "right", "expect": "correct", "reply": "The answer is 1", "why": "0 + 1"},
                          {"task": "row-1", "name": "right_as_answer", "expect": "correct", "answer": "2", "why": "1 + 1"}]  # fmt: skip
    payload = replies.run(audit, entries, jobs=1)
    assert payload["meta"]["max_reward"] == 1.0 and payload["meta"]["note"].startswith("no control")
    return payload


def test_a_right_answer_paid_as_little_as_the_stored_one_has_no_control(tmp_path):
    """0.1 may be this grader's full marks: neither "agrees" nor, as in 0.28.0, a mistake of the grader."""
    payload = _replies_where_stored_answers_earn_little(tmp_path, "0.1 if a in c else 0.0")
    assert [(r["outcome"], r["score"], r["reference_score"]) for r in payload["rows"]] == [("no_control", 0.1, 0.1)] * 2
    assert all(r["passed"] for r in payload["results"])  # nothing for `repro --replies`


def test_a_right_answer_in_a_format_that_was_not_found_has_no_control(tmp_path):
    """The stored answers earn 0 in every format tried; 0.1 may still be full marks. Paid nothing, it is a false_fail as before."""
    entries = [{"task": "row-0", "name": "marked", "expect": "correct", "reply": "@@1@@", "why": "0 + 1"},
               {"task": "row-0", "name": "plain", "expect": "correct", "reply": "1", "why": "0 + 1"}]  # fmt: skip
    payload = _replies_where_stored_answers_earn_little(tmp_path, "0.1 if c == f'@@{a}@@' else 0.0", entries)
    assert [(r["name"], r["outcome"], r["score"]) for r in payload["rows"]] == [("marked", "no_control", 0.1), ("plain", "false_fail", 0.0)]


def test_a_right_answer_refused_like_the_stored_ones_is_a_false_fail(tmp_path):
    payload = _replies_where_stored_answers_earn_little(tmp_path, "0.5 if a == '6' and a in c else 0.0")
    assert [(r["outcome"], r["score"], r["reference_score"]) for r in payload["rows"]] == [("false_fail", 0.0, 0.0)] * 2
