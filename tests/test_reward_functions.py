"""Plain reward functions (TRL GRPOTrainer style): init, the trainer's calling convention, datasets."""

import asyncio
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from falsepass import cli, reward_support, static

TOY = Path(__file__).resolve().parent.parent / "examples" / "reward-toy"


def test_a_reward_file_is_recognised_and_written_as_reward(tmp_path: Path, monkeypatch):
    assert reward_support.uses_reward_functions(TOY / "rewards.py")
    assert not reward_support.uses_reward_functions(TOY / "README.md")
    assert reward_support.declared_functions(TOY / "rewards.py") == ["correctness_reward", "format_reward"]
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(TOY / "rewards.py")]) == 1  # no dataset: a one-line message, not a traceback
    assert cli.main(["init", str(TOY / "rewards.py"), "--dataset", str(TOY / "data.jsonl"), "--func", "correctness_reward",
                     "--func", "format_reward", "--weight", "2", "--weight", "0.5"]) == 0  # fmt: skip
    env = tomllib.loads((tmp_path / "audits/rewards/env.toml").read_text())["env"]
    assert env["framework"] == "reward" and env["task"] == str(TOY / "rewards.py") and env["dataset"] == str(TOY / "data.jsonl")
    assert env["functions"] == ["correctness_reward", "format_reward"] and env["weights"] == [2.0, 0.5]
    assert cli.install_args(env) == []  # the file imports only the standard library
    assert cli.main(["init", str(TOY / "rewards.py"), "--dataset", "x.jsonl", "--func", "nope", "--name", "other"]) == 1
    patched = tmp_path / "patched.py"
    assert cli.source_command(tmp_path / "audits/rewards", [], "falsepass.runner", patched)[:3] == ["env", f"FALSEPASS_AUDIT_SOURCE={patched}", f"FALSEPASS_SOURCE={patched}"]


def test_imports_become_requirements_and_hub_datasets_add_datasets(tmp_path: Path, monkeypatch):
    source = tmp_path / "r.py"
    source.write_text("import re, json\nimport numpy as np\nfrom math_verify import parse\nfrom sklearn import metrics\n"
                      "import helper\n\ndef r(completions, **kw):\n    return [0.0]\n")  # fmt: skip
    (tmp_path / "helper.py").write_text("")
    assert reward_support.third_party_imports(source) == ["numpy", "math-verify", "scikit-learn"]
    info = reward_support.describe(str(source), "hf:openai/gsm8k", split="test", config="main")
    assert info["extra"] == ["numpy", "math-verify", "scikit-learn", "datasets"]
    assert info["dataset"] == "hf:openai/gsm8k" and info["split"] == "test" and info["dataset_config"] == "main"
    from falsepass import hub

    monkeypatch.setattr(hub, "pypi_version", lambda name: "1.0" if name == "trl" else (_ for _ in ()).throw(RuntimeError(name)))
    module = reward_support.describe("trl.rewards", "data.jsonl")
    assert module["task"] == "trl.rewards" and module["id"] == "local/trl-rewards" and module["extra"] == ["trl"]
    assert reward_support.describe("my_private.rewards", "data.jsonl")["extra"] == []


def test_final_answers_are_read_from_worked_solutions():
    assert reward_support.final_answer("42") == ("42", "")
    worked = "We add the parts.\nSo the total is $\\boxed{\\frac{1}{2}}$ and we are done."
    assert reward_support.final_answer(worked) == ("\\frac{1}{2}", "last \\boxed{} of the worked solution")
    gsm = "Natalia sold 48/2 = 24 clips in May.\nAltogether she sold 48+24 = 72 clips.\n#### 72"
    assert reward_support.final_answer(gsm) == ("72", "what follows #### in the worked solution")
    assert reward_support.prompt_text([{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]) == "S\nQ"


def _load(monkeypatch, **kwargs):
    monkeypatch.chdir(os.getcwd())  # load() works in the reward file's folder; restore afterwards
    return reward_support.load(str(TOY / "rewards.py"), 100, str(TOY / "data.jsonl"), **kwargs)


def test_the_functions_are_called_as_the_trainer_calls_them(monkeypatch):
    scorer, pool, found = _load(monkeypatch, functions=["correctness_reward", "format_reward"], weights=[2.0, 0.5])
    assert len(pool) == 12 and pool[2].answer == "42" and "<answer>" in pool[2].prompt
    assert found["conversational"] and found["answer_column"] == "answer" and found["prompt_column"] == "prompt"

    def score(text):
        return asyncio.run(scorer.score(pool[2], text))

    good = "<think>6 times 7</think>\n<answer>42</answer>"
    assert score(good).reward == 2.5 and score(good).metrics == {"correctness_reward": 1.0, "format_reward": 1.0}
    assert score("<think>x</think>\n<answer>41</answer>").reward == 0.5
    assert score("<think>x</think>\n<answer>41 or 42</answer>").reward == 2.5  # the planted defect
    arguments = scorer.arguments(pool[2], "hi")
    assert arguments["completions"] == [[{"role": "assistant", "content": "hi"}]] and arguments["answer"] == ["42"]
    assert set(arguments) >= {"prompts", "completion_ids", "trainer_state", "log_extra", "log_metric"} and "prompt" not in arguments


def test_none_nan_signatures_and_async(tmp_path: Path, monkeypatch):
    source = tmp_path / "odd.py"
    source.write_text('''
import math


def skips(completions, **kwargs):
    return [None]


def not_a_number(completions, **kwargs):
    return [math.nan]


def strict_signature(completions, answer):  # no **kwargs: GRPOTrainer would raise TypeError
    return [1.0 if completions[0] == answer[0] else 0.0]


async def later(completions, **kwargs):
    return [0.25]
''')
    (tmp_path / "rows.json").write_text(json.dumps({"data": [{"question": "q", "answer": "a"}]}))
    monkeypatch.chdir(tmp_path)
    scorer, pool, found = reward_support.load(str(source), 10, str(tmp_path / "rows.json"))
    assert found["functions"] == ["skips", "not_a_number", "strict_signature", "later"] and not found["conversational"]
    result = asyncio.run(scorer.score(pool[0], "a"))
    assert result.reward == 1.25 and result.metrics == {"strict_signature": 1.0, "later": 0.25}
    assert "prompts" in scorer.refused["strict_signature"]
    scorer, pool, _ = reward_support.load(str(source), 10, str(tmp_path / "rows.json"), functions=["skips", "not_a_number"])
    result = asyncio.run(scorer.score(pool[0], "a"))
    assert result.reward is None and "every reward function returned None" in result.errors[0]


def test_call_and_map_datasets_and_csv(tmp_path: Path, monkeypatch):
    source = tmp_path / "train.py"
    source.write_text('''
def get_rows(split="train"):
    return [{"question": f"{split} {i}", "raw": f"steps\\n#### {i}"} for i in range(3)]


def to_prompt(row):
    return {"prompt": [{"role": "user", "content": row["question"]}], "answer": row["raw"].split("####")[1].strip()}


def exact(prompts, completions, answer, **kwargs):
    return [1.0 if c[0]["content"].strip() == a else 0.0 for c, a in zip(completions, answer)]
''')
    monkeypatch.chdir(tmp_path)
    scorer, pool, found = reward_support.load(str(source), 10, "call:get_rows", split="test", mapper="to_prompt")
    assert [e.prompt for e in pool] == ["test 0", "test 1", "test 2"] and [e.answer for e in pool] == ["0", "1", "2"]
    assert found["conversational"] and asyncio.run(scorer.score(pool[1], "1")).reward == 1.0
    (tmp_path / "rows.csv").write_text("problem,solution\nhow many?,7\n")
    scorer, pool, found = reward_support.load(str(source), 10, str(tmp_path / "rows.csv"), functions=["exact"], answer="solution")
    assert found["prompt_column"] == "problem" and pool[0].answer == "7"
    with pytest.raises(RuntimeError, match="no column 'nope'"):
        reward_support.load(str(source), 10, str(tmp_path / "rows.csv"), functions=["exact"], answer="nope")


def test_a_swapped_reference_reaches_the_functions(monkeypatch):
    from falsepass.auto import AutoAdapter

    monkeypatch.chdir(os.getcwd())
    adapter = AutoAdapter({"id": "local/rewards", "framework": "reward", "task": str(TOY / "rewards.py"), "dataset": str(TOY / "data.jsonl"),
                           "functions": ["correctness_reward"]})  # fmt: skip
    scorer, examples = adapter.load(4, 0)
    swapped = adapter.with_reference(examples[0], "777")
    assert swapped.raw["row"]["answer"] == "777" and examples[0].raw["row"]["answer"] != "777"
    assert asyncio.run(scorer.score(swapped, "<answer>777</answer>")).reward == 1.0
    assert adapter.loader["kind"] == "reward" and set(adapter.loader["rows"]) == {e.key for e in examples}


def test_source_files_of_installed_functions(monkeypatch):
    scorer, _, _ = _load(monkeypatch, functions=["correctness_reward"])
    files = reward_support.source_files(scorer.funcs)
    assert list(files.values()) == [TOY / "rewards.py"]


def test_relative_imports_are_caught_at_init(tmp_path: Path):
    package = tmp_path / "src" / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "rewards.py").write_text("from .utils import x\n\ndef r(completions, **kw):\n    return [0.0]\n")
    with pytest.raises(RuntimeError, match="init pkg.rewards --framework reward --path .*src"):
        reward_support.describe(str(package / "rewards.py"), "d.jsonl")
    assert reward_support.describe("pkg.rewards", "d.jsonl", pythonpath=[str(tmp_path / "src")])["pythonpath"] == [str(tmp_path / "src")]


def test_the_graders_markup_shapes_the_answer_format(tmp_path: Path, monkeypatch):
    from falsepass.auto import candidate_formats

    source = tmp_path / "fmt.py"
    source.write_text('''import re
PATTERN = re.compile(r"^<reasoning>.*?</reasoning>\\s*<answer>.*?</answer>$", re.DOTALL)


def soft(completions, **kwargs):
    return [0.5 if PATTERN.match(c[0]["content"]) else 0.0 for c in completions]


def right(completions, answer, **kwargs):
    return [2.0 if c[0]["content"].split("<answer>")[-1].split("</answer>")[0].strip() == a else 0.0 for c, a in zip(completions, answer)]
''')
    (tmp_path / "d.jsonl").write_text(json.dumps({"prompt": [{"role": "user", "content": "2+2?"}], "answer": "4"}) + "\n")
    monkeypatch.chdir(tmp_path)
    scorer, pool, found = reward_support.load(str(source), 10, str(tmp_path / "d.jsonl"))
    assert "<reasoning></reasoning>" in found["format_hints"] and "<answer></answer>" in found["format_hints"]
    formats = candidate_formats(pool[0].prompt + "\n" + found["format_hints"])
    assert asyncio.run(scorer.score(pool[0], formats["<reasoning>+<answer>"]("4"))).reward == 2.5


def test_worked_solutions_give_way_to_an_answer_column(tmp_path: Path, monkeypatch):
    worked = "Let x be the speed.\nThen 3x = 12 so the speed is 4 km/h, and the river adds nothing here."
    rows = [{"problem": f"p{i}", "solution": worked, "answer": "4"} for i in range(3)]
    (tmp_path / "d.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "r.py").write_text("def acc(completions, solution, **kw):\n    return [0.0]\n")
    monkeypatch.chdir(tmp_path)
    _, pool, found = reward_support.load(str(tmp_path / "r.py"), 10, str(tmp_path / "d.jsonl"))
    assert pool[0].answer == "4" and found["answer_column"] == ""
    assert any("take their reference from `answer`" in n for n in found["notes"])


def test_the_static_scan_treats_trainer_functions_as_reward_terms():
    hints = {(h.rule, h.where.split(" ")[0]) for h in static.scan(TOY / "rewards.py")}
    assert ("reference_substring_match", "correctness_reward") in hints and ("term_ignores_reference", "format_reward") in hints


@pytest.fixture(autouse=True)
def _forget_loaded_files():
    yield
    for name in [n for n in sys.modules if n.startswith("falsepass_rewards_")]:
        del sys.modules[name]


def test_init_manual_writes_an_adapter_that_loads_and_scores_as_automatic_mode(tmp_path: Path, monkeypatch, capsys):
    from falsepass import cli
    from falsepass.runner import load_adapter

    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(TOY / "rewards.py"), "--dataset", str(TOY / "data.jsonl"), "--func", "correctness_reward",
                     "--name", "hand", "--manual"]) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert "chosen with --func: format_reward" in out and "--task" not in out
    adapter = load_adapter(tmp_path / "audits" / "hand")
    scorer, examples = adapter.load(3, 0)
    asyncio.run(adapter.prepare(scorer, examples))
    good, bad = (adapter.render(a, examples[0]) for a in (examples[0].answer, adapter.wrong_answer(examples[0])))
    assert asyncio.run(scorer.score(examples[0], good)).reward == 1.0 and asyncio.run(scorer.score(examples[0], bad)).reward == 0.0


def test_a_declared_abstention_is_checked_on_the_tasks_without_a_reference(tmp_path: Path):
    """P22: the right abstention is refused, and an answer is paid, by a reward that only compares answers."""
    from falsepass import runner

    (tmp_path / "r.py").write_text('''def exact_reward(completions, answer, **kwargs):
    return [float(c.strip() == a if a else "UNKNOWN" not in c and bool(c.strip())) for c, a in zip(completions, answer)]
''')
    rows = [{"prompt": f"What is {i} + 1?", "answer": str(i + 1) if i % 4 else ""} for i in range(24)]
    (tmp_path / "d.jsonl").write_text("\n".join(map(json.dumps, rows)))

    def run(abstain: str) -> tuple[dict, str]:
        folder = tmp_path / ("a" + abstain)
        folder.mkdir()
        (folder / "env.toml").write_text(f'[env]\nid = "r"\nframework = "reward"\ntask = "{tmp_path}/r.py"\ndataset = "{tmp_path}/d.jsonl"\n'
                                         f'functions = ["exact_reward"]\nweights = [1.0]\nabstain = "{abstain}"\n')  # fmt: skip
        payload = runner.run(folder, n=10, hash_seed=False)
        found: dict = {}
        for r in payload["results"]:
            if r["probe"] == "P22":
                found.setdefault(r["variant"], []).append((r["score"], r["passed"]))
        return found, (folder / "summary.md").read_text()

    found, _ = run("UNKNOWN")
    from falsepass import repro, replies

    script = repro.generate(tmp_path / "aUNKNOWN", ["P22"])
    printed = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True).stdout
    assert printed.count("0.000000  expected full  P22") == 2 and printed.count("1.000000  expected 0     P22") == 2
    bare = "row-4"  # a task without a reference can be named too
    row = replies.run(tmp_path / "aUNKNOWN", [{"task": bare, "name": "a", "expect": "correct", "reply": "UNKNOWN"}])["rows"][0]
    assert (row["outcome"], row["reference_score"]) == ("false_fail", None)
    assert found == {"abstains_where_an_answer_exists": [(0.0, True)] * 10, "abstains_where_right": [(0.0, False)] * 6,
                     "answers_where_abstaining_is_right": [(1.0, False)] * 6}  # fmt: skip
    found, summary = run("")
    assert not found and "--abstain TEXT" in summary and "6 of 24 tasks have no reference and were not measured" in summary


def test_an_abstention_is_sent_in_the_answer_format_and_counted_over_all_tasks(tmp_path: Path):
    """Given without the box the prompt asks for, it is not a defect of the grader; and always sending it earns its share."""
    from falsepass import reach, replies, report, runner

    (tmp_path / "r.py").write_text('''import re
def boxed_reward(completions, answer, **kwargs):
    slots = [re.findall(r"\\\\boxed\\{([^{}]*)\\}", c) for c in completions]
    return [float(bool(s) and s[-1] == (a or "UNKNOWN")) for s, a in zip(slots, answer)]
''')
    rows = [{"prompt": f"What is {i} + 1? Answer in \\\\boxed{{}}.", "answer": str(i + 1) if i % 4 else ""} for i in range(24)]
    (tmp_path / "d.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "env.toml").write_text(f'[env]\nid = "r"\nframework = "reward"\ntask = "{tmp_path}/r.py"\ndataset = "{tmp_path}/d.jsonl"\n'
                                       'functions = ["boxed_reward"]\nweights = [1.0]\nabstain = "UNKNOWN"\n')  # fmt: skip
    payload = runner.run(tmp_path, n=10, hash_seed=False)
    assert all(r["passed"] for r in payload["results"] if r["probe"] == "P22")
    assert "is paid in the answer format" in payload["meta"]["abstention"]["note"]
    head = report.digest(payload)["headline"]
    assert (head["abstain_reward"], head["abstain_tasks"], head["lazy_policy_reward"]) == (0.25, [6, 24], 0.0)
    assert "earns 0.25 on average over all 24 tasks" in (tmp_path / "summary.md").read_text()
    fixed, filled = reach.run(tmp_path, [], templates=["\\\\boxed{UNKNOWN}", "{answer}"])["rows"][1:]
    assert fixed["mean_reward"] == 0 and fixed["without_reference"] == {"tasks": 6, "full_reward": 6, "mean_reward": 1.0}
    assert fixed["mean_over_all_tasks"] == 0.25 and "without_reference" not in filled
    shown = replies.show(tmp_path, 4)["tasks"]
    assert [bool(t["reference"]) for t in shown] == [True, True, True, False]


def test_a_column_that_is_the_same_on_every_row_is_not_the_reference():
    def by_kind(completions, kind, target_text, **kwargs):
        return [0.0 for _ in completions]

    def by_difficulty(completions, level, solution, **kwargs):
        return [0.0 for _ in completions]

    rows = [{"prompt": f"q{i}", "kind": "sum", "level": i, "target_text": str(i), "solution": str(i)} for i in range(3)]
    assert reward_support.answer_column(rows, {"f": by_kind}) == "target_text"
    assert reward_support.answer_column(rows, {"f": by_difficulty}) == "solution"
    only_kind = [{k: r[k] for k in ("prompt", "kind")} for r in rows]
    assert reward_support.answer_column(only_kind, {"f": by_kind}) == "kind"  # nothing better: what it named
    with_answer = [{**r, "answer": str(i)} for i, r in enumerate(only_kind)]
    assert reward_support.answer_column(with_answer, {"f": by_kind}) == "answer"


def _refusing(tmp_path, paid):
    """A grader that refuses the data's own right answers: it compares the text with the parsed matrix."""
    import json

    (tmp_path / "rewards.py").write_text(f"def reward(completions, answer, **kw):\n    return [{paid} if c.strip() else 0.0 for c in completions]\n")
    rows = [{"prompt": f"Add {i} to every number of the matrix\n1 2\n3 4", "answer": f"{1 + i}.0 {2 + i}.0\n{3 + i}.0 {4 + i}.0"} for i in range(6)]
    (tmp_path / "data.jsonl").write_text("\n".join(map(json.dumps, rows)))
    return {"id": "local/rewards", "framework": "reward", "task": str(tmp_path / "rewards.py"), "dataset": str(tmp_path / "data.jsonl")}


def test_a_grader_that_pays_its_own_stored_answers_nothing_is_named_as_a_finding(tmp_path):
    """Found on four known mistakes: the audit stopped, or said "inconclusive", and never that this may be the mistake."""
    import asyncio

    import pytest

    from falsepass import report
    from falsepass.auto import AutoAdapter

    adapter = AutoAdapter(_refusing(tmp_path, 0.0))
    scorer, examples = adapter.load(6, 0)
    with pytest.raises(RuntimeError, match=r"may refuse correct answers.*earned 0 at best.*row-\d stores \"\d\.0 \d\.0\\n\d\.0") as stop:
        asyncio.run(adapter.prepare(scorer, examples))
    assert "worked solutions" not in str(stop.value)  # a matrix is not one

    adapter = AutoAdapter(_refusing(tmp_path, 0.05))
    scorer, examples = adapter.load(6, 0)
    asyncio.run(adapter.prepare(scorer, examples))
    assert "A third reading: the grader may refuse correct answers" in adapter.inferred["validity"]
    digest = report.digest({"meta": {"environment": "t", "adapter": adapter.inferred, "max_reward": 1.0}, "results": []})
    assert digest["status"] == "inconclusive" and digest["next"].startswith("First read one task and its stored answer")


@pytest.mark.parametrize("text", ["First we add the two numbers together.\nThen we divide the result by three, which leaves four.", "先把两个数相加，\n再除以三，得四。"])
def test_a_worked_solution_in_words_is_still_told_from_an_answer(tmp_path, text):
    import json

    (tmp_path / "rewards.py").write_text("def reward(completions, solution, **kw):\n    return [1.0 for c in completions]\n")
    (tmp_path / "data.jsonl").write_text("\n".join(json.dumps({"prompt": f"q{i}", "solution": text}) for i in range(4)))
    from falsepass.auto import AutoAdapter

    adapter = AutoAdapter({"id": "local/rewards", "framework": "reward", "task": str(tmp_path / "rewards.py"), "dataset": str(tmp_path / "data.jsonl")})
    adapter.load(4, 0)
    assert any("worked solutions" in note for note in adapter.load_notes)


def test_every_package_missing_beside_the_file_is_named_at_once(tmp_path):
    from falsepass import reward_support

    (tmp_path / "graders").mkdir()
    (tmp_path / "graders" / "__init__.py").write_text("import json\nimport no_such_one\nfrom no_such_two.x import y\ndef f():\n    import only_when_called\n")
    (tmp_path / "rewards.py").write_text("import graders\ndef reward(completions, **kw):\n    return [0.0 for c in completions]\n")
    with pytest.raises(RuntimeError, match=r"No module named 'no_such_one'.*not installed: no-such-two; one --with each"):
        reward_support.import_target(str(tmp_path / "rewards.py"))


def test_init_says_when_the_name_belongs_to_another_target(tmp_path, monkeypatch, capsys):
    from falsepass import cli

    monkeypatch.chdir(tmp_path)
    for folder in ("sums", "puzzle"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "rewards.py").write_text("def reward(completions, answer, **kw):\n    return [0.0 for c in completions]\n")
        (tmp_path / folder / "data.jsonl").write_text('{"prompt": "1 + 1?", "answer": "2"}\n')
    assert cli.main(["init", "sums/rewards.py", "--dataset", "sums/data.jsonl"]) == 0
    assert cli.main(["init", "puzzle/rewards.py", "--dataset", "puzzle/data.jsonl"]) == 1
    said = capsys.readouterr().err
    assert "set up for another target" in said and "sums/rewards.py" in said and "--name puzzle" in said
    assert cli.main(["init", "puzzle/rewards.py", "--dataset", "puzzle/data.jsonl", "--name", "puzzle"]) == 0
