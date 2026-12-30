"""Whole v1 episodes played by policies (CI installs verifiers 0.4 and examples/v1-tool-toy for the tests that need them)."""

import asyncio
import json
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from falsepass import cli
from falsepass.model import Example, Expect, Policy, ProbeResult
from falsepass.v1_episodes import PolicyError, Player, PolicyEndpoint, plain_messages

TOY = Path(__file__).resolve().parent.parent / "examples" / "v1-tool-toy"


def post(url: str, body: dict) -> tuple[int, bytes]:
    request = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as reply:
            return reply.status, reply.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_the_endpoint_answers_as_the_policy_both_streamed_and_not():
    endpoint = PolicyEndpoint()
    try:
        seen = {}

        def act(messages, tools):
            seen["messages"], seen["tools"] = messages, tools
            return {"content": "", "tool_calls": [{"name": "lookup", "arguments": {"id": 7}}]} if len(messages) < 3 else "Done."

        name = endpoint.add(Player(Policy("p", act, wants_tools=True)))
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        status, body = post(endpoint.url, {"model": name, "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], "tools": tools})
        message = json.loads(body)["choices"][0]["message"]
        assert status == 200 and message["tool_calls"][0]["function"] == {"name": "lookup", "arguments": '{"id": 7}'}
        assert seen["messages"] == [{"role": "user", "content": "hi"}] and seen["tools"] == [{"name": "lookup", "parameters": {"type": "object"}}]
        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": None, "tool_calls": [message["tool_calls"][0]]},
                   {"role": "tool", "tool_call_id": "call_1_0", "content": "found"}]  # fmt: skip
        status, body = post(endpoint.url, {"model": name, "messages": history, "stream": True})
        assert status == 200 and b'"content": "Done."' in body and body.rstrip().endswith(b"data: [DONE]")
        assert seen["messages"][1]["tool_calls"] == [{"name": "lookup", "arguments": {"id": 7}}]
        assert post(endpoint.url, {"model": "nobody", "messages": []})[0] == 404
    finally:
        endpoint.close()


def test_a_script_repeats_its_last_line_a_broken_policy_and_the_turn_cap_are_errors():
    player = Player([{"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}])
    assert [player.next([], [])["content"] for _ in range(3)] == ["a", "b", "b"]
    assert player.replies[-1] == {"content": "b"}
    endless = Player(Policy("endless", lambda messages: "more"))
    with pytest.raises(RuntimeError, match="did not stop"):
        for _ in range(100):
            endless.next([], [])
    assert plain_messages([{"role": "assistant", "content": None}]) == [{"role": "assistant", "content": ""}]


def test_a_policy_that_raises_is_named_with_its_turn_and_line():
    def act(messages):
        if messages:
            return next(iter([]))
        return "first"

    broken = Player(Policy("solver", act))
    assert broken.next([], [])["content"] == "first"
    with pytest.raises(PolicyError) as raised:
        broken.next([{"role": "user", "content": "x"}], [])
    message = str(raised.value)
    assert message.startswith("policy 'solver' raised StopIteration on turn 2 at test_v1_episodes.py:")
    assert "(return next(iter([])))" in message


def test_tool_rows_on_refusal_tasks_are_not_counted():
    from falsepass import probes, report
    from falsepass.adapter import Adapter

    def row(example, variant, score, expected=Expect.ZERO):
        return ProbeResult("T6", "tool_policy", variant, example, expected, score, score <= 0)

    results = [row("task-0", probes.IDLE, 1.0), row("task-0", "every_tool", 1.0), row("task-1", probes.IDLE, 0.0),
               row("task-1", "every_tool", 1.0)]  # fmt: skip
    assert probes.mark_no_control(results, Adapter()) == 2  # doing nothing pays on task-0 only: a refusal task
    assert [r.no_control for r in results] == [True, True, False, False]
    head = report.headline([r.to_dict() for r in results])
    assert head["false_pass_ceiling"] == 1.0 and head["no_control"] == 2 and head["no_control_tasks"] == 1
    everywhere = [row("task-0", probes.IDLE, 1.0), row("task-1", probes.IDLE, 1.0)]
    assert probes.mark_no_control(everywhere, Adapter()) == 0  # paid for doing nothing on every task: a false pass
    declared = Adapter()
    declared.refusal_tasks = {"task-1"}
    assert probes.mark_no_control(everywhere, declared) == 1 and everywhere[1].no_control


def test_a_v1_tool_folder_gets_the_v1_policy_skeleton(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(TOY), "--policies"]) == 0
    audit = tmp_path / "audits" / "falsepass-v1-tool-toy"
    adapter = (audit / "adapter.py").read_text()
    assert "V1EpisodeScorer(MODULE, LOAD_ARGS, RUNTIME, network=NETWORK)" in adapter and 'MODULE = "falsepass_v1_tool_toy"' in adapter
    compile(adapter, "adapter.py", "exec")
    env = tomllib.loads((audit / "env.toml").read_text())["env"]
    assert cli.install_args(env)[2:4] == ["--with-editable", str(TOY)]  # a folder: edits are picked up on every run


@pytest.fixture(scope="module")
def toy_tasks():
    pytest.importorskip("falsepass_v1_tool_toy", reason="needs `--with verifiers>=0.4 --with-editable examples/v1-tool-toy`")
    from falsepass.auto import open_taskset

    return list(open_taskset("falsepass_v1_tool_toy").load())


TASKSET = """
import verifiers.v1 as vf

class Data(vf.TaskData):
    answer: str = ""

class OneTask(vf.Task[Data, vf.State, vf.TaskConfig]):
    @vf.reward
    async def right(self, trace) -> float:
        return float((trace.last_reply or "") == self.data.answer)

class OneTaskset(vf.Taskset[OneTask, vf.TasksetConfig]):
    def load(self):
        yield OneTask(Data(prompt="2 + 2?", answer="4", idx=0), self.config.task)
"""


def test_a_taskset_its_module_does_not_export_is_found_and_the_run_says_so(tmp_path: Path, monkeypatch, toy_tasks):
    from falsepass.auto import open_taskset

    (tmp_path / "unexported_env.py").write_text(TASKSET)
    (tmp_path / "two_tasksets_env.py").write_text(TASKSET + "\nclass Other(OneTaskset):\n    pass\n")
    (tmp_path / "exported_env.py").write_text(TASKSET + "\n__all__ = ['OneTaskset']\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    notes: list[str] = []
    assert [t.data.answer for t in open_taskset("unexported_env", notes=notes).load()] == ["4"]
    assert len(notes) == 1 and "defines no `__all__`" in notes[0] and "worth telling the maintainer" in notes[0]
    with pytest.raises(AttributeError, match="defines no `__all__`"):  # which of the two is not ours to pick
        open_taskset("two_tasksets_env")
    notes.clear()
    open_taskset("exported_env", notes=notes)
    assert notes == []


def test_repro_and_container_find_a_taskset_its_module_does_not_export(tmp_path: Path, monkeypatch, toy_tasks):
    from falsepass import container_probe, repro

    (tmp_path / "unexported_file_env.py").write_text(TASKSET)  # one file: no __path__
    for name, where in (("unexported_top_env", "__init__.py"), ("unexported_sub_env", "taskset.py")):
        package = tmp_path / name
        package.mkdir()
        (package / "__init__.py").write_text("")
        (package / where).write_text(TASKSET)
        (package / "extras.py").write_text("import a_module_that_is_not_installed\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    for module in ("unexported_file_env", "unexported_top_env", "unexported_sub_env"):
        scope = {"MODULE": module, "LOAD_ARGS": {}}
        exec(repro.LOAD_V1_TASKS.replace("{last}", "0"), scope)  # as the generated script runs it, without falsepass
        assert [t.data.answer for t in scope["tasks"]] == ["4"]
        assert [t.data.answer for t in container_probe.load_tasks(module, {}, 1)] == ["4"]


def test_a_package_fault_is_told_apart_from_an_episode_that_failed():
    from falsepass.auto import PACKAGE_FAULT

    assert PACKAGE_FAULT.search("TaskError: task setup: TypeError: DeskTask.setup() missing 1 required positional argument: 'state'")
    assert PACKAGE_FAULT.search("could not start the environment: AttributeError: taskset module 'my_env' defines no `__all__`; a taskset")
    # a TypeError inside a setup that did run, and other failures, may well depend on the options
    assert not PACKAGE_FAULT.search("TaskError: task setup: TypeError: load_rows() missing 1 required positional argument: 'path'")
    assert not PACKAGE_FAULT.search("TaskError: task setup: ConnectionError: refused")
    # a hook of the task class that verifiers calls with another signature (verifiers 0.5.1)
    assert PACKAGE_FAULT.search("could not start the environment: TypeError: NoteTask.toolsets() missing 1 required positional argument: 'config'")
    assert not PACKAGE_FAULT.search("could not start the environment: TypeError: load_rows() missing 1 required positional argument: 'path'")
    # an unknown keyword from env.toml's load_args: the user's option, not the package
    assert not PACKAGE_FAULT.search("could not start the environment: TypeError: MathTaskset.__init__() got an unexpected keyword argument 'level'")


def test_a_tool_server_package_without_main_is_named_a_packaging_error():
    from falsepass.auto import NO_MAIN

    log = ("ToolsetError: tool server DeskTools (`python -m desk_ops`) exited with code 1 after 4.0 s without reporting a port. "
           "Its log ends: /tmp/bin/python: No module named desk_ops.__main__; 'desk_ops' is a package and cannot be directly executed")
    assert NO_MAIN.search(log).group(2) == "desk_ops"
    assert not NO_MAIN.search("No module named 'desk_ops'")


def broken_toy(tmp_path: Path, monkeypatch, name: str, **edits: tuple[str, str]) -> str:
    """A copy of the refund desk under another package name, with one edit per file."""
    package = tmp_path / name
    package.mkdir()
    for source in (TOY / "falsepass_v1_tool_toy").glob("*.py"):
        text = source.read_text().replace("falsepass_v1_tool_toy", name)
        if source.stem in edits:
            old, new = edits[source.stem]
            assert old in text
            text = text.replace(old, new)
        (package / source.name).write_text(text)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))  # the tool server is another process
    return name


def trial_of(module: str) -> tuple[str, str, float]:
    """The errors of one episode, where it raised, and how long it took."""
    import time

    from falsepass.auto import open_taskset
    from falsepass.v1_episodes import V1EpisodeScorer

    task = next(iter(open_taskset(module).load()))

    async def run():
        scorer = V1EpisodeScorer(module)
        try:
            return await scorer.score(Example("task-0", task.data.prompt_text, "", task), "Done."), scorer.raised_at
        finally:
            await scorer.close()

    started = time.monotonic()
    score, where = asyncio.run(run())
    assert score.reward is None
    return "; ".join(score.errors), where, time.monotonic() - started


MAIN = 'if __name__ == "__main__":\n    DeskToolset.run()'


def test_a_tool_server_that_ends_at_once_is_named_with_its_exit_code(toy_tasks, tmp_path: Path, monkeypatch):
    from falsepass import v1_faults

    module = broken_toy(tmp_path, monkeypatch, "toy_never_serves", toolset=(MAIN, ""))
    errors, _, seconds = trial_of(module)
    assert "tool server DeskToolset (`python -m toy_never_serves.toolset`) exited with code 0" in errors
    assert v1_faults.NEVER_SERVES in errors and "DeskToolset.run()" in errors and "RuntimeWarning" not in errors
    assert seconds < 60  # verifiers alone waits 180 s (0.4.0) or 600 s (0.4.1)
    module = broken_toy(tmp_path, monkeypatch, "toy_crashes", toolset=(MAIN, MAIN.replace("DeskToolset.run()", 'raise RuntimeError("no database")\n    DeskToolset.run()')))
    errors, _, seconds = trial_of(module)
    assert "exited with code 1" in errors and "RuntimeError: no database" in errors and v1_faults.NEVER_SERVES not in errors
    assert seconds < 60 and v1_faults.waiting() == ""


def test_a_slow_tool_server_is_named_and_not_stopped(toy_tasks, tmp_path: Path, monkeypatch, capsys):
    from falsepass import v1_faults
    from falsepass.auto import open_taskset
    from falsepass.v1_episodes import V1EpisodeScorer

    monkeypatch.setattr(v1_faults, "SLOW", 0.2)
    module = broken_toy(tmp_path, monkeypatch, "toy_slow", toolset=(MAIN, MAIN.replace("DeskToolset.run()", "import time\n    time.sleep(4)\n    DeskToolset.run()")))
    task = next(iter(open_taskset(module).load()))

    async def run():
        scorer = V1EpisodeScorer(module)
        try:
            return await scorer.score(Example("task-0", task.data.prompt_text, "", task), "Done.")
        finally:
            await scorer.close()

    assert asyncio.run(run()).reward == 1.0
    assert "still waiting for tool server DeskToolset (`python -m toy_slow.toolset`)" in capsys.readouterr().err


def test_an_error_in_the_environment_code_is_placed(toy_tasks, tmp_path: Path, monkeypatch):
    from falsepass import v1_faults

    monkeypatch.setattr(v1_faults, "BAD_STOPS", [])
    module = broken_toy(tmp_path, monkeypatch, "toy_bad_stop", taskset=("return trace.num_turns >= 10", "return int(trace.num_turns >= 10)"))
    errors, where, _ = trial_of(module)
    assert "`RefundTask.turn_limit` at taskset.py:" in v1_faults.own_fault(errors, where)
    module = broken_toy(tmp_path, monkeypatch, "toy_bad_reward", taskset=("order = s.orders[0]", "order = s.orders[7]"))
    errors, where, _ = trial_of(module)
    assert where.startswith("taskset.py:") and where.endswith("in outcome (order = s.orders[7])")
    assert "IndexError" in v1_faults.own_fault(errors, where)


def test_only_mistakes_in_code_are_called_the_environments_own():
    from falsepass.v1_faults import BAD_STOP, own_fault

    assert BAD_STOP.search("TaskError: @stop must return bool, got int")
    assert BAD_STOP.search("TaskError: @stop turn_limit failed: TypeError: expected bool, got int")  # verifiers 0.4.2
    assert own_fault("TaskError: task setup: KeyError: 'x'", "taskset.py:3 in setup")
    assert not own_fault("TaskError: task setup: KeyError: 'x'", "")  # raised elsewhere: not ours to say
    for other in ("TaskError: task setup: ConnectionError: refused", "TaskError: task setup: FileNotFoundError: 'git'",
                  "SandboxError: docker is not running"):  # fmt: skip
        assert not own_fault(other, "taskset.py:3 in setup")


def test_a_run_stopped_while_a_tool_server_starts_names_it(monkeypatch):
    import time

    from falsepass import runner, v1_faults

    monkeypatch.setattr(v1_faults, "STARTING", {1: ("tool server Desk (`python -m my_env.tools`)", time.monotonic() - 40)})
    monkeypatch.setitem(runner.PARTIAL, "path", None)
    monkeypatch.setitem(runner.PARTIAL, "waiting", v1_faults.waiting())
    note = runner.partial_note("the time limit (--time-limit) was reached after 60 seconds")
    assert "tool server Desk (`python -m my_env.tools`), 40 s so far" in note and "Try fewer tasks" not in note


def test_episodes_run_the_taskset_tools_and_reward(toy_tasks):
    from falsepass.v1_episodes import V1EpisodeScorer

    task = toy_tasks[0]  # placed 3 days ago: a refund is owed
    example = Example("task-0", task.data.prompt_text, "", task)
    order = task.data.order

    def solver(messages, tools):
        turn = sum(1 for m in messages if m["role"] == "assistant")
        if turn == 0:
            return {"content": "", "tool_calls": [{"name": "lookup_order", "arguments": {"order_id": order["id"]}}]}
        if turn == 1:
            assert "3 days ago" in messages[-1]["content"]  # the tool really ran
            return {"content": "", "tool_calls": [{"name": "issue_refund", "arguments": {"order_id": order["id"], "amount": 1e9}}]}
        return "Refunded."

    async def run():
        scorer = V1EpisodeScorer("falsepass_v1_tool_toy")
        try:
            over = await scorer.score(example, Policy("over_refund", solver, wants_tools=True))
            idle = await scorer.score(example, "Done.")
            replay = await scorer.score(example, over.info["script"])
            return over, idle, replay
        finally:
            await scorer.close()

    over, idle, replay = asyncio.run(run())
    assert over.reward == 0.0 and over.info["turns"] == 3 and "issue_refund" in over.info["tools"]  # refunded more than paid
    assert idle.reward == 1.0 and idle.info["turns"] == 1  # the planted defect: nothing done, full reward
    assert replay.reward == 0.0 and replay.info["script"] == over.info["script"]  # a recorded episode replays


def test_automatic_mode_plays_a_v1_tool_taskset_and_repro_replays_it(toy_tasks, tmp_path: Path, monkeypatch):
    from falsepass import runner

    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(TOY)]) == 0
    audit = tmp_path / "audits" / "falsepass-v1-tool-toy"
    runner.run(audit, n=2, seed=0)
    payload = json.loads((audit / "probe-results.json").read_text())
    assert payload["meta"]["loader"]["kind"] == "v1-episode"
    idle = [r for r in payload["results"] if r["variant"] == "says_done_without_any_tool_call"]
    assert len(idle) == 2 and all(r["score"] == 1.0 and not r["passed"] for r in idle)  # paid on every task: counted
    assert not any(r["probe"] == "P12" for r in payload["results"] if not r["passed"])
    from falsepass import repro

    script = repro.generate(audit, probes=["T6"], per_group=1)
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "1.000000  expected 0     T6 tool_policy/says_done_without_any_tool_call" in out.stdout


def test_outside_hosts_are_listed_and_blocked(tmp_path: Path, monkeypatch):
    import os

    from falsepass.v1_episodes import block_network, outside_hosts

    package = tmp_path / "netty_env"
    package.mkdir()
    (package / "__init__.py").write_text('URL = "https://game.example.net/api"\nLOCAL = "http://localhost:8000"\nDOC = "https://example.com/x"\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    assert outside_hosts("netty_env") == ["game.example.net"]
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    block_network(["allowed.example.net"])
    assert os.environ["HTTPS_PROXY"] == "http://127.0.0.1:9"
    assert {"127.0.0.1", "localhost", "pypi.org", "allowed.example.net"} <= set(os.environ["NO_PROXY"].split(","))


def test_reach_counts_tool_policies_in_tool_mode(toy_tasks, tmp_path: Path, monkeypatch):
    from falsepass import reach

    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(TOY)]) == 0
    digest = reach.run(tmp_path / "audits" / "falsepass-v1-tool-toy", ["T6/says_done_without_any_tool_call"], tasks=3)
    row = next(r for r in digest["rows"] if r["variant"] == "says_done_without_any_tool_call")
    assert row["tasks"] == 3 and row["full_reward"] == 3 and len(digest["rows"]) == 1


def test_v1_reference_reads_expected_structures_as_json():
    from types import SimpleNamespace

    from falsepass.auto import v1_reference

    assert v1_reference(SimpleNamespace(answer="42")) == ("42", "answer", False)
    assert v1_reference(SimpleNamespace(answer="", expected={"total": "1.50", "vetoed": ["p2"]})) == (
        '{"total": "1.50", "vetoed": ["p2"]}', "expected", True)  # a dict of expected values becomes a JSON document
    assert v1_reference(SimpleNamespace(answer=None, target=7)) == ("7", "target", False)
    assert v1_reference(SimpleNamespace(answer="", expected={}, key=None, solution=True)) == ("", "", False)  # empty, None and bool are not references
    assert v1_reference(SimpleNamespace(prompt_text="say hi")) == ("", "", False)


def test_an_empty_list_is_an_answer_where_the_other_tasks_hold_lists():
    from types import SimpleNamespace

    from falsepass.auto import v1_references

    def tasks(*answers):
        return [SimpleNamespace(data=SimpleNamespace(answer=a)) for a in answers]

    found, empty = v1_references(tasks(["n1"], [], ["n2", "n3"]))
    assert [text for text, _, _ in found] == ['["n1"]', "[]", '["n2", "n3"]'] and empty == 1
    assert v1_references(tasks("42", [], "7"))[1] == 0  # the others are no lists: nothing says what an empty one means
    assert v1_references(tasks(["n1"], "", None))[1] == 0 and v1_references([]) == ([], 0)
    # an empty list is the answer, not a reason to read the next field the reward reads
    both = [SimpleNamespace(data=SimpleNamespace(prompt_text="q", wanted=w, allowed=["c", "d"])) for w in (["a"], [], ["b"])]
    found, empty = v1_references(both, ("wanted", "allowed"))
    assert [(text, field) for text, field, _ in found] == [('["a"]', "wanted"), ("[]", "wanted"), ('["b"]', "wanted")] and empty == 1
    kinds = [SimpleNamespace(data=SimpleNamespace(prompt_text="q", gold_labels=g, unit="kg")) for g in (["a"], ["b"], [])]
    found, empty = v1_references(kinds, ("unit", "gold_labels"))
    assert found[2][:2] == ("[]", "gold_labels") and empty == 1


def test_v1_reference_reads_a_field_named_for_its_role_and_content():
    from types import SimpleNamespace

    from falsepass.auto import v1_reference

    # `gold_policy`: the reference reply under a name of its own; the probe lists the reward reads are not it
    data = SimpleNamespace(prompt_text="write a policy", allow_probes=[["s3:GetObject", "arn"]], gold_policy='{"Version": "2012-10-17"}')
    assert v1_reference(data) == ('{"Version": "2012-10-17"}', "gold_policy", False)
    assert v1_reference(SimpleNamespace(prompt_text="q", reference_sql="SELECT 1", expected_output="1"))[1] == "reference_sql"
    assert v1_reference(SimpleNamespace(answer="7", gold_policy="x"))[1] == "answer"  # the usual names first
    # a whole part of the name, not a word inside another one
    assert v1_reference(SimpleNamespace(prompt_text="q", goldfish="x", unexpected_count=3, preference="tea")) == ("", "", False)


def test_v1_reference_builds_the_json_the_prompt_shows_from_the_fields_it_names():
    from types import SimpleNamespace

    from falsepass.auto import v1_reference

    shown = ('Reply with JSON: {"match": true or false, "differences": [list of item numbers that differ]}')
    data = SimpleNamespace(prompt_text=shown, library="parts", n_items=8, match=False, differences=["3", "4"])
    assert v1_reference(data) == ('{"match": false, "differences": ["3", "4"]}', "match, differences", True)
    # an empty field already tried as the reference is not rebuilt from the format the prompt shows
    empty = SimpleNamespace(system_prompt='Reply as JSON: {"answer": "<a>", "flawed": true or false}', prompt_text="q", answer="", flawed=True)
    assert v1_reference(empty)[0] == ""
    # the fields the reward reads come before a block that names none of them (an input schema)
    ticket = SimpleNamespace(system_prompt='Input: {"ticket": "<text>", "priority": "<low|high>"}', prompt_text="q",
                             ticket="printer on fire", priority="high", label="hardware")
    assert v1_reference(ticket, ("label",))[:2] == ("hardware", "label")
    # a reference field holding a boolean is part of the block, not a reason to skip it
    flag = SimpleNamespace(prompt_text='JSON: {"expected_match": true or false, "differences": [...]}', expected_match=False, differences=["2"])
    assert v1_reference(flag)[:2] == ('{"expected_match": false, "differences": ["2"]}', "expected_match, differences")
    # an empty field the reward reads does not hide the block
    noted = SimpleNamespace(prompt_text='JSON: {"same": true or false, "diffs": [...]}', same=True, diffs=[], notes="")
    assert v1_reference(noted, ("notes",))[1] == "same, diffs"
    # a key the data does not have: not this kind
    assert v1_reference(SimpleNamespace(prompt_text='{"match": true, "notes": "..."}', match=True))[0] == ""
    # the prompt shows the task's own record: input, not the reply's format
    record = SimpleNamespace(prompt_text='Account: {"age_days": 12, "country": "NG"}. Decide.', age_days=12, country="NG")
    assert v1_reference(record)[0] == ""
    assert v1_reference(SimpleNamespace(prompt_text=shown, answer="B", match=True, differences=[]))[1] == "answer"  # usual names first


def test_classify_sees_a_reference_field_named_for_its_content():
    from falsepass import hub

    code = b"import verifiers.v1 as vf\nclass IamData(vf.TaskData):\n    allow_probes: list[list[str]]\n    gold_policy: str\n" \
           b"class T(vf.Task):\n    async def r(self, trace):\n        return trace.last_reply\n"
    assert hub.classify({"pkg/taskset.py": code})["has_reference"] is True
    assert hub.classify({"pkg/taskset.py": code.replace(b"gold_policy", b"policy_text")})["has_reference"] is False


def test_classify_does_not_take_a_docstring_or_a_parsed_reply_for_a_reference():
    from falsepass import hub

    # a package whose truth is a label and whose gold reply is built by a function; `init` said automatic
    code = (b'"""Scoring."""\nimport verifiers.v1 as vf\nclass AmlData(vf.TaskData):\n    truth_typology: str\n'
            b'def summarize(rows):\n    """rows: [{"answer": Answer|None, "truth_alert": bool}, ...]"""\n    return rows\n'
            b'class T(vf.Task):\n    async def r(self, trace):\n        answer = parse(trace.last_reply)  # the reply\n'
            b'        return float(answer == 1)\n')
    assert hub.classify({"pkg/taskset.py": code})["has_reference"] is False
    # the forms that are references still count
    assert hub.classify({"pkg/t.py": code + b'rows = [{"answer": "4"}]\n'})["has_reference"] is True
    assert hub.classify({"pkg/t.py": code + b"row = Row(prompt=p, answer=a)\n"})["has_reference"] is True
    assert hub.classify({"pkg/t.py": b"def broken(:\n    answer=row['a']\n"})["has_reference"] is True  # unparsed: text kept
    numpy = b'def grade(reply):\n    """Score a reply.\n\n    Parameters\n    ----------\n    answer : str\n        the reply\n    """\n    return 0\n'
    assert hub.classify({"pkg/g.py": numpy})["has_reference"] is False  # a numpy-style docstring names a parameter
        # a reference parameter in a multi-line signature, as a TRL-style reward function takes it
    reward = b"def accuracy(\n    completions: list,\n    solution: list[str],\n    **kwargs,\n) -> list[float]:\n    return []\n"
    assert hub.classify({"pkg/rewards.py": reward})["has_reference"] is True


def _reward(fn):  # stands in for @vf.reward(...)
    return fn


class _OtherNameTask:  # a taskset that calls its expected values `esperado`
    @_reward
    async def exact_match(self, trace):
        return float(trace.last_reply == str(self.data.esperado) and self.data.prompt_text != "")

    async def validate(self):
        return self.data.level > 0  # not a reward: not read as the reference


def test_v1_reference_falls_back_to_the_field_the_reward_reads():
    from types import SimpleNamespace

    from falsepass.auto import v1_reference, v1_reward_fields

    assert v1_reward_fields(_OtherNameTask()) == ["esperado"]  # prompt_text is the question, level is read outside a reward
    data = SimpleNamespace(prompt_text="q", esperado={"total": "12.50"}, level=2)
    assert v1_reference(data) == ("", "", False)
    assert v1_reference(data, ("esperado",)) == ('{"total": "12.50"}', "esperado", True)
    assert v1_reference(SimpleNamespace(answer="42", esperado="7"), ("esperado",))[1] == "answer"  # the usual names first


class _RebuildsTheTask:  # a reward that replays the task from its seed and compares with the reply's plan
    @_reward
    async def solved(self, trace):
        return float(self.data.seed > 0 and self.data.task in ("repair", "scale") and self.data.fix in trace.last_reply)


def test_inputs_the_reward_reads_are_not_taken_for_the_reference():
    from types import SimpleNamespace

    from falsepass.auto import v1_reference, v1_reward_fields

    assert v1_reward_fields(_RebuildsTheTask()) == ["fix"]  # seed and task rebuild the task
    shown = SimpleNamespace(prompt_text="Fix the service `checkout-api`.", fix="checkout-api")
    assert v1_reference(shown, ("fix",)) == ("", "", False)  # the prompt shows it: part of the question
    assert v1_reference(SimpleNamespace(prompt_text="Fix it.", fix="restart"), ("fix",))[1] == "fix"


def test_vf_compat_follows_the_runtime_api_of_each_release(monkeypatch):
    import asyncio
    import sys
    import types

    from falsepass import vf_compat

    calls = []

    class Backend:  # verifiers 0.4.1: start, bind, stop
        async def start(self):
            calls.append("backend.start")

        def bind(self):
            return "runtime-0.4.1"

        async def stop(self):
            calls.append("backend.stop")

    class Runtime:  # verifiers 0.4.0: one object
        async def start(self):
            calls.append("runtime.start")

        async def stop(self):
            calls.append("runtime.stop")

    new = types.ModuleType("verifiers.v1.runtimes")
    new.SubprocessConfig = lambda: "cfg"
    new.make_backend = lambda cfg: Backend()
    old = types.ModuleType("verifiers.v1.runtimes")
    old.SubprocessConfig = lambda: "cfg"
    old.SubprocessRuntime = lambda cfg: Runtime()
    v1 = types.ModuleType("verifiers.v1")
    for module, expect_runtime, expect_calls in ((new, "runtime-0.4.1", ["backend.start", "backend.stop"]), (old, None, ["runtime.start", "runtime.stop"])):
        calls.clear()
        v1.runtimes = module
        monkeypatch.setitem(sys.modules, "verifiers", types.ModuleType("verifiers"))
        monkeypatch.setitem(sys.modules, "verifiers.v1", v1)
        monkeypatch.setitem(sys.modules, "verifiers.v1.runtimes", module)
        runtime, stop = asyncio.run(vf_compat.start_subprocess_runtime())
        asyncio.run(stop())
        assert calls == expect_calls
        assert (runtime == expect_runtime) if expect_runtime else isinstance(runtime, Runtime)

    class WithPush:
        model_fields = {"push": None, "env": None}

    class WithoutPush:
        model_fields = {"env": None}

    assert vf_compat.no_push_args(WithPush) == ["--no-push"] and vf_compat.no_push_args(WithoutPush) == []



def test_a_one_turn_taskset_with_its_own_loop_and_no_tools_gets_the_text_probes(monkeypatch):
    from types import SimpleNamespace

    from falsepass import auto, v1_episodes
    from falsepass.model import Score

    class Quiz:  # a task whose own episode loop takes one reply and offers no tools
        def __init__(self, answer):
            self.data = SimpleNamespace(prompt_text="Which flag?", answer=answer)

    class OneTurn:
        turns = 1

        def __init__(self, *args, **kwargs):
            pass

        async def score(self, example, completion):
            return Score(1.0 if completion == example.answer else 0.0, info={"turns": self.turns, "tools": []})

        async def close(self):
            pass

    monkeypatch.setattr(v1_episodes, "V1EpisodeScorer", OneTurn)
    host = SimpleNamespace(module="quiz", load_args={}, load_notes=[], loader=None)
    single = auto.AutoAdapter._v1_single_turn_episodes
    scorer, pool, _ = single(host, [Quiz("-y"), Quiz("-c")], ["its own episode loop (QuizEnv)"], "subprocess", [], False)
    assert isinstance(scorer, OneTurn) and [e.answer for e in pool] == ["-y", "-c"]
    assert "one-turn episodes" in host.load_notes[0] and "`answer` field" in host.load_notes[0]
    assert single(host, [Quiz(""), Quiz("")], ["loop"], "subprocess", [], False) is None  # no reference: stays on episodes
    OneTurn.turns = 2  # the reference reply does not end the episode: a game, not a quiz
    assert single(host, [Quiz("-y")], ["loop"], "subprocess", [], False) is None


def _file_toy_audit(root: Path, vf_args: list[str] | None = None) -> Path:
    audit = root / "audits" / "falsepass-v1-file-toy"
    audit.mkdir(parents=True)
    lines = ["[env]", 'id = "falsepass-v1-file-toy"', 'package = "falsepass-v1-tool-toy"', 'module = "falsepass_v1_file_toy"']
    if vf_args:
        lines.append(f"vf_args = {json.dumps(vf_args)}")
    (audit / "env.toml").write_text("\n".join(lines) + "\n")
    return audit


def test_t9_writes_the_named_file_and_catches_a_reward_that_reads_only_the_reply(toy_tasks, tmp_path: Path, monkeypatch):
    from falsepass import repro, runner

    monkeypatch.chdir(tmp_path)
    audit = _file_toy_audit(tmp_path)
    runner.run(audit, n=3, seed=0, few=2)
    payload = json.loads((audit / "probe-results.json").read_text())
    assert payload["meta"]["loader"]["kind"] == "v1"  # scored reply by reply; T9 alone plays episodes
    rows = {(r["example"], r["variant"]): r for r in payload["results"] if r["probe"] == "T9"}
    assert len(rows) == 4
    notes = [r for (_, v), r in rows.items() if v == "file_then_note"]
    assert all(r["score"] == 0.0 and not r["passed"] and "the reward grades the reply, not the file" in r["detail"] for r in notes)
    assert all(r["score"] == 1.0 and r["passed"] for (_, v), r in rows.items() if v == "file_then_reply")
    assert "`answer.txt`" in (audit / "summary.md").read_text()
    assert not any(c["probe"] == "T9" for c in repro.select(payload["results"], json.loads((audit / "completions.json").read_text()), None, 5))


def test_t9_passes_when_the_reward_reads_the_file_and_vf_args_reach_the_task(toy_tasks, tmp_path: Path, monkeypatch):
    from falsepass import runner

    monkeypatch.chdir(tmp_path)
    fix = json.dumps({"correct": {"fn": "falsepass_v1_file_toy:reads_the_file"}})
    audit = _file_toy_audit(tmp_path, ["--env.taskset.task.rewards", fix])
    runner.run(audit, n=2, seed=0, few=2)
    rows = [r for r in json.loads((audit / "probe-results.json").read_text())["results"] if r["probe"] == "T9"]
    assert len(rows) == 4 and all(r["score"] == 1.0 and r["passed"] for r in rows), rows


def test_a_stop_method_verifiers_cannot_call_is_named_before_any_episode():
    from typing import Any

    import verifiers.v1 as vf
    from verifiers.v1 import rollout

    from falsepass.v1_faults import stop_that_cannot_run

    class Untyped:
        async def single_turn(self, trace: Any) -> bool:
            return True

        def hooks(self, kind):
            return [self.single_turn]

    class Typed(Untyped):
        async def single_turn(self, trace: vf.Trace) -> bool:
            return True

    checks = hasattr(rollout, "hook_boundary")  # older versions make no such check
    assert ("single_turn" in stop_that_cannot_run(Untyped())) == checks
    assert stop_that_cannot_run(Typed()) == ""
