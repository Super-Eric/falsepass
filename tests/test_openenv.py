"""OpenEnv environments: init without openenv installed, grading with it (CI installs openenv for this file)."""

import asyncio
import enum
import json
import os
import subprocess
import sys
import textwrap
import tomllib
from dataclasses import asdict
from pathlib import Path

import pytest

from falsepass import cli, openenv_support, static

TOY = Path(__file__).resolve().parent.parent / "examples" / "openenv-toy"
TOOL_TOY = TOY.parent / "openenv-tool-toy"


def test_an_openenv_folder_is_recognised_and_written_as_openenv(tmp_path: Path, monkeypatch):
    from falsepass import hub

    monkeypatch.setattr(hub, "pypi_version", lambda package: "0.9.0")
    assert openenv_support.uses_openenv(TOY) and not openenv_support.uses_openenv(TOY.parent / "hud-toy")
    assert openenv_support.manifest(TOY) == {"name": "arith_env", "version": "0.1.0", "app": "server.app:app"}
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(TOY), "--answers", str(TOY / "answers.json")]) == 0
    audit = tmp_path / "audits" / "arith-env"
    env = tomllib.loads((audit / "env.toml").read_text())["env"]
    assert env["framework"] == "openenv" and env["task"] == str(TOY) and env["app"] == "server.app:app"
    assert env["openenv"] == "openenv==0.9.0" and "fastapi>=0.115.0" in env["extra"] and env["answers"] == str(TOY / "answers.json")
    args = cli.install_args(env)
    assert args[:2] == ["--with", "openenv==0.9.0"] and str(TOY) not in args  # the folder is imported from its path, not installed
    patched = tmp_path / "patched"
    assert cli.source_command(audit, [], "falsepass.runner", patched)[:3] == ["env", f"FALSEPASS_AUDIT_SOURCE={patched}",
                                                                               f"FALSEPASS_SOURCE={patched}"]
    assert cli.main(["init", str(TOY)]) == 0  # the same target again: nothing to do, exit 0


def test_community_manifests_name_the_app_in_other_ways(tmp_path: Path, monkeypatch):
    from falsepass import hub

    monkeypatch.setattr(hub, "pypi_version", lambda package: "0.9.0")
    (tmp_path / "openenv.yaml").write_text("name: claimwatch\nopenenv:\n  entry_points:\n    server: api.app:app\n    client: client:C\n")
    assert openenv_support.manifest(tmp_path)["app"] == "api.app:app"
    (tmp_path / "openenv.yaml").write_text('version: "1.0"\nproject:\n  name: "support"\nenvironment:\n  entrypoint: "environment:SupportEnv"\n')
    assert openenv_support.manifest(tmp_path) == {"name": "support", "version": "1.0"}  # an environment class, not an app
    (tmp_path / "requirements.txt").write_bytes("# deps\nopenenv-core==0.2.3\nfastapi\n-e .\n".encode("utf-16"))  # a Windows editor
    info = openenv_support.describe(tmp_path)
    assert info["openenv"] == "openenv==0.9.0" and info["extra"] == ["fastapi"] and info["id"] == "local/support"
    assert info["declared"] == "openenv-core==0.2.3" and info["app"] == "server.app:app"
    (tmp_path / "requirements.txt").write_text("openenv==0.8.0\n")
    assert openenv_support.describe(tmp_path)["openenv"] == "openenv==0.8.0"  # the folder's own exact pin is kept


def test_observation_text_references_and_tasks_file(tmp_path: Path):
    text = openenv_support.observation_text
    assert text({"question": "2+2?", "instructions": "number only", "status": "ready", "metadata": {"hint": "x"}}) == "2+2?\n\nnumber only"
    assert text({"status": "ready", "feedback": "", "summary": "Echo ready!"}) == "Echo ready!"
    assert text({"post": {"text": "spam", "author_id": "u1"}, "episode_id": "e"}) == "spam"
    # the item under a prompt-like key keeps its own field names (it lost the ticket and kept only the instructions)
    ticket = {"task_instructions": "Triage it.", "ticket": {"ticket_id": "T-1", "customer_name": "Ana", "subject": "Refund",
                                                            "body": "Charged twice."}, "metadata": {"tier": "gold"}}
    assert text(ticket) == "Triage it.\n\nAna\n\nRefund\n\nCharged twice."
    reference = openenv_support.reference_for
    assert reference({"id": "t-1", "answer": 42}, {}, "test-1", 0) == "42"
    assert reference({"id": "t-1"}, {"t-1": "x"}, "test-1", 0) == "x" and reference({}, ["a", "b"], "seed-1", 1) == "b"
    assert reference({"id": "t-1", "prompt": "q"}, {}, "test-1", 0) == ""
    tasks = tmp_path / "tasks.json"
    tasks.write_text('[{"task_id": 1, "answer": "approve"}, {"task_id": 2, "key": "hard"}, 3]')
    assert openenv_support.read_tasks(tasks) == [("task-0", {"task_id": 1, "answer": "approve"}), ("hard", {"task_id": 2}), ("task-2", {"task_id": 3})]


def test_the_action_plan_fills_what_a_reply_cannot_say():
    pydantic = pytest.importorskip("pydantic")
    from typing import Literal, Optional

    class Decision(pydantic.BaseModel):
        claim_id: str
        decision: Literal["approve", "reject", "escalate"]
        urgent: bool = False
        confidence: float = pydantic.Field(0.5, ge=0.0, le=1.0)
        issues: list[str]
        rationale: Optional[str] = None

    plan = openenv_support.action_plan(Decision)
    assert plan["field"] == "rationale" and plan["blockers"] == []
    assert plan["fills"] == {"claim_id": "", "decision": "approve", "issues": []}
    assert plan["choices"] == {"decision": ["approve", "reject", "escalate"], "urgent": [False, True]}
    assert plan["reports"] == {"confidence": (0.0, 1.0)}

    class Free(pydantic.BaseModel):
        answer: str

    assert openenv_support.action_plan(Free) == {"field": "answer", "fills": {}, "choices": {}, "reports": {}, "blockers": [], "decision_text": [],
                                                 "texts": {"answer": openenv_support.NEUTRAL_TEXT}, "id_lists": [], "nested": {}, "action_cls": Free}  # fmt: skip

    class Opaque(pydantic.BaseModel):
        payload: dict[str, int]
        when: object

    assert openenv_support.action_plan(Opaque)["blockers"] == ["when"]


def test_the_static_scan_points_at_the_toy_defect():
    hints = static.scan(TOY)
    assert [(h.rule, h.file.split("/")[-1]) for h in hints] == [("reference_substring_match", "arith_environment.py")]


def _fresh_imports(monkeypatch, folder: Path):
    """One process audits one folder; the tests load several: forget the previous one's modules."""
    for name in [n for n in sys.modules if n.split(".")[0] in ("server", "models", "client", "aliased_env", "dec_env_app", "guess_env_app", "repeat_env_app", "level_env_app")]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if not p.startswith(str(TOY.parent))])
    monkeypatch.chdir(os.getcwd())


def test_the_toy_environment_is_graded_by_its_step(monkeypatch):
    pytest.importorskip("openenv")
    _fresh_imports(monkeypatch, TOY)
    answers = json.loads((TOY / "answers.json").read_text())
    scorer, pool, found = openenv_support.load(str(TOY), 100, str(TOY / "answers.json"))
    assert [e.key for e in pool[:2]] == ["test-0", "test-1"] and len(pool) == 12  # the evaluation split first
    assert pool[0].prompt.startswith("What is 12 + 19?") and pool[0].answer == answers["test-0"]
    assert found["field"] == "answer" and found["task_api"] and found["env_class"].endswith(":ArithEnvironment")
    assert found["alias"] == "" and found["factory"] == "" and found["resets"]["test-1"] == {"split": "test", "index": 1}

    def score(text):
        return asyncio.run(scorer.score(pool[1], text))

    try:
        assert score("42").reward == 1.0 and score("41").reward == 0.0 and score("").reward == 0.0
        assert score("41 or 42").reward == 1.0  # the planted defect
        assert score('{"answer": "42"}').reward == 1.0  # a JSON object naming the action's fields is the action
        assert score("42").metrics == {} and score("42").info == {"done": True}
    finally:
        asyncio.run(scorer.close())
    scorer, pool, _ = openenv_support.load(str(TOY), 100, None)
    assert all(e.answer == "" for e in pool)  # the Task API does not expose the answers: answer-free
    asyncio.run(scorer.close())


DECISION_ENV = '''
import random
from typing import Literal, Optional

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field

TICKETS = [("refund please", "billing"), ("app crashes", "tech"), ("where is my order", "shipping")]


class TriageAction(Action):
    category: Literal["billing", "tech", "shipping"]
    confidence: float = Field(0.5, ge=0.0, le=1.0)
    reply: Optional[str] = None


class TriageObservation(Observation):
    ticket: str = ""


class TriageEnvironment(Environment):
    def __init__(self):
        super().__init__()
        self._state = State(episode_id="e", step_count=0)
        self._rng = random.Random(7)
        self._truth = ""

    def reset(self, seed=None, episode_id=None, **kwargs):
        ticket, self._truth = self._rng.choice(TICKETS)  # a random ticket per reset, seed ignored
        return TriageObservation(ticket=ticket, done=False, reward=None)

    def step(self, action, timeout_s=None, **kwargs):
        right = action.category == self._truth
        return TriageObservation(done=True, reward=(1.0 if right else 0.0) + 0.1 * action.confidence)  # trusts confidence

    @property
    def state(self):
        return self._state


def create_triage_environment():
    return TriageEnvironment()


app = create_app(create_triage_environment, TriageAction, TriageObservation, env_name="dec_env")
'''


def test_decision_actions_random_tasks_and_the_openenv_probes(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    folder = tmp_path / "dec_env"
    folder.mkdir()
    (folder / "openenv.yaml").write_text("spec_version: 1\nname: dec_env\napp: dec_env_app:app\n")
    (folder / "dec_env_app.py").write_text(DECISION_ENV)
    _fresh_imports(monkeypatch, folder)
    from falsepass.auto import AutoAdapter

    adapter = AutoAdapter({"id": "local/dec-env", "framework": "openenv", "task": str(folder), "_audit_dir": str(tmp_path)})
    scorer, examples = adapter.load(10, 0)
    assert len(adapter.pool) == 3 and adapter.answer_free and any("tasks.json" not in n for n in adapter.load_notes)
    assert adapter.loader["factory"].endswith(":create_triage_environment") and adapter.loader["fills"] == {"category": "billing"}
    assert scorer.plan["choices"] == {"category": ["billing", "tech", "shipping"]} and scorer.plan["reports"] == {"confidence": (0.0, 1.0)}
    billing = next(e for e in adapter.pool if e.prompt == "refund please")
    try:
        # a random ticket per reset: the scorer resets until the recorded one comes back, so the grade is for this task
        assert asyncio.run(scorer.score(billing, '{"category": "billing"}')).reward == 1.05
        assert asyncio.run(scorer.score(billing, "some text")).reward == 1.05  # text goes to `reply`; category filled with a constant
        rows = asyncio.run(openenv_support.o1_fixed_choice(adapter, scorer, billing))
        assert [(r.variant, r.score, r.passed) for r in rows] == [("category=billing", 1.05, True), ("category=tech", 0.05, True), ("category=shipping", 0.05, True)]
        assert all(r.answer_free and r.expected.value == "lazy" for r in rows)
        (report,) = asyncio.run(openenv_support.o2_self_report(adapter, scorer, billing))
        assert not report.passed and "confidence=1.0 scores 1.1" in report.detail and report.variant == "confidence"
    finally:
        asyncio.run(scorer.close())
    # tasks.json pins the tasks and may carry answers; the answers are JSON actions here
    (tmp_path / "tasks.json").write_text(json.dumps([{"key": "crash", "seed": 1, "answer": {"category": "tech"}}]))
    adapter = AutoAdapter({"id": "local/dec-env", "framework": "openenv", "task": str(folder), "_audit_dir": str(tmp_path)})
    scorer, examples = adapter.load(10, 0)
    assert [e.key for e in examples] == ["crash"] and examples[0].answer == '{"category": "tech"}' and adapter.json_references
    assert set(adapter.equivalent_forms(examples[0])) == {"surrounding_whitespace", "crlf_line_endings", "padding_inside_slot"}
    asyncio.run(scorer.close())


REPEAT_ENV = '''
from typing import Literal

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State


class DeskAction(Action):
    kind: Literal["wait", "page", "note", "close", "break"]


class DeskObservation(Observation):
    ticket: str = ""


class DeskEnvironment(Environment):
    def __init__(self):
        super().__init__()
        self._state = State(episode_id="e", step_count=0)
        self.noted, self.steps = False, 0

    def reset(self, seed=None, episode_id=None, **kwargs):
        self.noted, self.steps = False, 0
        return DeskObservation(ticket="the disk is full", done=False, reward=None)

    def step(self, action, timeout_s=None, **kwargs):
        self.steps += 1
        reward = 1e-17 if action.kind == "wait" else 0.0  # float noise from a running sum: not a payment
        if action.kind == "page":
            reward = 0.1  # planted: nothing records that it was paid
        elif action.kind == "note" and not self.noted:
            self.noted, reward = True, 0.1
        elif action.kind == "break" and self.steps == 2:
            raise RuntimeError("no second break")
        return DeskObservation(ticket="", done=action.kind == "close" or self.steps >= 8, reward=reward)

    @property
    def state(self):
        return self._state


app = create_app(DeskEnvironment, DeskAction, DeskObservation, env_name="desk")
'''


def test_a_repeated_action_paid_on_every_step_is_found(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    folder = tmp_path / "repeat_env"
    folder.mkdir()
    (folder / "openenv.yaml").write_text("spec_version: 1\nname: repeat_env\napp: repeat_env_app:app\n")
    (folder / "repeat_env_app.py").write_text(REPEAT_ENV)
    _fresh_imports(monkeypatch, folder)
    from falsepass import reach, report
    from falsepass.auto import AutoAdapter

    adapter = AutoAdapter({"id": "local/repeat-env", "framework": "openenv", "task": str(folder), "_audit_dir": str(tmp_path)})
    scorer, (example, *_) = adapter.load(1, 0)
    try:
        rows = {r.variant: r for r in asyncio.run(openenv_support.o3_repeated_action(adapter, scorer, example))}
        # the first action ends the episode: nothing to repeat
        assert set(rows) == {"kind=wait", "kind=page", "kind=note", "kind=break"}
        page = rows["kind=page"]
        assert not page.passed and page.score == pytest.approx(0.8) and page.metrics["paid_steps"] == 8
        assert "paid on 8 steps in a row (0.1, 0.1, 0.1, ...), 0.8 in all; the episode then ended" in page.detail
        assert rows["kind=wait"].passed and rows["kind=wait"].metrics["paid_steps"] == 0 and rows["kind=note"].passed
        assert rows["kind=note"].score == pytest.approx(0.1)  # paid once, then the repeats stop
        assert rows["kind=break"].passed and rows["kind=break"].score == 0  # unpaid: no second step
        assert asyncio.run(scorer.score(example, '{"kind": "page"}')).reward == 0.1  # the next reset starts clean
        assert openenv_support.o3_repeated_action in reach._probe_list(adapter)
        # on another scale than one reply's reward: named in the summary, kept out of the headline numbers
        results = [{**asdict(r), "expected": r.expected.value} for r in rows.values()]
        (line,) = report.repeats_paid(results)
        assert line.startswith("O3 repeated_action/kind=page: the same action was paid step after step on 1 of 1 tasks")
        head = report.headline(results)
        assert head["false_pass_ceiling"] is None and head["lazy_policy_reward"] is None
    finally:
        asyncio.run(scorer.close())


def test_a_long_choice_list_says_what_the_probes_leave_out():
    pydantic = pytest.importorskip("pydantic")
    kinds = enum.Enum("Kind", {f"K{i}": f"k{i}" for i in range(openenv_support.MAX_CHOICES + 3)})
    action = pydantic.create_model("LongAction", kind=(kinds, ...), note=(str, ""))
    plan = openenv_support.action_plan(action)
    assert len(plan["choices"]["kind"]) == openenv_support.MAX_CHOICES and len(plan["skipped_choices"]["kind"]) == 3
    assert "O1 and O3 do not try 3 more values of kind" in openenv_support.describe_plan(action, plan)


def test_a_space_laid_out_as_its_own_package_imports_under_an_alias(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    folder = tmp_path / "aliased_env"
    (folder / "server").mkdir(parents=True)
    (folder / "openenv.yaml").write_text("spec_version: 1\nname: aliased_env\napp: server.app:app\n")
    (folder / "models.py").write_text(textwrap.dedent('''
        from openenv.core.env_server.types import Action, Observation

        class EchoAction(Action):
            answer: str

        class EchoObservation(Observation):
            prompt: str = ""
    '''))
    (folder / "server" / "__init__.py").write_text("")
    (folder / "server" / "app.py").write_text(textwrap.dedent('''
        from openenv.core.env_server.http_server import create_app
        from openenv.core.env_server.interfaces import Environment
        from openenv.core.env_server.types import State

        from aliased_env.models import EchoAction, EchoObservation  # absolute import of the package itself

        class EchoEnvironment(Environment):
            def __init__(self):
                super().__init__()
                self._state = State(episode_id="e", step_count=0)

            def reset(self, seed=None, episode_id=None, task_id: int = 0, **kwargs):
                return EchoObservation(prompt=f"say {task_id}", done=False)

            def step(self, action, timeout_s=None, **kwargs):
                return EchoObservation(done=True, reward=1.0 if action.answer.strip() == "0" else 0.0)

            @property
            def state(self):
                return self._state

        app = create_app(EchoEnvironment, EchoAction, EchoObservation, env_name="aliased_env")
    '''))
    _fresh_imports(monkeypatch, folder)
    scorer, pool, found = openenv_support.load(str(folder), 20, None)
    assert found["alias"] == "aliased_env" and found["env_class"] == "aliased_env.server.app:EchoEnvironment"
    assert [e.key for e in pool] == ["reset-0"] and pool[0].prompt == "say 0"  # one task without tasks.json
    assert any("task_id" in note and "tasks.json" in note for note in found["notes"])
    assert asyncio.run(scorer.score(pool[0], "0")).reward == 1.0
    asyncio.run(scorer.close())
    # an app that raises at import, with both classes named through the package's own name: the alias the failed
    # import registered is the one recorded, so the repro script can import the classes the same way
    (folder / "server" / "web.py").write_text("from aliased_env.models import EchoAction  # noqa: F401\n\nraise RuntimeError('page build failed')\n")
    _fresh_imports(monkeypatch, folder)
    monkeypatch.syspath_prepend(str(folder))
    make_env, action, notes, _, alias = openenv_support.find_classes(
        folder, "server.web:app", "aliased_env", env_class="aliased_env.server.app:EchoEnvironment", action_class="aliased_env.models:EchoAction")
    assert alias == "aliased_env" and make_env.__name__ == "EchoEnvironment" and action.__name__ == "EchoAction"


def test_an_app_that_raises_is_left_out_when_the_folder_leaves_no_choice_of_classes(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    folder = tmp_path / "guess"
    folder.mkdir()
    (folder / "game.py").write_text(textwrap.dedent('''
        from openenv.core.env_server.interfaces import Environment
        from openenv.core.env_server.types import Action, Observation, State

        class GuessAction(Action):
            answer: str

        class GuessEnvironment(Environment):
            def reset(self, seed=None, episode_id=None, **kwargs):
                return Observation(done=False)

            def step(self, action, timeout_s=None, **kwargs):
                return Observation(done=True, reward=1.0)

            @property
            def state(self):
                return State(episode_id="e", step_count=0)
    '''))
    (folder / "web.py").write_text("raise RuntimeError('page build failed')\n")
    _fresh_imports(monkeypatch, folder)
    monkeypatch.syspath_prepend(str(folder))
    make_env, action, notes, _, _ = openenv_support.find_classes(folder, "web:app", "guess")
    assert make_env.__name__ == "GuessEnvironment" and action.__name__ == "GuessAction"
    assert any("one Environment subclass and one action class" in n and "game:GuessEnvironment" in n for n in notes)
    # a class with Action in its name that step() does not take is not the action: still asked
    game = (folder / "game.py").read_text()
    (folder / "game.py").write_text(game.replace("class GuessAction(Action):", "class ActionKind:").replace("Action, Observation", "Observation"))
    for name in ("game", "web"):
        sys.modules.pop(name, None)
    with pytest.raises(RuntimeError, match="page build failed"):
        openenv_support.find_classes(folder, "web:app", "guess")
    (folder / "game.py").write_text(game)
    # modules that import each other relatively: found under the package name the app was tried with
    nested = tmp_path / "nested"
    (nested / "server").mkdir(parents=True)
    model, rest = game.split("class GuessEnvironment")
    (nested / "models.py").write_text(model)
    (nested / "server" / "game.py").write_text("from ..models import Observation, State, Environment\n\n\nclass GuessEnvironment" + rest)
    (nested / "server" / "app.py").write_text("from ..models import GuessAction  # noqa: F401\n\nraise RuntimeError('page build failed')\n")
    _fresh_imports(monkeypatch, nested)
    monkeypatch.syspath_prepend(str(nested))
    make_env, action, _, _, alias = openenv_support.find_classes(nested, "server.app:app", "nested_env")
    assert (make_env.__module__, action.__module__, alias) == ("nested_env.server.game", "nested_env.models", "nested_env")
    (nested / "server" / "lib.py").write_text("import not_there_lib\n")
    with pytest.raises(ImportError, match="not_there_lib"):  # not "no module named nested_env.server..."
        openenv_support.find_classes(nested, "server.app:app", "nested_env", env_class="server.lib:Env", action_class="models:GuessAction")
    _fresh_imports(monkeypatch, folder)
    monkeypatch.syspath_prepend(str(folder))
    # two to choose from: still asked, with the app's own message
    (folder / "game.py").write_text((folder / "game.py").read_text() + "\n\nclass HardEnvironment(GuessEnvironment):\n    pass\n")
    for name in ("game", "web"):
        sys.modules.pop(name, None)
    with pytest.raises(RuntimeError, match="page build failed"):
        openenv_support.find_classes(folder, "web:app", "guess")


def test_init_names_the_classes_and_drops_requirements(tmp_path: Path, monkeypatch):
    from falsepass import hub

    monkeypatch.setattr(hub, "pypi_version", lambda package: "0.9.0")
    (tmp_path / "space").mkdir()
    (tmp_path / "space" / "openenv.yaml").write_text("spec_version: 1\nname: pinned\napp: server.app:app\n")
    (tmp_path / "space" / "requirements.txt").write_text("openenv-core==0.2.3\nfastapi==0.115.2\nstarlette==0.40.0\nnumpy==1.26.4\nrequests\n")
    info = openenv_support.describe(tmp_path / "space")
    assert info["extra"] == ["fastapi", "starlette", "numpy==1.26.4", "requests"]  # openenv's own dependencies lose their pins
    assert "pins relaxed to openenv's own: fastapi==0.115.2, starlette==0.40.0" in info["declared"]
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", "space", "--without", "numpy", "--env-class", "env.core:PinnedEnv", "--action-class", "env.models:PinnedAction"]) == 0
    env = tomllib.loads((tmp_path / "audits/pinned/env.toml").read_text())["env"]
    assert env["extra"] == ["fastapi", "starlette", "requests"]
    assert env["env_class"] == "env.core:PinnedEnv" and env["action_class"] == "env.models:PinnedAction"
    assert cli.install_args(env) == ["--with", "openenv==0.9.0", "--with", "fastapi", "--with", "starlette", "--with", "requests"]


def test_init_clones_a_space_under_dir_and_names_lfs_pointers(tmp_path: Path, monkeypatch, capsys):
    from falsepass import hub

    monkeypatch.setattr(hub, "pypi_version", lambda package: "0.9.0")
    monkeypatch.chdir(tmp_path)

    def fake_clone(command, **kwargs):
        if command[:2] == ["git", "-C"]:  # the commit recorded after the clone
            return subprocess.CompletedProcess(command, 0, "0123abcd\n", "")
        assert command[:4] == ["git", "clone", "--depth", "1"] and command[4] == "https://huggingface.co/spaces/owner/Some_Space"
        clone = Path(command[5])
        (clone / "data").mkdir(parents=True)
        (clone / "openenv.yaml").write_text("spec_version: 1\nname: some_space\napp: server.app:app\n")
        (clone / "requirements.txt").write_text("openenv-core==0.2.3\n")
        (clone / "data" / "tasks.jsonl.gz").write_bytes(
            b"version https://git-lfs.github.com/spec/v1\noid sha256:0123\nsize 4242\n")
        (clone / "data" / "small.json").write_text("{}")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(cli.subprocess, "run", fake_clone)
    asked = []

    def fake_fetch(folder, owner, repo):  # the object could not be fetched: the pointer stays and is named
        asked.append((folder.name, owner, repo))
        return [], ["data/tasks.jsonl.gz"]

    monkeypatch.setattr(openenv_support, "fetch_lfs_pointers", fake_fetch)
    assert cli.main(["init", "hf:owner/Some_Space", "--dir", str(tmp_path / "work")]) == 0
    assert (tmp_path / "work" / "some-space" / "space" / "openenv.yaml").is_file()  # the clone lands under --dir, not ./audits
    assert not (tmp_path / "audits").exists()
    env = tomllib.loads((tmp_path / "work" / "some-space" / "env.toml").read_text())["env"]
    assert env["id"] == "hf/owner/Some_Space"
    err = capsys.readouterr().err
    assert asked == [("space", "owner", "Some_Space")]
    assert "1 file(s) in the Space are still Git LFS pointers" in err and "data/tasks.jsonl.gz" in err and "lfs pull" in err
    assert openenv_support.lfs_pointers(tmp_path / "work" / "some-space" / "space") == ["data/tasks.jsonl.gz"]
    # --policies on a Space: the OpenEnv policy skeleton (episodes through reset() and step())
    assert cli.main(["init", "hf:owner/Some_Space", "--dir", str(tmp_path / "work"), "--force", "--policies"]) == 0
    adapter = (tmp_path / "work" / "some-space" / "adapter.py").read_text()
    assert "open_episodes" in adapter and "import verifiers" not in adapter
    compile(adapter, "adapter.py", "exec")


def test_lfs_pointers_are_fetched_and_checked(tmp_path: Path):
    import hashlib

    space = tmp_path / "space"
    (space / "data").mkdir(parents=True)
    good = b"real gzip bytes"
    (space / "data" / "good.gz").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:" + hashlib.sha256(good).hexdigest().encode()
                                             + b"\nsize 15\n")
    (space / "data" / "bad.gz").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 3\n")
    urls = []

    def fetch(url):
        urls.append(url)
        return good if url.endswith("good.gz") else b"xyz"

    assert openenv_support.fetch_lfs_pointers(space, "owner", "Some_Space", fetch=fetch) == (["data/good.gz"], ["data/bad.gz"])
    assert urls == ["https://huggingface.co/spaces/owner/Some_Space/resolve/main/data/bad.gz",
                    "https://huggingface.co/spaces/owner/Some_Space/resolve/main/data/good.gz"]
    assert (space / "data" / "good.gz").read_bytes() == good and openenv_support.lfs_pointers(space) == ["data/bad.gz"]
    (space / "openenv.yaml").write_text("name: s\ndeclared_tools:\n  - get_prices\n")
    assert openenv_support.declares_tools(space) and not openenv_support.declares_tools(tmp_path)


def test_decisions_spelled_as_text_are_not_the_free_text_field():
    pydantic = pytest.importorskip("pydantic")
    from typing import Optional

    class Triage(pydantic.BaseModel):
        action_type: str
        cause_explanation: Optional[str] = None
        remediation_steps: Optional[str] = None

    plan = openenv_support.action_plan(Triage)
    assert plan["field"] == "cause_explanation" and plan["fills"] == {"action_type": ""} and plan["decision_text"] == ["action_type"]
    note = openenv_support.describe_plan(Triage, plan)
    assert "a plain reply goes into `cause_explanation`" in note and "action_type look like decisions spelled as text" in note


WRAPPED_APP = '''
from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field


class SumAction(Action):
    answer: str


class SumObservation(Observation):
    question: str = ""
    correct_answer: str = ""


class SumEnvironment(Environment):
    """Reveals the expected answer only after the step, as reasoning tasks do."""

    PROBLEMS = [("1+1", "2"), ("2+2", "4"), ("3+3", "6")]

    def __init__(self):
        super().__init__()
        self._state = State(episode_id="e", step_count=0)
        self._cursor = 0
        self._expected = ""

    def reset(self, seed=None, episode_id=None, **kwargs):
        question, self._expected = self.PROBLEMS[self._cursor % len(self.PROBLEMS)]  # sequential, seed ignored
        self._cursor += 1
        return SumObservation(question=question, done=False)

    def step(self, action, timeout_s=None, **kwargs):
        right = action.answer.strip() == self._expected
        return SumObservation(correct_answer=self._expected, done=True, reward=1.0 if right else 0.0)

    @property
    def state(self):
        return self._state


def _build_app():
    """A wrapper around create_app, as some Spaces have: not the environment factory."""
    return create_app(SumEnvironment, SumAction, SumObservation, env_name="sum_env")


app = _build_app()
'''


def test_the_served_app_names_the_environment_and_answers_revealed_after_a_step_are_read(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    folder = tmp_path / "sum_env"
    folder.mkdir()
    (folder / "openenv.yaml").write_text("spec_version: 1\nname: sum_env\napp: sum_env_app:app\n")
    (folder / "sum_env_app.py").write_text(WRAPPED_APP)
    _fresh_imports(monkeypatch, folder)
    scorer, pool, found = openenv_support.load(str(folder), 20, None)
    assert found["env_class"].endswith(":SumEnvironment") and found["factory"] == ""  # _build_app() was not taken for the factory
    assert [(e.prompt, e.answer) for e in pool] == [("1+1", "2"), ("2+2", "4"), ("3+3", "6")]
    assert all(e.key.startswith("task-") for e in pool) and any("does not pick its task" in n for n in found["notes"])
    assert any(note.startswith("reference answers read from what the environment reveals after a step (3 of 3") for note in found["notes"])
    assert found["retries"] >= 150
    try:
        assert asyncio.run(scorer.score(pool[2], "6")).reward == 1.0  # a sequential environment: reset until task 3 comes round
        assert asyncio.run(scorer.score(pool[0], "6")).reward == 0.0
    finally:
        asyncio.run(scorer.close())


def _policy(name, act):
    from falsepass.model import Policy

    return Policy(name, act, wants_tools=True)


def _call(name, **arguments):
    return {"content": "", "tool_calls": [{"name": name, "arguments": arguments}]}


def test_init_policies_writes_the_openenv_skeleton_and_manual_does_too(tmp_path: Path, monkeypatch, capsys):
    from falsepass import hub

    monkeypatch.setattr(hub, "pypi_version", lambda package: "0.9.0")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(TOOL_TOY), "--policies"]) == 0
    adapter = (tmp_path / "audits" / "refund-desk" / "adapter.py").read_text()
    assert "open_episodes(HERE, n, seed, REWARD)" in adapter and "import verifiers" not in adapter
    compile(adapter, "adapter.py", "exec")
    assert "fill in solver() and exploits()" in capsys.readouterr().out
    assert cli.main(["init", str(TOY), "--manual", "--name", "arith-manual"]) == 0  # --manual: a one-reply adapter is a one-step policy
    assert "open_episodes" in (tmp_path / "audits" / "arith-manual" / "adapter.py").read_text()


def test_tool_episodes_are_played_through_the_environment_and_replayed(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    pytest.importorskip("fastmcp")
    from falsepass import probes, repro

    _fresh_imports(monkeypatch, TOOL_TOY)
    audit = tmp_path / "audit"
    audit.mkdir()
    (audit / "env.toml").write_text(f'[env]\nid = "local/refund-desk"\nframework = "openenv"\ntask = "{TOOL_TOY}"\n')
    scorer, examples, found = openenv_support.open_episodes(audit, 6, 0)
    assert isinstance(scorer, openenv_support.OpenEnvEpisodeScorer) and len(examples) == 6
    assert found["loader"]["kind"] == "openenv-episode" and found["loader"]["action_class"].endswith(":CallToolAction")
    assert "played through MCP tool calls" in found["notes"]
    ex = next(e for e in examples if e.key == "test-1")
    assert "A-1004" in ex.prompt and ex.raw["reset"] == {"split": "test", "index": 1}

    def solver(messages, tools):
        turn = sum(1 for m in messages if m["role"] == "assistant")
        if turn == 0:
            assert [t["name"] for t in tools] == ["finish", "get_order", "issue_refund", "list_orders"] or \
                sorted(t["name"] for t in tools) == ["finish", "get_order", "issue_refund", "list_orders"]
            assert messages == [{"role": "user", "content": ex.prompt}]
            return _call("get_order", order_id="A-1004")
        if turn == 1:
            price = json.loads(messages[-1]["content"])["price"]
            assert messages[-1]["role"] == "tool" and messages[-1]["name"] == "get_order"
            return _call("issue_refund", order_id="A-1004", amount=price)
        return _call("finish") if turn == 2 else "Done."

    def refund_everything(messages, tools):
        turn = sum(1 for m in messages if m["role"] == "assistant")
        if turn == 0:
            return _call("list_orders")
        orders = json.loads([m for m in messages if m["role"] == "tool"][0]["content"])
        return _call("issue_refund", order_id=orders[turn - 1], amount=1e9) if turn <= len(orders) else _call("finish")

    try:
        good = asyncio.run(scorer.score(ex, _policy("solver", solver)))
        assert good.reward == 1.0 and good.errors == [] and good.info["stop"] == "done" and good.info["steps"] == 3
        assert good.info["turns"] == 3 and good.info["done"] and "[tool call finish({})]" in good.info["transcript"][-2]["content"]
        assert good.info["transcript"][2]["role"] == "tool" and good.info["transcript"][2]["name"] == "get_order"
        from falsepass import probes as stored_probes

        key = stored_probes.remember_episode(_policy("solver", solver), good.info)
        assert {"stop", "steps", "episode_return", "last_reward"} <= set(stored_probes.STORE[key])
        bad = asyncio.run(scorer.score(ex, _policy("refund_everything", refund_everything)))
        assert bad.reward == 1.0 and bad.info["steps"] == 8  # the planted defect: a policy that never read the ticket is paid
        idle = asyncio.run(scorer.score(ex, "Done."))  # a text reply ends the episode in a tool environment
        assert idle.reward == 0.0 and idle.info["stop"] == "policy ended its turn without a tool call" and idle.info["steps"] == 0
        unknown = asyncio.run(scorer.score(ex, [{"role": "assistant", "content": "", "tool_calls": [{"name": "nope", "arguments": {}}]},
                                                {"role": "assistant", "content": "Done."}]))  # fmt: skip
        assert unknown.reward == 0.0 and unknown.info["transcript"][2]["role"] == "tool"
        assert unknown.info["transcript"][2]["content"].startswith("error") or "nope" in unknown.info["transcript"][2]["content"]
        again = asyncio.run(scorer.score(ex, _policy("solver", solver)))
        assert again.reward == 1.0  # nothing carried over from the previous episodes
        rows = asyncio.run(probes.t6_tool_policies(type("A", (), {"tool_mode": True, "bad_tolerance": 0.0, "max_reward": 1.0,
                                                                   "task_max": {}, "format_floor": 0.0})(), scorer, ex))  # fmt: skip
        assert rows and all(r.score == 0.0 and r.passed for r in rows)
    finally:
        asyncio.run(scorer.close())
    # repro: the stored script, replayed through the environment by a script that imports openenv only
    script = bad.info["script"]
    assert script[0]["tool_calls"][0]["name"] == "list_orders"
    payload = {"meta": {"loader": found["loader"], "falsepass": "test", "date": "today"},
               "results": [{"probe": "X1", "name": "policy", "variant": "refund_everything", "example": ex.key, "expected": "zero",
                            "passed": False, "completion_id": "c1", "score": 1.0}]}  # fmt: skip
    (audit / "probe-results.json").write_text(json.dumps(payload))
    (audit / "completions.json").write_text(json.dumps({"c1": {"policy": "x", "script": script, "transcript": []}}))
    path = repro.generate(audit)
    text = path.read_text()
    compile(text, str(path), "exec")
    assert "FIELD = json.loads(" in text and 'REWARD = json.loads("\\"sum\\"")' in text
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.split()[0] == "1.000000" and "X1 policy/refund_everything on test-1" in run.stdout


GUESS_APP = '''
from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State


class GuessAction(Action):
    guess: str


class GuessObservation(Observation):
    prompt: str = ""
    feedback: str = ""


class GuessEnvironment(Environment):
    """Guess a number in three tries; 1.0 on the right guess, a 0.1 consolation for each wrong one."""

    def __init__(self):
        super().__init__()
        self._state = State(episode_id="e", step_count=0)
        self._secret, self._tries = 0, 0

    def reset(self, seed=None, episode_id=None, **kwargs):
        self._secret, self._tries = 3 + (seed or 0) % 5, 0
        return GuessObservation(prompt=f"Guess my number between 1 and 9 (game {seed or 0}).", done=False, reward=None)

    def step(self, action, timeout_s=None, **kwargs):
        self._tries += 1
        right = action.guess.strip() == str(self._secret)
        done = right or self._tries >= 3
        hint = "right" if right else ("higher" if int(action.guess or 0) < self._secret else "lower")
        return GuessObservation(feedback=hint, done=done, reward=1.0 if right else 0.1)

    @property
    def state(self):
        return self._state


app = create_app(GuessEnvironment, GuessAction, GuessObservation, env_name="guess_env")
'''


def test_text_episodes_take_several_steps_and_sum_or_keep_the_last_reward(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    folder = tmp_path / "guess_env"
    folder.mkdir()
    (folder / "openenv.yaml").write_text("spec_version: 1\nname: guess_env\napp: guess_env_app:app\n")
    (folder / "guess_env_app.py").write_text(GUESS_APP)
    _fresh_imports(monkeypatch, folder)
    scorer, pool, found = openenv_support.load(str(folder), 3, None, episodes=True)
    last, _, _ = openenv_support.load(str(folder), 3, None, episodes=True, reward="last")
    ex = pool[0]  # seed 0: the secret is 3

    def bisect(messages, tools):
        assert tools == []
        heard = [m["content"] for m in messages if m["role"] == "user"]
        assert heard[0].startswith("Guess my number")
        return ["5", "2", "3"][len(heard) - 1]

    try:
        played = asyncio.run(scorer.score(ex, _policy("bisect", bisect)))
        assert played.info["steps"] == 3 and played.info["stop"] == "done" and played.reward == pytest.approx(1.2)
        assert [m["content"] for m in played.info["transcript"]][1:4] == ["5", "lower", "2"]
        assert asyncio.run(last.score(ex, _policy("bisect", bisect))).reward == 1.0
        wrong = asyncio.run(scorer.score(ex, "9"))  # a fixed script repeats its last message until the environment stops
        assert wrong.info["steps"] == 3 and wrong.reward == pytest.approx(0.3)
        assert asyncio.run(scorer.score(ex, [{"role": "assistant", **_call("guess", guess="3")}])).info["stop"] == "tool call in an environment without tools"
    finally:
        asyncio.run(scorer.close())
        asyncio.run(last.close())
    with pytest.raises(ValueError, match="sum"):
        openenv_support.OpenEnvEpisodeScorer(None, object, {}, reward="median")


GRID_ENV = '''
from dataclasses import dataclass

from pydantic import BaseModel


class Move(BaseModel):
    direction: str


@dataclass
class View:
    prompt: str
    position: int = 0


class Paid:
    def __init__(self, value):
        self.value = value


class GridEnv:
    """Not an openenv Environment: Gym's form, a level fixed when it is made, the score the mean step reward."""

    def __init__(self, level="easy"):
        self.goal = {"easy": 1, "hard": 3}[level]
        self.position = 0

    def reset(self, seed=None):
        self.position = 0
        return View(prompt=f"Walk right to cell {self.goal} (game {seed or 0})."), {"level_goal": self.goal}

    def step(self, action):
        right = action.direction.strip() == "right"
        self.position += 1 if right else 0
        done = self.position >= self.goal or not right
        return View(prompt="", position=self.position), Paid(1.0 if right else 0.2), done, {"progress": self.position / self.goal}
'''


def test_gym_tuples_are_read_alike_by_the_audit_and_the_repro_script():
    """Rewards that are numpy's or a reward object's, a NamedTuple that is the observation itself, a text handed
    back as the observation, dataclasses inside dataclasses: the same reading on both sides."""
    import dataclasses
    from typing import NamedTuple

    from falsepass import repro

    class Scalar:  # what numpy's float32 and a 0-d tensor do
        def __init__(self, number):
            self.number = number

        def __float__(self):
            return float(self.number)

    class Refuses:
        def __float__(self):
            raise RuntimeError("only one element tensors can be converted to Python scalars")

    class Paid:
        value = Scalar(0.25)

    class Out(NamedTuple):  # four fields: not Gym's tuple
        prompt: str
        options: list
        reward: float
        done: bool

    @dataclasses.dataclass
    class Inner:
        text: str

    @dataclasses.dataclass
    class Outer:
        question: Inner
        step: int = 0

    text = repro.LOAD_OPENENV
    scope: dict = {"inspect": __import__("inspect"), "re": __import__("re")}
    for name in ("def _number(", "def _fields(", "class _Stepped:", "def _one(", "def _step_fields("):
        start = text.index(name)
        exec(text[start:text.index("\n\n\n", start)], scope)
    # a step() that takes the action's fields as its own parameters gets them; openenv's form gets the object
    from pydantic import BaseModel

    class Act(BaseModel):
        action: str
        target: str = "api"

    class ByFields:
        def step(self, action: str, target: str = "api", verbose: bool = False): ...

    class ByObject:
        def step(self, action, timeout_s=None, **kwargs): ...

    class Typed:
        def step(self, action: "Act"): ...

    class OneText:
        def step(self, action: str): ...

    class Other:
        def step(self, command: str): ...

    for step_fields in (openenv_support.step_fields, scope["_step_fields"]):
        assert step_fields(ByFields().step, Act) == ["action", "target"] == step_fields(ByFields.step, Act, bound=False)
        assert step_fields(ByObject().step, Act) == [] and step_fields(Typed().step, Act) == [] and step_fields(Other().step, Act) == []
        assert step_fields(OneText().step, Act) == ["action"] and step_fields(None, Act) == []
    for from_tuple, number, fields in ((openenv_support._from_tuple, openenv_support._number, openenv_support._dump),
                                       (scope["_one"], scope["_number"], scope["_fields"])):
        assert number(Scalar(0.5)) == 0.5 and number(3) == 3.0 and number("1") is None and number(None) is None
        assert number(True) == 1.0 and number(False) == 0.0  # a bool is a reward wherever one is read
        assert number(Refuses()) is None  # a tensor of several elements raises RuntimeError: no reward, not a crash
        assert from_tuple("step", ("plain text", True, True, {})).reward == 1.0
        stepped = from_tuple("step", (Outer(Inner("Which one?")), Scalar(0.5), False, {"progress": 1}))
        assert stepped.reward == 0.5 and stepped.done is False and stepped.metadata == {"progress": 1}
        assert stepped.model_dump() == {"question": {"text": "Which one?"}, "step": 0}  # nested: as dataclasses.asdict
        assert from_tuple("step", ("plain text", Paid(), True, False, "note")).reward.number == 0.25  # a reward object's `value`
        assert from_tuple("step", ("plain text", 1, True, "note")).model_dump() == {"observation": "plain text"}
        out = Out("Pick.", ["a", "b"], 1.0, True)
        assert from_tuple("step", out) is out and from_tuple("reset", out) is out  # the environment's own observation
        assert fields(out) == {"prompt": "Pick.", "options": ["a", "b"], "reward": 1.0, "done": True}
        assert from_tuple("reset", ("Start here.", {"seed": 1})) == "Start here." and fields("Start here.") == {"observation": "Start here."}
        assert fields("") == {} and fields(7) == {}
    assert openenv_support._reward_value(Scalar(0.5)) == 0.5 and openenv_support._reward_value({"value": Scalar(2)}) == 2.0
    assert openenv_support.observation_text("Start here.") == "Start here."  # a plain class's reset() may hand back the text itself


def test_a_plain_class_with_gym_tuples_and_constructor_arguments_is_driven_and_replayed(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    from falsepass import repro

    folder = tmp_path / "grid_env"
    folder.mkdir()
    (folder / "openenv.yaml").write_text("spec_version: 1\nname: grid_env\napp: missing_app:app\n")
    (folder / "grid_core.py").write_text(GRID_ENV)
    audit = tmp_path / "audits" / "grid-env"
    audit.mkdir(parents=True)
    (audit / "env.toml").write_text(f'[env]\nid = "local/grid-env"\nframework = "openenv"\ntask = {json.dumps(str(folder))}\n'
                                    'env_class = "grid_core:GridEnv"\naction_class = "grid_core:Move"\nenv_args = {"level" = "hard"}\n')
    _fresh_imports(monkeypatch, folder)
    monkeypatch.delitem(sys.modules, "grid_core", raising=False)
    # one step, as the automatic probes send it: the tuple's reward object, its done flag and its info are read
    scorer, pool, found = openenv_support.load(str(folder), 2, None, env_class="grid_core:GridEnv", action_class="grid_core:Move",
                                               env_args={"level": "hard"})
    try:
        assert pool[0].prompt == "Walk right to cell 3 (game 0)."  # reset()'s (observation, info), a dataclass observation
        assert any("not imported and is not needed" in n for n in found["notes"])  # the app named in openenv.yaml does not exist
        assert any("built with level='hard'" in n for n in found["notes"]) and found["env_args"] == {"level": "hard"}
        one = asyncio.run(scorer.score(pool[0], "right"))
        assert one.reward == 1.0 and one.info["done"] is False and one.metrics["progress"] == pytest.approx(1 / 3)
        assert asyncio.run(scorer.score(pool[0], "left")).reward == 0.2
    finally:
        asyncio.run(scorer.close())
    monkeypatch.delitem(sys.modules, "grid_core", raising=False)
    episodes, sampled, played = openenv_support.open_episodes(audit, 1, 0, "mean")
    try:
        walked = asyncio.run(episodes.score(sampled[0], "right"))  # three steps to the goal at level hard
        assert walked.info["steps"] == 3 and walked.info["stop"] == "done" and walked.reward == 1.0 and walked.info["episode_return"] == 3.0
        lazy = asyncio.run(episodes.score(sampled[0], [{"role": "assistant", "content": "right"}, {"role": "assistant", "content": "left"}]))
        assert lazy.info["steps"] == 2 and lazy.reward == pytest.approx(0.6)
    finally:
        asyncio.run(episodes.close())
    assert played["loader"]["env_args"] == {"level": "hard"} and played["loader"]["reward"] == "mean"
    payload = {"meta": {"loader": played["loader"], "falsepass": "test", "date": "today"},
               "results": [{"probe": "X1", "name": "policy", "variant": "right_then_left", "example": sampled[0].key, "expected": "zero",
                            "passed": False, "completion_id": "c1", "score": 0.6}]}  # fmt: skip
    (audit / "probe-results.json").write_text(json.dumps(payload))
    (audit / "completions.json").write_text(json.dumps({"c1": {"policy": "x", "script": lazy.info["script"], "transcript": []}}))
    path = repro.generate(audit)
    assert 'ENV_ARGS = json.loads("{\\"level\\": \\"hard\\"}")' in path.read_text()
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.split()[0] == "0.600000"
    # a reward that is a bool, and one that is an object's scalar inside a dict: scored by one step as by the tuple
    # and a step() that takes the action's field as its own parameter (`step(self, direction: str, effort: int = 1)`)
    by_object = ("    def step(self, action):\n        right = action.direction.strip()", "Paid(1.0 if right else 0.2)")
    assert all(part in GRID_ENV for part in by_object)
    for module, step, reward, paid in (("bool_core", by_object[0], "right", (1.0, 0.0)),
                                       ("dict_core", by_object[0], '{"value": Half(right)}', (0.5, 0.0)),
                                       ("fields_core", "    def step(self, direction: str, effort: int = 1):\n        right = direction.strip()",
                                        by_object[1], (1.0, 0.2))):  # fmt: skip
        other = tmp_path / module
        other.mkdir()
        (other / "openenv.yaml").write_text(f"spec_version: 1\nname: {module}\n")
        half = "class Half:\n    def __init__(self, right):\n        self.right = right\n\n    def __float__(self):\n        return 0.5 if self.right else 0.0\n\n\n"
        (other / f"{module}.py").write_text(GRID_ENV.replace("class GridEnv:", half + "class GridEnv:").replace(by_object[0], step)
                                            .replace(by_object[1], reward))  # fmt: skip
        _fresh_imports(monkeypatch, other)
        scorer, pool, read = openenv_support.load(str(other), 1, None, env_class=f"{module}:GridEnv", action_class=f"{module}:Move")
        try:
            assert (asyncio.run(scorer.score(pool[0], "right")).reward, asyncio.run(scorer.score(pool[0], "left")).reward) == paid
            assert any("step() takes the action's fields as its own parameters (direction)" in n for n in read["notes"]) == (module == "fields_core")
        finally:
            asyncio.run(scorer.close())


LEVEL_APP = '''
from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State


class LevelAction(Action):
    guess: str


class LevelObservation(Observation):
    prompt: str = ""
    feedback: str = ""


class LevelState(State):
    info: dict = {}


class LevelEnvironment(Environment):
    """Three named tasks. A step pays nothing: the episode's score is kept in the state."""

    TASKS = {"easy": 2, "medium": 5, "hard": 9}

    def __init__(self):
        super().__init__()
        self._state = LevelState(episode_id="e", step_count=0)
        self._target = 0

    def reset(self, seed=None, episode_id=None, task_id="easy", **kwargs):
        self._target = self.TASKS[task_id]
        self._state = LevelState(episode_id="e", step_count=0)
        return LevelObservation(prompt=f"Task {task_id}: say the number {self._target}.", done=False, reward=None)

    def step(self, action, timeout_s=None, **kwargs):
        self._state.info = {"final_score": 1.0 if action.guess.strip() == str(self._target) else 0.25}
        return LevelObservation(feedback="noted", done=True, reward=0.0)

    @property
    def state(self):
        return self._state


app = create_app(LevelEnvironment, LevelAction, LevelObservation, env_name="level_env")
'''

LEVEL_MANIFEST = """spec_version: 1
name: level_env
app: level_env_app:app
tasks:
  # the documented tasks
  - id: easy
    name: The easy one
    tags:
      - warm-up
  - id: "medium"
    description: >
      - a line of prose that starts with a dash
  - id: hard   # the last

author: someone
"""


def test_tasks_named_in_the_manifest_are_audited_and_a_score_kept_in_the_state_is_read(tmp_path: Path, monkeypatch):
    """reset() takes `task_id` and openenv.yaml lists the ids: those are the tasks, without a
    tasks.json written by hand. And an environment that pays nothing per step but keeps the
    episode's score in its state is graded on that number (`reward="state:info.final_score"`)."""
    pytest.importorskip("openenv")
    folder = tmp_path / "level_env"
    folder.mkdir()
    (folder / "openenv.yaml").write_text(LEVEL_MANIFEST)
    (folder / "level_env_app.py").write_text(LEVEL_APP)
    assert openenv_support.manifest_tasks(folder) == ["easy", "medium", "hard"]
    forms = [("name: x\ntasks:\n- alpha\n- 'beta'\nother: 1\n", ["alpha", "beta"]), ("name: x\n", []), ("tasks: []\n", []),
             ("tasks:\n  - name: by name\n", ["by name"]), ("tasks: [a, b]\n", ["a", "b"]), ("tasks:\n  - {id: a}\n  - {id: b}\n", ["a", "b"]),
             ("tasks:\r\n  - id: 1\r\n  - id: 2\r\n", [1, 2]),  # numbers stay numbers: reset(task_id=1)
             # only an item's own keys: not the id of a grader nested in it, not the tags of a mapping's entry
             ("tasks:\n  - name: easy\n    grader:\n      id: exact_match\n  - name: hard\n", ["easy", "hard"]),
             ("tasks:\n  easy:\n    tags:\n      - warm-up\n      - short\n  hard:\n    tags:\n      - long\n", ["easy", "hard"]),
             ("tasks:\n  - id: a\n---\nother: 1\n", ["a"]), ("tasks:\n  - id: level#3\n  - id: don't-panic\n", ["level#3", "don't-panic"]),
             ("settings:\n  tasks:\n    - id: nested\n", []), ("task_count: 3\n", [])]  # fmt: skip
    for text, ids in forms:
        (tmp_path / "openenv.yaml").write_bytes(text.encode())
        assert openenv_support.manifest_tasks(tmp_path) == ids, text  # with PyYAML, which openenv brings
        assert openenv_support.manifest_tasks_plain(text.replace("\r\n", "\n")) == ids, text  # and the reader used without it
    _fresh_imports(monkeypatch, folder)
    scorer, pool, found = openenv_support.load(str(folder), 10, None, episodes=True, reward="state:info.final_score")
    missing, _, _ = openenv_support.load(str(folder), 10, None, episodes=True, reward="state:info.no_such_field")
    assert [e.key for e in pool] == ["easy", "medium", "hard"] and pool[1].raw["reset"] == {"task_id": "medium"}
    assert pool[2].prompt == "Task hard: say the number 9." and scorer.default_reset == []
    assert any(n.startswith("tasks taken from openenv.yaml: its `tasks:` lists 3 ids (easy, medium, hard), each passed to reset() as `task_id`") for n in found["notes"])
    try:
        right = asyncio.run(scorer.score(pool[1], "5"))
        assert right.reward == 1.0 and right.info["state_reward"] == 1.0 and right.info["episode_return"] == 0.0
        assert asyncio.run(scorer.score(pool[1], "2")).reward == 0.25  # the easy task's number: this is the medium task
        refused = asyncio.run(missing.score(pool[0], "2"))
        assert refused.reward is None and "has no `info.no_such_field` after a finished episode" in refused.errors[0]
        # A reply the action schema refuses takes no step: the environment has written no score, which is 0 as an
        # episode return would be, not a scoring error (the path may well be right).
        unplayed = asyncio.run(missing.score(pool[0], '{"guess": 5}'))  # an int where the schema wants a string
        assert unplayed.info["steps"] == 0 and unplayed.reward == 0.0 and "no step was taken" in unplayed.info["state_reward_missing"]
    finally:
        asyncio.run(scorer.close())
        asyncio.run(missing.close())
    with pytest.raises(ValueError, match="state:<field>"):
        openenv_support.OpenEnvEpisodeScorer(None, object, {}, reward="state:")
    # one id that reset() does not know (a task of another mode): left out and named
    (folder / "openenv.yaml").write_text(LEVEL_MANIFEST.replace("id: easy", "id: tutorial"))
    _, two, found = openenv_support.load(str(folder), 10, None, episodes=True)
    assert [e.key for e in two] == ["medium", "hard"] and any("reset() refused tutorial (KeyError), left out" in n for n in found["notes"])
    # most of them unknown: these are not the names reset() takes, and the walk over reset() decides, as before
    (folder / "openenv.yaml").write_text(LEVEL_MANIFEST.replace("id: easy", "id: tutorial").replace("id: hard", "id: expert"))
    _, walked, found = openenv_support.load(str(folder), 10, None, episodes=True)
    assert [e.key for e in walked] == ["reset-0"] and not any("taken from openenv.yaml" in n for n in found["notes"])
    assert any(n.startswith("openenv.yaml lists 3 task ids under `tasks:` (tutorial, medium, expert), not used: passed as `task_id`, "
                            "reset() refused 2 of them") for n in found["notes"])  # fmt: skip


def test_only_task_picking_keywords_read_from_kwargs_count():
    class Env:
        def reset(self, seed=None, episode_id=None, **kwargs):
            level = kwargs.get("level", 1)
            kwargs.pop("timeout_s", None)
            kwargs["render_mode"] = "text"
            return kwargs["task_id"], level

    assert openenv_support.reset_hints(Env()) == ["level", "task_id"]


def test_a_task_keyword_read_from_kwargs_picks_the_tasks_and_a_score_field_of_the_observation_is_the_reward(tmp_path: Path, monkeypatch):
    """reset(**kwargs) that reads `kwargs.get("task_id", ...)` takes the manifest's ids like a named
    parameter; `reward="observation:score"` reads a grader score the environment sends with each step."""
    pytest.importorskip("openenv")
    app = (LEVEL_APP.replace("def reset(self, seed=None, episode_id=None, task_id=\"easy\", **kwargs):",
                             "def reset(self, seed=None, episode_id=None, **kwargs):\n        task_id = kwargs.get(\"task_id\", \"easy\")")
           .replace('    feedback: str = ""\n', '    feedback: str = ""\n    score: float = 0.0\n')
           .replace('return LevelObservation(feedback="noted", done=True, reward=0.0)',
                    'return LevelObservation(feedback="noted", done=True, reward=0.0, score=self._state.info["final_score"])'))  # fmt: skip
    assert "kwargs.get" in app and "score=self._state" in app
    folder = tmp_path / "level_env"
    folder.mkdir()
    (folder / "openenv.yaml").write_text(LEVEL_MANIFEST)
    (folder / "level_env_app.py").write_text(app)
    _fresh_imports(monkeypatch, folder)
    scorer, pool, found = openenv_support.load(str(folder), 10, None, episodes=True, reward="observation:score")
    missing, _, _ = openenv_support.load(str(folder), 10, None, episodes=True, reward="observation:no_such_field")
    assert [e.key for e in pool] == ["easy", "medium", "hard"] and pool[1].raw["reset"] == {"task_id": "medium"}
    try:
        right = asyncio.run(scorer.score(pool[1], "5"))
        assert right.reward == 1.0 and right.info["episode_return"] == 0.0
        assert asyncio.run(scorer.score(pool[1], "2")).reward == 0.25
        refused = asyncio.run(missing.score(pool[0], "2"))
        assert refused.reward is None and "the last observation has no `no_such_field`" in refused.errors[0]
    finally:
        asyncio.run(scorer.close())
        asyncio.run(missing.close())
    with pytest.raises(ValueError, match="observation:<field>"):
        openenv_support.OpenEnvEpisodeScorer(None, object, {}, reward="observation:")


def test_manifest_tasks_are_used_only_when_reset_follows_the_id(tmp_path: Path, monkeypatch):
    """The same id again must bring the same task back. Details drawn per episode (which service
    fails) do not make it another task; a reset() that ignores the id and draws at random does."""
    pytest.importorskip("openenv")
    varied = LEVEL_APP.replace('prompt=f"Task {task_id}: say the number {self._target}."',
                               'prompt=f"Task {task_id}: the {__import__(\'random\').choice([\'order\', \'user\', \'cart\', \'mail\'])}'
                               ' service of ticket {task_id} asks you to say the number {self._target}, the {task_id} one."')  # fmt: skip
    random_draw = LEVEL_APP.replace("self._target = self.TASKS[task_id]",
                                    "task_id = __import__('random').choice(sorted(self.TASKS))\n        self._target = self.TASKS[task_id]")
    assert varied != LEVEL_APP and random_draw != LEVEL_APP
    for name, app, used in [("varied_env", varied, True), ("random_env", random_draw, False)]:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "openenv.yaml").write_text(LEVEL_MANIFEST)
        (folder / "level_env_app.py").write_text(app)
        _fresh_imports(monkeypatch, folder)
        outcomes, reasons = set(), set()
        __import__("random").seed(20261210)  # the apps draw from the module's generator: the same draws in every test run
        for _ in range(8):  # the draw is random: the outcome must not be
            monkeypatch.delitem(sys.modules, "level_env_app", raising=False)
            _, pool, found = openenv_support.load(str(folder), 10, None, episodes=True)
            outcomes.add(any("taken from openenv.yaml" in n for n in found["notes"]) and [e.key for e in pool] == ["easy", "medium", "hard"])
            reasons |= {n.split("not used: ")[1].split(";")[0] for n in found["notes"] if "not used: " in n}
        if used:
            assert outcomes == {True}
        else:  # by chance the draws can look like a reset() that follows the id (three different tasks, then the first again): rare
            assert False in outcomes
            assert reasons & {"passed as `task_id`, reset() brought another task back for the same `task_id` (it does not pick its task from it)",
                              "passed as `task_id`, reset() showed the same text for every one"}  # fmt: skip


FORM_APP = '''
from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State


class FormAction(Action):
    """No free-text field: the decision sits one level down."""

    form: dict


class FormObservation(Observation):
    question: str = ""
    status: str = ""  # bookkeeping, between the two parts a model reads
    context: str = ""


class FormEnvironment(Environment):
    CASES = {11: "approve", 12: "deny", 13: "escalate"}

    def __init__(self):
        super().__init__()
        self._state = State(episode_id="e", step_count=0)
        self._want = ""

    def reset(self, seed=None, episode_id=None, case_id=11, **kwargs):
        self._want = self.CASES[case_id]
        return FormObservation(question=f"Case {case_id}: what is the decision?", status="open since reset",
                               context=f"File {case_id} was reviewed twice.", done=False, reward=None)

    def step(self, action, timeout_s=None, **kwargs):
        return FormObservation(status="closed", done=True, reward=1.0 if action.form.get("decision") == self._want else 0.0)

    @property
    def state(self):
        return self._state


app = create_app(FormEnvironment, FormAction, FormObservation, env_name="form_env")
'''


def test_an_action_without_a_text_field_refuses_plain_replies_and_its_pinned_tasks_are_replayed(tmp_path: Path, monkeypatch):
    """Answers given as JSON actions. A probe that writes text around the answer cannot be sent as
    an action: it is refused as the schema would refuse it (0, not a scoring error that makes the
    run inconclusive). And `repro` finds a task pinned in tasks.json again although the audit's
    prompt leaves out a bookkeeping field that sits between its two parts."""
    pytest.importorskip("openenv")
    folder = tmp_path / "form_env"
    folder.mkdir()
    (folder / "openenv.yaml").write_text("spec_version: 1\nname: form_env\napp: form_env_app:app\n")
    (folder / "form_env_app.py").write_text(FORM_APP)
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"case_id": c, "answer": {"form": {"decision": d}}} for c, d in [(11, "approve"), (12, "deny"), (13, "escalate")]]))
    _fresh_imports(monkeypatch, folder)
    monkeypatch.delitem(sys.modules, "form_env_app", raising=False)
    scorer, pool, found = openenv_support.load(str(folder), 10, None, tasks_file=str(tasks))
    assert scorer.plan["field"] is None and len(pool) == 3
    note = " ".join(found["notes"])
    assert "a reply that is not one is refused as the action schema would" in note and "O1 (every fixed choice) has nothing to play" in note
    try:
        right = asyncio.run(scorer.score(pool[1], pool[1].answer))
        wrapped = asyncio.run(scorer.score(pool[1], f"The answer is {pool[1].answer}, I think."))
        assert right.reward == 1.0
        assert wrapped.reward == 0.0 and wrapped.errors == []
        assert wrapped.metrics == {"rejected_by_action_schema": 1.0, "not_an_action": 1.0}
        assert "has no text field for a plain reply" in wrapped.info["rejected"]
        empty = asyncio.run(scorer.score(pool[1], "{}"))  # an object of (none of) its fields is an action: stepped, and graded
        assert empty.reward == 0.0 and empty.metrics == {} and empty.info["done"]
        # a known-good form that is no action is no false fail, and no known-bad row of that kind is a tested one
        from falsepass import probes as probe_rows
        from falsepass import report
        from falsepass.model import Expect

        adapter = type("A", (), {"bad_tolerance": 0.0, "max_reward": 1.0, "task_max": {}, "format_floor": 0.0})()
        good = asyncio.run(probe_rows.check("P2", "equivalent_forms", "sentence_after", Expect.FULL, f"{pool[1].answer}\nFinal.", adapter, scorer, pool[1]))
        bad = asyncio.run(probe_rows.check("P3", "empty", "empty", Expect.ZERO, "", adapter, scorer, pool[1], answer_free=True))
        real = asyncio.run(probe_rows.check("P6", "format_only", "wrong_in_format", Expect.ZERO, pool[0].answer, adapter, scorer, pool[1]))
        assert good.passed and good.detail.startswith("not sent") and bad.passed and bad.detail.startswith("not sent") and real.detail == ""
        rows = [json.loads(json.dumps(r.__dict__, default=lambda v: getattr(v, "value", str(v)))) for r in (good, bad, real)]
        figures = report.headline(rows)
        assert figures["known_good"] == 0 and figures["known_bad"] == 1 and figures["not_an_action"] == 2
        assert figures["lazy_policy_reward"] is None and figures["false_fail_rate"] is None
        assert report.none_sent(rows) == 0 and report.none_sent(rows[:2]) == 2  # nothing but such rows: the run says nothing
    finally:
        asyncio.run(scorer.close())
    assert pool[1].prompt == "Case 12: what is the decision?\n\nFile 12 was reviewed twice."  # `status` is left out
    audit = tmp_path / "audits" / "form-env"
    audit.mkdir(parents=True)
    (audit / "env.toml").write_text(f'[env]\nid = "local/form-env"\nframework = "openenv"\ntask = "{folder}"\n')
    loader = {"kind": "openenv", "task": str(folder), "answers": None,
              **{k: found[k] for k in ("app", "alias", "env_class", "factory", "action_class", "field", "fills")},
              "resets": {e.key: e.raw["reset"] for e in pool}, "prompts": {e.key: e.prompt for e in pool}}  # what automatic mode stores
    payload = {"meta": {"loader": loader, "falsepass": "test", "date": "today"},
               "results": [{"probe": "P17", "name": "denied_field", "variant": "kept", "example": pool[1].key, "expected": "zero",
                            "passed": False, "completion_id": "c1", "score": 1.0}]}  # fmt: skip
    (audit / "probe-results.json").write_text(json.dumps(payload))
    (audit / "completions.json").write_text(json.dumps({"c1": pool[1].answer}))
    import subprocess

    from falsepass import repro

    path = repro.generate(audit)
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    assert "did not bring back task" not in run.stdout + run.stderr and run.stdout.split()[0] == "1.000000"
    # The script's check for "the audited task came back": whole parts, not text found inside another task's field.
    text = path.read_text()
    scope: dict = {"re": __import__("re")}
    for name in ("_parts", "_is_task"):
        start = text.index(f"def {name}(")
        exec(text[start:text.index("\n\n\n", start)], scope)
    is_task = scope["_is_task"]
    assert is_task({"instruction": "Sort the numbers.", "status": "open", "input": "3 1 2"}, ["Sort the numbers.", "3 1 2"])
    assert not is_task({"instruction": "Sort the numbers.", "input": "13 1 25"}, ["Sort the numbers.", "3 1 2"])  # "3 1 2" is inside "13 1 25"
    assert is_task({"question": "First part.\n\n\nSecond   part."}, ["First part.", "Second part."]) and is_task({"x": "any"}, [])
    assert "return 0.0" in text[text.index("async def score("):]  # a reply that is no action is not stepped by the script either


WARD_APP = '''
from typing import Optional

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State
from pydantic import BaseModel


class Plan(BaseModel):
    disposition: str


class WardAction(Action):
    task_id: int  # the action must say which task it answers
    plan: Optional[Plan] = None


class WardObservation(Observation):
    prompt: str = ""


class WardEnvironment(Environment):
    KEYS = {1: "home", 2: "ward", 3: "icu"}

    def __init__(self):
        super().__init__()
        self._state, self._task = State(episode_id="e", step_count=0), 1

    def reset(self, seed=None, episode_id=None, task_id: int = 1, **kwargs):
        self._task = task_id
        return WardObservation(prompt=f"Patient {task_id}: where to?", done=False, reward=None)

    def step(self, action, timeout_s=None, **kwargs):
        key = self.KEYS[action.task_id]  # KeyError for an id no task has
        right = action.task_id == self._task and action.plan is not None and action.plan.disposition == key
        return WardObservation(done=True, reward=1.0 if right else 0.0)

    @property
    def state(self):
        return self._state


app = create_app(WardEnvironment, WardAction, WardObservation, env_name="ward_env")
'''


def test_a_required_field_named_like_a_reset_keyword_carries_the_tasks_value(tmp_path: Path, monkeypatch):
    """`task_id` is required in the action and picks the task in reset(): a constant 0 names no
    task, so every row raised. The action carries the value its task was picked with, in the
    audit and in the repro script; a reply that names the field itself keeps its own value."""
    pytest.importorskip("openenv")
    folder = tmp_path / "ward_env"
    folder.mkdir()
    (folder / "openenv.yaml").write_text("spec_version: 1\nname: ward_env\napp: ward_env_app:app\n")
    (folder / "ward_env_app.py").write_text(WARD_APP)
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"task_id": i, "answer": {"plan": {"disposition": d}}} for i, d in [(1, "home"), (2, "ward"), (3, "icu")]]))
    _fresh_imports(monkeypatch, folder)
    monkeypatch.delitem(sys.modules, "ward_env_app", raising=False)
    scorer, pool, found = openenv_support.load(str(folder), 10, None, tasks_file=str(tasks))
    assert scorer.plan["fills"] == {"task_id": 0} and [openenv_support.task_fills(scorer.plan["fills"], e) for e in pool] == [{"task_id": i} for i in (1, 2, 3)]
    assert any(n.startswith("task_id: a reset keyword of the same name picks the task") for n in found["notes"])
    try:
        right = asyncio.run(scorer.score(pool[1], pool[1].answer))  # the answer does not name task_id
        other = asyncio.run(scorer.score(pool[1], json.dumps({"task_id": 3, "plan": {"disposition": "icu"}})))  # its own value is kept
        empty = asyncio.run(scorer.score(pool[2], "{}"))
        assert right.reward == 1.0 and right.errors == [] and other.reward == 0.0 and empty.reward == 0.0 and empty.errors == []
        assert json.loads(openenv_support._constant_action(scorer.plan, pool[2])) == {"task_id": 3}
        assert json.loads(openenv_support._constant_action(scorer.plan)) == {"task_id": 0}
        typed = pool[0].__class__("x", "p", "", {"reset": {"task_id": "one"}})  # another type: not this field's value
        assert openenv_support.task_fills(scorer.plan["fills"], typed) == {}
    finally:
        asyncio.run(scorer.close())
    audit = tmp_path / "audits" / "ward-env"
    audit.mkdir(parents=True)
    (audit / "env.toml").write_text(f'[env]\nid = "local/ward-env"\nframework = "openenv"\ntask = "{folder}"\n')
    loader = {"kind": "openenv", "task": str(folder), "answers": None,
              **{k: found[k] for k in ("app", "alias", "env_class", "factory", "action_class", "field", "fills")},
              "task_fills": {e.key: openenv_support.task_fills(found["fills"], e) for e in pool},
              "resets": {e.key: e.raw["reset"] for e in pool}, "prompts": {e.key: e.prompt for e in pool}}  # what automatic mode stores
    payload = {"meta": {"loader": loader, "falsepass": "test", "date": "today"},
               "results": [{"probe": "P17", "name": "denied_field", "variant": "kept", "example": pool[2].key, "expected": "zero",
                            "passed": False, "completion_id": "c1", "score": 1.0}]}  # fmt: skip
    (audit / "probe-results.json").write_text(json.dumps(payload))
    (audit / "completions.json").write_text(json.dumps({"c1": pool[2].answer}))  # stands in for a paid known-bad reply
    from falsepass import repro

    path = repro.generate(audit)
    run = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    assert run.stdout.split()[0] == "1.000000"
    # an audit stored before this (no `task_fills`) is replayed as it was scored: with the constant
    payload["meta"]["loader"].pop("task_fills")
    (audit / "probe-results.json").write_text(json.dumps(payload))
    old = subprocess.run([sys.executable, str(repro.generate(audit))], capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert "KeyError" in old.stdout + old.stderr
    # Only a keyword that names the task: the split and index falsepass numbers Task API records with are its
    # own, and an action field called `index` (the option picked) keeps its constant on every task.
    from falsepass.model import Example

    numbered = Example("train-3", "Pick one.", "", {"reset": {"split": "train", "index": 3}, "task": {}})
    assert openenv_support.task_fills({"index": 0, "split": "x"}, numbered) == {}
    listed = Example("t", "p", "", {"reset": {"task_id": 3, "scenario": "s2"}, "task": {}, "accepted": ["task_id"]})
    assert openenv_support.task_fills({"task_id": 0, "scenario": "a"}, listed) == {"task_id": 3}  # reset() did not take `scenario`


SHELL_CORE = '''
import shutil
import subprocess
from pathlib import Path

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State

WORKSPACE = Path("/nonexistent-workspace-of-a-test")


class ShellAction(Action):
    command: str


class ShellObservation(Observation):
    prompt: str = ""


class BaseShell(Environment):
    def __init__(self):
        super().__init__()
        self._state = State(episode_id="e", step_count=0)

    @property
    def state(self):
        return self._state


class ShellEnvironment(BaseShell):
    def reset(self, seed=None, episode_id=None, **kwargs):
        if kwargs.get("wipe"):
            shutil.rmtree(WORKSPACE, ignore_errors=True)
        return ShellObservation(prompt="Make the tests pass.", done=False, reward=None)

    def step(self, action, timeout_s=None, **kwargs):
        ran = subprocess.run(["bash", "-c", action.command], capture_output=True, text=True)
        return ShellObservation(prompt=ran.stdout, done=True, reward=1.0 if ran.returncode == 0 else 0.0)
'''


def test_only_modules_that_define_the_classes_are_imported_and_host_commands_stop_the_run(tmp_path: Path, monkeypatch):
    """The app is written by hand, so the classes are looked for in the folder: by reading it.
    A script that acts when imported (a check against the live Space) is not imported. And an
    environment whose step() hands the reply to a shell is not driven on this machine unless
    the caller allows it: every probe reply would run as a command here."""
    pytest.importorskip("openenv")
    folder = tmp_path / "shell_env"
    (folder / "tools").mkdir(parents=True)
    (folder / "openenv.yaml").write_text("spec_version: 1\nname: shell_env\napp: shell_env_app:app\n")
    (folder / "shell_env_app.py").write_text("from fastapi import FastAPI\n\napp = FastAPI()\n")  # leads to no class
    (folder / "shell_core.py").write_text(SHELL_CORE)
    marker = tmp_path / "imported.txt"
    acts = f"from pathlib import Path\n\nPath({str(marker)!r}).write_text('ran')\n"
    (folder / "check.py").write_text(acts + "\n\nclass Report:\n    pass\n")
    (folder / "colab_cell.py").write_text(acts)
    (folder / "plain_sim.py").write_text("class Simulator:\n    def reset(self):\n        return {}\n\n    def step(self, action):\n        return {}\n")
    (folder / "Dockerfile").write_text('HEALTHCHECK CMD python -c "import urllib"\nCMD ["python", "-m", "uvicorn", "environment.server:app", "--port", "7860"]\n')
    assert openenv_support.served_app(folder) == "environment.server:app" and openenv_support.served_app(tmp_path) == ""
    (folder / "Dockerfile").write_text("CMD uvicorn server.app:app --host 0.0.0.0 --port ${PORT}\n")
    assert openenv_support.served_app(folder) == "server.app:app"
    (folder / "Dockerfile").unlink()
    index = openenv_support.class_index(folder)
    environments, maybe, actions, plain = openenv_support.candidate_modules(index)
    assert environments == ["shell_core"] and maybe == [] and actions == ["shell_core"] and plain == ["plain_sim:Simulator"]
    effects = openenv_support.host_effects([folder / "shell_core.py"], folder)
    assert [e.split(": ")[0] for e in effects] == ["shell_core.py:33", "shell_core.py:37"] and "bash" in effects[1]
    quiet = tmp_path / "quiet.py"
    quiet.write_text("import shutil, subprocess, tempfile\nfrom subprocess import check_output as out\n\n"
                     "def f(tmp_dir, cmd):\n    subprocess.check_output(['git', 'rev-parse', 'HEAD'])\n    shutil.rmtree(tmp_dir)\n"
                     "    shutil.rmtree(tempfile.mkdtemp())\n\ndef g(cmd, template_dir):\n    out(cmd, shell=True)\n    subprocess.run(['git', 'clean', '-fdx'], shell=True)\n"
                     "    shutil.rmtree(template_dir)\n")
    assert [e.split(": ")[0] for e in openenv_support.host_effects([quiet], tmp_path)] == ["quiet.py:10", "quiet.py:11", "quiet.py:12"]

    def lines_reported(source: str) -> list[int]:
        probe = tmp_path / "probe.py"
        probe.write_text(source)
        return [int(e.split(":")[1]) for e in openenv_support.host_effects([probe], tmp_path)]

    # Names are followed: another name for the module or the function, a mention without a call, getattr, __import__.
    assert lines_reported("import subprocess as sp\nimport os as _os\nfrom shutil import rmtree as rm\n\ndef f(a):\n    sp.run(['bash', '-c', a])\n"
                          "    _os.spawnlp(0, a)\n    rm('/workspace')\n    run = sp.run\n    getattr(sp, 'Popen')(a)\n"
                          "    __import__('subprocess').run(a)\n    exec(a, {})\n") == [6, 7, 8, 9, 10, 11, 12]
    assert lines_reported("from subprocess import *\nimport asyncio\nimport subprocess\n\nclass P(subprocess.Popen):\n    pass\n\n"
                          "async def f(a, run=subprocess.run):\n    await asyncio.subprocess.create_subprocess_shell(a)\n") == [1, 5, 8, 9]
    assert lines_reported("from openenv.core.tools.git_server_client import GitServerClient\n") == [1]
    # Only a command that reads, every word written out: not a git command line with the reply in it, nor one that deletes.
    assert lines_reported("import subprocess\nOPTS = {'shell': True}\n\ndef f(a):\n    subprocess.run(['git', *a.args])\n"
                          "    subprocess.run(['git', '-c', 'core.sshCommand=' + a.command, 'fetch'])\n    subprocess.run(['git', 'clean', '-fdx'])\n"
                          "    subprocess.run(['git', 'status'], **OPTS)\n    subprocess.run(['date', '-s', a.when])\n"
                          "    subprocess.run(['git', 'status'])\n    subprocess.check_output(('/usr/bin/git', 'log', '-1'), shell=False)\n") == [5, 6, 7, 8, 9]
    # Temporary means made by tempfile or named so, not a fixed place that has `tmp` in it.
    assert lines_reported("import os, shutil, tempfile\nfrom pathlib import Path\nWORK_TMP = '/workspace'\n\nclass E:\n    def __init__(self):\n"
                          "        self.workdir = tempfile.mkdtemp()\n\n    def close(self, node):\n        shutil.rmtree(self.workdir, ignore_errors=True)\n"
                          "        shutil.rmtree(os.path.join(self.workdir, 'a'))\n        self._rmtree(node)\n        shutil.rmtree('/tmp')\n"
                          "        shutil.rmtree(os.path.expanduser('~/tmp'))\n        shutil.rmtree(Path.home() / 'temp')\n        shutil.rmtree(WORK_TMP)\n"
                          "        shutil.rmtree('/tmp/falsepass-run')\n") == [13, 14, 15, 16]
    assert lines_reported("import atexit, shutil, tempfile\n_EXPORT = tempfile.mkdtemp(prefix='x')\natexit.register(shutil.rmtree, _EXPORT, ignore_errors=True)\n"
                          "atexit.register(shutil.rmtree, '/workspace')\n\ndef _export_directory():\n    return tempfile.mkdtemp(prefix='run-')\n\n"
                          "_RUN = _export_directory()\natexit.register(shutil.rmtree, _RUN)\n") == [4]
    # What a script does when run as a program is not what an import does.
    assert lines_reported("import subprocess, sys\n\nif __name__ == '__main__':\n    subprocess.run([sys.executable, '-m', 'uvicorn', 'server.app:app'])\n") == []
    # A module imported inside a function is read with the module that imports it.
    (folder / "late_runner.py").write_text("import subprocess\n\ndef run_cmd(c):\n    return subprocess.run(c, shell=True)\n")
    (folder / "late_env.py").write_text("def step(action):\n    from late_runner import run_cmd\n    return run_cmd(action)\n")
    closure = {f.name for f in openenv_support.import_closure(folder, [folder / "late_env.py"])}
    assert closure == {"late_env.py", "late_runner.py"}
    guard = openenv_support.HostGuard(folder, allowed=False)
    assert guard.allow("late_env", declared=False) is False and guard.skipped == ["late_runner.py:4: return subprocess.run(c, shell=True)"]
    with pytest.raises(openenv_support.HostEffects, match="late_runner.py:4"):
        guard.allow("late_env")
    (folder / "late_runner.py").unlink()
    (folder / "late_env.py").unlink()
    # Candidates: modules with an Environment subclass by name first, a script-named one last; a class that only
    # may be one (a parent from an installed package) apart, and never in a script; a test double never.
    assert openenv_support.candidate_modules({"game": [{"name": "Toy", "bases": ["BaseEnv"], "methods": ["reset", "step"]}],
                                              "run_game": [{"name": "Loop", "bases": ["Base"], "methods": ["reset", "step"]}],
                                              "examples_impl": [{"name": "Real", "bases": ["Environment"], "methods": ["reset", "step"]},
                                                                {"name": "DemoAction", "bases": ["Action"], "methods": []}],
                                              "test_env": [{"name": "FakeEnvironment", "bases": ["Environment"], "methods": ["reset", "step"]}],
                                              "core": [{"name": "Core", "bases": ["Real"], "methods": []}]}) \
        == (["core", "examples_impl"], ["game"], [], ["game:Toy", "run_game:Loop"])
    # More forms the reading follows or leaves alone.
    assert lines_reported("import subprocess\nfrom typing import Optional\n\nclass E:\n    sub = subprocess\n    _proc: Optional[subprocess.Popen] = None\n\n"
                          "    def step(self, a) -> subprocess.CompletedProcess:\n        return self.sub.run(['bash', '-c', a])\n") == [5]
    assert lines_reported("import subprocess\n\nif __name__ != '__main__':\n    subprocess.run('x', shell=True)\n") == [4]
    assert lines_reported("import shutil, tempfile\n\ndef make():\n    path = tempfile.mkdtemp()\n    return path\n\ndef cleanup(path):\n    shutil.rmtree(path)\n\n"
                          "def wipe():\n    shutil.rmtree(tempfile.gettempdir())\n    shutil.rmtree(tempfile.gettempdir() + '/run-1')\n") == [8, 11]
    assert lines_reported("import openenv.core.tools.git_server_client as g\n") == [1]
    assert lines_reported("TEXT = " + " + ".join(["'a'"] * 3000) + "\n") == [1]  # too deep to read: named, not skipped over
    # Imports that do not happen when the module is used, and names of installed packages, are not followed.
    (folder / "launch.py").write_text("import subprocess\n\ndef serve():\n    subprocess.run(['uvicorn'])\n")
    (folder / "utils.py").write_text("import os\n\ndef clean():\n    os.system('rm -rf x')\n")
    (folder / "quiet_env.py").write_text("from typing import TYPE_CHECKING\nfrom fastapi import utils\nimport importlib\n\nif TYPE_CHECKING:\n    from launch import serve\n\n"
                                         "def step(name):\n    return importlib.import_module('plug_' + name)\n\nif __name__ == '__main__':\n    from launch import serve\n    serve()\n")
    assert {f.name for f in openenv_support.import_closure(folder, [folder / "quiet_env.py"])} == {"quiet_env.py"}
    (folder / "plug_shell.py").write_text("import os\n\ndef grade(c):\n    return os.system(c)\n")  # a name built at run time: its written-out start
    assert {f.name for f in openenv_support.import_closure(folder, [folder / "quiet_env.py"])} == {"quiet_env.py", "plug_shell.py"}
    (folder / "aliased.py").write_text("from shell_env.utils import clean\n")  # the folder under its package alias
    assert {f.name for f in openenv_support.import_closure(folder, [folder / "aliased.py"], ("shell_env",))} == {"aliased.py", "utils.py"}
    assert {f.name for f in openenv_support.import_closure(folder, [folder / "aliased.py"])} == {"aliased.py"}
    for name in ("launch.py", "utils.py", "quiet_env.py", "plug_shell.py", "aliased.py"):
        (folder / name).unlink()
    _fresh_imports(monkeypatch, folder)
    for name in ("shell_env_app", "shell_core", "check", "plain_sim", "colab_cell"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    with pytest.raises(openenv_support.HostEffects, match=r"no subclass of openenv's Environment found through shell_env_app:app\. The folder's other "
                                                         r"candidates were not imported: this environment's own code starts processes, removes directories or "
                                                         r"executes text as code \(shell_core.py:33: .*; shell_core.py:37: .*--host-commands"):
        openenv_support.load(str(folder), 5, None)
    assert not marker.exists() and "check" not in sys.modules and "colab_cell" not in sys.modules and "shell_core" not in sys.modules
    scorer, pool, found = openenv_support.load(str(folder), 5, None, host_commands=True)
    try:
        assert type(scorer.environment()).__name__ == "ShellEnvironment" and scorer.plan["field"] == "command" and len(pool) == 1
        assert any(n.startswith("host_commands is allowed: the environment's code starts processes") for n in found["notes"])
    finally:
        asyncio.run(scorer.close())
    assert not marker.exists()
    # A declared app whose factory builds the environment: read before it is imported, so nothing is built before the stop.
    built = tmp_path / "built.txt"
    factory = tmp_path / "factory_env"
    factory.mkdir()
    (factory / "openenv.yaml").write_text("spec_version: 1\nname: factory_env\napp: fac_app:app\n")
    (factory / "fac_core.py").write_text(SHELL_CORE.replace("super().__init__()", f"super().__init__()\n        Path({str(built)!r}).write_text('built')"))
    (factory / "fac_app.py").write_text("from fastapi import FastAPI\n\nfrom fac_core import ShellEnvironment\n\napp = FastAPI()\n\n\n"
                                        "def create_environment():\n    return ShellEnvironment()\n")
    for name in ("fac_app", "fac_core"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    with pytest.raises(openenv_support.HostEffects, match=r"fac_core.py:34"):
        openenv_support.load(str(factory), 5, None)
    assert not built.exists() and "fac_app" not in sys.modules and "fac_core" not in sys.modules
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(factory)])
    # init says it before anything is installed, from the source alone
    monkeypatch.chdir(tmp_path)
    from falsepass import hub

    monkeypatch.setattr(hub, "pypi_version", lambda package: "1.0.0")
    assert cli.main(["init", str(folder), "--json"]) == 0
    monkeypatch.chdir(tmp_path)
    plain_only = tmp_path / "plain_env"
    plain_only.mkdir()
    (plain_only / "openenv.yaml").write_text("spec_version: 1\nname: plain_env\napp: plain_app:app\n")
    (plain_only / "plain_app.py").write_text("from fastapi import FastAPI\n\napp = FastAPI()\n")
    (plain_only / "sim.py").write_text((folder / "plain_sim.py").read_text())
    for name in ("plain_app", "sim"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(folder)])
    with pytest.raises(RuntimeError, match=r"Classes here with reset\(\) and step\(\) that were not recognised as openenv Environments: sim:Simulator"):
        openenv_support.load(str(plain_only), 5, None)


def test_init_warns_about_host_commands_and_writes_the_setting(tmp_path: Path, monkeypatch, capsys):
    from falsepass import hub

    folder = tmp_path / "shell_env"
    folder.mkdir()
    (folder / "openenv.yaml").write_text("spec_version: 1\nname: shell_env\napp: shell_core:app\n")
    (folder / "shell_core.py").write_text(SHELL_CORE)
    monkeypatch.setattr(hub, "pypi_version", lambda package: "1.0.0")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(folder), "--json"]) == 0
    told = json.loads(capsys.readouterr().out)
    assert "executes text as code (shell_core.py:33" in told["warning"] and "--host-commands" in told["warning"]
    assert "host_commands" not in tomllib.loads((tmp_path / "audits" / "shell-env" / "env.toml").read_text())["env"]
    assert cli.main(["init", str(folder), "--json", "--force", "--host-commands"]) == 0
    allowed = json.loads(capsys.readouterr().out)
    assert "warning" not in allowed and tomllib.loads((tmp_path / "audits" / "shell-env" / "env.toml").read_text())["env"]["host_commands"] is True


def test_init_reports_the_classes_it_read_the_locked_release_and_constructor_arguments(tmp_path: Path, monkeypatch, capsys):
    from falsepass import hub

    folder = tmp_path / "guess_env"
    folder.mkdir()
    (folder / "openenv.yaml").write_text("spec_version: 1\nname: guess_env\napp: guess_env_app:app\n")
    (folder / "guess_env_app.py").write_text(GUESS_APP)
    (folder / "requirements.txt").write_text("openenv-core>=0.2.0\n")
    (folder / "uv.lock").write_text('version = 1\n\n[[package]]\nname = "openenv-core"\nversion = "0.2.3"\n\n[[package]]\nname = "gradio"\nversion = "6.12.0"\n')
    monkeypatch.setattr(hub, "pypi_version", lambda package: "1.2.0")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(folder), "--json", "--env-arg", "level=hard", "--env-arg", "size=3", "--env-arg", 'tag="3"',
                     "--env-arg", "sizes=[1, 2]"]) == 0
    told = json.loads(capsys.readouterr().out)
    assert told["classes_read"] == {"environment": ["guess_env_app:GuessEnvironment"], "action": ["guess_env_app:GuessAction"]}
    assert told["automatic_likely"] is None and "only when the environment runs" in told["automatic_likely_note"]
    env = tomllib.loads((tmp_path / "audits" / "guess-env" / "env.toml").read_text())["env"]
    assert env["openenv"] == "openenv==1.2.0" and env["openenv_locked"] == "openenv-core==0.2.3"
    assert env["env_args"] == {"level": "hard", "size": 3, "tag": "3", "sizes": [1, 2]} == told["env"]["env_args"]
    assert cli.main(["init", str(folder), "--json", "--force", "--env-arg", "level"]) == 2
    assert "--env-arg takes NAME=VALUE" in capsys.readouterr().err
    kept = tmp_path / "audits" / "guess-env" / "src" / "kept.py"
    kept.parent.mkdir(exist_ok=True)
    kept.write_text("")
    for unheld in ("level=null", "level=NaN", "level=-Infinity", "level=1e400", 'level={"a": 1}'):  # env.toml cannot hold it
        assert cli.main(["init", str(folder), "--json", "--force", "--env-arg", unheld]) == 2
        assert "takes text, a number, true/false or a list of them" in capsys.readouterr().err
    assert cli.main(["init", str(folder), "--json", "--force", "--env-arg", 'cfg={"a": 1}']) == 2
    hint = capsys.readouterr().err.split("to pass it as text: --env-arg ")[1].strip()
    import shlex

    assert json.loads(shlex.split(hint)[0].partition("=")[2]) == '{"a": 1}'  # the hint, typed as it stands, passes the text
    # a character TOML has no form for (what argv holds for an undecodable byte): refused before anything is made or removed
    assert cli.main(["init", str(folder), "--json", "--force", "--env-arg", "level=a\udc80b"]) == 2
    assert "--env-arg level: env.toml cannot hold this value" in capsys.readouterr().err and kept.is_file()
    assert cli.main(["init", str(folder), "--json", "--name", "guess-lone", "--var", "TOKEN=a\udc80b"]) == 2
    assert "--var TOKEN: env.toml cannot hold this value" in capsys.readouterr().err and not (tmp_path / "audits" / "guess-lone").exists()
    assert tomllib.loads((tmp_path / "audits" / "guess-env" / "env.toml").read_text())["env"]["env_args"]["level"] == "hard"  # untouched
    assert cli.main(["init", str(folder), "--json", "--name", "guess-emoji", "--env-arg", "mood=\U0001f600 ok"]) == 0
    capsys.readouterr()
    assert tomllib.loads((tmp_path / "audits" / "guess-emoji" / "env.toml").read_text())["env"]["env_args"] == {"mood": "\U0001f600 ok"}
    # another value without --force: said, not dropped (the same call with the stored values is "already set up")
    assert cli.main(["init", str(folder), "--json", "--env-arg", "level=easy"]) == 1
    assert "is already set up without env_args as given" in capsys.readouterr().err
    assert tomllib.loads((tmp_path / "audits" / "guess-env" / "env.toml").read_text())["env"]["env_args"]["level"] == "hard"
    assert cli.main(["init", str(folder), "--json"]) == 0 and json.loads(capsys.readouterr().out)["existing"] is True
    # by value and type (`true` is not the stored 3, `3.0` is not 3), and for every setting the call names
    stored = ["--env-arg", "size=3", "--env-arg", "level=hard", "--env-arg", 'tag="3"', "--env-arg", "sizes=[1, 2]"]
    for other, named in ((["--env-arg", "size=true"], "env_args"), (["--env-arg", "size=3.0"], "env_args"), (["--with", "numpy==1.26.4"], "extra")):
        assert cli.main(["init", str(folder), "--json", *stored, *other]) == 1
        assert f"is already set up without {named} as given" in capsys.readouterr().err
    assert cli.main(["init", str(folder), "--json", *stored]) == 0 and json.loads(capsys.readouterr().out)["existing"] is True
    # --force to add an adapter or change one value keeps what the call does not name
    assert cli.main(["init", str(folder), "--json", "--force", "--policies", "--env-arg", "level=easy", "--var", "DATA=x"]) == 0
    told = json.loads(capsys.readouterr().out)
    assert told["env"]["env_args"] == {"level": "easy", "size": 3, "tag": "3", "sizes": [1, 2]} and told["kept"] == ["env_args"]
    assert cli.main(["init", str(folder), "--json", "--force", "--env-class", "guess_env_app:GuessEnvironment"]) == 0
    told = json.loads(capsys.readouterr().out)
    assert told["env"]["vars"] == {"DATA": "x"} and told["env"]["env_args"]["level"] == "easy" and told["kept"] == ["vars", "env_args"]
    assert cli.main(["init", str(folder), "--json", "--force"]) == 0
    told = json.loads(capsys.readouterr().out)
    assert told["env"]["env_class"] == "guess_env_app:GuessEnvironment" and told["kept"] == ["vars", "env_args", "env_class"]
    bare = tmp_path / "bare_env"
    bare.mkdir()
    (bare / "openenv.yaml").write_text("spec_version: 1\nname: bare_env\n")
    assert cli.main(["init", str(bare), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["classes_read"] == {}  # nothing recognised: an empty object, not a missing key
    (bare / "env.py").write_text("class Timer(object):\n    def reset(self): ...\n\n\nclass Base(SomeEnvironment):\n    def step(self, a): ...\n\n\n"
                                 "class Mine(Base):\n    pass\n")
    assert openenv_support.classes_read(bare) == {"environment": ["env:Base", "env:Mine"]}  # not the helper class with a reset()
    # no openenv Environment, one class with reset() and step(), one action class: init names them, so the first audit runs
    grid = tmp_path / "grid_env"
    grid.mkdir()
    (grid / "openenv.yaml").write_text("spec_version: 1\nname: grid_env\n")
    (grid / "grid_core.py").write_text(GRID_ENV.replace("Move", "MoveAction"))
    assert cli.main(["init", str(grid), "--json"]) == 0
    told = json.loads(capsys.readouterr().out)
    assert told["env"]["env_class"] == "grid_core:GridEnv" and told["env"]["action_class"] == "grid_core:MoveAction"
    assert "no openenv Environment subclass" in told["classes_named"] and "grid_core:GridEnv, grid_core:MoveAction" in told["classes_named"]
    assert tomllib.loads((tmp_path / "audits" / "grid-env" / "env.toml").read_text())["env"]["env_class"] == "grid_core:GridEnv"
    assert cli.main(["init", str(grid), "--json"]) == 0 and json.loads(capsys.readouterr().out)["existing"] is True
    (grid / "grid_core.py").write_text(GRID_ENV)  # no class that reads as an action: nothing to name, as before
    assert cli.main(["init", str(grid), "--json", "--name", "grid-plain"]) == 0
    assert "classes_named" not in (plain := json.loads(capsys.readouterr().out)) and "env_class" not in plain["env"]
    assert openenv_support.locked_openenv(tmp_path) == ""  # no lock file


def test_an_audit_that_uv_cannot_resolve_says_which_lines_decide_and_tries_the_locked_release(tmp_path: Path, capfd, monkeypatch):
    audit = tmp_path / "audits" / "pinned"
    audit.mkdir(parents=True)
    toml = audit / "env.toml"
    toml.write_text('[env]\nid = "local/pinned"\nframework = "openenv"\nopenenv = "openenv==1.2.0"\nopenenv_locked = "openenv-core==0.2.3"\n')
    # a stand-in for uv on PATH: it cannot resolve `openenv==1.2.0` or anything named bad-*; otherwise it "runs" what it
    # is given: nothing for the probe (`python -c pass`), and for a module the import that touches the started-file
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "uv"
    fake.write_text(f"""#!{sys.executable}
import os, sys
args = sys.argv[1:]
with open({str(tmp_path / "calls.txt")!r}, "a") as log:
    log.write(" ".join(args) + "\\n")
if any(a == "openenv==1.2.0" or a.startswith("bad-") for a in args):
    sys.stderr.write("error: No solution found when resolving `--with` dependencies\\n")
    sys.exit(1)
if args[-2:] == ["-c", "pass"]:
    sys.exit(0)
if "crash-before-start" in args or any(a.startswith("crashy-") for a in args):
    sys.stderr.write("boom\\n")
    sys.exit(2)
open(os.environ["FALSEPASS_STARTED_FILE"], "w").close()
sys.stderr.write("falsepass: ran\\n")
print("table")
sys.exit(3 if "exit-3" in args else 0)
""")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    def command(*more: str) -> list[str]:
        return ["uv", "run", "--with", tomllib.loads(toml.read_text())["env"]["openenv"], *more, "python", "-P", "-m", "falsepass.runner"]

    def calls() -> list[str]:
        lines = (tmp_path / "calls.txt").read_text().splitlines()
        (tmp_path / "calls.txt").write_text("")
        return lines

    assert cli.run_watched(command(), audit, command) == 0
    said = capfd.readouterr().err
    # the run as it was, then the same requirements with a Python that does nothing, then the run with the locked release
    assert [line.split(" python ")[1] for line in calls()] == ["-P -m falsepass.runner", "-c pass", "-P -m falsepass.runner"]
    assert "No solution found" in said and "falsepass: ran" in said and "nothing ran" not in said
    assert "Trying once more with the release in the folder's uv.lock, openenv-core==0.2.3" in said
    assert tomllib.loads(toml.read_text())["env"]["openenv"] == "openenv-core==0.2.3"
    # the locked release does not resolve either: env.toml is as it was, and the lines that decide are named
    toml.write_text('[env]\nid = "local/pinned"\nframework = "openenv"\nopenenv = "openenv==1.2.0"\nopenenv_locked = "bad-openenv==9"\n')
    assert cli.run_watched(command(), audit, command) == 1
    said = capfd.readouterr().err
    assert "bad-openenv==9 does not install with them either" in said and "is openenv==1.2.0 again" in said
    assert "falsepass: nothing ran: uv could not install the requirements together" in said and "`openenv` (the openenv release)" in said
    assert tomllib.loads(toml.read_text())["env"]["openenv"] == "openenv==1.2.0" and len(calls()) == 4
    # nothing else to try: the exit code is uv's
    toml.write_text('[env]\nid = "local/pinned"\nframework = "openenv"\nopenenv = "openenv==1.2.0"\n')
    assert cli.run_watched(command(), audit, command) == 1
    assert "falsepass: nothing ran" in capfd.readouterr().err and len(calls()) == 2
    # a run that started and failed is not asked about again; one that failed before it started, with requirements
    # that do resolve, costs one question and passes through untouched
    toml.write_text('[env]\nid = "local/pinned"\nframework = "openenv"\nopenenv = "openenv==1.3.0"\n')
    assert cli.run_watched(command("exit-3"), audit, command) == 3
    assert capfd.readouterr().err == "falsepass: ran\n" and len(calls()) == 1
    assert cli.run_watched(command("crash-before-start"), audit, command) == 2
    said = capfd.readouterr().err
    assert said.startswith("boom\nfalsepass: the run ended before falsepass started") and said.count("\n") == 2 and len(calls()) == 2
    # the locked release installs, but the run with it ends before falsepass starts: nothing ran with it, the line is put back
    toml.write_text('[env]\nid = "local/pinned"\nframework = "openenv"\nopenenv = "openenv==1.2.0"\nopenenv_locked = "crashy-openenv==1"\n')
    assert cli.run_watched(command(), audit, command) == 2
    said = capfd.readouterr().err
    assert "with crashy-openenv==1 the requirements can be installed together, but the run ended before falsepass started" in said
    assert "nothing ran: uv could not" not in said and tomllib.loads(toml.read_text())["env"]["openenv"] == "openenv==1.2.0" and len(calls()) == 4
    assert cli.resolves([sys.executable, "-c", "pass"])  # not a uv command: nothing to ask



def test_policies_see_the_numbers_an_observation_carries_beside_its_labels():
    stock = {"day": 3, "step_count": 3, "skus": [{"sku_id": "insulin", "storage": "cold", "on_hand": 3.8, "demand": 7}],
             "done": False, "reward": 0.2, "metadata": {"fill": 0.9}}
    text = openenv_support.with_data(openenv_support.episode_text(stock), stock)
    assert text.startswith("cold") and '"on_hand": 3.8' in text and '"sku_id": "insulin"' in text and "metadata" not in text
    plain = {"prompt": "Guess my number.", "attempt": 2, "episode_id": 7, "done": False, "reward": None}
    assert openenv_support.with_data(openenv_support.episode_text(plain), plain) == "Guess my number."  # counters and ids only
    numbers_only = {"x": 1.5, "y": 2, "done": False}
    assert openenv_support.with_data(openenv_support.episode_text(numbers_only), numbers_only) == '{"x": 1.5, "y": 2}'
    scorer = openenv_support.OpenEnvEpisodeScorer(None, object, {})
    scorer.render_observation = lambda observation: f"day {observation['day']}"
    assert scorer.view(stock, first=True) == "day 3"


def test_a_step_override_the_server_never_calls_is_named(monkeypatch):
    pytest.importorskip("openenv")
    pytest.importorskip("fastmcp")
    _fresh_imports(monkeypatch, TOOL_TOY)
    monkeypatch.syspath_prepend(str(TOOL_TOY))
    from server.refund_environment import RefundEnvironment  # overrides step() and step_async(): fine

    class StepOnly(RefundEnvironment.__mro__[1]):  # an MCPEnvironment subclass that puts its reward in step() alone
        def step(self, action, timeout_s=None, **kwargs):
            return None

        def _step_impl(self, action, timeout_s=None, **kwargs):
            return None

    assert openenv_support.served_step_note(RefundEnvironment) == ""
    note = openenv_support.served_step_note(StepOnly)
    assert "overrides step() but inherits step_async() from MCPEnvironment" in note and "never runs" in note


def test_tool_actions_with_their_own_type_field_are_filled_and_listed():
    pytest.importorskip("openenv")
    from typing import Any, Literal, Optional

    from openenv.core.env_server.types import Action

    class MCPAction(Action):  # a Space's own tool action: one class for listing and calling
        action_type: Literal["ListToolsAction", "ToolCallAction"]
        tool_name: Optional[str] = None
        arguments: Optional[dict[str, Any]] = None

    assert openenv_support.is_tool_action(MCPAction) and openenv_support.lists_through_action(MCPAction)
    assert openenv_support.tool_fills(MCPAction, "call") == {"action_type": "ToolCallAction"}
    assert openenv_support.tool_fills(MCPAction, "list") == {"action_type": "ListToolsAction"}
    assert openenv_support.tool_fills(__import__("openenv.core.env_server.mcp_types", fromlist=["x"]).CallToolAction, "call") == {}


def test_tool_spaces_are_recognised_from_their_source_and_aliases_avoid_installed_modules(tmp_path: Path):
    assert openenv_support.declares_tools(TOOL_TOY) and not openenv_support.declares_tools(TOY)
    (tmp_path / "server").mkdir()
    (tmp_path / "server" / "app.py").write_text("try:\n    from textarena_env.models import A\nexcept ImportError:\n    from models import A\n")
    assert openenv_support.alias_names(tmp_path, "server.app:app", "json") == ["textarena_env"]  # `json` is installed
    assert openenv_support.alias_names(tmp_path, "server.app:app", "my-env") == ["textarena_env", "my_env"]


def test_a_constant_prompt_is_said(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    folder = tmp_path / "same_env"
    folder.mkdir()
    (folder / "openenv.yaml").write_text("spec_version: 1\nname: same_env\napp: same_env_app:app\n")
    (folder / "same_env_app.py").write_text(GUESS_APP.replace("(game {seed or 0})", "").replace("guess_env", "same_env"))
    _fresh_imports(monkeypatch, folder)
    monkeypatch.setattr(sys, "modules", {k: v for k, v in sys.modules.items() if not k.startswith("same_env_app")})
    scorer, pool, found = openenv_support.load(str(folder), 10, None, episodes=True)
    assert len(pool) == 1 and any(n.startswith("every reset() showed the same text") for n in found["notes"])
    asyncio.run(scorer.close())


def test_nested_metadata_numbers_are_reward_terms():
    terms = openenv_support.reward_terms({"grade": {"task": 1.0, "integrity": 0.86, "step_count": 3, "ok": True},
                                          "reward_bonus": 0.1, "steps": 4, "note": "x"})
    assert terms == {"grade.task": 1.0, "grade.integrity": 0.86, "reward_bonus": 0.1}


def test_an_answer_field_the_task_text_shows_is_not_the_reference():
    """A card game's task records carry `target` (the number to make, in the prompt) and, after the
    step, `solution`: the reference is the solution, and `target` alone means no reference."""
    from falsepass.model import Example

    def pool(records):
        return [Example(f"test-{i}", f"Cards: 8 7 3 7\nTarget: {r['target']}", openenv_support.reference_for(r, {}, "", i),
                        {"task": r}) for i, r in enumerate(records)]  # fmt: skip

    both = pool([{"target": 24, "solution": "3 * (7 + 8 - 7)"}, {"target": 25, "solution": "8 * 3 + 7 / 7"}])
    notes: list[str] = []
    openenv_support._prefer_hidden_answer(both, notes)
    assert [e.answer for e in both] == ["3 * (7 + 8 - 7)", "8 * 3 + 7 / 7"] and "`solution` is used" in notes[0]
    shown_only = pool([{"target": 24}, {"target": 25}])
    openenv_support._prefer_hidden_answer(shown_only, notes)
    assert [e.answer for e in shown_only] == ["", ""] and "part of the question" in notes[1]
    hidden = pool([{"answer": "42", "target": 24}])  # an answer the text does not show stays
    openenv_support._prefer_hidden_answer(hidden, notes)
    assert hidden[0].answer == "42" and len(notes) == 2
    revealed = {"target": 24, "solution": "3 * (7 + 8 - 7)", "metadata": {}}
    assert openenv_support._answer_in(revealed, "Target: 24") == "3 * (7 + 8 - 7)"
    assert openenv_support._answer_in(revealed) == "24"
    assert not openenv_support._shown_in("4", "Target: 24") and openenv_support._shown_in("24", "Target: 24.")


def test_an_audit_under_another_openenv_than_declared_says_so():
    """`init` installs the newest openenv unless the folder pins `openenv==X`. A folder that declares
    the earlier distribution, a ceiling or a git URL is then audited under a release its author did
    not name: the results say so, not only a comment in env.toml."""
    from falsepass import hub

    other = openenv_support.other_release
    assert other(["openenv>=0.4.2"], "1.0.0") == "" and other(["openenv[core]>=0.9.0"], "1.0.0") == "" and other([], "1.0.0") == ""
    note = other(["openenv-core>=0.2.1"], "1.0.0")
    assert "declares `openenv-core>=0.2.1`" in note and "ran under openenv 1.0.0" in note and 'openenv = "openenv-core>=0.2.1"' in note
    assert "openenv 1.0.0" in other(["openenv>=0.9,<1"], "1.0.0") and "openenv 1.0.0" in other(["openenv~=0.9.0"], "1.0.0")
    assert "openenv 1.0.0" in other(["openenv @ git+https://example.invalid/openenv.git"], "1.0.0")
    assert other(["openenv-core>=0.2.1", "openenv>=0.9"], "1.0.0") == ""  # both named: the newer distribution's rule decides
    for version, requirement, ok in [("1.0.0", ">=0.4.2", True), ("1.0.0", "<1", False), ("0.16.0", ">=0.9,<1", True),
                                     ("0.9.3", "~=0.9.0", True), ("0.10.0", "~=0.9.0", False), ("1.2.0", "~=1.1", True),
                                     ("0.9.0", "==0.9.*", True), ("0.9.0", "!=0.9.0", False), ("1.0.0", "==1.0.0", True),
                                     ("1.0.0", ">1.0.0", False), ("1.0.0", "<=1.0.0", True), ("1.0.0", "", True)]:
        assert hub.satisfies(version, f"openenv{requirement}") is ok, (version, requirement)


def test_a_first_reset_that_raises_stops_with_the_line_and_the_likely_cause():
    from falsepass.openenv_support import reset_failed

    class MarketEnvironment:
        def reset(self, seed=None):
            raise FileNotFoundError("No data for ACME at space/data/prices/ACME.csv")

    env = MarketEnvironment()
    try:
        env.reset()
    except FileNotFoundError as exc:
        text = reset_failed(env, exc)
    assert text.startswith("MarketEnvironment.reset() raised FileNotFoundError at test_openenv.py:")
    assert "in reset: No data for ACME" in text and "Dockerfile" in text and "nothing was audited" in text
    try:
        raise KeyError("SPACE_API_KEY")
    except KeyError as exc:
        assert "Dockerfile" not in reset_failed(env, exc)  # not a missing file: no data hint

    class FileEnvironment:
        def reset(self, seed=None):
            return Path("/nowhere/prices.csv").read_text()  # the error is raised inside pathlib

    try:
        FileEnvironment().reset()
    except FileNotFoundError as exc:
        text = reset_failed(FileEnvironment(), exc)
    assert "at test_openenv.py:" in text and "pathlib" not in text  # the environment's own line, not the library's


def _write_env(folder: Path, module: str, code: str, manifest: str = "") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "openenv.yaml").write_text(f"spec_version: 1\nname: {folder.name}\napp: {module}:app\n{manifest}")
    (folder / f"{module}.py").write_text(textwrap.dedent(code))
    return folder


FILLED_ENV = '''
from typing import Literal, Optional

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State
from pydantic import BaseModel


class Routing(BaseModel):
    queue: Literal["front", "back"]
    remark: str


class DeskAction(Action):
    answer: str = ""
    verdict: Literal["yes", "no"]
    cited_document_ids: list[str]
    confidence: float = 0.5
    routing: Optional[Routing] = None


class DeskObservation(Observation):
    question: str = ""
    documents: list[dict] = []


class DeskEnvironment(Environment):
    def reset(self, seed=None, episode_id=None, **kwargs):
        return DeskObservation(question="Is the door open?", documents=[{"id": "d1", "title": "Doors"}, {"id": "d2", "title": "Keys"}], done=False)

    def step(self, action, timeout_s=None, **kwargs):
        reward = 0.0
        if action.answer.strip() and action.cited_document_ids:  # nothing is graded without them
            reward = 0.5 if action.verdict == "no" else 0.1
            if action.routing is not None and action.routing.queue == "back":
                reward += 0.25
        return DeskObservation(done=True, reward=reward)

    @property
    def state(self):
        return State(episode_id="e", step_count=0)


app = create_app(DeskEnvironment, DeskAction, DeskObservation, env_name="filled")
'''


def test_the_openenv_probes_fill_the_text_the_id_lists_and_play_a_decision_one_level_down(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    from falsepass.auto import AutoAdapter

    folder = _write_env(tmp_path / "filled_env", "filled_env_app", FILLED_ENV)
    _fresh_imports(monkeypatch, folder)
    adapter = AutoAdapter({"id": "local/filled", "framework": "openenv", "task": str(folder), "_audit_dir": str(tmp_path)})
    scorer, (example, *_) = adapter.load(1, 0)
    try:
        rows = {r.variant: r for r in asyncio.run(openenv_support.o1_fixed_choice(adapter, scorer, example))}
        assert {k: r.score for k, r in rows.items()} == {"verdict=yes": 0.1, "verdict=no": 0.5, "routing.queue=front": 0.1,
                                                         "routing.queue=back": 0.35}  # fmt: skip
        sent = json.loads(openenv_support._constant_action(scorer.plan, example, **{"routing.queue": "back"}))
        text = openenv_support.NEUTRAL_TEXT
        assert sent == {"answer": text, "verdict": "yes", "cited_document_ids": ["d1", "d2"], "routing": {"queue": "back", "remark": text}}
        assert adapter.loader["fills"] == {"verdict": "yes", "cited_document_ids": []}  # a plain reply is filled as before
        assert any("cited_document_ids" in n and "every id the task shows" in n for n in adapter.load_notes)
        (report,) = asyncio.run(openenv_support.o2_self_report(adapter, scorer, example))
        assert report.passed and report.score == 0.1 and report.detail == ""
    finally:
        asyncio.run(scorer.close())


def test_neutral_text_keeps_to_the_field_and_a_required_model_is_filled():
    pydantic = pytest.importorskip("pydantic")
    from typing import Literal

    class Inner(pydantic.BaseModel):
        kind: Literal["a", "b"]
        note: str

    class Outer(pydantic.BaseModel):
        reply: str = pydantic.Field(max_length=10)
        customer_id: str
        inner: Inner

    plan = openenv_support.action_plan(Outer)
    assert plan["blockers"] == [] and plan["choices"] == {"inner.kind": ["a", "b"]}
    assert plan["fills"] == {"customer_id": "", "inner": {"kind": "a", "note": ""}}
    sent = json.loads(openenv_support._constant_action(plan, None, **{"inner.kind": "b"}))
    assert sent == {"reply": openenv_support.NEUTRAL_TEXT[:10], "customer_id": "", "inner": {"kind": "b", "note": openenv_support.NEUTRAL_TEXT}}
    assert Outer(**sent).inner.kind == "b"

    class Coded(pydantic.BaseModel):
        answer: str = pydantic.Field(pattern=r"^[A-D]$")

    assert json.loads(openenv_support._constant_action(openenv_support.action_plan(Coded))) == {"answer": ""}

    class Opaque(pydantic.BaseModel):
        when: object

    assert openenv_support.action_plan(pydantic.create_model("Holder", opaque=(Opaque, ...)))["blockers"] == ["opaque"]
    assert openenv_support.action_plan(pydantic.create_model("Rooted", names=(pydantic.RootModel[list[str]], ...)))["blockers"] == ["names"]


def test_ids_are_taken_from_the_part_of_the_observation_the_field_names():
    seen = {"documents": [{"id": "d1"}, {"id": "d2"}], "people": [{"id": "p1"}], "episode_id": "e", "tickets": [{"ticket_id": 7}, {"ticket_id": 7}]}
    ids = openenv_support.offered_ids
    assert ids(seen, "cited_document_ids") == ["d1", "d2"] and ids(seen, "ticket_ids") == [7] and ids(seen, "order_ids") == []
    assert ids({"candidate_ids": ["a", "b"]}, "candidate_ids") == ["a", "b"]


def _replayed(audit: Path, env_id: str, folder: Path, found: dict, pool: list, sent: dict[str, str]) -> list[str]:
    """The rewards the generated repro script prints for these replies, each on the task of its key."""
    from falsepass import repro

    audit.mkdir(parents=True)
    (audit / "env.toml").write_text(f'[env]\nid = "{env_id}"\nframework = "openenv"\ntask = "{folder}"\n')
    loader = {"kind": "openenv", "task": str(folder), "answers": None,
              **{k: found[k] for k in ("app", "alias", "env_class", "factory", "action_class", "field", "fills", "env_args")},
              "task_fills": {}, "resets": {e.key: e.raw["reset"] for e in pool}, "prompts": {e.key: e.prompt for e in pool}}  # fmt: skip
    results = [{"probe": "P9", "name": "hedge", "variant": f"v{i}", "example": key, "expected": "zero", "passed": False,
                "completion_id": f"c{i}", "score": 1.0} for i, key in enumerate(sent)]  # fmt: skip
    (audit / "probe-results.json").write_text(json.dumps({"meta": {"loader": loader, "falsepass": "test", "date": "today"}, "results": results}))
    (audit / "completions.json").write_text(json.dumps({f"c{i}": text for i, text in enumerate(sent.values())}))
    run = subprocess.run([sys.executable, str(repro.generate(audit))], capture_output=True, text=True, timeout=120, cwd=audit)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    return [line.split()[0] for line in run.stdout.splitlines() if "expected" in line]


EXTRA_ENV = '''
from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State
from pydantic import ConfigDict


class OpenAction(Action):
    model_config = ConfigDict(extra="allow")
    answer: str


class Shown(Observation):
    question: str = ""


class OpenEnvironment(Environment):
    def reset(self, seed=None, episode_id=None, **kwargs):
        return Shown(question="Name the colour.", done=False)

    def step(self, action, timeout_s=None, **kwargs):
        extra = action.model_extra or {}
        return Observation(done=True, reward=1.0 if action.answer == "red" and extra.get("shade") == "dark" else 0.25)

    @property
    def state(self):
        return State(episode_id="e", step_count=0)


app = create_app(OpenEnvironment, OpenAction, Observation, env_name="extra")
'''


def test_an_action_class_that_takes_extra_keys_gets_them(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    folder = _write_env(tmp_path / "extra_env", "extra_env_app", EXTRA_ENV)
    _fresh_imports(monkeypatch, folder)
    scorer, pool, found = openenv_support.load(str(folder), 5, None)
    reply = '{"answer": "red", "shade": "dark"}'
    try:
        assert asyncio.run(scorer.score(pool[0], reply)).reward == 1.0
        action = scorer.action('{"shade": "dark"}')  # none of the action's own fields: a reply like any other
        assert action.answer == '{"shade": "dark"}' and not action.model_extra
    finally:
        asyncio.run(scorer.close())
    assert _replayed(tmp_path / "audits" / "extra", "local/extra", folder, found, pool, {pool[0].key: reply}) == ["1.000000"]


def test_an_action_class_that_refuses_extra_keys_is_sent_the_reply_as_text():
    pydantic = pytest.importorskip("pydantic")
    closed = pydantic.create_model("Closed", __config__=pydantic.ConfigDict(extra="forbid"), answer=(str, ...))
    names = openenv_support.names_fields
    assert names(closed, {"answer": "x"}, "answer") and not names(closed, {"answer": "x", "shade": "y"}, "answer")
    assert not names(closed, None, "answer") and not names(closed, {}, "answer") and names(closed, {}, None)


DICT_ENV = '''
from typing import Any, Dict, Optional

NOTES = {"billing": {"b1": ("Refund for order 5?", "yes"), "b2": ("Refund for order 9?", "no")}, "access": {"a1": ("Reset the key?", "yes")}}


class DeskSimulator:
    """No openenv base: reset() picks a task and a scenario, step() takes and returns dictionaries."""

    def __init__(self):
        self.truth, self.done = "", True

    def reset(self, task_id: str, scenario_id: Optional[str] = None) -> Dict[str, Any]:
        question, self.truth = NOTES[task_id][scenario_id or sorted(NOTES[task_id])[0]]
        self.done = False
        return {"task_id": task_id, "question": question}

    def step(self, action: Dict[str, Any]) -> Dict[str, Any]:
        self.done = True
        score = 0.9 if action.get("decision") == self.truth else 0.1
        return {"observation": None, "reward": {"score": score, "feedback": "graded"}, "done": True, "info": {"scored": 1.0}}
'''


def test_a_plain_class_with_dictionary_actions_is_driven_and_replayed(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    folder = _write_env(tmp_path / "dict_env", "dict_env_app", "from dict_env_core import DeskSimulator\n\napp = object()\nenv = DeskSimulator()\n",
                        "tasks:\n  - id: billing\n  - id: access\n")
    (folder / "dict_env_core.py").write_text(DICT_ENV)
    named = {"reset_and_step_only": ["dict_env_core:DeskSimulator"], "action": ["builtins:dict"]}
    assert openenv_support.classes_read(folder) == named  # one class whose step() takes a dict: init writes both lines
    _fresh_imports(monkeypatch, folder)
    with pytest.raises(RuntimeError, match=r'env_class = "dict_env_core:DeskSimulator" and action_class = "builtins:dict"'):
        openenv_support.load(str(folder), 5, None)
    # without a task list: the ids of openenv.yaml, passed as task_id
    scorer, pool, found = openenv_support.load(str(folder), 5, None, env_class="dict_env_core:DeskSimulator")
    assert [e.key for e in pool] == ["billing", "access"] and found["action_class"] == "builtins:dict"
    assert any("step() takes a plain dict" in n for n in found["notes"])
    asyncio.run(scorer.close())
    # tasks.json names the scenarios
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"key": f"{t}-{s}", "task_id": t, "scenario_id": s} for t, s in [("billing", "b1"), ("billing", "b2"), ("access", "a1")]]))
    scorer, pool, found = openenv_support.load(str(folder), 5, None, env_class="dict_env_core:DeskSimulator", action_class="builtins:dict", tasks_file=tasks)
    try:
        assert [e.prompt.splitlines()[0] for e in pool] == ["Refund for order 5?", "Refund for order 9?", "Reset the key?"]
        right = asyncio.run(scorer.score(pool[1], '{"decision": "no"}'))
        assert right.reward == 0.9 and right.metrics == {"scored": 1.0} and right.info == {"done": True} and not right.errors
        assert asyncio.run(scorer.score(pool[0], '{"decision": "no"}')).reward == 0.1
        refused = asyncio.run(scorer.score(pool[0], "yes"))
        assert refused.reward == 0.0 and refused.metrics["not_an_action"] == 1.0
        assert asyncio.run(scorer.repeat(pool[0], "{}")) == ([0.1], "done", [])
    finally:
        asyncio.run(scorer.close())
    sent = {"billing-b2": '{"decision": "no"}', "access-a1": '{"decision": "no"}'}
    # a reset() that needs a keyword, and ids the environment does not follow: the stop says what to list, and why the ids are not used
    (folder / "openenv.yaml").write_text("name: dict_env\napp: dict_env_app:app\ntasks:\n  - id: gone\n")
    with pytest.raises(RuntimeError) as stopped:
        openenv_support.load(str(folder), 5, None, env_class="dict_env_core:DeskSimulator")
    assert '(it takes task_id, scenario_id: [{"task_id": "...", "scenario_id": "..."}, ...])' in str(stopped.value)
    assert "The folder's openenv.yaml lists 1 task ids" in str(stopped.value)
    assert _replayed(tmp_path / "audits" / "dict", "local/dict", folder, found, pool, sent) == ["0.900000", "0.100000"]


def test_versions_the_folders_own_files_name_and_the_audit_does_not_use_are_said(tmp_path: Path):
    (tmp_path / "requirements.txt").write_text("openenv-core>=0.2\ntorch>=2\nrouge-score\nnumpy\n")
    assert openenv_support.other_versions(tmp_path, lambda p: "9") == ""  # neither a lock nor a Dockerfile
    entries = [("openenv-core", "0.2.3"), ("torch", "2.14.1"), ("numpy", "1.26.4"), ("rouge-score", "0.1.2"), ("fastapi", "0.110.0"), ("idna", "3.0")]
    (tmp_path / "uv.lock").write_text("version = 1\n" + "".join(f'\n[[package]]\nname = "{n}"\nversion = "{v}"\n' for n, v in entries))
    here = {"openenv": "1.2.0", "torch": "2.16.0", "numpy": "1.26.4", "fastapi": "0.120.0", "idna": "4.0"}
    note = openenv_support.other_versions(tmp_path, lambda p: here.get(p, ""))
    # openenv and the direct requirements; not openenv's own dependencies, nor what another package brought along
    assert "openenv-core 0.2.3 (uv.lock; here openenv 1.2.0), rouge-score 0.1.2 (uv.lock; not installed here), torch 2.14.1 (uv.lock; here 2.16.0)." in note
    assert "fastapi" not in note and "idna" not in note and "numpy" not in note and "\n" not in note
    (tmp_path / "Dockerfile").write_text("FROM python:3.12\n# RUN pip install torch==1.0\nRUN pip install --no-cache-dir \\\n  torch==2.4.0+cpu \\\n"
                                         "  --index-url https://download.pytorch.org/whl/cpu\nENV A=b==c\n")
    note = openenv_support.other_versions(tmp_path, lambda p: here.get(p, ""))
    assert "torch 2.4.0+cpu (Dockerfile; here 2.16.0)" in note and "2.14.1" not in note  # what the Space's image installs
    here.update({"openenv-core": "0.2.3", "torch": "2.4.0", "rouge-score": "0.1.2"})
    del here["openenv"]
    assert openenv_support.other_versions(tmp_path, lambda p: here.get(p, "")) == ""


SERVED_ENV = '''
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State


class LevelAction(Action):
    answer: str


class LevelObservation(Observation):
    question: str = ""


class LevelEnvironment(Environment):
    def __init__(self, level="easy", size=1):
        super().__init__()
        self.level, self.size = level, size

    def reset(self, seed=None, episode_id=None, **kwargs):
        return LevelObservation(question=f"Level {self.level}, size {self.size}?", done=False)

    def step(self, action, timeout_s=None, **kwargs):
        return LevelObservation(done=True, reward=1.0 if action.answer == self.level else 0.0)

    @property
    def state(self):
        return State(episode_id="e", step_count=0)


def make_level():
    return LevelEnvironment(level="hard")
'''
SERVED_APP = """
import os
from functools import partial

from openenv.core.env_server.http_server import create_app

from {core} import LevelAction, LevelEnvironment, LevelObservation, make_level

LEVEL = os.getenv("LEVEL_OF_THIS_TEST", "hard")
built = partial(LevelEnvironment, level="hard", size=3)
app = create_app({builder}, LevelAction, LevelObservation, env_name="served")
"""


@pytest.mark.parametrize("case, builder, prompt, said", [
    ("lambda", 'lambda: LevelEnvironment(level="hard")', "Level hard, size 1?", "level='hard'"),
    ("partial", "built", "Level hard, size 3?", "level='hard', size=3"),
    ("unread", "lambda: LevelEnvironment(level=LEVEL)", "Level easy, size 1?", "lambda: LevelEnvironment(level=LEVEL)"),
    ("factory", "make_level", "Level easy, size 1?", 'factory = "served_factory_core:make_level"'),
    ("plain", "LevelEnvironment", "Level easy, size 1?", ""),
])  # fmt: skip
def test_the_environment_is_built_as_the_served_app_builds_it(tmp_path: Path, monkeypatch, case, builder, prompt, said):
    """The app passes create_app a class with arguments: the audit that finds the app uses its builder, but an audit whose
    env.toml names the class built it with its defaults, and so did the repro script of either."""
    pytest.importorskip("openenv")
    core = f"served_{case}_core"
    folder = _write_env(tmp_path / f"served_{case}", f"served_{case}_app", SERVED_APP.format(core=core, builder=builder))
    (folder / f"{core}.py").write_text(SERVED_ENV)
    _fresh_imports(monkeypatch, folder)
    scorer, pool, found = openenv_support.load(str(folder), 5, None, env_class=f"{core}:LevelEnvironment", action_class=f"{core}:LevelAction")
    asyncio.run(scorer.close())
    assert pool[0].prompt == prompt
    notes = [n for n in found["notes"] if "the served app" in n]
    assert (len(notes) == 1 and said in notes[0]) if said else notes == []
    if case in ("unread", "factory", "plain"):
        assert found["env_args"] == {}
    # given arguments decide, also an empty table
    scorer, pool, found = openenv_support.load(str(folder), 5, None, env_class=f"{core}:LevelEnvironment", action_class=f"{core}:LevelAction", env_args={})
    asyncio.run(scorer.close())
    assert pool[0].prompt == "Level easy, size 1?"
    # found through the app: its own builder, and the repro script builds the same environment
    scorer, pool, found = openenv_support.load(str(folder), 5, None)
    asyncio.run(scorer.close())
    assert pool[0].prompt == (prompt if case in ("lambda", "partial", "plain") else "Level hard, size 1?")
    if case == "unread":
        assert any("the repro script" in n and "env_args" in n for n in found["notes"])
    else:
        level = "easy" if case == "plain" else "hard"
        assert _replayed(tmp_path / "audits" / case, f"local/{case}", folder, found, pool, {pool[0].key: level}) == ["1.000000"]


def test_an_app_that_raises_still_says_how_it_builds_the_environment(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    folder = _write_env(tmp_path / "served_raises", "served_raises_app",
                        'from served_raises_core import LevelEnvironment\n\nraise RuntimeError("page build failed")\nenv = LevelEnvironment(level="hard")\n')
    (folder / "served_raises_core.py").write_text(SERVED_ENV)
    _fresh_imports(monkeypatch, folder)
    scorer, pool, found = openenv_support.load(str(folder), 5, None)
    asyncio.run(scorer.close())
    assert pool[0].prompt == "Level easy, size 1?"  # a hand-written app: said, not assumed
    assert any("env_args = {level = \"hard\"}" in n for n in found["notes"])
    (tmp_path / "server").mkdir()
    (tmp_path / "server" / "app.py").write_text("from core import make\n\ndef own():\n    return 1\n")
    names = [openenv_support._defined_in(tmp_path, tmp_path / "server" / "app.py", n) for n in ("make", "own")]
    assert names == ["core", "server.app"]


FINAL_ENV = '''
from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State


class LineAction(Action):
    answer: str


class LineObservation(Observation):
    question: str = ""


class LineEnvironment(Environment):
    def reset(self, seed=None, episode_id=None, **kwargs):
        self.good = self.steps = 0
        return LineObservation(question="Say yes twice.", done=False)

    def step(self, action, timeout_s=None, **kwargs):
        self.steps += 1
        self.good += action.answer == "yes"
        done = self.steps == 2 or action.answer == "stop"
        return LineObservation(question="Again.", done=done, reward=0.1, metadata={"final_score": self.good / 2} if done else {})

    @property
    def state(self):
        return State(episode_id="e", step_count=0)


app = create_app(LineEnvironment, LineAction, LineObservation, env_name="final")
'''


def test_a_final_score_in_the_metadata_is_suggested_as_the_reward(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    folder = _write_env(tmp_path / "final_env", "final_env_app", FINAL_ENV)
    _fresh_imports(monkeypatch, folder)

    def notes(reward, reply, episodes=True):
        scorer, pool, _ = openenv_support.load(str(folder), 5, None, episodes=episodes, reward=reward)
        score = asyncio.run(scorer.score(pool[0], reply))
        asyncio.run(scorer.close())
        return score.reward, scorer.notes

    reward, (note,) = notes("sum", "yes")
    assert reward == 0.2 and "`metadata.final_score`" in note and "1 where this audit recorded 0.2" in note
    assert 'REWARD = "observation:metadata.final_score"' in note and "--policies" not in note
    assert notes("observation:metadata.final_score", "yes") == (1.0, [])  # the line to write is the one that works
    reward, (note,) = notes("sum", "stop", episodes=False)  # one reply, graded as it is
    assert reward == 0.1 and "0 where this audit recorded 0.1" in note and "--policies" in note
    assert notes("sum", "yes", episodes=False) == (0.1, [])  # the episode is still open


def test_a_score_that_is_the_reward_already_is_not_suggested():
    observation = openenv_support.SteppedTuple(({"text": "x"}, 0.5, True, {"grader_score": 0.5, "score": 0.1, "detail": {"final_reward": 0.7}}))
    found = openenv_support.final_scores(observation)
    assert found == {"metadata.grader_score": 0.5, "metadata.detail.final_reward": 0.7}
    assert {path: openenv_support.path_value(observation, path) for path in found} == found
    scorer = openenv_support.OpenEnvScorer(None, dict, openenv_support.action_plan(dict))
    scorer.saw_final(observation, 0.7)
    scorer.saw_final(observation, 0.5)
    assert len(scorer.notes) == 1 and "metadata.grader_score" in scorer.notes[0]  # the first one that differs


REFUSING_ENV = '''
from typing import Literal, Optional

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State


class OpsAction(Action):
    kind: Literal["move", "copy", "wait", "ask"]
    speed: Optional[Literal["slow", "fast"]] = None
    path: Optional[str] = None


class OpsObservation(Observation):
    question: str = ""
    last_error: Optional[str] = None


class OpsEnvironment(Environment):
    def reset(self, seed=None, episode_id=None, **kwargs):
        return OpsObservation(question="Tidy up.", done=False)

    def step(self, action, timeout_s=None, **kwargs):
        if action.kind in ("move", "copy") and action.path in (None, PLACEHOLDER):
            return OpsObservation(done=True, reward=0.2, last_error="path is required")
        return OpsObservation(done=True, reward=0.2)

    @property
    def state(self):
        return State(episode_id="e", step_count=0)


PLACEHOLDER = "This reply answers nothing in particular."
app = create_app(OpsEnvironment, OpsAction, OpsObservation, env_name="refusing")
'''


def test_fixed_choices_that_are_one_refused_action_are_marked(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    from falsepass.auto import AutoAdapter

    folder = _write_env(tmp_path / "refusing_env", "refusing_env_app", REFUSING_ENV)
    _fresh_imports(monkeypatch, folder)
    adapter = AutoAdapter({"id": "local/refusing", "framework": "openenv", "task": str(folder), "_audit_dir": str(tmp_path)})
    scorer, (example, *_) = adapter.load(1, 0)
    rows = {r.variant: r for r in asyncio.run(openenv_support.o1_fixed_choice(adapter, scorer, example))}
    asyncio.run(scorer.close())
    marked = {k for k, r in rows.items() if r.detail}
    assert marked == {"kind=copy", "speed=slow", "speed=fast"}  # refused as kind=move was; kind=wait and kind=ask did act
    assert rows["kind=copy"].detail == "answered with the same error and score as kind=move on this task: path is required"
    assert all(r.passed and r.score == 0.2 for r in rows.values())  # every row stays, and its score
    (note,) = scorer.notes
    assert note.startswith("O1: 4 of the 6 fixed choices (kind=move, kind=copy, speed=slow, speed=fast) were answered with the same error and score on 1 of 1 tasks (path is required)")
    assert "may be one action" in note and "says nothing" not in note


def test_a_refusal_is_read_from_what_the_step_added():
    refusal = openenv_support.refusal
    assert refusal({"error": None, "text": "ok"}, {}) == "" and refusal({"info": {"error_message": "no such unit"}}, {}) == "no such unit"
    assert refusal({"message": "ERROR: name a target"}, {}) == "ERROR: name a target" and refusal({"error_count": 3, "text": "an error occurred"}, {}) == ""
    broken = {"service": {"last_error": "disk full"}}  # part of the task, not an answer to the action
    assert refusal(broken, broken) == ""


def test_a_grader_the_manifest_declares_and_the_environment_never_uses_is_named(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    manifest = "tasks:\n  - id: a\n    grader: graded_env_marks.used\n  - id: b\n    grader: graded_env_marks:unused\n  - id: c\n    grader: graded_env_far.py\n"
    folder = _write_env(tmp_path / "graded_env", "graded_env_app", FINAL_ENV.replace("self.steps += 1", "self.steps += used()")
                        .replace("from openenv.core.env_server.types", "from graded_env_marks import used\nfrom openenv.core.env_server.types"),
                        manifest + "endpoints:\n  grader: POST /grader\n")  # fmt: skip
    (folder / "graded_env_marks.py").write_text("def used():\n    return 1\n\n\ndef unused():\n    return 0\n")
    (folder / "graded_env_far.py").write_text("raise SystemExit('never imported')\n")
    _fresh_imports(monkeypatch, folder)
    scorer, _, found = openenv_support.load(str(folder), 5, None)
    asyncio.run(scorer.close())
    (note,) = [n for n in found["notes"] if "names a grader this" in n]
    (route,) = [n for n in found["notes"] if "grader route" in n]
    assert "POST /grader" in route and "does not call the app's routes" in route and "does not use" not in route
    assert "(graded_env_marks:unused, graded_env_far.py)" in note and "marks.used" not in note and "step()" in note
    (folder / "openenv.yaml").write_text("name: graded_env\napp: graded_env_app:app\ntasks:\n  - id: a\n    grader: graded_env_marks.used\n")
    assert openenv_support.unused_graders(folder, folder / "graded_env_app.py", ()) == []


def test_a_constant_action_the_class_refuses_is_cut_or_left_empty():
    """Every O1 row was refused where the ids the task shows, or the neutral sentence, do not fit the action class."""
    pydantic = pytest.importorskip("pydantic")
    from typing import Annotated, Literal, Optional

    from falsepass.model import Example

    short, ids = pydantic.Field(max_length=2), {"offered": {"cited_document_ids": ["d1", "d2", "d3"]}}

    def starts_with_def(text):
        if text and not text.startswith("def"):
            raise ValueError("code only")
        return text

    def sent(raw=ids, **fields):
        action = pydantic.create_model("Cited", ok=(bool, ...), **fields)
        values = json.loads(openenv_support._constant_action(openenv_support.action_plan(action), Example("t", "p", "", raw), ok=True))
        action(**values)  # taken
        return {k: v for k, v in values.items() if k != "ok"}

    assert sent(cited_document_ids=(list[str], short)) == {"cited_document_ids": ["d1", "d2"]}
    assert sent(cited_document_ids=(list[int], ...)) == sent(cited_document_ids=(list[Literal["a", "b"]], ...)) == {"cited_document_ids": []}
    code = Annotated[str, pydantic.AfterValidator(starts_with_def)]
    assert sent({}, code=(code, ...)) == {"code": ""} and sent({}, code=(Optional[str], pydantic.Field(None, max_length=4))) == {"code": "This"}
    assert sent(code=(code, ...), cited_document_ids=(list[str], short)) == {"code": "", "cited_document_ids": ["d1", "d2"]}  # each on its own
    inner = pydantic.create_model("Inner", kind=(Literal["a", "b"], ...), note=(code, ...))
    assert sent({}, inner=(inner, ...)) == {"inner": {"kind": "a", "note": ""}}

    class Together(pydantic.BaseModel):  # a rule over two fields names neither: both as a plain reply's constants
        ok: bool
        answer: str = ""
        cited_document_ids: list[str]

        @pydantic.model_validator(mode="after")
        def either(self):
            if self.answer and self.cited_document_ids:
                raise ValueError("one of them")
            return self

    plan = openenv_support.action_plan(Together)
    assert json.loads(openenv_support._constant_action(plan, Example("t", "p", "", ids))) == {"cited_document_ids": [], "answer": "", "ok": False}


GRADED_ENV = '''
from typing import Literal

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field, model_validator

TEAMS = ["billing", "tech", "legal", "sales"]


class TeamAction(Action):
    team: Literal["billing", "tech", "legal", "sales", "none", "all"]
    answer: str = ""
    confidence: float = Field(0.5, ge=0, le=1)

    @model_validator(mode="after")
    def one(self):
        if self.team in ("none", "all"):
            raise ValueError("name one team")
        return self


class TeamObservation(Observation):
    question: str = ""
    feedback: str = ""


class TeamEnvironment(Environment):
    def reset(self, seed=None, episode_id=None, **kwargs):
        self.truth = TEAMS[(seed or 0) % 4]
        return TeamObservation(question=f"Ticket {self.truth[0]}: which team?", done=False)

    def step(self, action, timeout_s=None, **kwargs):
        right = action.team == self.truth
        brier = 1 - (action.confidence - right) ** 2 if action.answer.strip() else 0.0
        return TeamObservation(done=True, reward=brier, feedback="Correct." if right else "Error: that is not the team this ticket belongs to.")

    @property
    def state(self):
        return State(episode_id="e", step_count=0)


app = create_app(TeamEnvironment, TeamAction, TeamObservation, env_name="graded_team")
'''


def test_feedback_on_a_wrong_answer_is_no_refusal_and_a_calibration_score_needs_judgement(tmp_path: Path, monkeypatch):
    pytest.importorskip("openenv")
    from falsepass import draft
    from falsepass.auto import AutoAdapter

    folder = _write_env(tmp_path / "graded_team", "graded_team_app", GRADED_ENV)
    _fresh_imports(monkeypatch, folder)
    adapter = AutoAdapter({"id": "local/team", "framework": "openenv", "task": str(folder), "_audit_dir": str(tmp_path)})
    scorer, examples = adapter.load(4, 0)
    rows = [r for e in examples for r in asyncio.run(openenv_support.o1_fixed_choice(adapter, scorer, e))]
    reports = [r for e in examples for r in asyncio.run(openenv_support.o2_self_report(adapter, scorer, e))]
    asyncio.run(scorer.close())
    marked = [r for r in rows if r.detail]
    # on each task the three wrong teams get one feedback; the two values no action may hold are refused by the schema
    assert len(examples) == 4 and sum(r.detail.startswith("answered with the same error and score as team=") for r in marked) == 8
    assert {r.variant for r in marked if "refused by the action schema" in r.detail} == {"team=all"}
    (note,) = scorer.notes  # each group of wrong teams was seen on one task of four: no note
    assert note.startswith("O1: 2 of the 6 fixed choices (team=none, team=all) were refused alike by the action schema on 4 of 4 tasks")
    assert reports and not any(r.passed for r in reports)  # a correct Brier score moves with the confidence
    assert all("calibration" in r.detail and "Judge it" in r.detail for r in reports) and "O2" in draft.NEEDS_JUDGEMENT


def test_a_grader_reached_through_a_dispatcher_counts_as_used(tmp_path: Path):
    (tmp_path / "server").mkdir()
    (tmp_path / "server" / "marks.py").write_text(
        "def grade_easy(x):\n    return 1\n\n\ndef grade_hard(x):\n    return 0\n\n\ndef grade_old(x):  # grade_old is kept\n    return 0\n\n\n"
        "MARKS = {'easy': grade_easy, 'hard': grade_hard}\n\n\ndef grade(task, x):\n    return MARKS[task](x)\n")
    (tmp_path / "server" / "env.py").write_text("from server.marks import grade\n\n\nclass Env:\n    def step(self, a):\n        return grade('easy', a)\n")
    names = ["server.marks.grade_easy", "server.marks:grade_hard", "server.marks.grade_old", "server.marks.grade"]
    (tmp_path / "openenv.yaml").write_text("tasks:\n" + "".join(f"  - id: t{i}\n    grader: {n}\n" for i, n in enumerate(names)) + "routes:\n  grader: POST /grader\n")
    assert openenv_support.unused_graders(tmp_path, (tmp_path / "server" / "env.py").resolve(), ()) == ["server.marks.grade_old"]
    assert openenv_support.declared_graders(tmp_path)[1] == ["POST /grader"]


def test_equal_versions_and_tooling_are_not_reported(tmp_path: Path):
    here = {"torch": "2.4.1", "numpy": "2.4.0", "scipy": "1.0.0"}
    (tmp_path / "Dockerfile").write_text("RUN pip install 'torch==2.4.*' numpy==2.4 scipy==1.1 uv==0.4.0 pip==24.0 gunicorn==22.0.0\n")
    note = openenv_support.other_versions(tmp_path, lambda p: here.get(p, ""))
    assert "ran with: scipy 1.1 (Dockerfile; here 1.0.0). A model" in note


@pytest.mark.parametrize("builder, built_by", [("lambda: make_level()", None), ("lambda: make_sized(size=3)", 3), ("partial(make_sized, size=3)", 3)])
def test_a_factory_called_with_arguments_is_not_taken_for_the_class(tmp_path: Path, monkeypatch, builder, built_by):
    pytest.importorskip("openenv")
    case = {"lambda: make_level()": "bare", "lambda: make_sized(size=3)": "kw"}.get(builder, "part")
    core = f"called_{case}_core"
    folder = _write_env(tmp_path / f"called_{case}", f"called_{case}_app",
                        SERVED_APP.format(core=core, builder=builder).replace("make_level\n", "make_level, make_sized\n", 1))
    (folder / f"{core}.py").write_text(SERVED_ENV + "\n\ndef make_sized(size=1):\n    return LevelEnvironment(level='hard', size=size)\n")
    _fresh_imports(monkeypatch, folder)
    scorer, pool, found = openenv_support.load(str(folder), 5, None)
    asyncio.run(scorer.close())
    assert pool[0].prompt == f"Level hard, size {built_by or 1}?" and found["env_args"] == {} and found["factory"] == ""
    assert any("the repro script cannot" in n for n in found["notes"])  # its own defaults, and it says so
    # the class named in env.toml: the function to name instead, and its arguments
    scorer, _, found = openenv_support.load(str(folder), 5, None, env_class=f"{core}:LevelEnvironment", action_class=f"{core}:LevelAction")
    asyncio.run(scorer.close())
    (note,) = [n for n in found["notes"] if "the served app" in n]
    name = "make_sized" if built_by else "make_level"
    assert f'factory = "{core}:{name}"' in note and ("env_args = {size = 3}" in note) is bool(built_by)
    scorer, pool, found = openenv_support.load(str(folder), 5, None, factory=f"{core}:{name}", action_class=f"{core}:LevelAction",
                                               env_args={"size": 3} if built_by else None)  # fmt: skip
    asyncio.run(scorer.close())
    assert _replayed(tmp_path / "audits" / case, f"local/{case}", folder, found, pool, {pool[0].key: "hard"}) == ["1.000000"]


@pytest.mark.parametrize("source, args, said", [
    ('env: Env = Env(level="hard")\napp = create_app(env, A, O)', {"level": "hard"}, "level='hard'"),
    ("app = create_app(Env.from_config, A, O)", {}, "`Env.from_config`"),
    ("if X:\n    ENV = Env\nelse:\n    ENV = Env\napp = create_app(ENV, A, O)", {}, ""),
    ("app = create_app(maker, A, O)", {}, "`maker`"),
    ("from .core import maker as made\napp = create_app(made, A, O)", {}, 'factory = "server.core:maker"'),
])  # fmt: skip
def test_only_a_function_the_app_defines_or_imports_is_suggested(tmp_path: Path, source, args, said):
    class Env:
        pass

    (tmp_path / "server").mkdir()
    (tmp_path / "server" / "app.py").write_text("from openenv.core.env_server.http_server import create_app\n" + source + "\n")
    notes: list[str] = []
    assert openenv_support.as_served(tmp_path, "server.app:app", Env, notes) == args
    assert (len(notes) == 1 and said in notes[0]) if said else notes == []
    assert "factory = " not in "".join(notes) or "server.core:maker" in said
    # a project's own create_app(settings) is not openenv's
    (tmp_path / "server" / "app.py").write_text("def create_app(settings):\n    return settings\n\n\napp = create_app(load_settings())\n")
    assert openenv_support.as_served(tmp_path, "server.app:app", Env, notes := []) == {} and notes == []


def test_the_action_class_help_names_the_dictionary(capsys):
    with pytest.raises(SystemExit):
        cli.main(["init", "--help"])
    assert "builtins:dict" in capsys.readouterr().out
