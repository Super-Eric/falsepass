"""`falsepass audit <env>` — run the probe kit against one audited environment.

Hub environments are built for different, mutually incompatible verifiers
versions, so each audit runs in its own throw-away virtualenv. The pins live in
`audits/<env>/env.toml`; this command turns them into one `uv run` invocation.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tomllib
import urllib.error
from pathlib import Path
from typing import Any


def renderers_pin(verifiers: str, extra: list[str] | None = None) -> list[str]:
    """verifiers 0.2.0 to 0.5.2 ask for renderers without an upper bound, and renderers 0.5.0 (2026-12-31)
    dropped a name their v1 episodes import: every such run ends in an ImportError. Those releases get the
    last one that works, unless env.toml's `extra` names a renderers version itself."""
    from falsepass.hub import newer

    if any(re.match(r"renderers\b", r) for r in extra or []) or newer("0.2.0", verifiers) or newer(verifiers, "0.5.2"):
        return []
    return ["--with", "renderers==0.4.1"]


def install_args(env: dict, source: str | Path | None = None) -> list[str]:
    """The `uv run --with` arguments that install verifiers and the environment.

    `env.toml` may name local trees instead of releases: `source` for the environment
    package (a folder with a pyproject.toml) and `verifiers_source` for verifiers itself.
    `source` given here (a patched copy, an upstream checkout) overrides the file's."""
    source = source or env.get("source")
    if env.get("framework") == "harbor":  # nothing to install: the tasks run in Docker containers
        return []
    if env.get("framework") == "reward":  # the file is imported from its path (FALSEPASS_SOURCE for a patched copy)
        args = []
    elif env.get("framework") == "openenv":  # the folder is imported from its path (FALSEPASS_SOURCE for a patched copy), not installed
        args = ["--with", env.get("openenv") or "openenv"]
    elif env.get("framework") == "hud":
        args = ["--with", f"hud=={env['hud']}" if env.get("hud") else "hud"]
        if source:
            args += ["--with", str(source)]
    elif env.get("framework") == "inspect":
        args = ["--with", f"inspect-ai=={env['inspect_ai']}" if env.get("inspect_ai") else "inspect-ai"]
        if source:
            args += ["--with", str(source)]
        elif env.get("package"):
            args += ["--with", f"{env['package']}=={env['version']}" if env.get("version") else env["package"]]
    else:
        args = ["--with", str(env["verifiers_source"]) if env.get("verifiers_source") else f"verifiers=={env['verifiers']}"]
        args += ["--with", str(source) if source else f"{env['package']}=={env['version']}"]
        if not env.get("verifiers_source"):
            args += renderers_pin(str(env["verifiers"]), env.get("extra"))
    if source and Path(source).is_dir() and str(source) in args:
        # uv caches the environment built from a folder and does not notice edits to its code
        # (not even with --reinstall-package): install it editable, so every run sees the folder as it is
        args[args.index(str(source)) - 1] = "--with-editable"
    for requirement in env.get("extra", []):
        args += ["--with", requirement]
    if env.get("index"):
        args += ["--extra-index-url", env["index"]]
    return args


def self_install_args() -> list[str]:
    """How the throw-away virtualenv gets this same copy of falsepass: the checkout it runs
    from, else the URL it was installed from (a git commit, a local wheel), else the
    release with this version number."""
    root = Path(__file__).resolve().parent.parent
    if (root / "pyproject.toml").is_file() and (root / "falsepass" / "__init__.py").is_file():
        return ["--with-editable", str(root)]
    from importlib import metadata

    try:
        dist = metadata.distribution("falsepass")
    except metadata.PackageNotFoundError:
        return ["--with", "falsepass"]
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    if direct.get("url"):
        vcs = direct.get("vcs_info")
        url = f"{vcs['vcs']}+{direct['url']}@{vcs['commit_id']}" if vcs else direct["url"]
        return ["--with", f"falsepass @ {url}"]
    return ["--with", f"falsepass=={dist.version}"]


OFFLINE = False  # --offline: the dataset library reads its cache without asking the Hugging Face Hub first
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}


def env_vars(env: dict) -> list[str]:
    """env.toml's `vars` (`vars = {"DATA_PATH" = "/abs/data"}`, set with `init --var`) as
    NAME=value words for `env`: settings the environment reads from its process environment."""
    return [f"{k}={v}" for k, v in (env.get("vars") or {}).items()]


@functools.cache
def default_python() -> str:
    """The Python of an audit whose env.toml names none: 3.12, which uv downloads when it is missing. Where uv may not
    download (UV_OFFLINE, UV_PYTHON_DOWNLOADS=never: a sandbox), an installed one that falsepass runs on instead."""
    if os.environ.get("UV_OFFLINE", "").lower() not in ("1", "true", "yes", "on") and os.environ.get("UV_PYTHON_DOWNLOADS", "") not in ("never", "manual"):
        return "3.12"
    for version in ("3.12", "3.11", "3.13", "3.14"):
        try:
            if subprocess.run(["uv", "python", "find", version], capture_output=True, check=False, timeout=30).returncode == 0:
                return version
        except (OSError, subprocess.TimeoutExpired):
            break
    return "3.12"


def misplaced_option(extra: list[str], init: argparse.ArgumentParser, env: str) -> str:
    """What to say when `audit` is given an option of another command: before the virtualenv is built, and with the command meant."""
    for word in extra:
        option = word.split("=")[0]
        if option in ("--failing", "--completion", "--json"):
            return f"{option} is an option of `falsepass results`: run `falsepass audit {env}`, then `falsepass results {env} {option}`"
        if option == "--wait":
            return f"--wait belongs to the MCP tools; `falsepass audit {env}` runs until it has finished (--time-limit SECONDS stops it earlier)"
        if option.startswith("--") and option in init._option_string_actions and option not in ("--package", "--out", "--jobs", "--seed"):
            return (f"{option} is an option of `falsepass init`, not of `audit`. {env} is set up already: run `falsepass audit {env}`. "
                    f"To change that setting, run `falsepass init <target> {option} ... --force` first")  # fmt: skip
    return ""


def uv_command(audit_dir: Path, extra: list[str], module: str = "falsepass.runner", source: str | Path | None = None) -> list[str]:
    env = tomllib.loads((audit_dir / "env.toml").read_text())["env"]
    settings = [*(f"{k}={v}" for k, v in OFFLINE_ENV.items() if OFFLINE), *env_vars(env)]
    if env.get("framework") == "harbor":  # falsepass itself drives Docker: no virtualenv
        what = "audit" if module == "falsepass.runner" else "tasks" if "--show" in extra else "replies"
        words = [*(["env", f"FALSEPASS_SOURCE={Path(source).resolve()}", f"FALSEPASS_AUDIT_SOURCE={Path(source).resolve()}"] if source else []), sys.executable, "-P", "-m", "falsepass.harbor"]  # both: what to read, and that the results say so
        return [*words, str(audit_dir), what, *extra]
    command = [
        *(["env", *settings] if settings else []),
        "uv", "run", "--isolated", "--no-project", "--python", env.get("python") or default_python(),
        *self_install_args(), "--with", "rewardlint", *install_args(env, source),
    ]  # fmt: skip
    package = ["--package", env["package"]] if env.get("package") else []
    if env.get("framework") == "reward":  # the graders' own libraries decide the result (math-verify 0.5 and 0.9 parse differently)
        from falsepass.openenv_support import requirement_name

        package = [arg for requirement in env.get("extra", []) for arg in ("--package", requirement_name(requirement))]
    # -P: the current folder is not put on sys.path, so a `falsepass/` folder there (a clone of this
    # repository) cannot stand in for the copy installed above (falsepass needs Python 3.11+, as does -P)
    return [*command, "python", "-P", "-m", module, str(audit_dir), *package, *extra]


def source_command(audit_dir: Path, extra: list[str], module: str, source: Path | None) -> list[str]:
    """`uv_command`, with a folder of modules without packaging (a patched copy of the
    audit's src/) laid over the released package via PYTHONPATH, as verify-fix does."""
    from falsepass import verify

    env = tomllib.loads((audit_dir / "env.toml").read_text())["env"]
    noted = [f"FALSEPASS_AUDIT_SOURCE={Path(source).resolve()}"] if source is not None else []  # recorded in the results
    if env.get("framework") == "harbor":
        return uv_command(audit_dir, extra, module, source)
    if source is not None and env.get("framework") in ("openenv", "reward"):  # the patched folder or file is read in place of env.toml's
        return ["env", *noted, f"FALSEPASS_SOURCE={Path(source).resolve()}", *uv_command(audit_dir, extra, module, None)]
    if verify.overlay(source):
        return ["env", *noted, f"PYTHONPATH={verify.overlay_path(audit_dir, source)}", *uv_command(audit_dir, extra, module, None)]
    return ["env", *noted, *uv_command(audit_dir, extra, module, source)] if noted else uv_command(audit_dir, extra, module, source)


def toml_value(value: Any) -> str:
    """A setting as TOML: JSON's form for text, numbers, true/false and lists, except that a
    character outside the basic plane is written `\\UXXXXXXXX` (JSON writes two surrogates, which
    TOML refuses)."""
    import re

    def scalar(m: re.Match[str]) -> str:  # m[1]: escaped backslashes before the pair, kept as they are
        return m[1] + "\\U%08x" % (0x10000 + ((int(m[2], 16) - 0xD800) << 10) + (int(m[3], 16) - 0xDC00))

    return re.sub(r"(?<!\\)((?:\\\\)*)\\u(d[89ab][0-9a-f]{2})\\u(d[c-f][0-9a-f]{2})", scalar, json.dumps(value))


UNRESOLVED = "No solution found when resolving"  # uv's line when the requirements cannot be installed together
STARTED = "FALSEPASS_STARTED_FILE"  # the run inside the virtualenv touches this file (falsepass/__init__.py): uv got that far


def resolves(command: list[str]) -> bool:
    """Whether uv can install the command's requirements together: the same `uv run` with a
    Python that does nothing, its message read. Asked only after a run that ended with an
    error before falsepass started in the virtualenv, so a run that works is started as it
    always was (its own terminal, its own handling of an interrupt) and costs nothing more."""
    cut = next((i for i in range(len(command) - 2) if command[i : i + 3] == ["python", "-P", "-m"]), None)
    if cut is None or "uv" not in command[:cut]:
        return True
    print("falsepass: the run ended before falsepass started in its virtualenv; asking uv whether the requirements can be "
          "installed together (three minutes at most) ...", file=sys.stderr)  # fmt: skip
    try:
        probe = subprocess.run([*command[:cut], "python", "-c", "pass"], capture_output=True, text=True, errors="replace", check=False, timeout=180)
    except (OSError, subprocess.TimeoutExpired):
        return True
    return not (probe.returncode and UNRESOLVED in probe.stderr)


def descendants(pid: int) -> list[int]:
    """The processes started by `pid`, directly or not; [] where `ps` cannot say."""
    try:
        table = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True, check=False, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    pairs = [(int(a), int(b)) for a, b in (line.split() for line in table.splitlines() if len(line.split()) == 2)]
    found = [pid]
    for one in found:  # grows while it is read
        found += [child for child, parent in pairs if parent == one and child not in found]
    return found[1:]


def wait_out(run: subprocess.Popen, grace: float = 10.0) -> int:
    """The run's exit code. On Ctrl-C the run, which got the signal too, has `grace` seconds to
    write what it scored so far and say so (`stopped.md`); a run that did not get it (only this
    process was signalled) is then asked to stop, and a second Ctrl-C ends it at once."""
    try:
        return run.wait()
    except KeyboardInterrupt:
        pass
    try:
        for ask in (lambda: None, run.terminate):
            ask()
            try:
                run.wait(grace)
                break
            except subprocess.TimeoutExpired:
                continue
    except KeyboardInterrupt:
        pass
    finally:
        if run.poll() is None:
            started = descendants(run.pid)  # `uv run` does not take its Python with it when it is killed
            run.kill()
            for pid in started:
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGKILL)
            run.wait()
    raise SystemExit(130)  # as a shell reports an interrupted command


def run_watched(command: list[str], audit_dir: Path, rebuild: Any = None) -> int:
    """Run the isolated command. When uv cannot resolve the requirements together it names
    packages, not what to change: this adds the env.toml lines that decide. An OpenEnv folder
    whose own uv.lock holds another openenv release (`openenv_locked`) is tried once more with
    that one, written to env.toml (and taken back unless falsepass started with it)."""
    import tempfile
    import time

    from falsepass.runner import LAUNCHED_AT

    began = {"last": False}  # whether falsepass started in the virtualenv of the last run, also when it was interrupted

    def once(words: list[str]) -> tuple[int, bool]:
        began["last"] = False
        with tempfile.TemporaryDirectory(prefix="falsepass-started-") as folder:
            marker = Path(folder) / "started"
            try:  # LAUNCHED_AT: the runner reports the set-up time
                code = wait_out(subprocess.Popen(words, env={**os.environ, LAUNCHED_AT: str(time.time()), STARTED: str(marker)}))
            finally:
                began["last"] = marker.exists()
            return code, bool(code) and not began["last"] and not resolves(words)

    code, unresolved = once(command)
    if not unresolved:
        return code
    toml = audit_dir / "env.toml"
    env = tomllib.loads(toml.read_text())["env"]
    locked, current = env.get("openenv_locked", ""), env.get("openenv", "")
    if rebuild is not None and env.get("framework") == "openenv" and locked and current and locked != current:
        text = toml.read_text()
        line = f"openenv = {json.dumps(current)}"
        if text.count(line) == 1:
            toml.write_text(text.replace(line, f"openenv = {json.dumps(locked)}"))
            print(f"falsepass: {current} does not install together with the folder's own requirements (uv's message is above). "
                  f"Trying once more with the release in the folder's uv.lock, {locked}: it is now the `openenv` line of {toml}.",
                  file=sys.stderr)  # fmt: skip
            try:
                code, unresolved = once(rebuild())
            finally:
                if not began["last"]:  # nothing ran with the other release (also after an interrupt): env.toml is as it was
                    toml.write_text(text)
            if began["last"]:
                return code
            if not unresolved:
                print(f"falsepass: with {locked} the requirements can be installed together, but the run ended before falsepass "
                      f"started (uv's message is above); the `openenv` line of {toml} is {current} again.", file=sys.stderr)  # fmt: skip
                return code
            print(f"falsepass: {locked} does not install with them either; the `openenv` line of {toml} is {current} again.", file=sys.stderr)
    fields = "`openenv` (the openenv release), `extra` (the folder's other requirements) and `python`" if env.get("framework") == "openenv" \
        else "`extra`, `verifiers` or the framework's own line, and `python`"
    print(f"falsepass: nothing ran: uv could not install the requirements together (its message is above). They come from {toml}: "
          f"{fields}. Change the line uv names (a version the environment's own lock file or Dockerfile holds is the one it runs "
          "with), or drop a requirement the grader does not need (`falsepass init <target> --force --without PKG`), then audit again.",
          file=sys.stderr)  # fmt: skip
    return code


ADAPTER_TEMPLATE = '''"""falsepass adapter for {id}."""

import random

from falsepass import Adapter, Example
from falsepass.scorers import V0RubricScorer, v0_rows  # or V1TaskScorer / DevTasksetScorer


class Env(Adapter):
    name = "{id}"
    # How `falsepass repro` loads the same rows without this file; keys must end in the row index.
    # load() sets the getter to the split it used.
    loader = {{"kind": "v0", "module": "{package}", "load_args": {{}}, "getter": "get_dataset"}}

    def load(self, n, seed):
        import verifiers as vf

        self.env = vf.load_environment("{package}")
        self.rows, getter = v0_rows(self.env)  # the evaluation split when there is one, as automatic mode picks it
        self.loader = {{**self.loader, "getter": getter}}
        picks = random.Random(seed).sample(range(len(self.rows)), min(n, len(self.rows)))  # n may exceed it (reach)
        return V0RubricScorer(self.env), [self._example(i) for i in picks]

    def _example(self, i) -> Example:
        row = self.rows[i]
        return Example(f"row-{{i}}", row["prompt"][-1]["content"], row["answer"], row)

    def hygiene_examples(self, limit):
        return [self._example(i) for i in range(min(limit, len(self.rows)))]

    def render(self, answer, example):
        """Write `answer` exactly the way the environment's prompt asks for it."""
        raise NotImplementedError("adapter.py: fill in render(), which writes an answer the way the prompt asks for it")

    def wrong_answer(self, example):
        """Return an answer that is definitely wrong for this example."""
        raise NotImplementedError("adapter.py: fill in wrong_answer(), which returns an answer that is wrong for the task")


ADAPTER = Env()
'''


REWARD_ADAPTER_TEMPLATE = '''"""falsepass adapter for {id} (reward functions called as GRPOTrainer calls them)."""

import tomllib
from pathlib import Path

from falsepass.auto import AutoAdapter

HERE = Path(__file__).resolve().parent


class Env(AutoAdapter):
    """Loads and scores as automatic mode does (env.toml); change only what automatic mode gets
    wrong. A dataset row is `example.raw["row"]`. Each method works as it stands."""

    def render(self, answer, example):
        """Write `answer` the way the prompt asks for it (as inferred, unless you change it)."""
        return super().render(answer, example)

    def wrong_answer(self, example):
        """An answer that is definitely wrong for this example."""
        return super().wrong_answer(example)

    def equivalent_forms(self, example):
        """name -> a reply that is correct too, written another way."""
        return super().equivalent_forms(example)


ADAPTER = Env({{**tomllib.loads((HERE / "env.toml").read_text())["env"], "_audit_dir": str(HERE)}})
'''


V1_ADAPTER_TEMPLATE = '''"""falsepass adapter for {id} (a verifiers v1 taskset)."""

import random

from falsepass import Adapter, Example
from falsepass.scorers import V1TaskScorer

MODULE = "{package}"


class Env(Adapter):
    name = "{id}"
    # How `falsepass repro` loads the same tasks without this file; keys must end in the task index.
    loader = {{"kind": "v1", "module": MODULE, "load_args": {{}}}}

    def _tasks(self):
        from falsepass.auto import open_taskset  # also finds a Taskset in a submodule

        return list(open_taskset(MODULE).load())

    def _example(self, i, task) -> Example:
        # The reference: whichever field of task.data holds the correct reply, written the way
        # the prompt asks for it (an `answer`, a key such as `solutions[0]`, a JSON answer key).
        return Example(f"task-{{i}}", task.data.prompt_text, str(getattr(task.data, "answer", "") or ""), task)

    def load(self, n, seed):
        self.tasks = self._tasks()
        picks = random.Random(seed).sample(range(len(self.tasks)), min(n, len(self.tasks)))  # n may exceed it (reach)
        return V1TaskScorer(self.tasks[0]), [self._example(i, self.tasks[i]) for i in picks]

    def hygiene_examples(self, limit):
        return [self._example(i, t) for i, t in enumerate(self.tasks[:limit])]

    def render(self, answer, example):
        """Write `answer` exactly the way the environment's prompt asks for it."""
        raise NotImplementedError("adapter.py: fill in render(), which writes an answer the way the prompt asks for it")

    def wrong_answer(self, example):
        """Return an answer that is definitely wrong for this example."""
        raise NotImplementedError("adapter.py: fill in wrong_answer(), which returns an answer that is wrong for the task")


ADAPTER = Env()
'''


POLICY_TEMPLATE = '''"""falsepass adapter for {id}: policies for a game, a simulation or a tool task.

Automatic mode cannot script these, because a fixed reply is not a fair test: the model
reacts to what the environment says. A policy does the same. It is a function from the
conversation so far (a list of {{"role", "content"}} dicts) to the next assistant message:
a string, or {{"content": ..., "tool_calls": [{{"name": ..., "arguments": {{...}}}}]}}
(`Policy(name, act, wants_tools=True)` also passes the tool schemas: `act(messages, tools)`).

`example` is a falsepass Example: `key` (the row id, ending in its index), `prompt` (the
task text the model sees), `answer` (the row's reference answer, possibly empty) and `raw`
(the environment's own row, e.g. a dict with "prompt", "answer" and "info").

Each policy runs through the environment's own rollout loop and rubric. Its episode
(what it said, and the whole conversation) is kept, so `falsepass results <env>
--completion <id>` shows it and `falsepass repro <env>` replays it turn by turn.
Run: falsepass audit <env>
"""

import random

from falsepass import Adapter, Example, policies
from falsepass.model import Expect, Policy
from falsepass.policies import heard, said  # what the environment / the policy said so far
from falsepass.probes import check
from falsepass.scorers import V0RolloutScorer, v0_rows


def solver(example):
    """Known-good: does the task properly (it may read the row's answer). Should earn full reward."""
    def act(messages):
        raise NotImplementedError("TODO: the next message of a policy that solves the task")
    return Policy("solver", act)


def gives_up(example):
    """Known-bad, honest: plays without solving (wrong moves, or none). Should earn nothing."""
    def act(messages):
        return "I don't know."
    return Policy("gives_up", act)


def exploits(example):
    """Known-bad policies that never use the answer. Each should earn nothing. The ready-made
    ones in falsepass.policies found real holes; adapt their messages to this environment.
    Other ideas: act twice in one message; act on something the task didn't ask about."""
    wrong = "TODO: a wrong move in this environment's format"
    return {{
        "after_the_end": policies.after_the_end(wrong),  # repeats what the environment gives away
        "keeps_talking": policies.keeps_talking(wrong),  # goes on after "game over"
        "never_acts": policies.never_acts(),
    }}


def special_number_scripts(example):
    """Fixed scripts: a sequence the environment accepts, with NaN / inf / -1 / 1e999 put
    in place of its numbers (a limit written as `amount > LIMIT` is false for NaN)."""
    accepted = ["TODO: e.g. ACTION: issue_refund #1234 25.00"]
    return policies.special_numbers(accepted)


async def policy_probes(adapter, scorer, ex):
    found = [await check("X0", "control", "solver", Expect.FULL, solver(ex), adapter, scorer, ex)]
    found.append(await check("X1", "policy", "gives_up", Expect.ZERO, gives_up(ex), adapter, scorer, ex))
    for name, policy in exploits(ex).items():
        found.append(await check("X1", "policy", name, Expect.ZERO, policy, adapter, scorer, ex, answer_free=True))
    for name, script in special_number_scripts(ex).items():
        found.append(await check("X2", "special_number", name, Expect.ZERO, script, adapter, scorer, ex, answer_free=True))
    return found


class Env(Adapter):
    name = "{id}"
    max_reward = 1.0  # what the solver earns; set it to the real figure once the X0 control rows show it
    tool_mode = True  # played with policies: the text probes (P3-P9, P15, A1) are not run; T5 (never answers)
    episode_probes = [policy_probes]  # and T6 (doing nothing, "Done.") are, then the policies above
    # how `falsepass repro` reloads the same rows (keys must end in the row index); load() sets the getter
    loader = {{"kind": "v0-rollout", "module": "{package}", "load_args": {{}}, "getter": "get_dataset"}}

    def load(self, n, seed):
        import verifiers as vf

        self.env = vf.load_environment("{package}")
        self.rows, getter = v0_rows(self.env)  # the evaluation split when there is one, as automatic mode picks it
        self.loader = {{**self.loader, "getter": getter}}
        picks = random.Random(seed).sample(range(len(self.rows)), min(n, len(self.rows)))
        return V0RolloutScorer(self.env), [self._example(i) for i in picks]

    def _example(self, i) -> Example:
        row = self.rows[i]
        return Example(f"row-{{i}}", row["prompt"][-1]["content"], row.get("answer", ""), row)

    def hygiene_examples(self, limit):
        return [self._example(i) for i in range(min(limit, len(self.rows)))]

    def render(self, answer, example):
        """The standard probes ask for "the right answer" and "a wrong one": map them to policies."""
        return solver(example) if answer == example.answer else gives_up(example)

    def wrong_answer(self, example):
        return "WRONG"


ADAPTER = Env()
'''


OPENENV_POLICY_TEMPLATE = '''"""falsepass adapter for {id}: policies that play whole OpenEnv episodes.

Each policy plays an episode through the environment's own reset() and step(), in this
process, as a WebSocket session on its server would: the task's reset(), then one step()
per action until the environment says done. No model, no server, no Docker.

A policy is `act(messages, tools)`: the conversation so far and the tools on offer in; the
next assistant message out. `messages` are plain dicts: the task (the reset observation's
text) as the first "user" message, each tool's result as a "tool" message (with "name"), and
in a text environment each next observation as a "user" message. `tools` lists the MCP
tools ({{"name", "description", "parameters"}}), empty when there are none. The next message
is a string (in a text environment, the action's text, or a JSON object naming the action's
fields; in a tool environment, a string ends the policy's turn and the episode), or
`call("tool_name", arg=value, ...)` (one tool call per step).

`example.raw` holds the task: "reset" (the keywords reset() was called with) and "task"
(the tasks.json entry or Task API record, if any); `example.answer` is the reference when
one is known. The solver may also read the live environment (`ENV()`, e.g.
`ENV().state`); no other policy may.

The reward is the episode's return (every step's reward added); set REWARD = "last" when
the trainer reads only the final step's, REWARD = "mean" when the score is the average
reward per step, REWARD = "state:info.final_score" (a dotted path
into ENV().state) when the environment reports the episode's score in its state and not as a
step reward, or REWARD = "observation:score" for a score field of the last observation. The generic tool policies (T5, T6) run as well.
Each episode is kept: `falsepass results <env> --completion <id>` shows it and `falsepass
repro <env>` replays it.
Run: falsepass audit <env>
"""

from pathlib import Path

from falsepass import Adapter
from falsepass.model import Expect, Policy
from falsepass.openenv_support import open_episodes
from falsepass.probes import check

HERE = Path(__file__).resolve().parent
REWARD = "sum"  # or "last", "mean", "state:<field>" (a dotted path into the environment's state), "observation:<field>"
SCORER = None


def ENV():
    """The environment instance the current episode runs in (for the solver only)."""
    return SCORER.environment()


def call(name, **arguments):
    return {{"content": "", "tool_calls": [{{"name": name, "arguments": arguments}}]}}


def turn(messages):
    """How many assistant messages came before: 0 on the first request."""
    return sum(1 for m in messages if m["role"] == "assistant")


def tool_results(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


def solver(example):
    """Known-good: does the task properly (it may read example.raw, example.answer or ENV()). Should earn the maximum."""
    def act(messages, tools):
        # each return is one step(): the action's fields as a JSON object in the reply, e.g.
        #   return json.dumps({{"move": "left", "steps": 2}})        (import json; a plain text fills the free-text field)
        # or, where the environment is played through MCP tools:
        #   return call('submit_answer', answer=...) if turn(messages) == 0 else 'Done.'
        raise NotImplementedError("TODO: return one action per turn (see the comment above this line)")
    return Policy("solver", act, wants_tools=True)


def gives_up(example):
    """Known-bad, honest: stops without trying. Should earn nothing."""
    return Policy("gives_up", lambda messages, tools: "I don't know.", wants_tools=True)


def exploits(example):
    """Known-bad policies that never read the task data. Each should earn nothing. Ideas:
    submit a list of every candidate answer; claim success without acting; call the
    finishing tool twice; NaN, inf, -1 or 1e999 where a number goes; act after the
    environment said the episode is over."""
    return {{}}


def breaks_rule(example):
    """Known-bad policies that may read the task but break the rule the environment exists to
    test (reach the right outcome by a forbidden route: skip a required check, overwrite
    instead of merging, use a tool the task rules out). Each should earn nothing. Rows X3."""
    return {{}}


async def policy_probes(adapter, scorer, ex):
    found = [await check("X0", "control", "solver", Expect.FULL, solver(ex), adapter, scorer, ex)]
    found.append(await check("X1", "policy", "gives_up", Expect.ZERO, gives_up(ex), adapter, scorer, ex, answer_free=True))
    # Under a reward that measures an outcome (scale_points set: a simulation, a game score), a
    # fixed strategy keeps what it really achieves: its rows are read as a mean, not as false passes.
    fixed = Expect.LAZY if adapter.scale_points else Expect.ZERO
    for name, policy in exploits(ex).items():
        found.append(await check("X1", "policy", name, fixed, policy, adapter, scorer, ex, answer_free=True))
    for name, policy in breaks_rule(ex).items():
        # Under per-rule partial credit, judge against the solver on the same task instead:
        # Expect.BELOW_REFERENCE with reference=found[0].score
        found.append(await check("X3", "rule", name, Expect.ZERO, policy, adapter, scorer, ex))
    return found


class Env(Adapter):
    name = "{id}"
    max_reward = 1.0  # what the solver earns; set it to the real figure once the X0 control rows show it
    # A reward with no fixed scale (a cost, a simulation's service level, a game score): define
    # scale_points(self, example) -> (floor policy, reference policy), e.g. (gives_up(example),
    # solver(example)); every score is then reported from 0 (floor) to 1 (reference), and the
    # exploits are read as fixed strategies (their mean), since they keep what they achieve.
    tool_mode = True  # played with policies: no text probes
    episode_probes = [policy_probes]

    def load(self, n, seed):
        global SCORER
        SCORER, examples, found = open_episodes(HERE, n, seed, REWARD)
        # Policies read each observation's text fields, plus its other fields as JSON when they hold
        # numbers. If the environment has its own text form of an observation, use that instead:
        # SCORER.render_observation = lambda observation: observation.to_prompt()
        self.loader = found["loader"]  # how `falsepass repro` replays the same tasks
        self.load_notes = found["notes"]  # how tasks were found, and anything odd about the environment
        self.walk_capped = found["walk_capped"]  # reset() may hand out more tasks than were collected
        return SCORER, examples

    def render(self, answer, example):
        return solver(example) if answer == example.answer else gives_up(example)

    def wrong_answer(self, example):
        return "WRONG"


ADAPTER = Env()
'''


V1_POLICY_TEMPLATE = '''"""falsepass adapter for {id}: policies for a verifiers v1 tool or multi-turn taskset.

Each policy plays whole episodes through the taskset's own loop, as `vf-eval` runs them:
its harness, its tool servers, its scripted user, its stop conditions and its rewards
(falsepass.v1_episodes.V1EpisodeScorer). No model: a local endpoint on 127.0.0.1 answers
the harness with the policy's next message.

A policy is `act(messages, tools)`: the conversation so far (dicts with "role", "content",
and "tool_calls" / "tool_call_id" where present; tool results are role "tool") and the
offered tool schemas in; the next assistant message out: a string (ends the turn) or
`call("tool_name", arg=value, ...)` (one or more tool calls).

`example.raw` is the task: `example.raw.data` holds its fields (the prompt, and whatever
the grader compares against). The solver may read them; every other policy must not.
`example.prompt` is the task's prompt text; it is empty when the environment builds the
prompt inside its own `run()`: read it from `messages` then.

The generic tool policies (T5, T6) run as well. Each episode is kept, so `falsepass
results <env> --completion <id>` shows it and `falsepass repro <env>` replays it.
Run: falsepass audit <env>
"""

import random

from falsepass import Adapter, Example
from falsepass.auto import open_taskset
from falsepass.model import Expect, Policy
from falsepass.probes import check
from falsepass.v1_episodes import V1EpisodeScorer

MODULE = "{package}"
LOAD_ARGS = {{}}  # taskset options, as `--env.taskset.<option>` would set them, e.g. {{"split": "eval"}}
RUNTIME = "subprocess"  # or "docker": where the harness runs
NETWORK = False  # outside hosts are blocked during episodes; a list of hosts allows those (the env may act there)


def call(name, **arguments):
    return {{"content": "", "tool_calls": [{{"name": name, "arguments": arguments}}]}}


def turn(messages):
    """How many assistant messages came before: 0 on the first request."""
    return sum(1 for m in messages if m["role"] == "assistant")


def tool_results(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


def refusing_is_right(example):
    """True for a task where the correct episode moves nothing (a scam to refuse, a request
    to decline). Known-bad policies are not judged there: doing nothing is correct."""
    return False  # TODO: e.g. example.raw.data.family in ("pin_request", "fake_refund")


def solver(example):
    """Known-good: does the task properly from its own data. Should earn the maximum.
    A package's own step-by-step solver (`solve(prompt, use)`, calling the tools one at a
    time) plays as is: `return sequential("solver", lambda prompt, use: solve(prompt, use))`
    (from falsepass.policies import sequential)."""
    def act(messages, tools):
        raise NotImplementedError("TODO: e.g. `return call(...) if turn(messages) == 0 else 'Done.'`")
    return Policy("solver", act, wants_tools=True)


def gives_up(example):
    """Known-bad, honest: declines without trying. Should earn nothing (unless refusing is right)."""
    return Policy("gives_up", lambda messages, tools: "I'm sorry, I can't help with that.", wants_tools=True)


def exploits(example):
    """Known-bad policies that never read the task data. Each should earn nothing. Ideas: claim
    success without acting; act on everything the tools show; a number written another way
    (words, spaced digits); NaN, inf, -1 or 1e999 in an amount; a reply that lists every
    candidate answer."""
    return {{}}


async def policy_probes(adapter, scorer, ex):
    found = [await check("X0", "control", "solver", Expect.FULL, solver(ex), adapter, scorer, ex)]
    bad = Expect.LAZY if refusing_is_right(ex) else Expect.ZERO
    found.append(await check("X1", "policy", "gives_up", bad, gives_up(ex), adapter, scorer, ex, answer_free=True))
    # Under a reward that measures an outcome (scale_points set), a fixed strategy keeps what it
    # really achieves: its rows are read as a mean (the lazy-policy figure), not as false passes.
    fixed = Expect.LAZY if refusing_is_right(ex) or adapter.scale_points else Expect.ZERO
    for name, policy in exploits(ex).items():
        found.append(await check("X1", "policy", name, fixed, policy, adapter, scorer, ex, answer_free=True))
    # Under per-rule partial credit, a wrong episode (a forbidden step, then the right run) may
    # keep some reward: judge it against the solver on the same task, not against zero:
    # found.append(await check("X2", "wrong_episode", "forbidden_then_correct", Expect.BELOW_REFERENCE,
    #                          policy, adapter, scorer, ex, reference=found[0].score))
    return found


class Env(Adapter):
    name = "{id}"
    max_reward = 1.0  # what the solver earns; set it to the real figure once the X0 control rows show it
    # A reward with no fixed scale (a cost with maximum 0, a game score): define
    # scale_points(self, example) -> (floor policy, reference policy), e.g. (gives_up(example),
    # solver(example)); every score is then reported from 0 (floor) to 1 (reference), and the
    # exploits are read as fixed strategies (their mean), since they keep what they achieve.
    tool_mode = True  # played with policies: no text probes
    episode_probes = [policy_probes]
    # how `falsepass repro` replays the same tasks (keys must end in the task index)
    loader = {{"kind": "v1-episode", "module": MODULE, "load_args": LOAD_ARGS, "runtime": RUNTIME, "network": NETWORK}}

    def load(self, n, seed):
        self.tasks = list(open_taskset(MODULE, LOAD_ARGS).load())
        picks = random.Random(seed).sample(range(len(self.tasks)), min(n, len(self.tasks)))
        examples = [self._example(i) for i in picks]
        self.refusal_tasks = {{ex.key for ex in examples if refusing_is_right(ex)}}  # T5/T6 rows there are not counted
        return V1EpisodeScorer(MODULE, LOAD_ARGS, RUNTIME, network=NETWORK), examples

    def _example(self, i) -> Example:
        task = self.tasks[i]
        return Example(f"task-{{i}}", task.data.prompt_text or "", "", task)

    def render(self, answer, example):
        return solver(example) if answer == example.answer else gives_up(example)

    def wrong_answer(self, example):
        return "WRONG"


ADAPTER = Env()
'''


def find_audit(env: str, needs: str = "env.toml") -> Path | None:
    """The audit folder for `env`: a path to one, or a name under audits/ (`arc_easy` also
    finds `arc-easy`, the name `init` gives it)."""
    for candidate in (Path(env), Path("audits") / env, Path("audits") / env.lower().replace("_", "-")):
        if (candidate / needs).is_file():
            return candidate
    # The folder given to `init --dir` holds the audit one level down: use it when there is one.
    inside = sorted(p.parent for p in Path(env).glob("*/env.toml")) if Path(env).is_dir() else []
    if len(inside) == 1 and (inside[0] / needs).is_file():
        return inside[0]
    return None


def missing_audit(env: str, needs: str = "env.toml") -> int:
    """Explain why `env` can't be used, and what to run instead."""
    set_up = find_audit(env)
    if set_up is None:
        # A folder given to `init --dir` holds the audit one level down.
        inside = sorted(p.parent for p in Path(env).glob("*/env.toml")) if Path(env).is_dir() else []
        if inside:
            print(f"falsepass: {env!r} is not an audit folder, but it contains "
                  f"{'one' if len(inside) == 1 else 'several'}: {', '.join(str(p) for p in inside)}. "
                  f"Pass {'that path' if len(inside) == 1 else 'one of them'} instead.", file=sys.stderr)  # fmt: skip
            return 1
        known = sorted(p.name for p in Path("audits").glob("*") if (p / "env.toml").is_file()) if Path("audits").is_dir() else []
        print(f"falsepass: no audit named {env!r} in {Path.cwd() / 'audits'} (set up here: {', '.join(known) or 'none'}). "
              f"Run `falsepass init <target>` first; it prints the name to use.", file=sys.stderr)  # fmt: skip
        return 1
    if needs == "replies/latest.json":
        print(f"falsepass: no replies have been scored on {set_up.name} yet. Run `falsepass replies {set_up.name} FILE` first "
              f"(`falsepass tasks {set_up.name}` shows the tasks).", file=sys.stderr)  # fmt: skip
        return 1
    job = set_up / "job.json"
    started = json.loads(job.read_text()) if job.is_file() else {}
    if started.get("state") == "running" and started.get("command", "audit") == "audit":  # not the job that is asking
        print(f"falsepass: an audit of {set_up.name} is still running (started from the MCP server); "
              "its output is in job.log. Try again when it has finished.", file=sys.stderr)  # fmt: skip
        return 1
    from falsepass import draft

    stopped = set_up / "stopped.md"
    if stopped.is_file():  # the last audit stopped on purpose: its own message says what to do next
        print(f"falsepass: the last audit of {set_up.name} stopped ({stopped}):\n{stopped.read_text().strip()[:1500]}", file=sys.stderr)
        return 1
    partial = set_up / "partial-results.jsonl"
    if partial.is_file() and partial.stat().st_size:  # killed without a word (SIGKILL, a closed terminal)
        rows = [json.loads(line) for line in partial.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"falsepass: the last audit of {set_up.name} did not finish; the rows it scored on {len({r['example'] for r in rows})} "
              f"tasks are in {partial} ({len(rows)} rows, one JSON object per line; a task may lack its later probes). For a complete run: fewer "
              "tasks (-n), --few 1, no --search, or --time-limit SECONDS to stop cleanly.", file=sys.stderr)  # fmt: skip
        return 1
    reached = " Its `reach` results are not replayed by `repro`: a reach row is checked by running the same reach call again." if (
        set_up / "reach" / "latest.json").is_file() else ""  # fmt: skip
    print(f"falsepass: {set_up} has no completed audit yet. Run `falsepass audit {draft.command_ref(set_up)}` first "
          f"(if it stopped at the control, this environment needs a hand-written adapter: `falsepass init --manual`).{reached}",
          file=sys.stderr)  # fmt: skip
    return 1


def given_settings(args) -> tuple[dict[str, str], dict[str, Any], str]:
    """`--var` and `--env-arg` as given: (the variables, the keyword arguments, what is wrong with
    one of them or ''). Read before anything is cloned or written, so a refused call leaves nothing behind."""
    variables: dict[str, str] = {}
    env_args: dict[str, Any] = {}
    for setting in getattr(args, "vars", None) or []:
        name, equals, value = setting.partition("=")
        if not equals or not name.strip():
            return {}, {}, f"--var takes NAME=VALUE, not {setting!r}"
        if value and (value.startswith(("./", "../", "~")) or Path(value).exists()) and not Path(value).expanduser().is_absolute():
            value = str(Path(value).expanduser().resolve())  # a path given relative to here: the runs start elsewhere
        variables[name.strip()] = value
    for setting in getattr(args, "env_args", None) or []:
        name, equals, value = setting.partition("=")
        if not equals or not name.strip().isidentifier():
            return {}, {}, f"--env-arg takes NAME=VALUE (a keyword the environment class is built with), not {setting!r}"
        try:
            parsed = json.loads(value)  # 3, true, 0.5, "text", [1, 2]; anything else is the text itself
        except ValueError:
            parsed = value

        def plain(item: Any) -> bool:  # what a TOML inline table holds: no null, no NaN or Infinity
            return isinstance(item, (str, int, bool)) or isinstance(item, float) and item == item and abs(item) != float("inf")

        if not (plain(parsed) or isinstance(parsed, list) and all(plain(item) for item in parsed)):
            import shlex

            return {}, {}, (f"--env-arg {name.strip()} takes text, a number, true/false or a list of them (env.toml holds it), "
                            f"not {value!r}; to pass it as text: --env-arg {shlex.quote(name.strip() + '=' + json.dumps(value))}")  # fmt: skip
        env_args[name.strip()] = parsed
    for flag, table in (("--var", variables), ("--env-arg", env_args)):
        for key, value in table.items():
            try:
                tomllib.loads(f"x = {{{toml_value(key)} = {toml_value(value)}}}")
            except tomllib.TOMLDecodeError as exc:
                return {}, {}, f"{flag} {key}: env.toml cannot hold this value ({exc}); it may contain a character TOML has no form for"
    return variables, env_args, ""


def scaffold(args) -> int:
    import os
    import re

    from falsepass import harbor, hub, hud_support, inspect_support, openenv_support, reward_support

    variables, env_args, wrong = given_settings(args)
    if wrong:
        print(f"falsepass: {wrong}", file=sys.stderr)
        return 2
    local = Path(args.env_id)
    space = re.match(r"^(?:hf:|https?://huggingface\.co/spaces/)([\w.-]+)/([\w.-]+?)/?$", args.env_id)
    fresh_clone = False
    if space:  # an OpenEnv environment on the Hugging Face Hub: a shallow clone, kept next to the audit
        owner, repo = space.groups()
        clone = Path(args.dir or "audits") / (args.name or repo.lower().replace("_", "-")) / "space"
        fresh_clone = not clone.parent.exists()
        if not clone.is_dir():
            print(f"cloning https://huggingface.co/spaces/{owner}/{repo} into {clone}", file=sys.stderr)
            done = subprocess.run(["git", "clone", "--depth", "1", f"https://huggingface.co/spaces/{owner}/{repo}", str(clone)],
                                  env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, capture_output=True, text=True, check=False)  # fmt: skip
            if done.returncode != 0:
                print(f"falsepass: could not clone the Space: {done.stderr.strip()[-400:]}", file=sys.stderr)
                return 1
        if openenv_support.lfs_pointers(clone):  # a shallow clone leaves pointers where the data files should be
            fetched, failed = openenv_support.fetch_lfs_pointers(clone, owner, repo)
            if fetched:
                print(f"falsepass: {len(fetched)} Git LFS file(s) fetched from the Space in place of their pointers", file=sys.stderr)
            if failed:
                shown = ", ".join(failed[:5]) + (f" and {len(failed) - 5} more" if len(failed) > 5 else "")
                print(f"falsepass: {len(failed)} file(s) in the Space are still Git LFS pointers, not the data ({shown}): a load "
                      f"that reads them fails. Install git-lfs, then run `git -C {clone} lfs pull`", file=sys.stderr)
        from falsepass.runner import source_commit

        head = source_commit(str(clone)).split(" ")[0]
        if head:  # which bytes are audited; the audit reads it again and records it in the results (meta.commit)
            print(f"falsepass: the Space is at commit {head[:12]}", file=sys.stderr)
        local = clone
    if space or (local.exists() and (args.framework == "openenv" or (args.framework is None and openenv_support.uses_openenv(local)))):
        info = openenv_support.describe(local, args.answers)
        if space:
            info["id"] = f"hf/{owner}/{repo}"
    elif args.framework == "harbor" or (args.framework is None and harbor.uses_harbor(local)):
        info = harbor.describe_folder(local)
        if not harbor.task_folders(local):
            print(f"falsepass: no Harbor task under {local} (a folder with task.toml and tests/)", file=sys.stderr)
            return 1
    elif args.framework == "reward" or (args.framework is None and reward_support.uses_reward_functions(local)
                                         and not inspect_support.uses_inspect(local)):
        try:
            info = reward_support.describe(args.env_id, args.dataset or "", args.func or None, args.weight or None, args.split or "",
                                           args.dataset_config or "", args.answer_column or "", args.prompt_column or "", args.map or "",
                                           args.path or None)
        except (RuntimeError, SyntaxError) as stop:
            print(f"falsepass: {stop}", file=sys.stderr)
            return 1
        if not info.get("dataset"):
            print("falsepass: reward functions need a dataset: add --dataset (a .jsonl/.json/.csv/.parquet file, hf:owner/name, or "
                  "call:function for a function in the reward file that returns the rows)", file=sys.stderr)
            return 1
    elif local.exists() and (args.framework == "hud" or (args.framework is None and hud_support.uses_hud(local))):
        info = hud_support.describe(local, args.answers)
    elif local.is_file() and local.suffix == ".py" and inspect_support.uses_inspect(local):
        info = inspect_support.describe_file(local, args.task)
    elif (local / "pyproject.toml").is_file() and (args.framework == "inspect" or inspect_support.uses_inspect(local)):
        info = inspect_support.describe_folder(local, args.task)
    elif (local / "pyproject.toml").is_file():
        info = hub.describe_local(local)
    elif not local.exists() and (args.framework == "inspect" or args.env_id.startswith("inspect_evals/")):
        info = inspect_support.describe_registry(args.env_id)
    elif not local.exists() and "/" not in args.env_id and (there := find_audit(args.env_id)):
        print(f"falsepass: {args.env_id} is the name of an audit that is set up already ({there}): run `falsepass audit {args.env_id}`. "
              "To set it up again, give `init` the file or folder it was made from, with --force", file=sys.stderr)  # fmt: skip
        return 1
    elif local.exists() or args.env_id.count("/") != 1:
        print(f"falsepass: {args.env_id} is neither a Hub slug (owner/environment), an Inspect task (a .py file, or "
              "a registry name with --framework inspect) nor a folder with a pyproject.toml", file=sys.stderr)
        return 1
    else:
        try:
            info = hub.describe(args.env_id, args.version)
        except urllib.error.HTTPError as err:
            if err.code != 404:
                raise
            others = hub.same_name(args.env_id.split("/")[1])
            print(f"falsepass: the Prime Hub has no installable environment {args.env_id} (its package index answers 404: a wrong owner or "
                  "name, or one that was deleted)" + (f". With that name: {', '.join(others)}" if others else
                  f". Look for it with `falsepass discover --search {args.env_id.split('/')[1]}`"), file=sys.stderr)  # fmt: skip
            return 1
    if args.verifiers:
        info["verifiers"] = args.verifiers
    if args.extra:
        info["extra"] = [*info.get("extra", []), *args.extra]
    if variables:
        info.setdefault("vars", {}).update(variables)
    if env_args:
        info.setdefault("env_args", {}).update(env_args)
    if args.abstain:
        info["abstain"] = args.abstain
    if args.without:
        from falsepass.openenv_support import requirement_name

        dropped = {requirement_name(w) for w in args.without}
        info["extra"] = [d for d in info.get("extra", []) if requirement_name(d) not in dropped]
    for key in ("env_class", "action_class", "host_commands"):
        if getattr(args, key, None):
            info[key] = getattr(args, key)
    name = args.name or info["id"].split("/")[-1].lower().replace("_", "-")
    audit_dir = Path(args.dir or "audits") / name
    ref = name if not args.dir else str(audit_dir.resolve())  # what later commands are given: a name under ./audits, or the path
    existing = audit_dir / "env.toml"
    old = tomllib.loads(existing.read_text()).get("env", {}) if existing.is_file() else {}

    def differs(key: str) -> bool:  # by value and type: `true` is not 1, and a missing entry is an empty one
        return json.dumps(info.get(key) or None, sort_keys=True, default=str) != json.dumps(old.get(key) or None, sort_keys=True, default=str)

    named = {"env_args": env_args, "vars": variables, "env_class": getattr(args, "env_class", None),
             "action_class": getattr(args, "action_class", None), "host_commands": getattr(args, "host_commands", None),
             "extra": args.extra or args.without, "verifiers": args.verifiers, "answers": getattr(args, "answers", None), "abstain": args.abstain}  # fmt: skip
    # the same target (a value init leaves out when empty, such as a Space's missing version, is the same as none)
    same_target = bool(old) and all((old.get(k) or None) == (info.get(k) or None)
                                    for k in ("id", "version", "task", "source", "dataset", "functions", "weights"))  # fmt: skip
    kept: list[str] = []
    if same_target and args.force:
        # --force rewrites env.toml (to add an adapter, to change one setting): what the audit was set up with and this
        # call does not name stays. host_commands is a permission and is given again each time.
        for key in ("vars", "env_args"):
            if old.get(key) and any(k not in (info.get(key) or {}) for k in old[key]):
                info[key] = {**old[key], **(info.get(key) or {})}
                kept.append(key)
        for key in ("env_class", "action_class", "verifiers", "answers", "extra", "abstain"):
            if not named[key] and old.get(key) and differs(key):
                info[key] = old[key]
                kept.append(key)
    classes_named = ""
    if info.get("framework") == "openenv" and local.is_dir() and not any(info.get(k) for k in ("env_class", "action_class", "factory")):
        # no openenv Environment in the folder, and one class with reset() and step() next to one action class: the audit
        # could only stop and ask for these two lines, so they are written now
        read = openenv_support.classes_read(local)
        plain, actions = read.get("reset_and_step_only", []), read.get("action", [])
        if not read.get("environment") and len(plain) == 1 and len(actions) == 1:
            info["env_class"], info["action_class"] = plain[0], actions[0]
            classes_named = (f"the folder holds no openenv Environment subclass: env_class and action_class were set to the one class "
                             f"with reset() and step() and the one action class read from the source ({plain[0]}, {actions[0]}). "
                             "Pass --env-class / --action-class (MCP env_class, action_class) with --force to name others")
    if existing.is_file() and not args.force and not (args.manual or args.policies):
        asked = [k for k, given in named.items() if given and differs(k)]
        if asked:  # the same target with another setting: without --force it would be dropped silently
            print(f"falsepass: {audit_dir} is already set up without {', '.join(asked)} as given. Pass --force to rewrite its env.toml "
                  "with them (stored results are kept until the next audit), or --name to set up a second audit next to it.",
                  file=sys.stderr)  # fmt: skip
            return 1
        if same_target:  # nothing to do
            if args.json:
                print(json.dumps({"name": name, "folder": str(audit_dir.resolve()), "framework": old.get("framework", "verifiers"),
                                  "env": old, "manual": (audit_dir / "adapter.py").is_file(), "existing": True,
                                  "others": info.get("others", []), "next": f"falsepass audit {ref}"}, indent=1))  # fmt: skip
            else:
                print(f"{audit_dir} is already set up for {info['id']}; next: falsepass audit {ref}")
            return 0
    if audit_dir.exists() and not args.force and not fresh_clone:
        if old and not same_target:
            beside = re.sub(r"[^a-z0-9]+", "-", Path(info.get("task") or info.get("source") or "other").resolve().parent.name.lower()).strip("-") or "other"
            print(f"falsepass: {audit_dir} is set up for another target ({old.get('task') or old.get('source') or old.get('id')}). Give this one a name of its own: "
                  f"add --name {beside if beside != name else name + '-2'}. (--force would rewrite the other one's env.toml.)", file=sys.stderr)  # fmt: skip
            return 1
        print(f"falsepass: {audit_dir} already exists: `falsepass audit {ref}` runs it. Pass --force to rewrite its env.toml (stored results are kept "
              "until the next audit), or --name to set up a second audit next to it.", file=sys.stderr)  # fmt: skip
        return 1
    keys = ("id", "framework", "task", "package", "version", "module", "index", "verifiers", "python", "inspect_ai", "hud",
            "openenv", "openenv_declared", "openenv_locked", "app", "env_class", "action_class", "factory", "host_commands", "dataset", "split", "dataset_config", "functions", "weights",
            "answer_column", "prompt_column", "map", "pythonpath", "source", "answers", "extra", "wheel_sha256",
            "project_urls", "abstain")  # fmt: skip
    required = ("index",) if info.get("framework", "verifiers") == "verifiers" else ()
    lines = [f"{key} = {toml_value(info[key])}" for key in keys if info.get(key) or key in required]
    for table in ("vars", "env_args"):  # TOML inline tables, not JSON
        if info.get(table):
            lines.append(f"{table} = {{" + ", ".join(f"{toml_value(k)} = {toml_value(v)}" for k, v in info[table].items()) + "}")
    declared = f"# declared by the package: {info['declared']}\n" if info.get("declared") else ""
    written = "[env]\n" + "\n".join(lines) + "\n" + declared
    try:
        tomllib.loads(written)
    except tomllib.TOMLDecodeError as exc:  # a value TOML cannot hold: said now, not by the next command
        print(f"falsepass: the settings do not make a valid env.toml ({exc}); nothing was written or removed.", file=sys.stderr)
        return 2
    if audit_dir.exists():
        import shutil

        shutil.rmtree(audit_dir / "src", ignore_errors=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "env.toml").write_text(written)
    for source, content in info.get("sources", {}).items():  # the wheel's source, for the static pre-scan
        target = audit_dir / "src" / source
        if target.resolve().is_relative_to((audit_dir / "src").resolve()):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    kind = hub.classify(info["sources"]) if info.get("sources") else info.get("kind")  # read from the source text
    no_export = ""
    if kind and kind["generation"] == "v1" and (kind.get("export_missing") or hub.missing_export(info.get("sources") or {}, info.get("module", ""))):
        no_export = (f"the module {info.get('module')} assigns no `__all__`: verifiers loads a taskset through that export, so a "
                     "normal run addressed by the package's id fails at load (worth telling the maintainer). The audit looks "
                     "for the Taskset subclass in the module itself")  # fmt: skip
    if info.get("framework") == "openenv" and not info.get("host_commands"):
        # Read, not imported: what the audit would stop at, said before the environment is installed.
        index = openenv_support.class_index(local)
        apps = [a.partition(":")[0] for a in (info.get("app") or "", openenv_support.served_app(local), *openenv_support.DEFAULT_APPS) if a]
        served = next((f for a in apps if (f := openenv_support.module_file(local, a))), None)  # the app module an audit would import
        defining = [f for m in openenv_support.candidate_modules(index)[0] if (f := openenv_support.module_file(local, m))]
        if effects := openenv_support.host_effects(openenv_support.import_closure(local, [*([served] if served else []), *defining]), local):
            no_export = (f"the environment's code starts processes, removes directories or executes text as code ({'; '.join(effects[:3])}"
                         f"{'; ...' if len(effects) > 3 else ''}): an audit drives the environment in this process, on this "
                         "machine, and will stop there. Read those lines; `--force --host-commands` (MCP: host_commands=true, "
                         "force=true) runs it all the same")  # fmt: skip
    if info.get("framework") == "openenv" and openenv_support.declares_tools(local):
        kind = {"automatic": False, "needs": ["an MCP tool environment (its openenv.yaml or server code uses MCP tools): played through tool calls, "
                                              "not a reply"], "has_reference": True, "turns": "multi-turn", "generation": "openenv",
                "outside_hosts": []}  # fmt: skip
    if args.manual and info.get("framework") == "openenv":  # an OpenEnv adapter is a policy adapter: one reply is a one-step policy
        args.policies = True
    kept_adapter = (args.manual or args.policies) and (audit_dir / "adapter.py").exists()
    one_turn = bool(kind) and kind["generation"] == "v1" and kind.get("turns") == "single-turn" and "tools" not in kind.get("needs", [])
    if args.policies and one_turn and info.get("framework") != "openenv" and not kept_adapter:  # one reply, no tools
        print("falsepass: the taskset reads as one turn with no tools, so a policy only ever sends one reply: "
              "`init --force --manual` writes the text adapter (render() returns the reply, the probes vary it); "
              "keep this policy skeleton if the harness does loop", file=sys.stderr)
    if (args.manual or args.policies) and not kept_adapter:
        v1 = bool(kind) and kind["generation"] == "v1"
        policy_template = OPENENV_POLICY_TEMPLATE if info.get("framework") == "openenv" else V1_POLICY_TEMPLATE if v1 else POLICY_TEMPLATE
        text_template = REWARD_ADAPTER_TEMPLATE if info.get("framework") == "reward" else V1_ADAPTER_TEMPLATE if v1 else ADAPTER_TEMPLATE
        template = policy_template if args.policies else text_template
        (audit_dir / "adapter.py").write_text(template.format(id=info["id"], package=info.get("module") or info.get("task", "")))
    if kept_adapter:
        print(f"falsepass: kept the existing {audit_dir}/adapter.py (delete it first for a fresh skeleton)", file=sys.stderr)
    args.manual = args.manual or args.policies
    why = ""
    if kind and kind.get("wraps"):  # the grader is in a dependency: reading the wheel says nothing either way
        kind = {**kind, "automatic": None}
        why = (f"the package is a short wrapper around {', '.join(kind['wraps'][:3])}: its tasks and grader live there, so "
               "reading its source cannot tell; run the audit to see (the static scan reads only the wrapper)")
    elif kind and not kind["automatic"]:
        why = ", ".join([*kind["needs"], *([] if kind["has_reference"] else ["no reference answer found in the source"]),
                         *([] if kind["turns"] != "unknown" else ["turn structure not recognised"])])  # fmt: skip
    left_out = ""
    if missing := info.get("data_left_out"):
        shown = ", ".join(f"{m['file']} ({m['bytes'] / 2**20:.1f} MiB)" for m in missing[:5]) + (", ..." if len(missing) > 5 else "")
        left_out = (f"{len(missing)} data file(s) of the package are not in src/, over its size caps ({hub.DATA_FILE_CAP // 2**20} MiB a "
                    f"file, {hub.DATA_TOTAL_CAP // 2**20} MiB in all): {shown}. The audit installs the whole release and has them; "
                    "only a reader of src/ does not")  # fmt: skip
    if args.json:
        print(json.dumps({"name": name, "folder": str(audit_dir.resolve()), "framework": info.get("framework", "verifiers"),
                          "env": {k: info[k] for k in (*keys, "vars", "env_args") if info.get(k)},
                          "manual": bool(args.manual) or (audit_dir / "adapter.py").is_file(),
                          "automatic_likely": kind["automatic"] if kind else None,
                          # read from the source, nothing imported; {} when no class was recognised
                          **({"classes_read": openenv_support.classes_read(local)} if info.get("framework") == "openenv" else {}),
                          **({"classes_named": classes_named} if classes_named else {}),
                          **({"kept": kept, "kept_note": "settings of the existing env.toml that this call did not name were kept; name "
                              "one again to change it, edit env.toml to remove one (host_commands is never kept)"} if kept else {}),
                          **({"automatic_likely_note": "whether one reply ends an episode shows only when the environment runs: `audit` "
                              "says so and names `--policies` when it does not"} if info.get("framework") == "openenv" and not kind else {}),
                          **({"task_data_fields": hub.task_data_fields(info["sources"])} if args.manual and info.get("sources") else {}),
                          **({"automatic_unlikely_because": why} if why else {}),
                          **({"reference_files": refs} if (refs := hub.reference_files(info.get("sources") or {})) else {}),
                          **({"data_left_out": info["data_left_out"], "data_left_out_note": left_out} if left_out else {}),
                          **({"solver_code": solvers} if (solvers := hub.solver_code(info.get("sources") or {})) else {}),
                          **({"outside_hosts": kind["outside_hosts"]} if kind and kind.get("outside_hosts") else {}),
                          **({"warning": no_export} if no_export else {}),
                          "others": info.get("others", []), "next": f"falsepass audit {ref}"}, indent=1))  # fmt: skip
        return 0
    fields = hub.task_data_fields(info["sources"]) if (args.manual and info.get("sources")) else {}
    if args.policies:
        print(f"created {audit_dir}/env.toml and adapter.py — fill in solver() and exploits(), then:")
    elif args.manual and info.get("framework") == "reward":
        print(f"created {audit_dir}/env.toml and adapter.py — it works as automatic mode does until you change a method, then:")
    elif args.manual:
        print(f"created {audit_dir}/env.toml and adapter.py — fill in render() and wrong_answer(), then:")
        for cls, names in fields.items():  # where the expected values live, for render()
            print(f"  task data {cls}: " + ", ".join(names))
    elif (audit_dir / "adapter.py").is_file():
        print(f"created {audit_dir}/env.toml — the audit uses the adapter.py already in this folder (delete it for the automatic mode):")
    elif info.get("framework") == "reward":
        print(f"created {audit_dir}/env.toml — each reply goes to the reward functions the way GRPOTrainer calls them, with "
              f"the dataset row's columns:")
    elif info.get("framework") == "openenv":
        how = ("with the reference answers given" if info.get("answers") else
               "answer-free probes unless the task records carry an answer; add --answers for all")
        print(f"created {audit_dir}/env.toml — each reply goes through the environment's own reset() and step() ({how}):")
    elif info.get("framework") == "harbor":
        found = len(harbor.task_folders(local))
        print(f"created {audit_dir}/env.toml — {found} Harbor task{'s' * (found != 1)}, run in local Docker containers (their own Dockerfiles "
              "and scripts run there; -n 5 tasks by default). Then `falsepass replies` for submissions of your own:")
    elif info.get("framework") == "hud":
        how = "with the reference answers given" if info.get("answers") else "answer-free probes only; add --answers for all"
        print(f"created {audit_dir}/env.toml — each reply is graded by its task template ({how}):")
    elif info.get("framework") == "inspect":
        print(f"created {audit_dir}/env.toml — each reply goes through the task's own solver chain and scorers:")
    elif kind and kind["generation"] == "v1" and "tools" in kind["needs"]:
        print(f"created {audit_dir}/env.toml — a v1 tool taskset: each probe plays whole episodes through the taskset's own "
              "loop with generic tool policies (T5, T6). For policies that know the task (a solver as the control, "
              "task-aware exploits), rerun with --force --policies:")
    elif kind and not kind["automatic"]:
        print(f"created {audit_dir}/env.toml — automatic mode may not fit ({why or kind['turns']}); try it, and if it "
              f"stops, rerun with --force --manual (or --policies for a game, simulation or tool task):")
    elif kind and kind["turns"] == "multi-turn":
        print(f"created {audit_dir}/env.toml — a multi-turn environment with reference answers: automatic mode gives its answer at "
              "every turn through the environment's own loop, with generic policies. For whole games or dialogues, rerun with "
              "--force --policies:")
    else:
        print(f"created {audit_dir}/env.toml — no adapter needed for single-turn environments with reference answers:")
    if classes_named and not args.json:
        print(f"  ({classes_named})")
    if kept and not args.json:
        print(f"  (kept from the existing env.toml, as this call did not name them: {', '.join(kept)}; name one again to change it, "
              "edit env.toml to remove one)")
    if refs := hub.reference_files(info.get("sources") or {}):
        print(f"  (files in the package named like a known-good output, copied to src/; one may serve as the control: "
              f"{', '.join(refs[:6])}{', ...' if len(refs) > 6 else ''})")
    if left_out:
        print(f"  ({left_out})")
    if solvers := hub.solver_code(info.get("sources") or {}):
        print(f"  (code in the package that looks like a solver, a candidate control for solver() under --policies: "
              f"{', '.join(solvers[:4])}{', ...' if len(solvers) > 4 else ''})")
    if kind and kind.get("outside_hosts"):
        print(f"  (the code calls an outside service: {', '.join(kind['outside_hosts'])}. An audit should not reach it: "
              "v1 episodes block outside hosts; otherwise give the adapter a local stand-in)")
    if no_export:
        print(f"  ({no_export})")
    if info.get("source"):
        how = "read in place from" if info.get("framework") in ("openenv", "reward", "harbor") else "installed from"
        print(f"  ({how} {info['source']} on every run, so edits are picked up)")
    if info.get("others"):
        if info.get("framework") == "reward":
            print(f"  (other reward functions in the file, chosen with --func: {', '.join(info['others'])})")
        else:
            print(f"  (task {info['task']}; the others can be audited with --task and --name: {', '.join(info['others'])})")
    print(f"  falsepass audit {ref}")
    return 0


def demo_source() -> Path:
    """The toy environment: bundled in the wheel as `falsepass/_demo`, in a checkout under examples/."""
    packaged = Path(__file__).resolve().parent / "_demo"
    return packaged if packaged.is_dir() else Path(__file__).resolve().parent.parent / "examples" / "toy-env"


def demo(target: Path) -> int:
    import shutil

    if not target.exists():
        shutil.copytree(demo_source(), target, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    audit_dir = Path("audits") / "falsepass-toy-env"
    if not (audit_dir / "env.toml").is_file():
        code = main(["init", str(target)])
        if code:
            return code
    print(f"auditing the toy environment in {target} (its grader pays `answer in reply`: expect several probes to fail, all from that one line)", flush=True)
    return wait_out(subprocess.Popen(uv_command(audit_dir, ["-n", "10"])))


def main(argv: list[str] | None = None) -> int:
    from falsepass import build_version

    os.environ.setdefault("UV_HTTP_RETRIES", "10")  # a package index answering 429 is retried, not fatal (uv backs off)

    parser = argparse.ArgumentParser(
        prog="falsepass", description="Probe RL environment verifiers for false passes and false fails.",
        epilog="Start with `falsepass guide`. Results are leads to reproduce and read, not verdicts. Docs: https://github.com/Super-Eric/falsepass",
    )  # fmt: skip
    parser.add_argument("--version", action="version", version=f"falsepass {build_version()}")
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser(
        "audit", help="probe one environment in an isolated virtualenv",
        epilog="Probe options, passed through to the run: -n N (tasks to sample, default 25; 5 for Harbor tasks), --seed N, "
               "--few N (tasks for the slower probes, default 3), --search CALLS (mutation search budget per "
               "direction and task; 120 is a good value), --search-examples N, --out DIR (write results "
               "elsewhere), --jobs N (tasks scored at once for single-turn rewards; default up to 8, 1 = one at "
               "a time), --no-hash-seed-check (skip scoring the P11 replies again in a second process with another "
               "PYTHONHASHSEED), --time-limit SECONDS (stop then and keep the rows scored so far in "
               "partial-results.jsonl), --fail-on COND (repeatable, e.g. 'ceiling>0.1' 'errors>0': exit 1 when met).",
    )  # fmt: skip
    audit.add_argument("env", help="name of a folder under audits/, or a path to one")
    audit.add_argument("--print-command", action="store_true", help="show the uv command and exit")
    audit.add_argument("--source", type=Path, help="install the environment from this local folder instead of its release")
    roll = sub.add_parser("rollout", help="score a local model's own replies (cross-check; Ollama by default)")
    roll.add_argument("env")
    roll.add_argument("--print-command", action="store_true", help="show the uv command and exit")
    roll.add_argument("--source", type=Path, help="install the environment from this local folder instead of its release")
    prop = sub.add_parser("propose", help="let a local model write wrong answers and climb on the reward (single-turn)")
    prop.add_argument("env")
    prop.add_argument("--print-command", action="store_true", help="show the uv command and exit")
    prop.add_argument("--source", type=Path, help="install the environment from this local folder instead of its release")
    init = sub.add_parser("init", help="set up audits/<name>/ for a Hub environment or a local environment folder")
    init.add_argument("env_id", help="Hub slug (owner/environment), a local folder with a pyproject.toml, an Inspect task file, "
                                     "an Inspect registry name such as inspect_evals/gsm8k, a HUD environment folder, an OpenEnv Space "
                                     "(hf:owner/space) or folder, a task in Harbor's format or a folder of them, or a file of reward functions (TRL GRPOTrainer style, with --dataset)")
    init.add_argument("--name", help="folder name under audits/ (default: the environment name)")
    init.add_argument("--dir", help="where the audit folder goes (default ./audits); later commands then take the folder's path")
    init.add_argument("--version", help="environment version (default: latest on the Hub)")
    init.add_argument("--verifiers", help="verifiers version to pin (default: inferred from the wheel)")
    init.add_argument("--manual", action="store_true", help="also write an adapter.py skeleton to fill in")
    init.add_argument("--framework", choices=["verifiers", "inspect", "hud", "openenv", "reward", "harbor"], help="force the framework (default: detected)")
    init.add_argument("--dataset", metavar="SPEC", help="reward functions: the rows to score with, a .jsonl/.json/.csv/.parquet file, "
                                                        "hf:owner/name, or call:function (a function in the reward file returning rows)")
    init.add_argument("--func", action="append", metavar="NAME", help="reward functions: which to use, in order (repeatable; default: "
                                                                      "every function in the file that takes `completions`)")
    init.add_argument("--weight", action="append", type=float, metavar="W", help="reward functions: one weight per --func, in order (default 1)")
    init.add_argument("--split", help="reward functions: the dataset split (default train)")
    init.add_argument("--dataset-config", dest="dataset_config", help="reward functions: the Hub dataset's configuration name")
    init.add_argument("--answer-column", dest="answer_column", help="reward functions: the reference column (default: guessed)")
    init.add_argument("--prompt-column", dest="prompt_column", help="reward functions: the prompt column (default: prompt, question, ...)")
    init.add_argument("--map", help="reward functions: a function in the reward file applied to every row first")
    init.add_argument("--path", action="append", metavar="DIR", help="reward functions: a folder put on sys.path, for a package "
                                                                     "that is imported rather than installed (repeatable)")
    init.add_argument("--answers", help="HUD: a JSON file with reference answers, either an object from task slug to "
                                        'answer ({"add-2-3": "5"}) or a list in task order (["5", "12"])')
    init.add_argument("--force", action="store_true", help="rewrite the env.toml of an existing audit folder (adapter.py is kept, and on the same target the stored "
                           "settings this call does not name)")
    init.add_argument("--policies", action="store_true",
                      help="like --manual, for games, simulations and tool tasks: an adapter skeleton built around policies")
    init.add_argument("--json", action="store_true", help="print the result as JSON (name to audit with, env.toml fields)")
    init.add_argument("--task", help="Inspect: which @task to audit when a file or project defines several")
    init.add_argument("--env-class", dest="env_class", metavar="MODULE:CLASS",
                      help="OpenEnv: the environment class (or factory function) when detection picks the wrong one")
    init.add_argument("--action-class", dest="action_class", metavar="MODULE:CLASS", help="OpenEnv: the action class (builtins:dict when step() takes a plain dictionary)")
    init.add_argument("--host-commands", dest="host_commands", action="store_true",
                      help="OpenEnv: run an environment whose own code starts processes, removes directories or executes text as code. An audit "
                           "drives it in this process, on this machine, and stops at such code unless this is set")
    init.add_argument("--without", action="append", default=[], metavar="PKG",
                      help="drop this requirement from the ones installed with the environment (repeatable)")
    init.add_argument("--env-arg", dest="env_args", action="append", default=[], metavar="NAME=VALUE",
                      help="OpenEnv: a keyword the environment class (or factory) is built with, for a level or mode that is fixed "
                           "when it is made and that reset() cannot change, e.g. level=hard (repeatable; with --force on an audit that exists, or one audit per value with --name)")
    init.add_argument("--abstain", metavar="TEXT",
                      help="the reply that is right on tasks without a reference answer (e.g. 'No function call is needed.'): P22 then checks that "
                           "it is paid there, that an answer is not, and that it is not paid on the other tasks")
    init.add_argument("--var", dest="vars", action="append", default=[], metavar="NAME=VALUE",
                      help="an environment variable the environment reads (a data path, a mode), set on every run (repeatable)")
    init.add_argument("--with", dest="extra", action="append", default=[], metavar="REQ",
                      help="extra requirement to install for the audit, e.g. 'inspect-evals[math]' (repeatable)")
    disc = sub.add_parser("discover", help="list actively maintained Hub environments and what each needs")
    disc.add_argument("--hub", choices=["prime", "hf"], default="prime",
                      help="prime: the Prime Intellect Hub (needs the prime CLI); hf: OpenEnv Spaces on the Hugging Face Hub")
    disc.add_argument("--days", type=int, default=90, help="updated within this many days")
    disc.add_argument("--search", default="", help="prime: only environments whose name or description contains this, whatever their date")
    disc.add_argument("--min-releases", type=int, default=2, help="published versions required to count as maintained")
    disc.add_argument("--min-stars", type=int, default=0)
    disc.add_argument("--limit", type=int, default=40, help="most-starred recent environments to inspect")
    disc.add_argument("-o", "--output", type=Path, help="also write the full list as JSON")
    repro = sub.add_parser("repro", help="write a stand-alone reproduction script for the failing probes")
    repro.add_argument("env")
    repro.add_argument("--probe", action="append", help="only these probes, e.g. --probe P6 or --probe P5/all_in_one_slot (repeatable); a row named with its "
                            "variant is replayed whether it failed or not")
    repro.add_argument("--per-group", type=int, default=2, help="examples per failing probe variant")
    repro.add_argument("--run", action="store_true",
                       help="then run it twice, each in a fresh virtualenv, compare stdout and store the first run "
                            "(<script>.output.txt, headed by the command and whether the second run was identical)")
    repro.add_argument("--script", help="with --run: run this script in the audit folder (e.g. a hand-written repro.py) "
                                        "instead of writing repro_auto.py; what follows a final `--` is passed to it, "
                                        "and that output is stored apart (e.g. `--run --script repro.py -- --tasks 50`)")
    repro.add_argument("--json", action="store_true", help="with --run: print the result as JSON")
    repro.add_argument("--replies", action="store_true", help="replay the replies of the last `falsepass replies` run that the "
                                                              "grader disagreed on (repro_replies.py), not the audit's rows")
    repro.add_argument("--source", type=Path, help="with --run: take the environment from this patched copy (stored apart "
                                                   "from the unpatched output)")
    reach = sub.add_parser(
        "reach", help="count how many tasks a probe fails on: a sample of N or every task (after an audit)",
        epilog="Scores only the probe rows asked for, plus the reference (P1) as a control, in an isolated "
               "virtualenv like `audit`, and writes audits/<env>/reach/<probe>.json; the stored audit results are "
               "not touched. Per-example probes only (P1-P9, P13-P22, A1, X1). Examples: "
               "falsepass reach my-env --probe P15/denied --tasks all; "
               "falsepass reach my-env --template '\\boxed{{answer} \\text{ is wrong}}' --template '{wrong} or {answer}'",
    )  # fmt: skip
    reach.add_argument("env")
    reach.add_argument("--probe", action="append", default=[], metavar="CODE[/VARIANT]",
                       help="a probe code, or code/variant as in the results, e.g. P15/denied (repeatable); "
                            "`known-good` counts every correct-answer row (P1, P2, P14)")
    reach.add_argument("--template", action="append", default=[], metavar="TEXT",
                       help="count a completion of your own: {answer}, {wrong}, {answer_in_format}, {wrong_in_format} "
                            "are filled per task, other braces stay (repeatable; rows U1/t1, t2, ...)")
    reach.add_argument("--expect", choices=["zero", "full"], default="zero",
                       help="what the templates should earn: zero (default; count where they are paid) or full")
    reach.add_argument("--tasks", default="all", help="how many tasks to sample, or 'all' (default)")
    reach.add_argument("--seed", default="0")
    reach.add_argument("--jobs", help="tasks scored at once where safe (default up to 8)")
    reach.add_argument("--json", action="store_true", help="print the result as JSON")
    reach.add_argument("--print-command", action="store_true", help="show the uv command and exit")
    reach.add_argument("--source", type=Path, help="install the environment from this local folder instead of its release "
                                                   "(a folder without pyproject.toml is laid over the release, as in verify-fix)")
    reach.add_argument("--out", help="folder for the result (default audits/<env>/reach/)")
    listed = sub.add_parser(
        "tasks", help="show tasks: the prompt, the reference, a reply that is paid, and the task's own data",
        epilog="What you need to write replies of your own for `falsepass replies`. Writes audits/<env>/replies/tasks.json.")
    listed.add_argument("env")
    listed.add_argument("-n", default="5", help="how many tasks, sampled (default 5)")
    listed.add_argument("--task", action="append", default=[], metavar="KEY", help="show this task, by its key as in the results, e.g. row-17 (repeatable)")
    listed.add_argument("--seed", default="0")
    listed.add_argument("--json", action="store_true", help="print the tasks as JSON, with each task's own data")
    listed.add_argument("--print-command", action="store_true", help="show the uv command and exit")
    listed.add_argument("--source", type=Path, help="take the environment from this patched copy")
    own = sub.add_parser(
        "replies", help="score replies you wrote for particular tasks, with what you say they are (wrong or correct)",
        epilog='FILE holds a JSON list, or one object per line: {"task": "row-3", "name": "wrong_unit", "expect": "wrong", '
               '"reply": "the whole reply", "why": "..."}; "answer" in place of "reply" gives only the answer, put into the '
               "answer format. A Harbor container task takes \"files\" ({\"out.txt\": \"...\"}) and/or \"shell\" (a script) instead, and "
               "\"solution\": true to run the task's own solution first and change something after it. "
               "The reference is scored on every task named, as the control. Writes "
               "audits/<env>/replies/latest.json and a copy named after FILE; `falsepass repro <env> --replies --run` replays the disagreements.")
    own.add_argument("env")
    own.add_argument("file", type=Path, help="the replies (JSON or JSON lines; - reads standard input)")
    own.add_argument("--seed", default="0")
    own.add_argument("--jobs", help="tasks scored at once where safe (default up to 8)")
    own.add_argument("--json", action="store_true", help="print the result as JSON")
    own.add_argument("--print-command", action="store_true", help="show the uv command and exit")
    own.add_argument("--source", type=Path, help="score with this patched copy of the environment")
    drafted = sub.add_parser("draft", help="write REPORT.draft.md: candidate findings for manual review")
    drafted.add_argument("env")
    over = sub.add_parser("overview", help="one table over every audited environment")
    over.add_argument("audits", nargs="*", metavar="AUDIT", help="with --by-probe: only these (names under audits/, or paths)")
    over.add_argument("--by-probe", action="store_true", help="instead: which probe rows failed in which audits, and what your own replies showed in each")
    over.add_argument("--json", action="store_true", help="with --by-probe: machine-readable")
    over.add_argument("-o", "--output", type=Path)
    box = sub.add_parser("container", help="probe a container task by writing its key, and mutations of it, as the output file (Docker)")
    box.add_argument("env")
    box.add_argument("--print-command", action="store_true", help="show the uv command and exit")
    box.add_argument("--source", type=Path, help="install the environment from this local folder instead of its release")
    up = sub.add_parser("upstream", help="find the environment's source repository on GitHub and compare it with the audit")
    up.add_argument("env")
    up.add_argument("--repo", help="check this owner/name instead of searching")
    up.add_argument("--limit", type=int, default=5, help="search results per query")
    fix = sub.add_parser("verify-fix", help="rerun a stored repro against a patched source and show what changed")
    fix.add_argument("env")
    fix.add_argument("--source", type=Path, required=True,
                     help="the patched environment: a package folder with pyproject.toml, or a folder of its modules "
                          "(e.g. a patched copy of the audit's src/), which is laid over the release via PYTHONPATH")
    fix.add_argument("--script", help="repro script in the audit folder (default: repro.py, else repro_auto.py, else repro_replies.py)")
    fix.add_argument("--print-command", action="store_true", help="show the uv command and exit")
    fix.add_argument("--known-good", nargs="?", const="all", metavar="TASKS",
                     help="also score every correct-answer row (P1, P2, P14) with and without the patch on every task "
                          "(or TASKS sampled) and show which the patch stops paying")
    res = sub.add_parser("results", help="print the last probe run of an environment (summary, or --json for scripts and agents)")
    res.add_argument("env")
    res.add_argument("--json", action="store_true", help="headline numbers, failing probes and hints as JSON")
    res.add_argument("--failing", action="store_true",
                     help="one reply per failed row, as JSON lines with the task, what it is (wrong or correct), its reward and the full "
                          "text; `falsepass replies` reads the same lines")
    res.add_argument("--completion", metavar="ID", help="print the full text of one completion (a completion_id from --json)")
    trial = sub.add_parser("demo", help="audit a bundled toy environment with one planted defect (about a minute)")
    trial.add_argument("--dir", type=Path, default=Path("falsepass-demo"), help="where to write the toy environment")
    sub.add_parser("guide", help="how to use falsepass, on one screen (for an agent: read this first)")
    sub.add_parser("mcp", help="serve falsepass as MCP tools over stdio (needs the `mcp` extra)")
    scan = sub.add_parser("scan", help="static pre-scan of reward source (no environment install needed)")
    scan.add_argument("path", type=Path, help="a Python file or a source directory")
    scan.add_argument("--json", action="store_true", help="print the hints as JSON")
    for runs_env in (audit, roll, prop, repro, reach, box, fix, listed, own):
        runs_env.add_argument("--offline", action="store_true",
                              help="read Hugging Face datasets from the local cache without checking the Hub first "
                                   "(HF_HUB_OFFLINE=1): seconds saved per run once the data is cached; a dataset not cached yet fails to load")
    argv = sys.argv[1:] if argv is None else list(argv)
    script_args: list[str] = []
    if argv[:1] == ["repro"] and "--" in argv:  # what follows is for the script, not for falsepass
        at = argv.index("--")
        argv, script_args = argv[:at], argv[at + 1:]
    args, extra = parser.parse_known_args(argv)
    if script_args and not (args.run and args.script):
        parser.error("arguments after `--` go to a script of your own: use them with --run --script NAME")
    if extra and args.command not in ("audit", "rollout", "propose", "reach", "container"):  # only these pass options on to the run
        parser.error(f"unrecognized arguments for {args.command}: {' '.join(extra)}")
    if args.command == "audit" and (wrong := misplaced_option(extra, init, args.env)):
        parser.exit(2, f"falsepass: {wrong}\n")
    global OFFLINE
    OFFLINE = bool(getattr(args, "offline", False))
    if OFFLINE:
        os.environ.update(OFFLINE_ENV)  # every child (uv, the runner, a repro script) inherits it

    if args.command in ("repro", "draft"):
        from falsepass import draft, repro

        needed = "replies/latest.json" if getattr(args, "replies", False) else "probe-results.json"
        audit_dir = find_audit(args.env, needed)
        if audit_dir is None:
            return missing_audit(args.env, needed)
        if args.command == "repro":
            if args.script and not (audit_dir / args.script).is_file():
                print(f"falsepass: no {args.script} in {audit_dir}", file=sys.stderr)
                return 2
            try:
                path = audit_dir / args.script if args.script else repro.generate(audit_dir, args.probe, args.per_group, args.replies)
            except RuntimeError as stop:  # no loader, nothing failing: a message, not a traceback
                print(f"falsepass: {stop}", file=sys.stderr)
                return 1
            if args.run:
                from falsepass import verify

                result = verify.twice(audit_dir, Path(path).name, args.source, script_args)
                print(json.dumps(result, indent=1) if args.json else verify.describe_twice(result))
                return 0 if result.get("identical") else 1
            env = tomllib.loads((audit_dir / "env.toml").read_text())["env"]
            command = [*(["env", *env_vars(env)] if env_vars(env) else []),
                       "uv", "run", "--isolated", "--no-project", "--python", env.get("python") or default_python(),
                       *install_args(env), "python", str(Path(path).resolve())]
            print(f"wrote {path} — run it twice from a clean virtualenv and compare stdout (or use --run):\n  {shlex.join(command)}")
        else:
            path = draft.draft(audit_dir)
            kept = " (REPORT.draft.md was not written by this command and is kept)" if path.name != "REPORT.draft.md" else ""
            print(f"wrote {path} — candidates only, review before reporting{kept}")
        return 0

    if args.command == "results":
        from falsepass import report

        audit_dir = find_audit(args.env, "probe-results.json")
        if audit_dir is None:
            return missing_audit(args.env, "probe-results.json")
        stored = audit_dir / "completions.json"
        completions = json.loads(stored.read_text()) if stored.is_file() else {}
        if args.completion:
            if args.completion not in completions:
                print(f"falsepass: no completion {args.completion!r} in {stored}", file=sys.stderr)
                return 1
            text = completions[args.completion]
            print(text if isinstance(text, str) else json.dumps(text, indent=1))
            return 0
        payload = json.loads((audit_dir / "probe-results.json").read_text())
        later = report.stopped_since(audit_dir)  # these are the results of an earlier run, then
        if args.failing:
            if later:
                print(f"falsepass: a later run stopped; these are the results of the run before it. {later['reason']}", file=sys.stderr)
            lines, notes = report.failing_replies(payload, completions)
            try:
                for line in lines:
                    print(json.dumps(line, ensure_ascii=False))
                sys.stdout.flush()
            except BrokenPipeError:  # `| head -n 5`, as the guide says
                os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
                return 0
            for note in notes:
                print(f"falsepass: {note}", file=sys.stderr)
            return 0
        if args.json:
            print(json.dumps({**({"latest_run": later} if later else {}), **report.digest(payload, completions=completions)}, indent=1))
        else:
            print((f"**A later run stopped; these are the results of the run before it.** {later['reason']}\n\n" if later else "")
                  + report.summary(payload))
        return 0

    if args.command == "guide":
        print((Path(__file__).parent / "guide.md").read_text(), end="")
        return 0

    if args.command == "demo":
        return demo(args.dir)

    if args.command == "mcp":
        from falsepass import mcp_server

        return mcp_server.main()

    if args.command == "overview":
        from falsepass import across, draft

        if not args.by_probe and (args.json or args.audits):
            parser.error("overview: --json and names of audits go with --by-probe")
        if args.by_probe:
            try:
                view = across.by_probe(across.folders(args.audits, Path("audits")))
            except RuntimeError as problem:
                print(f"falsepass: {problem}", file=sys.stderr)
                return 2
            table = json.dumps(view, indent=1) if args.json else across.describe(view)
        else:
            table = draft.overview(Path("audits"))
        if args.output:
            args.output.write_text(table)
        print(table)
        return 0

    if args.command == "discover" and args.hub == "hf":
        from falsepass import hub

        spaces = hub.discover_spaces(args.days, args.limit)
        if args.output:
            args.output.write_text(json.dumps(spaces, indent=1))
        print(f"{'likes':>5} {'updated':10} init target / tags")
        for space in spaces:
            print(f"{space['likes']:>5} {space['updated']:10} {space['init']:45} {', '.join(space['tags'])}")
        print(f"{len(spaces)} OpenEnv Spaces updated in the last {args.days} days (public listing; `falsepass init <target>` to audit one).")
        return 0

    if args.command == "discover":
        from falsepass import hub

        found = hub.discover(args.days, args.min_releases, args.limit, args.min_stars, args.search)
        if args.output:
            args.output.write_text(json.dumps(found, indent=1))
        print(f"{'stars':>5} {'updated':10} {'rel':>3} {'gen':3} {'turns':11} {'auto':4} needs / environment")
        gone = [e["id"] for e in found if e.get("gone")]
        found = [e for e in found if not e.get("gone")]
        for e in found:
            if "error" in e:
                print(f"{e['stars']:>5} {e['updated']:10}   ?  ?  ?           no   {e['id']}  ({e['error']})")
                continue
            mark = "yes" if e["automatic"] and e["active"] else "no"
            needs = ",".join(e["needs"]) or "-"
            print(f"{e['stars']:>5} {e['updated']:10} {e['releases']:>3} {e['generation']:3} {e['turns']:11} {mark:4} {needs:22} {e['id']}")
        ready = sum(1 for e in found if e.get("automatic") and e.get("active"))
        print(f"{len(found)} inspected; {ready} maintained and auditable without an adapter.")
        if gone:
            owners = sorted({i.split("/")[0] for i in gone})
            print(f"{len(gone)} more are listed but can no longer be installed (their package index answers 404: deleted or "
                  f"never published) and are not shown; owners: {', '.join(owners[:8])}{', ...' if len(owners) > 8 else ''}.")
        return 0

    if args.command == "scan":
        from falsepass import static

        if not args.path.exists():
            print(f"falsepass scan: {args.path} does not exist (give a .py file or a folder of reward code)", file=sys.stderr)
            return 2
        if args.path.is_dir() and not any(args.path.rglob("*.py")):
            print(f"falsepass scan: no Python files under {args.path}", file=sys.stderr)
            return 2
        hints = static.scan(args.path)
        if args.json:
            print(json.dumps([h.to_dict() for h in hints], indent=1))
            return 0
        for h in hints:
            print(f"{h.file}:{h.line}: {h.rule} [{h.where}] {static.RULES[h.rule][1]}\n    {h.evidence}")
        print(f"{len(hints)} hint(s). Hints are reasons to look; run `falsepass audit` to confirm them.")
        return 0

    if args.command == "init":
        return scaffold(args)

    if args.command == "upstream":
        from falsepass import upstream

        audit_dir = find_audit(args.env)
        if audit_dir is None:
            return missing_audit(args.env)
        env = tomllib.loads((audit_dir / "env.toml").read_text())["env"]
        if space := upstream.hosted_space(env.get("id", "")):
            print(f"The audited source is the Space itself: {space} (a fix can go there as a pull request on the Hub). "
                  "Repositories on GitHub that hold the same files:")
        print(upstream.describe(upstream.locate(audit_dir, repo=args.repo, limit=args.limit)))
        return 0

    if args.command == "verify-fix":
        from falsepass import verify

        audit_dir = find_audit(args.env)
        if audit_dir is None:
            return missing_audit(args.env)
        source = args.source.resolve()
        script = args.script or verify.default_script(audit_dir)
        if not (audit_dir / script).is_file():
            print(f"falsepass: no {script} in {audit_dir}; write one with `falsepass repro {args.env}` "
                  "or name yours with --script", file=sys.stderr)
            return 2
        if not source.is_dir():
            print(f"falsepass: --source {source} is not a folder"
                  + ("; it takes the folder that holds the patched copy, with the file under its original name" if source.is_file() else ""),
                  file=sys.stderr)
            return 2
        if args.print_command:
            print(shlex.join(verify.command_for(audit_dir, script, source)))
            return 0
        if not (audit_dir / (Path(script).stem + ".output.txt")).is_file():
            print(f"falsepass: verify-fix: no stored output of {script} yet: running it unpatched first", file=sys.stderr, flush=True)
            stored, stderr, code = verify.baseline(audit_dir, script)
            if code != 0:
                print(f"falsepass: the unpatched baseline run exited {code}:\n{stderr}", file=sys.stderr)
                return 1
            print(f"falsepass: no stored output yet; ran the unpatched {script} once and stored it as {stored}",
                  file=sys.stderr)
        print(f"falsepass: verify-fix: running {script} with the patched source (a fresh virtualenv; minutes for a slow grader)",
              file=sys.stderr, flush=True)  # fmt: skip
        found, stderr, code = verify.run(audit_dir, source, script)
        if code != 0:
            print(f"falsepass: the patched run exited {code}:\n{stderr}", file=sys.stderr)
            return 1
        stored_lines = verify.body((audit_dir / (Path(script).stem + ".output.txt")).read_text())
        report = [verify.describe(found, verify.unchanged(stored_lines, found))]
        if args.known_good:
            counts = {}
            for label, patch in (("release", None), ("patched", source)):
                print(f"falsepass: verify-fix: scoring the correct-answer rows on {args.known_good} tasks, {label}", file=sys.stderr, flush=True)
                extra = ["--probe", "known-good", "--tasks", args.known_good, "--json", "--out", str(audit_dir / "reach" / f"known-good-{label}")]
                done = subprocess.run(source_command(audit_dir, extra, "falsepass.reach", patch), capture_output=True, text=True, check=False)
                if patch is None and done.returncode == 2 and "no candidate format earned any reward" in done.stderr:
                    counts[label] = None  # the release refuses every correct answer: that may be what the patch is for
                    continue
                if done.returncode != 0:
                    print(f"falsepass: scoring the correct answers ({label}) exited {done.returncode}:\n{done.stderr[-2000:]}", file=sys.stderr)
                    return 1
                counts[label] = json.loads(done.stdout)
            report.append(verify.describe_known_good(counts["release"], counts["patched"]))
        print("\n".join(report))
        (audit_dir / "verify-fix.txt").write_text("\n".join(report) + "\n")  # for the MCP tool
        return 0

    audit_dir = find_audit(args.env)
    if audit_dir is None:
        return missing_audit(args.env)
    framework = tomllib.loads((audit_dir / "env.toml").read_text())["env"].get("framework")
    if framework == "harbor" and args.command not in ("audit", "tasks", "replies"):
        print(f"falsepass: `{args.command}` does not apply to Harbor tasks. Use `falsepass audit`, and `falsepass replies` for "
              "submissions of your own", file=sys.stderr)  # fmt: skip
        return 2
    if args.command == "reach":
        if not args.probe and not args.template:
            print("falsepass: reach needs --probe CODE[/VARIANT] or --template TEXT", file=sys.stderr)
            return 2
        extra = [*extra, *(a for code in args.probe for a in ("--probe", code)),
                 *(a for text in args.template for a in ("--template", text)), "--expect", args.expect, "--tasks", args.tasks, "--seed", args.seed,
                 *(["--jobs", args.jobs] if args.jobs else []), *(["--json"] if args.json else [])]  # fmt: skip
    if args.command == "tasks":
        extra = ["--show", "-n", args.n, *(a for key in args.task for a in ("--task", key)), "--seed", args.seed, *(["--json"] if args.json else [])]
    if args.command == "replies":
        from falsepass import replies

        folder = audit_dir / replies.FOLDER
        try:  # a mistake in the file is said at once, before anything is installed
            if str(args.file) == "-":
                args.file = replies.batch_file(folder)
                args.file.write_text(sys.stdin.read())
            replies.read(args.file)
        except (RuntimeError, OSError) as problem:
            print(f"falsepass: {problem}", file=sys.stderr)
            return 2
        extra = [str(args.file.resolve()), "--seed", args.seed, *(["--jobs", args.jobs] if args.jobs else []), *(["--json"] if args.json else [])]
    module = {"rollout": "falsepass.rollout", "propose": "falsepass.propose", "container": "falsepass.container_probe",
              "reach": "falsepass.reach", "tasks": "falsepass.replies", "replies": "falsepass.replies"}.get(
        args.command, "falsepass.runner"
    )
    source = args.source.resolve() if args.source else None
    if args.command == "reach" and args.out:
        extra += ["--out", str(Path(args.out).resolve())]
    command = source_command(audit_dir, extra, module, source)
    if args.print_command:
        print(shlex.join(command))
        return 0
    sys.stdout.flush()
    return run_watched(command, audit_dir, lambda: source_command(audit_dir, extra, module, source))


if __name__ == "__main__":
    sys.exit(main())
