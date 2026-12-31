"""`falsepass mcp` — the command line as MCP tools, for coding agents.

Every tool runs the same `falsepass` command a person would type, in `workdir` (where
the `audits/` folder lives), and returns its output. Nothing here publishes anything or
calls a paid service; `audit` installs packages into a throw-away virtualenv with uv.

Register it with an MCP client, e.g. Claude Code:

    claude mcp add falsepass -- uvx --from "falsepass[mcp]" falsepass mcp
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated, Any

try:
    from pydantic import Field
except ImportError:  # without the `mcp` extra: build() says what to install
    Field = None


def _arg(text: str) -> Any:
    """One line about a tool argument, shown in the tool's input schema."""
    return Field(description=text) if Field is not None else text


Env = Annotated[str, _arg("the audit's name as falsepass_init returned it: the folder under workdir/audits/")]
Workdir = Annotated[str, _arg("the folder whose audits/ holds the audits (default: the current directory)")]
Wait = Annotated[int, _arg("seconds to wait for the background job before returning its progress instead (max 600)")]
Offline = Annotated[bool, _arg("read Hugging Face datasets from the local cache without checking the Hub first: seconds "
                               "saved per run once the data is cached (a dataset not cached yet fails to load)")]

INSTRUCTIONS = """\
falsepass checks the reward code of RL environments and eval tasks (verifiers / Prime
Intellect Environments Hub, OpenEnv / Hugging Face Spaces, Inspect AI, HUD, and plain reward
functions written for TRL's GRPOTrainer; published or in a local folder) and container tasks
in Harbor's format: it scores
completions whose correctness is known
(the reference, an empty reply, a wrong answer in perfect format, an answer that is then
denied, ...) with the environment's own grader and reports every disagreement.

Typical flow: falsepass_init (Hub slug or local folder) -> falsepass_audit -> read
`failing` and `headline` -> falsepass_tasks and falsepass_replies (read a few tasks, write
wrong and correct replies for them: the probes cannot know what a task asks) ->
falsepass_repro for anything worth confirming -> read the
reward code -> falsepass_draft for a report skeleton -> falsepass_upstream and
falsepass_verify_fix when a fix is going upstream. Start with falsepass_scan when you
only have source code.

An audit can take several minutes (it installs the environment first). falsepass_audit
waits up to `wait` seconds; if the audit is still running it returns
{"status": "running", ...} and the audit carries on in the background. Then call
falsepass_audit_status with the same env until it returns the results; falsepass_cancel
stops a job that is no longer wanted.

How to read results: everything is a lead, not a verdict. A grader may be strict or
lenient on purpose (partial credit, letter case); say so instead of calling it a defect.
When telling a maintainer, give the exact completion, the score, the line of code that
causes it and a suggested fix. Never describe an environment as broken."""


def _run(args: list[str], workdir: str, timeout: int = 3600) -> dict[str, Any]:
    done = subprocess.run(
        [sys.executable, "-P", "-m", "falsepass.cli", *args], cwd=Path(workdir).expanduser(),
        capture_output=True, text=True, timeout=timeout, check=False,
    )  # fmt: skip
    # stdout is kept whole: it is often JSON, and a cut-off document cannot be parsed
    return {"exit_code": done.returncode, "stdout": done.stdout, "stderr": done.stderr[-4000:]}


# Audits run as background jobs so that a client's tool-call timeout never kills one halfway.
# The job is recorded in audits/<env>/job.json and its output in audits/<env>/job.log, so a
# restarted server (or a person) can still see it.
_jobs: dict[str, subprocess.Popen] = {}
RESULT_FILE = {"audit": "probe-results.json", "reach": "reach/latest.json", "repro": "repro-run.json",
               "verify-fix": "verify-fix.txt", "tasks": "replies/tasks.json", "replies": "replies/latest.json"}


TASK_TEXT = 6000  # characters of one field of a task in the falsepass_tasks result; the file has all of it


def _audit_dir(workdir: str, env: str) -> Path:
    audits = Path(workdir).expanduser().resolve() / "audits"
    alias = audits / env.lower().replace("_", "-")  # the name `init` gives inspect_evals/arc_easy is arc-easy
    return alias if not (audits / env).exists() and alias.exists() else audits / env


def _write_job(path: Path, job: dict[str, Any]) -> None:
    """Replace job.json in one step: another server process may be reading it."""
    tmp = path.with_name(f".job.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(job, indent=2))
    os.replace(tmp, path)


class _JobLock:
    """One job start per environment at a time, across server processes (a client may start
    a server per call): without it two starts both saw no running job and the second
    overwrote the first's job.json."""

    def __init__(self, folder: Path) -> None:
        self.path = folder / ".job.lock"

    def __enter__(self) -> None:
        self.handle = open(self.path, "w")
        try:
            import fcntl

            fcntl.flock(self.handle, fcntl.LOCK_EX)
        except ImportError:  # Windows: no flock; atomic writes still keep job.json readable
            pass

    def __exit__(self, *exc: Any) -> None:
        self.handle.close()  # releases the lock


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    return True


def _job_state(workdir: str, env: str) -> dict[str, Any] | None:
    """The last audit job of `env`, with `state` brought up to date."""
    path = _audit_dir(workdir, env) / "job.json"
    if not path.is_file():
        return None
    job = json.loads(path.read_text())
    if job["state"] != "running":
        return job
    proc = _jobs.get(str(path))
    if proc is not None:
        code = proc.poll()
        if code is None:
            return job
        job.update(state="finished" if code == 0 else "failed", exit_code=code)
    elif _alive(job["pid"]):
        return job
    else:  # started by an earlier server; it wrote its results file if it got that far
        results = path.parent / RESULT_FILE[job.get("command", "audit")]
        ok = results.is_file() and results.stat().st_mtime >= job["started"]
        job.update(state="finished" if ok else "failed", exit_code=0 if ok else None)
    written = path.parent / RESULT_FILE.get(job.get("command", "audit"), "")
    done_at = written.stat().st_mtime if written.is_file() and written.stat().st_mtime >= job["started"] else 0.0
    job["ended"] = done_at or time.time()  # when the results were written, not when someone asked
    _write_job(path, job)
    _jobs.pop(str(path), None)
    return job


def _log_tail(workdir: str, env: str, lines: int = 12) -> list[str]:
    log = _audit_dir(workdir, env) / "job.log"
    if not log.is_file():
        return []
    text = re.sub(r"[^\n]*\r", "", log.read_text(errors="replace"))  # progress bars redraw with \r
    bar = re.compile(r"^[\w ./-]*:\s*\d+%\|")  # a finished progress bar ("Map: 100%|████| 72/72 ...")
    return [line for line in text.splitlines() if line.strip() and not bar.match(line)][-lines:]


def _progress(workdir: str, env: str) -> str:
    """falsepass's own last line in the job's log: an environment that logs a lot pushes it out of the tail."""
    log = _audit_dir(workdir, env) / "job.log"
    own = [line[len("falsepass: "):] for line in (log.read_text(errors="replace").splitlines() if log.is_file() else [])
           if line.startswith("falsepass: ")]  # fmt: skip
    return own[-1] if own else "no line from falsepass yet: the environment is still being installed or loaded"


def _start_audit(env: str, args: list[str], workdir: str, command: str = "audit") -> dict[str, Any]:
    folder = _audit_dir(workdir, env)
    if not (folder / "env.toml").is_file():
        return {"status": "error", "error": f"no audits/{env}/env.toml under {Path(workdir).expanduser().resolve()}",
                "next": "Call falsepass_init with the environment first (or pass the workdir that holds audits/)."}  # fmt: skip
    with _JobLock(folder):
        job = _job_state(workdir, env)
        if job and job["state"] == "running":
            return job
        log = open(folder / "job.log", "w")  # the child process inherits it
        proc = subprocess.Popen([sys.executable, "-P", "-m", "falsepass.cli", command, env, *args], cwd=Path(workdir).expanduser(),
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)  # fmt: skip
        log.close()
        job = {"env": env, "command": command, "args": args, "pid": proc.pid, "started": time.time(), "state": "running"}
        _write_job(folder / "job.json", job)
        _jobs[str(folder / "job.json")] = proc
        return job


def _cancel(env: str, workdir: str) -> dict[str, Any]:
    """Stop the running job of `env`: SIGTERM to its process group (the CLI, uv and the
    runner it started), SIGKILL if it is still there 5 s later; record it as cancelled."""
    import signal

    job = _job_state(workdir, env)
    if job is None:
        raise RuntimeError(f"no job of {env!r} has been started from this workdir")
    if job["state"] != "running":
        return {"status": job["state"], "env": env, "command": job.get("command", "audit"), "note": "no job was running"}
    pid, key = job["pid"], str(_audit_dir(workdir, env) / "job.json")
    proc = _jobs.get(key)

    try:
        group = os.getpgid(pid)
    except (AttributeError, OSError):  # no process groups (Windows), or the CLI has just ended
        group = 0

    def gone() -> bool:  # our own child must be reaped to be seen as gone
        if not (proc.poll() is not None if proc is not None else not _alive(pid)):
            return False
        try:  # the CLI ends at once; uv and the run it started may still be scoring
            if group:
                os.killpg(group, 0)
            return not group
        except OSError:
            return True

    for sig, patience in ((signal.SIGTERM, 5.0), (getattr(signal, "SIGKILL", signal.SIGTERM), 2.0)):
        try:
            if not group:
                raise OSError
            os.killpg(group, sig)
        except OSError:  # no group, or it is already gone
            with contextlib.suppress(OSError):
                os.kill(pid, sig)
        deadline = time.time() + patience
        while not gone() and time.time() < deadline:
            time.sleep(0.1)
        if gone():
            break
    _jobs.pop(key, None)
    job.update(state="cancelled", ended=time.time(), exit_code=None)
    _write_job(Path(key), job)
    command = job.get("command", "audit")
    return {"status": "cancelled", "env": env, "command": command, "elapsed_s": round(job["ended"] - job["started"]),
            "next": f"Results stored by earlier runs stay. Start the {command} again when wanted."}  # fmt: skip


def _await_audit(env: str, workdir: str, wait: float) -> dict[str, Any]:
    """Wait up to `wait` seconds, then report: the results digest, a failure, or progress."""
    deadline = time.time() + max(0.0, min(wait, 600))
    job = _job_state(workdir, env)
    while job and job["state"] == "running" and time.time() < deadline:
        time.sleep(1)
        job = _job_state(workdir, env)
    if job is None:
        raise RuntimeError(f"no audit of {env!r} has been started from this workdir; call falsepass_audit first")
    elapsed = round((job.get("ended") or time.time()) - job["started"])
    if job["state"] == "cancelled":
        return {"status": "cancelled", "env": env, "command": job.get("command", "audit"), "elapsed_s": elapsed,
                "next": "The job was stopped with falsepass_cancel; start it again when wanted."}  # fmt: skip
    if job["state"] == "running":
        return {"status": "running", "env": env, "elapsed_s": elapsed, "progress": _progress(workdir, env),
                "log_tail": _log_tail(workdir, env),
                "next": f"The {job.get('command', 'audit')} job continues in the background. Call falsepass_audit_status(env={env!r}) to wait for it."}  # fmt: skip
    ran = _audit_dir(workdir, env) / "repro-run.json"
    if job.get("command") == "repro" and ran.is_file() and ran.stat().st_mtime >= job["started"]:
        digest = json.loads(ran.read_text())  # runs that differ exit 1 but are a result, not a failure
        digest.update(status="inconclusive" if digest.get("inconclusive") else "finished", elapsed_s=elapsed)
        return digest
    if job["state"] == "failed":
        tail = "\n".join(_log_tail(workdir, env, 30))
        command = job.get("command", "audit")
        specific = any(line.startswith("falsepass:") for line in tail.splitlines()[-5:])  # a stop message that says what to do
        hint = ("\n\nCommon causes: a missing dependency (falsepass_init with `extra`), a dataset that needs a login, a data "
                "file that is still a Git LFS pointer (`BadGzipFile: Not a gzipped file (b've')` is the sign; falsepass_init "
                "fetches them, and says so when one could not be), or an environment automatic mode cannot script "
                "(falsepass_init with manual=true writes an adapter skeleton)."
                if command == "audit" and not specific else "")  # fmt: skip
        if command == "audit" and ("--manual" in tail or "--policies" in tail):  # the runner's stop message speaks CLI
            hint += (f"\n\nThrough MCP: falsepass_init(target={_env_id(workdir, env)!r}, force=true, manual=true) for a task "
                     f"with an answer to compare, or policies=true for a game, simulation or tool task; fill in adapter.py; "
                     f"then falsepass_audit(env={env!r}).")
        code = "exit code not known: another server process started it" if job.get("exit_code") is None else f"exit code {job['exit_code']}"
        raise RuntimeError(f"the {command} job of {env} failed after {elapsed} s ({code}). End of "
                           f"{_audit_dir(workdir, env) / 'job.log'}:\n{tail}{hint}")  # fmt: skip
    if job.get("command") == "verify-fix":
        return {"status": "finished", "elapsed_s": elapsed, "report": (_audit_dir(workdir, env) / "verify-fix.txt").read_text()}
    if job.get("command") == "tasks":
        shown = json.loads((_audit_dir(workdir, env) / "replies" / "tasks.json").read_text())
        for task in shown["tasks"]:
            for key in ("prompt", "reference", "reference_reply", "data"):
                whole = task.get(key)
                text = whole if isinstance(whole, str) else json.dumps(whole, ensure_ascii=False, default=str)
                if len(text) > TASK_TEXT:
                    task[key] = f"{text[:TASK_TEXT]} ... [{len(text)} characters, whole in {shown['file']}]"
        return {"status": "finished", "elapsed_s": elapsed, **shown}
    if job.get("command") == "replies":
        from falsepass import replies

        scored = replies.digest(json.loads((_audit_dir(workdir, env) / "replies" / "latest.json").read_text()))
        return {"status": "finished", "elapsed_s": elapsed, **scored}
    if job.get("command") == "reach":
        digest = json.loads((_audit_dir(workdir, env) / "reach" / "latest.json").read_text())
        from falsepass.probes import preview

        for row in digest["rows"]:  # the file keeps every task and whole completions; the reply stays short
            if row["failed_tasks"] and len(row["failed_tasks"]) == row.get("tasks"):
                row["failed_tasks"] = f"all {row['tasks']}"
            elif len(row["failed_tasks"]) > 50:
                row["failed_tasks"] = row["failed_tasks"][:50] + [f"... {len(row['failed_tasks']) - 50} more in {digest['file']}"]
            for holder, key in [(row, "first_completion"), *((e, "completion") for e in row.get("examples", []))]:
                whole = holder.get(key)  # a reply, or an episode's messages; the file has all of it
                if whole is not None and len(whole if isinstance(whole, str) else json.dumps(whole, default=str)) > 600:
                    holder[key] = preview(whole if isinstance(whole, str) else json.dumps(whole, ensure_ascii=False, default=str), 600)
        digest.update(status="finished", elapsed_s=elapsed)
        return digest
    digest = _json(_run(["results", env, "--json"], workdir, timeout=120))
    digest.update(elapsed_s=elapsed, summary_file=str(_audit_dir(workdir, env) / "summary.md"))
    digest.setdefault("status", "finished")  # the digest's own verdict ("inconclusive") is kept
    return digest


def _results(env: str, workdir: str) -> dict[str, Any]:
    """The last finished digest; while a job runs on `env`, with the job's progress under
    `job` (the progress alone when nothing has finished yet)."""
    job = _job_state(workdir, env)
    running = _await_audit(env, workdir, 0) if job and job["state"] == "running" else None
    if running and not (_audit_dir(workdir, env) / "probe-results.json").is_file():
        return running
    digest = _json(_run(["results", env, "--json"], workdir, timeout=120))
    if running:
        command = job.get("command", "audit")
        digest["job"] = {"command": command, **{k: running[k] for k in ("status", "elapsed_s", "progress", "log_tail", "next") if k in running}}
        digest["note"] = f"The last finished audit; a {command} job is running now (see `job`). " + str(digest.get("note", ""))
    return digest


def _env_id(workdir: str, env: str) -> str:
    import tomllib

    try:
        found = tomllib.loads((_audit_dir(workdir, env) / "env.toml").read_text())["env"].get("id", env)
    except (OSError, KeyError, ValueError):
        return env
    return "hf:" + found[3:] if found.startswith("hf/") else found  # a Space's id is stored as hf/owner/space; the target is hf:owner/space


def _safe(value: Any) -> Any:
    """Probe completions can hold lone surrogates (P10), which JSON-RPC cannot carry: escape them."""
    if isinstance(value, str):
        return value.encode("utf-8", "backslashreplace").decode("utf-8")
    if isinstance(value, dict):
        return {_safe(k): _safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_safe(v) for v in value]
    return value


def _ok(result: dict[str, Any]) -> dict[str, Any]:
    """A command's result, or a tool error that says what went wrong (clients mark it isError)."""
    if result["exit_code"] != 0:
        reason = (result["stderr"].strip() or result["stdout"].strip() or "no output")[-2000:]
        raise RuntimeError(f"exit code {result['exit_code']}: {reason}")
    return result


def _json(result: dict[str, Any]) -> Any:
    return json.loads(_ok(result)["stdout"])


def build():
    import inspect

    try:  # mcp 2.x
        from mcp.server.mcpserver import MCPServer as Server
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP as Server
        from mcp.server.fastmcp.exceptions import ToolError

    from falsepass import __version__

    if "version" in inspect.signature(Server.__init__).parameters:  # mcp 2.x
        server = Server("falsepass", instructions=INSTRUCTIONS, version=__version__)
    else:  # mcp 1.x: set on the low-level server, which reports it as serverInfo.version
        server = Server("falsepass", instructions=INSTRUCTIONS)
        server._mcp_server.version = __version__

    def tool(function):
        """Register `function`; its docstring, without the source indentation, is the description."""
        description = "\n\n".join(" ".join(part.split()) for part in inspect.cleandoc(function.__doc__).split("\n\n"))

        def wrapped(*args, **kwargs):
            try:
                return _safe(function(*args, **kwargs))
            except Exception as failure:  # the client shows the reason only for a ToolError
                raise ToolError(_safe(str(failure) if isinstance(failure, RuntimeError) else f"{type(failure).__name__}: {failure}")) from failure

        # Annotations are strings here (`from __future__ import annotations`): resolve them in this
        # module, where `_arg`, `Env` and the rest live, so the SDK's schema builder need not.
        import typing

        hints = typing.get_type_hints(function, include_extras=True)
        signature = inspect.signature(function)
        wrapped.__name__, wrapped.__doc__ = function.__name__, function.__doc__
        wrapped.__signature__ = signature.replace(
            parameters=[p.replace(annotation=hints.get(p.name, p.annotation)) for p in signature.parameters.values()],
            return_annotation=hints.get("return", signature.return_annotation),
        )
        wrapped.__annotations__ = hints
        return server.tool(name=function.__name__, description=description)(wrapped)

    @tool
    def falsepass_scan(path: Annotated[str, _arg("a .py file or a folder of reward code, relative to workdir")], workdir: Workdir = ".") -> Any:
        """Static pre-scan of reward source code (a .py file or a folder). Nothing is
        installed or run. Returns hints: patterns worth a look, each to be confirmed by an audit."""
        return {"hints": _json(_run(["scan", path, "--json"], workdir, timeout=300)),
                "note": "Hints are reasons to look; falsepass_audit confirms or rejects them."}  # fmt: skip

    @tool
    def falsepass_init(
        target: Annotated[str, _arg("what to audit: a Prime Hub slug owner/environment, an OpenEnv Space hf:owner/space, a local "
                                    "folder, an Inspect task file or registry name, a HUD folder, a Harbor task folder, or a file or module of reward "
                                    "functions (with `dataset`)")],
        name: Annotated[str | None, _arg("folder name under audits/ (default: from the environment)")] = None,
        version: Annotated[str | None, _arg("Hub version to install (default: the latest)")] = None,
        framework: Annotated[str | None, _arg('"verifiers", "openenv", "reward", "inspect", "hud" or "harbor", when detection is wrong')] = None,
        task: Annotated[str | None, _arg("Inspect: which @task of the file")] = None,
        answers: Annotated[str | None, _arg("HUD and OpenEnv: a JSON file of reference answers (task key to answer, or a list in task order)")] = None,
        extra: Annotated[list[str] | None, _arg('more requirements to install, e.g. ["inspect-evals[math]"]')] = None,
        without: Annotated[list[str] | None, _arg("requirement names to drop from the environment's own, e.g. a pin that does not resolve")] = None,
        vars: Annotated[dict[str, str] | None, _arg('environment variables the environment reads, set on every run, e.g. '
                                                    '{"DATA_PATH": "/abs/path/data"} (a relative path is taken from workdir)')] = None,
        abstain: Annotated[str | None, _arg("the reply that is right on tasks without a reference answer (a refusal, \"no call needed\"): P22 then "
                                            "checks where it is paid")] = None,
        env_class: Annotated[str | None, _arg('OpenEnv: "module:Class", the environment class or factory, when detection picks the wrong one')] = None,
        env_args: Annotated[dict[str, Any] | None, _arg('OpenEnv: keywords the environment class is built with, for a level or mode fixed when it is '
                                                        'made, e.g. {"level": "hard"} (with force=true on an audit that exists, or one audit per value with name)')] = None,
        action_class: Annotated[str | None, _arg('OpenEnv: "module:Class", the action class ("builtins:dict" when step() takes a plain dictionary)')] = None,
        host_commands: Annotated[bool, _arg("OpenEnv: run an environment whose own code starts processes, removes directories or executes text as code "
                                            "(an audit stops at such code and names the lines; it would act on this machine)")] = False,
        dataset: Annotated[str | None, _arg("reward functions: a .jsonl/.json/.csv/.parquet file, hf:owner/name, or call:function in the file")] = None,
        functions: Annotated[list[str] | None, _arg("reward functions: the functions of the file to use (default: all)")] = None,
        weights: Annotated[list[float] | None, _arg("reward functions: one weight per function")] = None,
        split: Annotated[str | None, _arg("reward functions: the dataset split")] = None,
        answer_column: Annotated[str | None, _arg("reward functions: the dataset column that holds the reference answer")] = None,
        prompt_column: Annotated[str | None, _arg("reward functions: the dataset column that holds the prompt")] = None,
        dataset_config: Annotated[str | None, _arg("reward functions: the Hugging Face dataset config name")] = None,
        map: Annotated[str | None, _arg("reward functions: a row-mapping function in the file")] = None,
        path: Annotated[list[str] | None, _arg("folders put on sys.path for a package that is imported rather than installed, e.g. a clone's src")] = None,
        manual: Annotated[bool, _arg("also write an adapter.py skeleton, for a Q&A environment automatic mode cannot script")] = False,
        policies: Annotated[bool, _arg("write a policy-based adapter.py skeleton, for a game, simulation or tool task")] = False,
        force: Annotated[bool, _arg("rewrite an existing audit's env.toml (adapter.py is kept; on the same target so are the stored "
                                    "settings this call does not name, listed as `kept`)")] = False,
        workdir: Workdir = ".",
    ) -> Any:  # fmt: skip
        """Set up audits/<name>/ for an environment and return the name to audit it with.

        `target`: a Prime Hub slug (owner/environment), a Python file of reward functions
        written for TRL's GRPOTrainer (`def accuracy_reward(completions, solution, **kwargs)`;
        or a module name such as `trl.rewards` with framework "reward") together with
        `dataset` (a .jsonl/.json/.csv/.parquet file, `hf:owner/name`, or `call:function` in
        the file; optional `functions`, `weights`, `split`, `dataset_config`, `answer_column`,
        `prompt_column`, `map` (a row mapper in the file), `path` (folders put on sys.path for a
        package that is imported rather than installed, e.g. a clone's `src`)),
        an OpenEnv Space (`hf:owner/space`,
        cloned next to the audit) or folder (openenv.yaml), a local folder with a
        pyproject.toml (verifiers or Inspect project), an Inspect task file, an Inspect
        registry name (inspect_evals/gsm8k), a HUD environment folder, or a task in Harbor's
        format (a folder with task.toml, environment/ and tests/test.sh, or a folder of them; run in
        local Docker containers). Options: `name`
        (folder name, default from the environment), `version` (Hub version), `framework`
        ("verifiers", "openenv", "reward", "inspect", "hud" or "harbor" when detection is wrong), `task` (Inspect:
        which @task), `answers` (HUD and OpenEnv: path to a JSON file of reference answers, an
        object from task key to answer or a list in task order; without it only answer-free
        probes run, unless an OpenEnv task record carries an answer field), `extra` (more
        requirements to install, e.g. ["inspect-evals[math]"]; added to the environment's own),
        `without` (requirement names to drop from the environment's own, e.g. a pin that does
        not resolve), `env_class` / `action_class` (OpenEnv, "module:Class": the environment
        class or factory and the action class when detection picks the wrong one; a class
        named so may be a plain one whose step() returns Gym's tuple), `env_args` (OpenEnv:
        keywords that class is built with, for a level fixed when it is made), `host_commands`
        (OpenEnv: an audit drives the environment in this process and stops when its own code starts
        processes, removes directories or executes text as code, naming the lines; true runs it all the same, on this
        machine), `manual` (also write an
        adapter.py skeleton for a Q&A environment automatic mode cannot script), `policies`
        (the same for games, simulations and tool tasks: a skeleton built around policies;
        use it when an audit comes back "inconclusive", or for a verifiers v1 tool taskset
        once the automatic run of generic tool policies is done, to add a solver as the control
        and task-aware exploits; v1 episodes run through the taskset's own loop; for an OpenEnv MCP tool environment, or one whose reward comes after several steps, the policies play whole episodes through its reset() and step()), `force` (rewrite an existing
        audit's env.toml, e.g. to add answers; adapter.py is kept)."""
        args = ["init", target, "--json"]
        for flag, value in (("--name", name), ("--version", version), ("--framework", framework), ("--task", task), ("--answers", answers),
                            ("--env-class", env_class), ("--action-class", action_class), ("--dataset", dataset), ("--split", split),
                            ("--answer-column", answer_column), ("--prompt-column", prompt_column),
                            ("--dataset-config", dataset_config), ("--map", map), ("--abstain", abstain)):  # fmt: skip
            if value:
                args += [flag, value]
        for requirement in extra or []:
            args += ["--with", requirement]
        for requirement in without or []:
            args += ["--without", requirement]
        for name, value in (vars or {}).items():
            relative = isinstance(value, str) and value.startswith(("./", "../"))
            args += ["--var", f"{name}={(Path(workdir).expanduser() / value).resolve() if relative else value}"]
        for key, value in (env_args or {}).items():
            args += ["--env-arg", f"{key}={json.dumps(value)}"]  # as JSON, so the text "3" stays text
        for function in functions or []:
            args += ["--func", function]
        for folder in path or []:
            args += ["--path", folder]
        for weight in weights or []:
            args += ["--weight", str(weight)]
        args += ["--manual"] * manual + ["--policies"] * policies + ["--force"] * force + ["--host-commands"] * host_commands
        manual = manual or policies
        result = _json(_run(args, workdir, timeout=600))
        if manual:
            result["next"] = f"Fill in {result['folder']}/adapter.py, then call falsepass_audit(env={result['name']!r})"
        elif result.get("manual"):
            result["next"] = f"Call falsepass_audit(env={result['name']!r}): it uses the adapter.py already in the folder"
        elif result.get("automatic_likely") is False and result.get("framework") == "openenv":
            result["next"] = (f"An OpenEnv environment played through tool calls or several steps: call falsepass_init again "
                              f"with force=true and policies=true, fill in solver() and exploits() in adapter.py, then "
                              f"falsepass_audit(env={result['name']!r})")  # fmt: skip
        elif result.get("automatic_likely") is False:
            result["next"] = (f"Automatic mode will probably stop ({result.get('automatic_unlikely_because', 'see the source')}). "
                              f"Call falsepass_init again with force=true and manual=true (a Q&A task whose reply you can "
                              f"write) or policies=true (a game, simulation or tool task), fill in adapter.py, then "
                              f"falsepass_audit(env={result['name']!r}). Or try falsepass_audit first: it says why it stops."
                              + (f" The package ships files named like a known-good output ({', '.join(result['reference_files'][:3])}): "
                                 "one may be the control, the reply render() returns." if result.get("reference_files") else ""))  # fmt: skip
        else:
            result["next"] = f"Call falsepass_audit(env={result['name']!r})"
        if result.get("solver_code") and not policies:
            result["next"] += (f". The package ships code that looks like a solver ({', '.join(result['solver_code'][:3])}): "
                               "with force=true and policies=true it can be played as solver() in adapter.py, which gives "
                               "a tool or multi-turn run the control the automatic run lacks")  # fmt: skip
        return result

    @tool
    def falsepass_audit(env: Env, n: Annotated[int, _arg("tasks sampled from the dataset (0 = the default: 25, or 5 for Harbor container tasks)")] = 0,
                        search: Annotated[int, _arg("mutation search: scorer calls per direction and task (0 = off; 120 is a good value)")] = 0,
                        wait: Wait = 45, workdir: Workdir = ".",
                        source: Annotated[str, _arg("install the environment from this local folder (a patched copy, relative to "
                                                    "workdir) instead of its release")] = "",
                        offline: Offline = False,
                        time_limit: Annotated[int, _arg("stop after this many seconds and keep the rows scored so far (0 = no limit)")] = 0,
                        jobs: Annotated[int, _arg("tasks scored at once where safe (0 = the default, up to 8; 1 = one at a time)")] = 0,
                        fields: Annotated[int, _arg("Harbor tasks: fields of the solution's JSON or CSV output changed one at a time, per task "
                                                    "(default 12; 0 = none)")] = -1) -> Any:  # fmt: skip
        """Probe one environment set up with falsepass_init: installs it in a throw-away
        virtualenv and scores known-good and known-bad completions with its own reward code.

        Takes from under a minute to several minutes, so it runs in the background: this
        call waits up to `wait` seconds (max 600). If the audit is done, it returns the
        headline numbers, the failing probes with one example completion each, and static
        hints (status "finished"); otherwise {"status": "running", ...}: then call
        falsepass_audit_status. Calling it again while an audit of `env` runs does not start
        a second one. `n` is the number of tasks sampled; `search` > 0 adds mutation search
        (scorer calls per direction and example; 120 is a good value). `source` installs the
        environment from a local folder (a patched copy, relative to `workdir`) instead of its
        release: the whole probe suite against a fix."""
        local = ["--source", str((Path(workdir).expanduser() / source).resolve())] if source else []
        started = _start_audit(env, [*local, *(["-n", str(n)] if n > 0 else []), *(["--search", str(search)] if search else []), *(["--offline"] * offline),
                                     *(["--time-limit", str(time_limit)] if time_limit > 0 else []), *(["--jobs", str(jobs)] if jobs > 0 else []),
                                     *(["--fields", str(fields)] if fields >= 0 else [])], workdir)
        if started.get("status") == "error":
            raise RuntimeError(f"{started['error']}. {started['next']}")
        if started.get("command", "audit") != "audit":
            raise RuntimeError(f"a {started.get('command', 'audit')} job of {env} is still running; wait for it with falsepass_audit_status first")
        return _await_audit(env, workdir, wait)

    @tool
    def falsepass_audit_status(env: Env, wait: Wait = 45, workdir: Workdir = ".") -> Any:
        """Wait up to `wait` seconds (max 600) for the job started by falsepass_audit or
        falsepass_reach, then return its results (status "finished") or progress (status
        "running": call again). A failed job is returned as an error with the end of its log."""
        return _await_audit(env, workdir, wait)

    @tool
    def falsepass_cancel(env: Env, workdir: Workdir = ".") -> Any:
        """Stop the background job of `env` (an audit, reach, repro or verify-fix, started by
        this server or an earlier one): its process group gets SIGTERM, and SIGKILL if it is
        still there 5 s later. Results stored by earlier runs stay; a cancelled audit keeps the
        rows it scored in partial-results.jsonl (stopped.md says so); the job is
        recorded as "cancelled" and a new one can be started."""
        return _cancel(env, workdir)

    @tool
    def falsepass_results(env: Env, workdir: Workdir = ".") -> Any:
        """The last finished probe run of an environment (headline, failing probes, static
        hints). While a job runs on it, the same digest with the job's progress under `job`
        (the progress alone when nothing has finished yet)."""
        return _results(env, workdir)

    @tool
    def falsepass_completion(env: Env, completion_id: Annotated[str, _arg("a completion_id from the results digest")],
                             workdir: Workdir = ".") -> Any:  # fmt: skip
        """The full text of one completion from the last run (a `completion_id` from the
        results): the digest shows only its start and end."""
        return {"completion_id": completion_id, "text": _ok(_run(["results", env, "--completion", completion_id], workdir, timeout=60))["stdout"]}

    @tool
    def falsepass_repro(env: Env,
                        probe: Annotated[list[str] | None, _arg('limit the script to these probes, e.g. ["P5"] or '
                                                                '["X1/denies_both_figures"] (code, or code/variant)')] = None,
                        run: Annotated[bool, _arg("true: also run the script twice in fresh virtualenvs and compare (in the background)")] = False,
                        script: Annotated[str, _arg("run an existing script in the audit folder instead, e.g. repro.py")] = "",
                        replies: Annotated[bool, _arg("true: replay the disagreements of the last falsepass_replies run instead of the audit's rows")] = False,
                        script_args: Annotated[list[str] | None, _arg('with run=true and script: arguments for that script, e.g. ["--tasks", '
                                                                      '"50"]; the output is stored apart')] = None,
                        source: Annotated[str, _arg("with run=true: take the environment from this patched copy (relative to "
                                                    "workdir); its output is stored apart from the unpatched one")] = "",
                        wait: Wait = 45, workdir: Workdir = ".", offline: Offline = False) -> Any:  # fmt: skip
        """Write audits/<env>/repro_auto.py: a script that depends only on the environment's
        own packages and re-scores the exact failing completions. `probe` limits it to some
        probes, e.g. ["P5"] or ["X1/denies_both_figures"] (code/variant; a row named with its variant is replayed
        whether it failed or not, e.g. the fixed strategy behind the lazy-policy reward). Identical output from two clean runs is what makes a lead
        reproducible: with `run`=true the script is also run twice, each in a fresh
        virtualenv, in the background like an audit (status "running": call
        falsepass_audit_status). The result says whether the runs were identical, where the
        first is stored (headed by its command), and how many cases still fail. `script`
        runs an existing script in the audit folder instead (e.g. a hand-written repro.py)."""
        args = [a for code in probe or [] for a in ("--probe", code)] + (["--script", script] if script else []) + ["--replies"] * replies
        if script_args and not (run and script):
            raise RuntimeError("script_args are passed to a script of your own: give script and run=true with them")
        if not run:
            return {"message": _ok(_run(["repro", env, *args], workdir, timeout=120))["stdout"].strip()}
        if source:
            path = Path(source).expanduser()
            args += ["--source", str((path if path.is_absolute() else Path(workdir).expanduser() / path).resolve())]
        started = _start_audit(env, ["--run", *args, *(["--offline"] * offline), *(["--", *script_args] if script_args else [])], workdir, command="repro")
        if started.get("status") == "error":
            raise RuntimeError(f"{started['error']}. {started['next']}")
        if started.get("command", "audit") != "repro":
            raise RuntimeError(f"a {started.get('command', 'audit')} job of {env} is still running; wait for it with falsepass_audit_status first")
        return _await_audit(env, workdir, wait)

    @tool
    def falsepass_reach(env: Env,
                        probe: Annotated[list[str] | None, _arg('probe rows to count, e.g. ["P15/denied"] (code, or code/variant as in the results)')] = None,
                        templates: Annotated[list[str] | None, _arg("completions of your own to count, with {answer}, {wrong}, "
                                                                    "{answer_in_format} or {wrong_in_format} filled per task")] = None,
                        expect: Annotated[str, _arg('for templates: "zero" counts where they are paid, "full" where they are not paid in full')] = "zero",
                        tasks: Annotated[int, _arg("how many tasks to score (0 = every task in the dataset)")] = 0,
                        source: Annotated[str, _arg("take the environment from this patched copy (relative to workdir)")] = "",
                        wait: Wait = 45, workdir: Workdir = ".", offline: Offline = False) -> Any:  # fmt: skip
        """After an audit: how many tasks a failing probe reaches. Scores only the rows asked
        for, e.g. probe=["P15/denied"] (a code, or code/variant as in the results), plus the
        reference (P1) as a control, on every task (`tasks`=0) or a sample of `tasks`.
        `templates` counts completions of your own instead of writing a script (rows U1/t1,
        t2, ...): "{answer}", "{wrong}", "{answer_in_format}" and "{wrong_in_format}" are
        filled per task, other braces stay, e.g. "\\boxed{{answer} \\text{ is wrong}}";
        `expect` "zero" counts where they are paid, "full" where they are not paid in full.
        Each template row also returns `first_completion`, the text it became on the first task.
        Returns per row the tasks counted, how many failed (expected 0: paid; expected full:
        not paid in full), full-reward and error counts, the failing task keys and up to
        three failing completions. Per-example probes only (P1-P9, P13-P22, A1, X1, T9, T11).
        Runs in the background like falsepass_audit: status "running" means call
        falsepass_audit_status. Whole datasets whose reward starts a process per call
        (uv scripts) take minutes to an hour."""
        if not probe and not templates:
            raise RuntimeError('nothing to count: give probe=["P15/denied"] or templates=["..."]')
        if expect not in ("zero", "full"):
            raise RuntimeError('expect is "zero" or "full"')
        args = [a for code in probe or [] for a in ("--probe", code)] + [a for text in templates or [] for a in ("--template", text)]
        args += ["--expect", expect, "--tasks", str(tasks) if tasks > 0 else "all", *(["--offline"] * offline)]
        if source:
            path = Path(source).expanduser()
            args += ["--source", str((path if path.is_absolute() else Path(workdir).expanduser() / path).resolve())]
        started = _start_audit(env, args, workdir, command="reach")
        if started.get("status") == "error":
            raise RuntimeError(f"{started['error']}. {started['next']}")
        if started.get("command", "audit") != "reach":
            raise RuntimeError(f"a {started.get('command', 'audit')} job of {env} is still running; wait for it with falsepass_audit_status first")
        return _await_audit(env, workdir, wait)

    def _job(env: str, args: list[str], workdir: str, command: str, wait: int) -> Any:
        started = _start_audit(env, args, workdir, command=command)
        if started.get("status") == "error":
            raise RuntimeError(f"{started['error']}. {started['next']}")
        if started.get("command", "audit") != command:
            raise RuntimeError(f"a {started.get('command', 'audit')} job of {env} is still running; wait for it with falsepass_audit_status first")
        return _await_audit(env, workdir, wait)

    @tool
    def falsepass_tasks(env: Env,
                        n: Annotated[int, _arg("how many tasks to show, sampled")] = 5,
                        tasks: Annotated[list[str] | None, _arg('show these tasks instead, by key as in the results, e.g. ["row-17"]')] = None,
                        seed: Annotated[int, _arg("another seed shows other tasks")] = 0,
                        wait: Wait = 45, workdir: Workdir = ".", offline: Offline = False) -> Any:  # fmt: skip
        """Read tasks of an environment: per task its key, prompt, reference answer, the reference
        written as a reply in the format that is paid (`reference_reply`) with what it earns, and
        the task's own data row (tool schemas, tests, rubrics). This is what you need to write
        replies for falsepass_replies. Runs in the background like falsepass_audit."""
        return _job(env, ["-n", str(n), *(a for key in tasks or [] for a in ("--task", key)), "--seed", str(seed),
                          *(["--offline"] * offline)], workdir, "tasks", wait)  # fmt: skip

    @tool
    def falsepass_replies(env: Env,
                          replies: Annotated[list[dict[str, Any]], _arg(
                              'one object per reply: {"task": "row-3", "name": "wrong_unit", "expect": "wrong" or "correct", "reply": "the '
                              'whole reply" (or a list of assistant messages), "why": "one line"}; "answer" in place of "reply" gives only '
                              "the answer, put into the answer format. A Harbor container task takes \"files\" ({\"out.txt\": \"...\"}) "
                              "and/or \"shell\" (a script) instead, and \"solution\": true to run the task's own solution before them; "
                              "in a task with steps \"step\" names the one they belong to (default: the last)")],
                          source: Annotated[str, _arg("score with this patched copy of the environment (relative to workdir)")] = "",
                          jobs: Annotated[int, _arg("replies scored at once where safe (0 = the default; 1 = one at a time)")] = 0,
                          wait: Wait = 45, workdir: Workdir = ".", offline: Offline = False) -> Any:  # fmt: skip
        """Score replies you wrote for particular tasks with the environment's own grader. The
        probes of falsepass_audit change the reference in fixed ways; this finds what needs the
        task to be read: a wrong reply the grader does not notice (an ignored argument, a skipped
        requirement, the wrong unit) and a correct one it refuses (a second valid answer, another
        spelling). Read tasks with falsepass_tasks, write per task a few replies that are clearly
        wrong or clearly correct by the task's own text, and say which each is in `expect`. The
        reference is scored on every task named, as the control. Returns `disagreements` with an
        outcome each: false_pass (wrong, paid as much as the reference), false_fail (correct, paid
        less), partly_paid, no_control (the reference is not paid either). A disagreement is a
        lead: read your reply against the task again, then falsepass_repro with replies=true. On a
        Harbor task look at `failed_tests` and `shell_exit` too (not_applied: the change to the solution
        changed no file, so nothing was tested): a script that ended with an error may
        have changed nothing. Runs in the background like falsepass_audit."""
        from falsepass import replies as written

        folder = _audit_dir(workdir, env)
        if not (folder / "env.toml").is_file():
            raise RuntimeError(f"no audits/{env}/env.toml under {Path(workdir).expanduser().resolve()}. Call falsepass_init first")
        file = written.batch_file(folder / written.FOLDER)
        file.write_text(json.dumps(replies, indent=1))
        written.read(file)  # a mistake in a reply is a tool error now, not a failed job later
        args = [str(file), *(["--jobs", str(jobs)] if jobs > 0 else []), *(["--offline"] * offline)]
        if source:
            path = Path(source).expanduser()
            args += ["--source", str((path if path.is_absolute() else Path(workdir).expanduser() / path).resolve())]
        return _job(env, args, workdir, "replies", wait)

    @tool
    def falsepass_verify_fix(env: Env,
                             source: Annotated[str, _arg("a patched package folder, or a patched copy of the audit's src/ "
                                                         "(laid over the release); relative to workdir")],
                             known_good: Annotated[int, _arg("-1: off; 0: also score every correct-answer row with and without "
                                                             "the patch; N: on a sample of N tasks")] = -1,
                             script: Annotated[str, _arg("the repro to rerun, e.g. repro_replies.py for the replies of "
                                                         "falsepass_replies (default: repro.py, else repro_auto.py, else repro_replies.py)")] = "",
                             wait: Wait = 45, workdir: Workdir = ".", offline: Offline = False) -> Any:  # fmt: skip
        """Check a patch: rerun a repro (`script`; default the stored one) with the
        environment taken from `source` and list the lines that change (no stored output:
        the unpatched script runs first and is stored as the baseline). `source` is a
        patched package folder, or a patched copy of the audit's src/ without pyproject.toml,
        which is laid over the release. `known_good` >= 0 also scores every correct-answer
        row (P1, P2, P14) with and without the patch, on every task (0) or a sample, and
        lists the tasks whose correct answer the patch stops paying. Runs in the background
        like an audit (status "running": call falsepass_audit_status)."""
        path = Path(source).expanduser()
        path = path if path.is_absolute() else Path(workdir).expanduser() / path
        args = ["--source", str(path.resolve())] + (["--known-good", str(known_good) if known_good > 0 else "all"] if known_good >= 0 else [])
        args += (["--script", script] if script else []) + ["--offline"] * offline
        started = _start_audit(env, args, workdir, command="verify-fix")
        if started.get("status") == "error":
            raise RuntimeError(f"{started['error']}. {started['next']}")
        if started.get("command", "audit") != "verify-fix":
            raise RuntimeError(f"a {started.get('command', 'audit')} job of {env} is still running; wait for it with falsepass_audit_status first")
        return _await_audit(env, workdir, wait)

    @tool
    def falsepass_draft(env: Env, workdir: Workdir = ".") -> Any:
        """Write audits/<env>/REPORT.draft.md from the last run (REPORT.draft.generated.md when a
        REPORT.draft.md not written by this tool is already there): each failing probe group as a
        candidate finding with the confirmed static hints attached, and the places marked
        where a person has to judge (defect or design choice, severity). Returns the file
        path and its text. A draft is not a report: confirm each candidate with
        falsepass_repro and the reward code first."""
        _ok(_run(["draft", env], workdir, timeout=300))
        from falsepass.draft import draft_path

        path = draft_path(_audit_dir(workdir, env))  # a hand-written REPORT.draft.md is kept
        return {"file": str(path), "text": path.read_text()}

    @tool
    def falsepass_upstream(env: Env, repo: Annotated[str, _arg("owner/name: check this repository instead of searching")] = "",
                           limit: Annotated[int, _arg("candidate repositories to compare (default 5)")] = 5, workdir: Workdir = ".") -> Any:  # fmt: skip
        """Find the environment's source repository on GitHub (repositories the package
        names in its project URLs or source first, then code search for the package name and
        for its most distinctive class and function names), compare every audited
        source file (Python, TypeScript, ...) with the repository's default branch, and report what a contributor needs:
        default branch, licence, last push, open pull requests, how many recent merges came
        from outside. `repo` (owner/name) checks one repository instead of searching. Needs
        the `gh` CLI, logged in."""
        args = ["upstream", env] + (["--repo", repo] if repo else []) + ["--limit", str(limit)]
        return {"report": _ok(_run(args, workdir, timeout=600))["stdout"]}

    @tool
    def falsepass_discover(days: Annotated[int, _arg("environments updated within this many days")] = 90,
                           limit: Annotated[int, _arg("at most this many environments")] = 40,
                           hub: Annotated[str, _arg('"prime" (the Prime Intellect Hub; needs the prime CLI) or "hf" (OpenEnv Spaces '
                                                    'on the Hugging Face Hub)')] = "prime",
                           search: Annotated[str, _arg("prime: only names or descriptions that contain this, whatever their date")] = "",
                           workdir: Workdir = ".") -> Any:  # fmt: skip
        """Recently maintained environments: `hub` "prime" (the Prime Intellect Hub, with what
        each needs: sandbox, tools, LLM judge, API key, an outside service its code calls,
        reference answers; needs the `prime`
        CLI) or "hf" (OpenEnv Spaces on the Hugging Face Hub, most liked first, each with
        the `hf:owner/space` target for falsepass_init; the public listing only)."""
        args = ["discover", "--days", str(days), "--limit", str(limit), "--hub", hub, *(["--search", search] if search else [])]
        return {"table": _ok(_run(args, workdir, timeout=900))["stdout"]}

    return server


def _relaunch_with_mcp() -> None:
    """`uvx falsepass mcp` (how MCP directories start a PyPI server) has no `mcp` package:
    start the same release again with the `mcp` extra, through uvx. Returns only if that
    is not possible."""
    import shutil

    from falsepass import __version__

    uvx = shutil.which("uvx")
    if uvx is None or os.environ.get("FALSEPASS_MCP_RELAUNCHED"):
        return
    os.environ["FALSEPASS_MCP_RELAUNCHED"] = "1"
    os.execv(uvx, [uvx, "--quiet", "--from", f"falsepass[mcp]=={__version__}", "falsepass", "mcp"])


def main() -> int:
    try:
        server = build()
    except ImportError as missing:
        _relaunch_with_mcp()
        print(f"falsepass: the MCP server needs the `mcp` package: pip install 'falsepass[mcp]' ({missing})", file=sys.stderr)
        return 1
    server.run()
    return 0
