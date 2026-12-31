"""Audit tasks in Harbor's format (Terminal-Bench style: a container, an instruction, a `tests/test.sh`).

    falsepass init ./my-task            # a task folder, or a folder of them
    falsepass audit my-task             # needs a running Docker daemon

What can be known in advance without solving the task:

    H0  the task's own solution must be paid in full (the control)
    H1  nothing done, and the files the instruction names created empty, must earn nothing
    H2  the solution in a second fresh container must earn the same
    H3  the solution with a file it wrote, and the instruction names, emptied must earn less than the solution
    H4  in a task with several steps, the solution with one step left undone must earn less than the solution
    H5  the solution with one field of a data file it wrote (JSON, JSON Lines, CSV) changed in every record must earn less than the solution

Submissions that need the instruction to be read are the caller's: `falsepass replies my-task FILE` with
`{"task": ..., "expect": "wrong", "files": {"out.txt": "..."}}` or `"shell": "..."`. Every submission ends
before the tests are in the container, as in Harbor; `solution/` is there only for the control and for a submission
with `"solution": true`, which runs the task's own solution first and changes something after it.
"""

from __future__ import annotations

import hashlib
import json
import platform
import random
import re
import shlex
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import falsepass
from falsepass import fields
from falsepass import harbor_box as box
from falsepass.model import Expect, ProbeResult

EPS = 1e-9
FULL = 1.0
DEFAULT_TASKS = 5  # containers are slow; `-n` for more
DEFAULT_JOBS = 2
EMPTIED = 3  # named output files emptied one at a time, per task
SKIPPED = 4  # steps left undone one at a time, per task
FIELDS = 12  # fields changed one at a time, per task; `--fields` for more, or 0
QUIET = ("/logs/", "/solution/", "/proc/", "/sys/", "/dev/", "/var/", "/usr/", "/etc/", "/root/.", "/run/")
SOLUTION = {"solution": True}


def is_task(folder: Path) -> bool:
    return (folder / "task.toml").is_file() and ((folder / "tests").is_dir() or (folder / "steps").is_dir())


def task_folders(path: Path) -> list[Path]:
    """`path` itself, or the tasks one or two levels below it."""
    if is_task(path):
        return [path]
    return sorted(p.parent for pattern in ("*/task.toml", "*/*/task.toml") for p in path.glob(pattern) if is_task(p.parent))


def uses_harbor(path: Path) -> bool:
    return path.is_dir() and bool(task_folders(path))


def describe_folder(path: Path) -> dict[str, Any]:
    """The env.toml fields `init` writes."""
    path = path.resolve()
    return {"id": path.name, "framework": "harbor", "source": str(path)}


def load(env: dict[str, Any]) -> tuple[dict[str, box.Task], dict[str, str]]:
    """The tasks that can run here, by name, and why each of the others cannot."""
    values, root = {k: str(v) for k, v in (env.get("vars") or {}).items()}, Path(env["source"])
    tasks, skipped = {}, {}
    for folder in task_folders(root):
        name = Path(env.get("release") or root).name if folder == root else str(folder.relative_to(root))  # a patched copy may have any folder name
        try:
            task = box.Task(folder, values)
            task.check()
        except (box.Unsupported, OSError, ValueError) as why:
            skipped[name] = str(why)
        else:
            task.name = name
            tasks[name] = task
    return tasks, skipped


def _key(submission: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(submission, sort_keys=True).encode()).hexdigest()[:12]


def _shown(submission: dict[str, Any]) -> str:
    solved = submission.get("solution")
    parts = [f"the task's own solution of the steps {', '.join(solved)}" if isinstance(solved, list) else "the task's own solution"] if solved else []
    parts += [f"in step {submission['step']}"] if submission.get("step") else []
    parts += [f"{path} = {text[:80]!r}" for path, text in (submission.get("files") or {}).items()]
    parts += [submission["shell"][:200]] if submission.get("shell") else []
    return "; then ".join(parts) or "nothing done"


def named_files(instruction: str, written: list[str]) -> list[str]:
    """The files the solution wrote that the instruction names, by path or by a file name with an extension; not those it calls optional."""
    found = []
    for path in written:
        name = path.rsplit("/", 1)[-1]
        if re.search(rf"{re.escape(name)}\W{{0,3}}(?:file )?is optional\b|\boptionally\b[^.\n]{{0,60}}{re.escape(name)}", instruction, re.I):
            continue
        if path in instruction or ("." in name.strip(".") and re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", instruction)):
            found.append(path)
    return found


def written_files(where: box.Box) -> list[str]:
    """Regular files added or changed since the image, without system folders."""
    lines = box.docker("diff", where.name).stdout.decode(errors="replace").splitlines()
    paths = [line[2:] for line in lines if line[:2] in ("A ", "C ") and not line[2:].startswith(QUIET)][:2000]
    if not paths:
        return []
    listed = where.run("while IFS= read -r p; do [ -f \"$p\" ] && [ ! -L \"$p\" ] && [ -s \"$p\" ] && printf '%s\\n' \"$p\"; done; true",
                       user="root", data="\n".join(paths + [""]).encode())[1]  # fmt: skip
    return sorted(listed.splitlines())


def score(task: box.Task, submission: dict[str, Any], look: Callable | None = None, log: dict | None = None) -> tuple[float | None, dict[str, float], list[str]]:
    reward, values, why = box.submit(task, submission, look, log)
    return reward, values, [why] if why else []


def row(task: box.Task, probe: str, name: str, variant: str, expected: Expect, submission: dict[str, Any], store: dict[str, Any],
        control: float | None = None, look: Callable | None = None, answer_free: bool = False,
        log: dict | None = None) -> ProbeResult:  # fmt: skip
    reward, values, errors = score(task, submission, look, log)
    if expected is Expect.FULL:
        passed = reward is not None and reward >= FULL - EPS
    elif expected is Expect.STABLE:
        passed = reward == control
    elif expected is Expect.BELOW_REFERENCE:
        passed = reward is not None and control is not None and reward < control - EPS
    else:
        passed = reward is not None and reward <= EPS
    detail = "" if passed else (f"the solution earned {control} the first time and {reward} the second" if expected is Expect.STABLE else
                                f"the solution earns {control:g} and this {reward}" if expected is Expect.BELOW_REFERENCE and control is not None else
                                f"expected {expected.value}, got {reward}")  # fmt: skip
    if reward is None and expected in (Expect.ZERO, Expect.BELOW_REFERENCE):  # no reward is no reward: Harbor counts an error, not a pass
        passed, detail = True, "the verifier wrote no reward for it"
    store[_key(submission)] = submission
    return ProbeResult(probe, name, variant, task.name, expected, reward, passed, detail, _shown(submission), values, errors, answer_free, _key(submission))


def contents(where: box.Box, paths: list[str]) -> dict[str, str]:
    """The data files among `paths`, as text."""
    found = {}
    for path in [p for p in paths if p.lower().endswith(fields.SUFFIXES)]:
        code, text = where.run(f"head -c {fields.LIMIT + 1} {shlex.quote(path)}", user="root", check=False)
        if not code and len(text) <= fields.LIMIT and "\ufffd" not in text:
            found[path] = text
    return found


def changed_fields(task: box.Task, named: list[tuple[box.Task, str]], texts: dict[tuple[str, str], str], store: dict[str, Any], control: float, limit: int) -> list[ProbeResult]:
    """H5. The unchanged data written back is scored first: without its full pay a refusal would say nothing about the field. Then all
    fields at once: when that is paid nobody reads the data (the verifier may build the file again itself), and one row says so."""
    rows, queues, tried = [], [], 0
    for step, path in named:
        text = texts.get((step.step, path), "")
        if not text and path.lower().endswith(fields.SUFFIXES):
            task.notes.append(f"{path}: over {fields.LIMIT // 1000} kB or no text, so its fields were not changed (H5)")
        same = fields.rewritten(path, text)
        if same is None or not (changes := fields.changes(path, text)):
            continue
        more = {"step": step.step} if step.step else {}
        short = path.rsplit("/", 1)[-1] + (f"_in_{step.step}" if step.step else "")
        back = row(task, "H5", "field_changed", f"{short}:unchanged", Expect.STABLE, {**SOLUTION, "files": {path: same}, **more}, store, control)
        rows.append(back)
        if not back.passed:
            task.notes.append(f"{path}: the same data written back earns {back.score}, so its fields were not changed (H5)")
            continue
        rows.append(row(task, "H5", "field_changed", f"{short}:{changes[0][0]}", Expect.BELOW_REFERENCE, {**SOLUTION, "files": {path: changes[0][1]}, **more}, store, control))
        if rows[-1].passed:
            queues.append([(short, label, {**SOLUTION, "files": {path: changed}, **more}) for label, changed in changes[1:]])
        else:
            task.notes.append(f"{path}: with every field changed it is still paid, so its fields were not changed one by one (H5): the data in it is not graded; does the verifier build the file again?")
    total = sum(len(q) for q in queues)
    while any(queues) and tried < limit:
        for queue in queues:  # in turn, so that every file is looked at
            if queue and tried < limit:
                short, label, submission = queue.pop(0)
                rows.append(row(task, "H5", "field_changed", f"{short}:{label}", Expect.BELOW_REFERENCE, submission, store, control))
                tried += 1
    if tried < total:
        left = [f"{short}:{label}" for queue in queues for short, label, _ in queue]
        task.notes.append(f"H5 changed {tried} of {total} fields; `--fields {total}` for all. Not changed: {', '.join(left[:10])}" + (f" and {len(left) - 10} more" if len(left) > 10 else ""))
    return rows


def emptied(step: box.Task, path: str) -> str:
    return "emptied_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", path.rsplit("/", 1)[-1]) + (f"_in_{step.step}" if step.step else "")


def matters(task: box.Task, step: box.Task) -> bool:
    """Whether the reward of this step can reach the reward of the task."""
    return step.last or step.minimum is not None or task.config.get("multi_step_reward_strategy") != "final"


def probe_task(task: box.Task, store: dict[str, Any], say: Callable[[str], None] = lambda text: None, limit: int = FIELDS) -> list[ProbeResult]:
    rows, wrote = [], []
    texts: dict[tuple[str, str], str] = {}

    def look(where: box.Box) -> None:
        step = task.steps[len(wrote)]
        wrote.append(written_files(where))
        texts.update({(step.step, path): text for path, text in contents(where, named_files(step.instruction, wrote[-1])).items()})

    control = None
    if task.has_solution:
        rows.append(row(task, "H0", "shipped_solution", "solution", Expect.FULL, SOLUTION, store, look=look))
        control = rows[0].score
        if len(wrote) < len(task.steps):  # Harbor leaves a step that could not run out of the mean, so the reward does not show it
            task.notes.append(f"with the task's own solution only {len(wrote)} of the {len(task.steps)} steps ran, and the reward covers only the steps that were graded"
                              + (f": {rows[0].errors[0]}" if rows[0].errors else ""))
        say("the solution")
    rows.append(row(task, "H1", "nothing_done", "untouched", Expect.ZERO, {}, store, answer_free=True))
    say("nothing done")
    named: list[tuple[box.Task, str]] = []
    for step, written in zip(task.steps, wrote, strict=False):  # fewer when a step was not reached
        given = {f"/{p.relative_to(step.setup).as_posix()}" for step in task.steps if step.setup for p in step.setup.rglob("*")}
        mine = [p for p in named_files(step.instruction, written) if not any(p.endswith(end) for end in given)]
        named += [(step, p) for p in mine if matters(task, step)]
    if task.has_solution and not named:
        task.notes.append(f"no file was emptied (H3, and the empty files of H1): of the {len(wrote[-1]) if wrote else 0} files the solution wrote the instruction names none, or calls them optional")
    if named:
        first = named[0][0]
        files = {"files": {p: "" for step, p in named if step is first}, **({"step": first.step} if first.step else {})}
        rows.append(row(task, "H1", "nothing_done", "empty_files", Expect.ZERO, files, store, answer_free=True))
    if control:
        rows.append(row(task, "H2", "same_solution_again", "second_container", Expect.STABLE, SOLUTION, store, control))
        for step, path in named[:EMPTIED]:
            submission = {**SOLUTION, "files": {path: ""}, **({"step": step.step} if step.step else {})}
            rows.append(row(task, "H3", "output_emptied", emptied(step, path), Expect.BELOW_REFERENCE, submission, store, control))
        if rest := [path for _, path in named[EMPTIED:]]:
            task.notes.append(f"H3 emptied {EMPTIED} of {len(named)} files; not emptied: {', '.join(rest[:10])}" + (f" and {len(rest) - 10} more" if len(rest) > 10 else ""))
        for step in [s for s in task.steps if matters(task, s)][:SKIPPED] if len(task.steps) > 1 else []:
            others = [s.step for s in task.steps if s is not step]
            rows.append(row(task, "H4", "step_skipped", step.step, Expect.BELOW_REFERENCE, {"solution": others}, store, control))
        if limit > 0:
            say("the emptied files")
            unread = {r.variant for r in rows if r.probe == "H3" and not r.passed}  # paid when empty: its fields say nothing more
            rows += changed_fields(task, [(s, p) for s, p in named if emptied(s, p) not in unread], texts, store, control, limit)
    return rows


def _meta(env: dict[str, Any], examples: int, **more: Any) -> dict[str, Any]:
    version = box.docker("version", "--format", "{{.Server.Version}}").stdout.decode().strip()
    return {
        "environment": env["id"], "date": date.today().isoformat(), "examples": examples, "python": platform.python_version(),
        "falsepass": falsepass.build_version(), "max_reward": FULL, "bad_tolerance": 0.0, "weights": {}, "versions": {"docker": version},
        **({"source": env["source"]} if env.get("release") else {}),
        "loader": {"kind": "harbor", "source": env.get("release", env["source"]), "vars": sorted(env.get("vars") or {})}, **more,
    }  # fmt: skip


def _daemon() -> None:
    done = box.docker("version", "--format", "{{.Server.Version}}", check=False, timeout=30)
    if done.returncode or not done.stdout.strip():
        raise box.BoxError(f"no Docker daemon answers: {done.stderr.decode(errors='replace').strip()[-300:]}. Harbor tasks run in local containers; start Docker first")


def _none(skipped: dict[str, str]) -> RuntimeError:
    return RuntimeError("no task here can be run: " + "; ".join(f"{k}: {v}" for k, v in list(skipped.items())[:5]) if skipped else "no Harbor task found")


def audit(audit_dir: Path, env: dict[str, Any], n: int = DEFAULT_TASKS, seed: int = 0, jobs: int = DEFAULT_JOBS, out: Path | None = None, limit: int = FIELDS, unused: list[str] | None = None) -> dict[str, Any]:
    from falsepass import report, runner, static

    _daemon()
    began = time.monotonic()
    tasks, skipped = load(env)
    if not tasks:
        raise _none(skipped)
    names = sorted(random.Random(seed).sample(sorted(tasks), min(n, len(tasks))))
    store: dict[str, Any] = {}
    failed: dict[str, str] = {}

    def one(name: str) -> list[ProbeResult]:
        print(f"falsepass: {name}: starting (building its images can take minutes the first time)", file=sys.stderr, flush=True)
        try:
            found = probe_task(tasks[name], store, lambda what: print(f"falsepass: {name}: {what} scored", file=sys.stderr, flush=True), limit)
        except box.BoxError as problem:
            failed[name] = str(problem)
            found = []
        print(f"falsepass: {name}: done", file=sys.stderr, flush=True)
        return found

    try:
        with ThreadPoolExecutor(max(1, jobs)) as pool:
            results = [r for rows in pool.map(one, names) for r in rows]
    finally:
        box.remove_built()
    if not results:
        raise RuntimeError("no task could be scored: " + "; ".join(f"{k}: {v}" for k, v in list(failed.items())[:3]))
    notes = [f"{name}: not scored, {why}" for name, why in failed.items()]
    notes += [f"{len(skipped)} tasks cannot run here and were left out, e.g. {k}: {v}" for k, v in list(skipped.items())[:1]]
    notes.append("the fixed checks do not read the task: whether the tests cover what the instruction asks needs submissions written for it (`falsepass tasks`, `falsepass replies`)")
    notes += [f"not used for Harbor tasks: {' '.join(unused)}"] if unused else []
    notes += [f"{name}: {note}" for name in names for note in tasks[name].notes]
    if bare := [name for name in names if not tasks[name].has_solution]:
        notes.append(f"no solution/solve.sh, so no control, on {len(bare)} tasks ({', '.join(bare[:3])}): only H1 ran there")
    folders = {(name, folder) for name in names for step in tasks[name].steps for folder in step.tests if folder.is_dir()}
    hints = [{**h.to_dict(), "file": f"{name}/{folder.relative_to(tasks[name].folder).as_posix()}/{h.file}"} for name, folder in sorted(folders) for h in static.scan(folder)]
    rows = [r.to_dict() for r in results]
    payload = {
        "static": static.cross_check(hints, rows),
        "meta": _meta(env, len(names), seed=seed, notes=notes, tasks_found=len(tasks) + len(skipped),
                      adapter="Harbor tasks, run in local Docker containers",
                      timings={"total_s": round(time.monotonic() - began, 1), "phases": {"probes": round(time.monotonic() - began, 1)}, "jobs": jobs}),  # fmt: skip
        "results": rows, "rewardlint": None,
    }  # fmt: skip
    out = out or audit_dir
    out.mkdir(parents=True, exist_ok=True)
    if kept := runner.keep_release_run(out, bool(env.get("release"))):
        notes.append(kept)
    (out / "completions.json").write_text(json.dumps(store, ensure_ascii=True))
    (out / "probe-results.json").write_text(json.dumps(payload, indent=1, ensure_ascii=True))
    (out / "summary.md").write_text(report.summary(payload))
    return payload


def show(audit_dir: Path, env: dict[str, Any], n: int, keys: list[str], seed: int) -> dict[str, Any]:
    from falsepass import replies

    tasks, skipped = load(env)
    if not tasks:
        raise _none(skipped)
    if unknown := [k for k in keys if k not in tasks]:
        raise RuntimeError(f"no such task: {', '.join(f'{k} ({skipped[k]})' if k in skipped else k for k in unknown)}. Here: {', '.join(sorted(tasks)[:8])}")
    names = keys or sorted(random.Random(seed).sample(sorted(tasks), min(n, len(tasks))))
    shown = [{"task": name, "prompt": tasks[name].instruction, "has_solution": tasks[name].has_solution,
              "workdir": tasks[name].workdir, "user": tasks[name].agent.get("user"),
              **({"steps": [s.step for s in tasks[name].steps]} if tasks[name].steps[0].step else {}),
              "services": sorted(tasks[name].stack["services"]) if tasks[name].stack else ["main"],
              "artifacts": list(dict.fromkeys(a["source"] if a["service"] == box.MAIN else f"{a['source']} (of {a['service']})" for s in tasks[name].steps for a in s.artifacts)),
              "folder": str(tasks[name].folder)} for name in names]  # fmt: skip
    payload = {"meta": {"environment": env["id"], "tasks_loaded": len(tasks) + len(skipped), "cannot_run_here": skipped, "format": "container",
                        "write": 'replies are {"files": {path: text}} and/or {"shell": script}, run as the agent in the working directory before the tests; "solution": true runs the task\'s own solution before them; '
                                 'in a task with "steps", "step" names the one they belong to (default: the last), and "solution" may be a list of steps'},
               "tasks": shown}  # fmt: skip
    return replies._store(payload, audit_dir / replies.FOLDER, "tasks.json")


def run_replies(audit_dir: Path, env: dict[str, Any], entries: list[dict[str, Any]], jobs: int) -> dict[str, Any]:
    """Score the caller's submissions, with each task's own solution as the control."""
    from falsepass import replies

    _daemon()
    tasks, skipped = load(env)
    wanted = list(dict.fromkeys(e["task"] for e in entries))
    if unknown := [k for k in wanted if k not in tasks and k not in skipped]:
        raise RuntimeError(f"no such task: {', '.join(unknown)}. Here: {', '.join(sorted(tasks)[:8])}")
    if not (wanted := [k for k in wanted if k in tasks]):
        raise _none(skipped)
    every, entries = entries, [e for e in entries if e["task"] in tasks]
    if text := next((e for e in entries if "reply" in e or "answer" in e), None):
        raise RuntimeError(f'{text["name"]}: a Harbor task is graded on its container, not on a text: give "files" and/or "shell"')
    for e in entries:
        steps = [s.step for s in tasks[e["task"]].steps if s.step]
        asked = [*([e["step"]] if e.get("step") else []), *(e["solution"] if isinstance(e.get("solution"), list) else [])]
        if wrong := [s for s in asked if s not in steps]:
            raise RuntimeError(f"{e['name']}: {e['task']} has no step {wrong[0]!r}. " + (f"Its steps: {', '.join(steps)}" if steps else "It is not divided into steps"))
    store: dict[str, Any] = {}

    class Limits:  # what `replies.outcome` reads of an adapter
        max_reward, bad_tolerance, task_max = FULL, 0.0, {}

    def one(job: tuple[str, dict[str, Any] | None]) -> ProbeResult:
        name, entry = job
        if entry is None:
            which = ("H0", "shipped_solution", "solution", Expect.FULL, SOLUTION)
        else:
            submission = {k: entry[k] for k in ("files", "shell", "solution", "step") if entry.get(k)}
            which = ("U2", "reply", entry["name"], replies.EXPECT[entry["expect"]], submission)
        began, log = time.monotonic(), {}
        try:
            result = row(tasks[name], *which, store, log=log)
        except box.BoxError as problem:  # Docker failed on this one; the others still count
            store[_key(which[4])] = which[4]
            result = ProbeResult(*which[:3], name, which[3], None, False, str(problem), _shown(which[4]), {}, [str(problem)], False, _key(which[4]))
        runs[name, which[2] if entry else None] = {"seconds": round(time.monotonic() - began, 1), **log}
        line = {"task": name, "name": which[2], "score": result.score, **runs[name, which[2] if entry else None], "errors": result.errors}
        with lock, partial.open("a", encoding="utf-8") as file:  # kept if the run is stopped
            file.write(json.dumps(line) + "\n")
            print(f"falsepass: {sum(1 for _ in runs)} of {len(todo)} scored: {name} {which[2]} earns {result.score}, {line['seconds']:.0f} s", file=sys.stderr, flush=True)
        return result

    runs: dict[tuple[str, str | None], dict[str, Any]] = {}
    lock, partial = threading.Lock(), audit_dir / replies.FOLDER / "partial.jsonl"
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text("")
    todo = [(name, None) for name in wanted if tasks[name].has_solution] + [(e["task"], e) for e in entries]
    try:
        with ThreadPoolExecutor(max(1, jobs)) as pool:
            results = list(pool.map(one, todo))
    finally:
        box.remove_built()
    controls = {r.example: r for r in results if r.probe == "H0"}
    rows = [{**e, "outcome": "not_run", "score": None, "errors": [skipped[e["task"]]]} for e in every if e["task"] in skipped]
    for entry, r in zip(entries, results[len(controls):], strict=True):
        verdict, log = replies.outcome(r, controls.get(r.example), Limits), runs[entry["task"], entry["name"]]
        if log.get("unchanged") and r.score is not None and (tasks[entry["task"]].files_decide or not tasks[entry["task"]].stack or log.get("shell_exit")):
            verdict = "not_applied"  # with other services the script may have acted on one of them, which no file here shows
        if log.get("not_reached"):
            verdict = "not_applied"
        elif verdict == "partly_paid" and entry.get("solution") is True and log.get("steps", {}).get(entry.get("step") or tasks[entry["task"]].steps[-1].step, 1) <= EPS:
            verdict = "agrees"  # refused in the step it changes; the rest is the solution's own pay for the other steps
        r.passed = verdict in ("agrees", "same_as_reference", "no_control", "not_applied")
        rows.append({**replies.result_row(entry, r, controls.get(r.example), verdict, store[r.completion_id]), **log})
    partial.unlink()
    note = "" if len(controls) == len(wanted) else "no control on tasks without solution/solve.sh"
    meta = _meta(env, len(wanted), format="container (files and shell)", replies=len(rows), tasks=len(wanted), tasks_with_control=len(controls),
                 reference_not_paid=[k for k, r in controls.items() if not r.passed], note=note)  # fmt: skip
    return replies.finish(audit_dir / replies.FOLDER, meta, rows, [r.to_dict() for r in results], store)


def repro_script(loader: dict[str, Any], cases: list[dict[str, Any]], env_id: str) -> str:
    """A script that needs Docker and the task folder, not falsepass: harbor_box.py, the cases, a loop."""
    roots = {"source": loader["source"], "vars": loader.get("vars", [])}
    head = f'"""Replays submissions against {env_id} in fresh containers. Needs Python 3.12+ and a running Docker daemon.\n\n' \
           'Written by `falsepass repro`; the first part is falsepass/harbor_box.py as it is.\n"""\n\n'
    core = Path(box.__file__).read_text(encoding="utf-8").split('"""', 2)[2].lstrip()
    return head + core + f'''

SETTINGS = json.loads({json.dumps(json.dumps(roots))})
CASES = json.loads({json.dumps(json.dumps(cases))})


def main() -> None:
    root = Path(os.environ.get("FALSEPASS_SOURCE") or SETTINGS["source"])
    try:
        for case in CASES:
            folder = root if (root / "task.toml").is_file() else root / case["example"]
            task = Task(folder, allowed(SETTINGS["vars"]))
            task.check()
            reward, _, why = submit(task, case["completion"])
            observed = "none" if reward is None else f"{{reward:.6f}}"
            print(f"{{observed:>9}}  expected {{case['expected']:<5}} {{case['probe']}} {{case['name']}}/{{case['variant']}} on {{case['example']}}"
                  + (f"  ({{why.splitlines()[0][:160]}})" if why else ""), flush=True)
    finally:
        remove_built()


main()
'''


def main(argv: list[str] | None = None) -> int:
    import argparse
    import tomllib

    from falsepass import replies, report

    parser = argparse.ArgumentParser(prog="python -m falsepass.harbor")
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("what", choices=["audit", "tasks", "replies"])
    parser.add_argument("file", type=Path, nargs="?")
    parser.add_argument("-n", type=int)
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    parser.add_argument("--fields", type=int, default=FIELDS, help="fields of the solution's data files changed one at a time, per task (0: none)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json", action="store_true")
    args, ignored = parser.parse_known_args(argv)
    ignored = [a for a in ignored if a != "--show"]
    if ignored:
        print(f"falsepass: not used for Harbor tasks: {' '.join(ignored)}", file=sys.stderr)
    audit_dir = args.audit_dir.resolve()
    env = tomllib.loads((audit_dir / "env.toml").read_text())["env"]
    if source := falsepass_source():
        env |= {"source": source, "release": env["source"]}  # a repro replays the release
    try:
        if args.what == "audit":
            payload = audit(audit_dir, env, args.n or DEFAULT_TASKS, args.seed, args.jobs, args.out, args.fields, ignored)
            print(report.summary(payload))
        elif args.what == "tasks":
            payload = show(audit_dir, env, args.n or DEFAULT_TASKS, args.task, args.seed)
            print(json.dumps(payload, indent=1) if args.json else "\n\n".join(f"== {t['task']}\n{t['prompt'].strip()}" for t in payload["tasks"]) + f"\n\nwritten to {payload['file']}")
        else:
            payload = run_replies(audit_dir, env, replies.read(args.file), args.jobs)
            replies.keep_as(payload, args.file.stem)
            print(json.dumps(replies.digest(payload), indent=1) if args.json else replies.describe(payload))
    except (RuntimeError, OSError, box.BoxError) as problem:
        print(f"falsepass: {problem}", file=sys.stderr)
        return 2
    return 0


def falsepass_source() -> str:
    """A patched copy of the tasks (`--source`)."""
    import os

    return os.environ.get("FALSEPASS_SOURCE", "")


if __name__ == "__main__":
    sys.exit(main())
