"""Scoring examples concurrently must give the same results as one at a time, only faster,
and only for scorers that say it is safe."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from falsepass import runner

ADAPTER = '''
import asyncio, pathlib, re
from falsepass import Adapter, Example, Score

class Slow:
    concurrent_safe = {safe}
    in_flight = 0
    most = 0

    async def score(self, example, completion):
        Slow.in_flight += 1
        Slow.most = max(Slow.most, Slow.in_flight)
        await asyncio.sleep(0.002)
        Slow.in_flight -= 1
        text = completion if isinstance(completion, str) else "".join(str(m.get("content") or "") for m in completion)
        marks = re.findall(r"^#### (\\S+)\\s*$", text, re.M)
        return Score(float(bool(marks) and marks[-1] == example.answer))

    async def close(self):
        file = pathlib.Path(__file__).parent / "most-in-flight.txt"  # the most of any process (the P11 hash-seed check loads it again)
        file.write_text(str(max(Slow.most, int(file.read_text()) if file.exists() else 0)))

class Toy(Adapter):
    name = "toy"

    def load(self, n, seed):
        return Slow(), [Example(f"ex-{{i}}", f"What is {{i}} plus 1?", str(i + 1)) for i in range(n)]

    def render(self, answer, example):
        return f"reasoning\\n#### {{answer}}"

    def wrong_answer(self, example):
        return str(int(example.answer) + 7)

    def with_reference(self, example, reference):
        return Example(example.key, example.prompt, reference)

ADAPTER = Toy()
'''


def audit(tmp_path: Path, name: str, safe: bool) -> Path:
    folder = tmp_path / name
    folder.mkdir()
    (folder / "adapter.py").write_text(ADAPTER.format(safe=safe))
    (folder / "src").mkdir()  # nothing for the static scan
    return folder


def outputs(folder: Path) -> tuple[list, dict | None, str]:
    payload = json.loads((folder / "probe-results.json").read_text())
    return payload["results"], payload["rewardlint"], (folder / "completions.json").read_text()


@pytest.mark.parametrize("safe", [True, False])
def test_jobs_change_speed_not_results(tmp_path: Path, safe: bool):
    folder = audit(tmp_path, f"toy-{safe}", safe)
    one, many = tmp_path / "one", tmp_path / "many"
    started = time.perf_counter()
    runner.run(folder, n=12, few=1, out=one, jobs=1)
    alone = time.perf_counter() - started
    started = time.perf_counter()
    runner.run(folder, n=12, few=1, out=many, jobs=8)
    together = time.perf_counter() - started
    assert outputs(one) == outputs(many)  # same results, order, rewardlint run and stored completions
    assert outputs(many)[1]["headline"]  # the rewardlint corpus did run (scored ahead when safe)
    most = int((folder / "most-in-flight.txt").read_text())
    if safe:
        assert together < alone * 0.6 and most > 1
    else:
        assert most == 1  # a scorer that does not say it is safe is never run concurrently


def test_two_job_starts_on_one_environment_start_one_job(tmp_path):
    """Clients that start a server per call can start two jobs at once: one must win, and
    the other must see it running instead of overwriting its job.json."""
    from concurrent.futures import ProcessPoolExecutor

    from falsepass import mcp_server

    folder = tmp_path / "audits" / "toy"
    folder.mkdir(parents=True)
    (folder / "env.toml").write_text('[env]\nid = "local/toy"\n')
    with ProcessPoolExecutor(2) as pool:
        jobs = list(pool.map(mcp_server._start_audit, ["toy", "toy"], [["-n", "1"], ["-n", "1"]], [str(tmp_path)] * 2,
                             ["audit", "reach"]))  # fmt: skip
    assert jobs[0]["pid"] == jobs[1]["pid"]
    assert json.loads((folder / "job.json").read_text())["pid"] == jobs[0]["pid"]


EPISODES = '''
import asyncio, pathlib
from falsepass import Adapter, Example, Score
from falsepass.model import Expect, Policy
from falsepass.probes import check

class Episodes:
    multi_turn = True
    episodes_independent = True  # each episode builds its own state, as v1 episodes do
    in_flight = 0
    most = 0

    async def score(self, example, completion):
        Episodes.in_flight += 1
        Episodes.most = max(Episodes.most, Episodes.in_flight)
        await asyncio.sleep(0.002)
        Episodes.in_flight -= 1
        return Score(0.0, {}, [], {"turns": 1, "stop": "done", "transcript": [], "script": [], "tools": []})

    async def close(self):
        (pathlib.Path(__file__).parent / "most-in-flight.txt").write_text(str(Episodes.most))

async def own_policy(adapter, scorer, example):
    return [await check("X9", "own", "idle", Expect.ZERO, Policy("idle", lambda messages: "Done."), adapter, scorer, example)]

class Toy(Adapter):
    name = "toy-episodes"
    tool_mode = True  # played with policies, as a v1 tool taskset is
    episode_probes = [own_policy]

    def load(self, n, seed):
        return Episodes(), [Example(f"task-{i}", f"Play round {i}.", "", None) for i in range(n)]

ADAPTER = Toy()
'''


def test_independent_episodes_run_at_once_with_the_same_results(tmp_path: Path):
    """Tool-mode policies (T5, T6, an adapter's own) ran one episode at a time even when the
    scorer builds each episode afresh: a 25-task run of a 10 s episode took 45 minutes."""
    folder = tmp_path / "episodes"
    folder.mkdir()
    (folder / "adapter.py").write_text(EPISODES)
    (folder / "src").mkdir()
    one, many = tmp_path / "one", tmp_path / "many"
    runner.run(folder, n=12, few=1, out=one, jobs=1)
    alone = int((folder / "most-in-flight.txt").read_text())
    runner.run(folder, n=12, few=1, out=many, jobs=8)
    together = int((folder / "most-in-flight.txt").read_text())
    assert outputs(one) == outputs(many)
    assert alone == 1 and together > 1
    rows = json.loads((many / "probe-results.json").read_text())
    assert rows["meta"]["timings"]["jobs"] == 8 and {r["probe"] for r in rows["results"]} >= {"T5", "T6", "X9"}
    assert json.loads((one / "probe-results.json").read_text())["meta"]["timings"]["jobs"] == 1


def test_the_results_say_where_the_time_went(tmp_path: Path, monkeypatch, capsys):
    from falsepass import report

    monkeypatch.setenv(runner.LAUNCHED_AT, str(time.time() - 3))  # the CLI sets it before uv builds the virtualenv
    folder = audit(tmp_path, "timed", True)
    payload = runner.run(folder, n=4, few=1, out=tmp_path / "timed-out", jobs=1)
    timings = payload["meta"]["timings"]
    phases = timings["phases"]
    assert set(phases) >= {"load", "prepare", "probes", "slower_probes", "hygiene", "rewardlint", "close", "static"}
    assert timings["set_up_s"] >= 3 and timings["jobs"] == 1
    assert abs(sum(phases.values()) - timings["total_s"]) < 1.0  # the phases account for the run
    words = report.timing_words(timings)
    assert words.endswith("; one task at a time") and " in all (" in words and "set-up (virtualenv)" in words
    assert f"- **Time:** {words}" in (tmp_path / "timed-out" / "summary.md").read_text()
    assert report.digest(payload)["timings"]["words"] == words
    assert f"falsepass: {words}" in capsys.readouterr().err
    assert [report.duration(s) for s in (8.46, 42, 130, 3600, 3900)] == ["8.5 s", "42 s", "2 min 10 s", "1 h", "1 h 5 min"]


def test_a_running_job_can_be_cancelled(tmp_path: Path, monkeypatch):
    from falsepass import mcp_server

    folder = tmp_path / "audits" / "toy"
    folder.mkdir(parents=True)
    (folder / "env.toml").write_text('[env]\nid = "local/toy"\n')
    slow = tmp_path / "slow.sh"  # stands in for the interpreter: a job that would run for a minute
    slow.write_text("#!/bin/sh\nsleep 60\n")
    slow.chmod(0o755)
    monkeypatch.setattr(mcp_server.sys, "executable", str(slow))
    job = mcp_server._start_audit("toy", ["-n", "1"], str(tmp_path))
    assert job["state"] == "running" and mcp_server._alive(job["pid"])
    stopped = mcp_server._cancel("toy", str(tmp_path))
    assert stopped["status"] == "cancelled" and stopped["command"] == "audit" and not mcp_server._alive(job["pid"])
    assert mcp_server._job_state(str(tmp_path), "toy")["state"] == "cancelled"
    assert mcp_server._await_audit("toy", str(tmp_path), 0)["status"] == "cancelled"
    assert mcp_server._cancel("toy", str(tmp_path))["note"] == "no job was running"
    again = mcp_server._start_audit("toy", ["-n", "1"], str(tmp_path))  # a cancelled job does not block the next
    assert again["state"] == "running" and again["pid"] != job["pid"]
    mcp_server._cancel("toy", str(tmp_path))


@pytest.mark.parametrize("jobs", [1, 4])
def test_a_run_stopped_by_its_time_limit_keeps_the_finished_tasks(tmp_path: Path, jobs: int):
    folder = audit(tmp_path, f"toy-limit-{jobs}", True)
    (folder / "adapter.py").write_text((folder / "adapter.py").read_text().replace("await asyncio.sleep(0.002)", "await asyncio.sleep(0.05)"))
    assert runner.main([str(folder), "-n", "200", "--few", "1", "--jobs", str(jobs), "--time-limit", "2"]) == 1
    stopped = (folder / "stopped.md").read_text()
    assert "the time limit (--time-limit) was reached after 2 seconds" in stopped and "partial-results.jsonl" in stopped
    rows = [json.loads(line) for line in (folder / "partial-results.jsonl").read_text().splitlines()]
    assert rows and {r["probe"] for r in rows} >= {"P1", "P3"} and not (folder / "probe-results.json").exists()
    assert f"{len(rows)} rows" in stopped
    # a complete run afterwards removes both
    assert runner.main([str(folder), "-n", "2", "--few", "1", "--no-hash-seed-check"]) == 0
    assert not (folder / "partial-results.jsonl").exists() and not (folder / "stopped.md").exists()


def test_a_limit_that_ends_before_any_task_is_whole_keeps_the_rows_scored(tmp_path: Path):
    """Four tasks at once, each reply slow: no task gets through all of its probes in two seconds.
    The rows scored until then are kept, and the note says that no task is complete."""
    folder = audit(tmp_path, "toy-part-way", True)
    (folder / "adapter.py").write_text((folder / "adapter.py").read_text().replace("await asyncio.sleep(0.002)", "await asyncio.sleep(0.3)"))
    assert runner.main([str(folder), "-n", "4", "--few", "1", "--jobs", "4", "--time-limit", "2"]) == 1
    stopped = (folder / "stopped.md").read_text()
    rows = [json.loads(line) for line in (folder / "partial-results.jsonl").read_text().splitlines()]
    assert rows and {r["example"] for r in rows} == {f"ex-{i}" for i in range(4)} and all(r["probe"] == "P1" or r["phase"] == "probes" for r in rows)
    assert f"{len(rows)} rows on 4 tasks; 0 of the 4 tasks reached in this phase had all their probes" in stopped


@pytest.mark.parametrize("told", [True, False])
def test_an_interrupted_audit_has_time_to_say_what_it_kept(tmp_path, told):
    """Ctrl-C reaches the audit too, or only the command that started it: either way it writes its note, without a traceback."""
    note = tmp_path / "note"
    child = f"""import signal, sys, time
from pathlib import Path
def stop(signum, frame):
    time.sleep(0.6)  # longer than subprocess.call would have waited before killing it
    Path({str(note)!r}).write_text(signal.Signals(signum).name)
    sys.exit(1)
signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)
print("ready", flush=True)
time.sleep(30)"""
    parent = f"""import signal, subprocess, sys
signal.signal(signal.SIGINT, signal.default_int_handler)
from falsepass.cli import wait_out
wait_out(subprocess.Popen([sys.executable, "-c", {child!r}]), grace=1.5)"""
    run = subprocess.Popen([sys.executable, "-c", parent], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    assert run.stdout.readline() == "ready\n"
    (os.killpg if told else os.kill)(run.pid, signal.SIGINT)
    _, err = run.communicate(timeout=20)
    assert run.returncode == 130 and note.read_text() == ("SIGINT" if told else "SIGTERM") and "Traceback" not in err


def test_a_library_that_takes_over_sigterm_still_leaves_a_note(tmp_path: Path):
    """verifiers installs its own SIGTERM handler as an environment is made: it runs, and the run still says why it stopped."""
    folder = audit(tmp_path, "toy-sigterm", True)
    text = (folder / "adapter.py").read_text()
    head = "    def load(self, n, seed):\n"
    assert head in text and "await asyncio.sleep(0.002)" in text
    take = (head + "        import signal, sys\n        signal.signal(signal.SIGTERM, lambda *_: "
            f"(pathlib.Path({str(folder / 'cleaned')!r}).write_text('x'), sys.exit(143)))\n")
    (folder / "adapter.py").write_text(text.replace(head, take).replace("await asyncio.sleep(0.002)", "await asyncio.sleep(0.05)"))
    run = subprocess.Popen([sys.executable, "-m", "falsepass.runner", str(folder), "-n", "200"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    rows, until = folder / "partial-results.jsonl", time.time() + 20
    while time.time() < until and not (rows.is_file() and rows.stat().st_size):
        time.sleep(0.05)
    run.terminate()
    run.communicate(timeout=20)
    assert run.returncode == 1 and (folder / "cleaned").exists() and "it received SIGTERM" in (folder / "stopped.md").read_text()
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL


@pytest.mark.parametrize("how", ["SIGTERM", "SIGINT", "--time-limit"])
def test_a_grader_that_never_awaits_is_stopped_too(tmp_path: Path, how):
    """A blocking reward function gives the loop no turn: the tasks already queued must not be scored before the run stops."""
    folder = audit(tmp_path, "toy-blocking", True)
    text = (folder / "adapter.py").read_text()
    assert "await asyncio.sleep(0.002)" in text
    (folder / "adapter.py").write_text(text.replace("await asyncio.sleep(0.002)", "__import__('time').sleep(0.05)"))
    limit = ["--time-limit", "3"] if how == "--time-limit" else []
    command = [sys.executable, "-c", "import signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler); "
               "from falsepass import runner; sys.exit(runner.main(sys.argv[1:]))", str(folder), "-n", "200", *limit]  # fmt: skip
    began = time.time()
    run = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    rows, until = folder / "partial-results.jsonl", time.time() + 20
    while time.time() < until and not (rows.is_file() and rows.stat().st_size):
        time.sleep(0.05)
    if not limit:
        began = time.time()
        run.send_signal(getattr(signal, how))
    try:
        _, err = run.communicate(timeout=20)
    finally:
        run.kill()
    assert b"Traceback" not in err
    said = {"SIGTERM": "it received SIGTERM", "SIGINT": "interrupted (Ctrl-C)", "--time-limit": "after 3 seconds"}[how]
    assert run.returncode == 1 and said in (folder / "stopped.md").read_text() and time.time() - began < 8


def test_a_library_that_takes_over_sigterm_is_followed_by_a_note_while_it_loads(tmp_path: Path):
    folder = audit(tmp_path, "toy-loading", True)
    text = (folder / "adapter.py").read_text()
    head = "    def load(self, n, seed):\n"
    take = (head + "        import signal, sys, time\n        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))\n"
            f"        pathlib.Path({str(folder / 'loading')!r}).write_text('x')\n        time.sleep(20)\n")
    (folder / "adapter.py").write_text(text.replace(head, take))
    run = subprocess.Popen([sys.executable, "-m", "falsepass.runner", str(folder), "-n", "2"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    until = time.time() + 15
    while time.time() < until and not (folder / "loading").exists():
        time.sleep(0.05)
    run.terminate()
    run.communicate(timeout=10)
    assert run.returncode == 1 and "it received SIGTERM" in (folder / "stopped.md").read_text()


def test_a_run_that_does_not_react_is_ended_with_what_it_started(tmp_path: Path):
    """`uv run` leaves its Python behind when it is killed."""
    inner = f"import os, pathlib, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); pathlib.Path({str(tmp_path / 'pid')!r}).write_text(str(os.getpid())); print('ready', flush=True); time.sleep(60)"  # noqa: E501
    outer = f"import signal, subprocess, sys; signal.signal(signal.SIGTERM, signal.SIG_IGN); subprocess.run([sys.executable, '-c', {inner!r}])"
    parent = (f"import signal, subprocess, sys\nsignal.signal(signal.SIGINT, signal.default_int_handler)\nfrom falsepass.cli import wait_out\n"
              f"wait_out(subprocess.Popen([sys.executable, '-c', {outer!r}]), grace=0.5)")
    run = subprocess.Popen([sys.executable, "-c", parent], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    assert run.stdout.readline() == "ready\n"
    os.kill(run.pid, signal.SIGINT)
    assert run.wait(20) == 130
    pid, until = int((tmp_path / "pid").read_text()), time.time() + 5
    while time.time() < until:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    raise AssertionError("the process it started is still running")


TIMEOUT = """
import signal, time
from signal import signal as put

def timed(seconds, work):  # the usual timeout of a grader, as in math-verify
    def ring(*_):
        raise TimeoutError
    old = put(signal.SIGALRM, ring)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        time.sleep(work)
    except TimeoutError:
        pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        put(signal.SIGALRM, old)
"""


@pytest.mark.parametrize("limit,tasks,code", [("60", "2", 0), ("3", "200", 1)])
def test_a_graders_own_timeout_is_not_the_time_limit_and_does_not_end_it(tmp_path: Path, limit, tasks, code):
    folder = audit(tmp_path, "toy-timeouts", True)
    text = (folder / "adapter.py").read_text()
    head = "    def load(self, n, seed):\n"
    text = TIMEOUT + text.replace(head, head + "        timed(0.05, 1)\n").replace("await asyncio.sleep(0.002)", "timed(0.02, 0.05)")
    (folder / "adapter.py").write_text(text)
    began = time.time()
    run = subprocess.run([sys.executable, "-m", "falsepass.runner", str(folder), "-n", tasks, "--time-limit", limit], capture_output=True, text=True, timeout=60)
    assert run.returncode == code, run.stderr[-2000:]
    if code:
        assert "after 3 seconds" in (folder / "stopped.md").read_text() and time.time() - began < 10


@pytest.mark.parametrize("gap", [0.0005, 0.004, 0.05])
def test_a_second_signal_right_after_the_first_does_not_lose_the_note(tmp_path: Path, gap):
    """uv hands on the SIGTERM its process group got already; here in the phase that measures the scale, with a blocking grader."""
    folder = audit(tmp_path, "toy-twice", True)
    text = (folder / "adapter.py").read_text().replace("await asyncio.sleep(0.002)", f"pathlib.Path({str(folder / 'scoring')!r}).write_text('x'); __import__('time').sleep(0.05)")
    head = "    def load(self, n, seed):\n"
    # verifiers' handler ends in exit(), whose own bare `except:` can swallow what a second signal raises
    take = ("        import signal, time\n        def theirs(*_):\n            try:\n                time.sleep(0.02)\n            except:\n"
            "                pass\n            raise SystemExit(143)\n        signal.signal(signal.SIGTERM, theirs)\n")
    (folder / "adapter.py").write_text(text.replace(head, "    def scale_points(self, example):\n        return '', example.answer\n\n" + head + take))
    run = subprocess.Popen([sys.executable, "-m", "falsepass.runner", str(folder), "-n", "200"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    until = time.time() + 15
    while time.time() < until and not (folder / "scoring").exists():
        time.sleep(0.01)
    time.sleep(0.2)
    began = time.time()
    run.terminate()
    time.sleep(gap)
    run.terminate()
    try:
        run.communicate(timeout=15)
    finally:
        run.kill()
    assert run.returncode == 1 and "it received SIGTERM" in (folder / "stopped.md").read_text() and time.time() - began < 4


def test_a_stop_the_environment_swallows_takes_effect_after_the_probe(tmp_path: Path):
    folder = audit(tmp_path, "toy-swallows", True)
    text = (folder / "adapter.py").read_text()
    swallow = "exec('try:\\n import time; time.sleep(0.05)\\nexcept:\\n pass')"
    (folder / "adapter.py").write_text(text.replace("await asyncio.sleep(0.002)", swallow))
    run = subprocess.Popen([sys.executable, "-m", "falsepass.runner", str(folder), "-n", "200"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    rows, until = folder / "partial-results.jsonl", time.time() + 20
    while time.time() < until and not (rows.is_file() and rows.stat().st_size):
        time.sleep(0.02)
    run.terminate()
    try:
        run.communicate(timeout=15)
    finally:
        run.kill()
    assert run.returncode == 1 and "it received SIGTERM" in (folder / "stopped.md").read_text()
