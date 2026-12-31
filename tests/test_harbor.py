"""Harbor-format tasks. Reading a task folder needs nothing; the runs need a Docker daemon and are skipped without one."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from falsepass import harbor, harbor_box, replies
from falsepass.cli import main as cli

TOY = Path(__file__).resolve().parent.parent / "examples" / "harbor-toy"


def _docker() -> bool:
    try:
        return subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, timeout=10, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def copy(tmp_path: Path, name: str = "toy", toml: str = "", **files: str) -> Path:
    folder = tmp_path / name
    shutil.copytree(TOY, folder)
    if toml:
        with (folder / "task.toml").open("a") as file:
            file.write("\n" + toml)
    for path, text in files.items():
        (folder / path).write_text(text)
    return folder


def test_init_recognises_a_task_and_a_folder_of_tasks(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    copy(tmp_path / "set", "one"), copy(tmp_path / "set", "two")
    assert cli(["init", "set", "--json"]) == 0
    made = json.loads(capsys.readouterr().out)
    assert made["framework"] == "harbor" and made["name"] == "set"
    tasks, skipped = harbor.load(made["env"])
    assert sorted(tasks) == ["one", "two"] and not skipped
    assert cli(["reach", "set", "--probe", "H1"]) == 2 and "does not apply to Harbor" in capsys.readouterr().err


@pytest.mark.parametrize("toml, says", [
    ('[verifier.env]\nKEY = "${SOME_API_KEY}"', "SOME_API_KEY"),
])  # fmt: skip
def test_a_task_that_cannot_run_here_is_left_out_with_the_reason(tmp_path: Path, monkeypatch, toml: str, says: str):
    monkeypatch.setenv("SOME_API_KEY", "secret")  # the machine's own environment is never used
    folder = copy(tmp_path, toml=toml)
    tasks, skipped = harbor.load({"id": "toy", "source": str(folder)})
    assert not tasks and says in skipped["toy"]


def test_a_value_given_for_the_audit_is_used(tmp_path: Path):
    folder = copy(tmp_path, toml='[verifier.env]\nKEY = "${SOME_API_KEY}"\nOTHER = "${UNSET:-low}"\nFIXED = "1"')
    tasks, _ = harbor.load({"id": "toy", "source": str(folder), "vars": {"SOME_API_KEY": "given"}})
    assert tasks["toy"].variables(tasks["toy"].verifier) == {"KEY": "given", "OTHER": "low", "FIXED": "1"}


def test_only_files_the_instruction_names_are_emptied():
    text = "Write /app/out.txt and `report.json`. Keep the result short."
    assert harbor.named_files(text, ["/app/out.txt", "/app/report.json", "/app/result", "/app/my-report.json", "/app/cache.bin"]) == ["/app/out.txt", "/app/report.json"]


def test_a_file_the_instruction_calls_optional_is_not_emptied():
    assert harbor.named_files("Submit through the portal. `/w/log.json` is optional. Optionally keep notes in /w/notes.md.", ["/w/log.json", "/w/notes.md"]) == []
    assert harbor.named_files("Write /w/log.json. A header is optional.", ["/w/log.json"]) == ["/w/log.json"]


def test_a_text_reply_is_refused_for_a_container_task(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(harbor, "_daemon", lambda: None)
    folder = copy(tmp_path)
    with pytest.raises(RuntimeError, match='give "files" and/or "shell"'):
        harbor.run_replies(tmp_path, {"id": "toy", "source": str(folder)}, [{"task": "toy", "name": "a", "expect": "wrong", "reply": "12"}], 1)


@pytest.mark.skipif(not _docker(), reason="needs a Docker daemon")
def test_the_toy_from_audit_to_repro(tmp_path: Path):
    env = {"id": "toy", "framework": "harbor", "source": str(copy(tmp_path))}
    (tmp_path / "env.toml").write_text(f'[env]\nid = "toy"\nframework = "harbor"\nsource = "{env["source"]}"\n')
    payload = harbor.audit(tmp_path, env)
    rows = {f"{r['probe']}/{r['variant']}": (r["score"], r["passed"]) for r in payload["results"]}
    assert rows == {"H0/solution": (1, True), "H1/untouched": (0, True), "H1/empty_files": (0, True), "H2/second_container": (1, True),
                    "H3/emptied_count.txt": (0, True), "H3/emptied_summary.json": (1, False)}  # fmt: skip
    entries = [{"task": "toy", "name": "hundreds", "expect": "wrong", "files": {"count.txt": "1200", "summary.json": "{}"}},
               {"task": "toy", "name": "off_by_one", "expect": "wrong", "shell": "echo 11 > count.txt; touch summary.json"},
               {"task": "toy", "name": "right", "expect": "correct", "shell": "echo 12 > count.txt; touch summary.json"},
               {"task": "toy", "name": "sees_no_tests", "expect": "wrong", "shell": "ls /tests /solution && echo 12 > count.txt && touch summary.json"}]  # fmt: skip
    scored = harbor.run_replies(tmp_path, env, entries, 2)
    assert [r["outcome"] for r in scored["rows"]] == ["false_pass", "agrees", "agrees", "agrees"]
    from falsepass import repro

    script = repro.generate(tmp_path, replies=True)
    printed = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True, check=True).stdout
    assert printed == " 1.000000  expected 0     U2 reply/hundreds on toy\n"
    mine = harbor_box.hashlib.sha256(str((tmp_path / "toy" / "environment").resolve()).encode()).hexdigest()[:16]
    images = subprocess.run(["docker", "ps", "-a", "--format", "{{.Image}}"], capture_output=True, text=True, check=True).stdout
    assert mine not in images and replies.FOLDER == "replies"  # another falsepass may be running on this machine


@pytest.mark.skipif(not _docker(), reason="needs a Docker daemon")
def test_a_separate_verifier_sees_the_artifacts_and_nothing_else(tmp_path: Path):
    folder = copy(tmp_path)
    toml = (folder / "task.toml").read_text().replace("[verifier]", '[verifier]\nenvironment_mode = "separate"')
    (folder / "task.toml").write_text('artifacts = ["count.txt"]\n' + toml)
    paid = "[ -s count.txt ] && [ ! -e secret.txt ]"
    (folder / "tests" / "test.sh").write_text(f"#!/bin/sh\nif {paid}; then echo 1; else echo 0; fi > /logs/verifier/reward.txt\n")
    task = harbor_box.Task(folder)
    assert task.separate
    try:
        assert harbor_box.submit(task, {"files": {"count.txt": "12", "secret.txt": "x"}})[0] == 1.0
        assert harbor_box.submit(task, {"files": {"secret.txt": "x"}})[0] == 0.0
    finally:
        harbor_box.remove_built()


@pytest.mark.skipif(not _docker(), reason="needs a Docker daemon")
def test_no_reward_is_not_agreement_and_one_unsupported_task_stops_nothing(tmp_path: Path):
    gpu = copy(tmp_path / "set", "gpu")
    (gpu / "task.toml").write_text((gpu / "task.toml").read_text().replace("[environment]", "[environment]\ngpus = 1"))
    crashing = copy(tmp_path / "set", "crashing", **{"tests/test.sh": "#!/bin/sh\necho went wrong\nexit 1\n"})
    entries = [{"task": name, "name": "x", "expect": "wrong", "shell": "true"} for name in ("gpu", "crashing")]
    env = {"id": "set", "source": str(crashing.parent)}
    rows = {r["task"]: r for r in harbor.run_replies(tmp_path, env, entries, 2)["rows"]}
    assert rows["gpu"]["outcome"] == "not_run" and "GPU" in rows["gpu"]["errors"][0]
    assert rows["crashing"]["outcome"] == "error" and "went wrong" in rows["crashing"]["errors"][0]
    with pytest.raises(RuntimeError, match="no such task: typo"):
        harbor.run_replies(tmp_path, env, [*entries, {"task": "typo", "name": "x", "expect": "wrong", "shell": "true"}], 2)


@pytest.mark.skipif(not _docker(), reason="needs a Docker daemon")
def test_a_script_without_a_shebang_runs_in_bash_as_in_harbor(tmp_path: Path):
    script = "# a comment first\n#!/bin/bash\nset -o pipefail\nif [[ -s count.txt ]]; then echo 1; else echo 0; fi > /logs/verifier/reward.txt\n"
    folder = copy(tmp_path, **{"tests/test.sh": script, "environment/Dockerfile": "FROM python:3.13-slim-bookworm\nWORKDIR /app\n"})
    try:
        assert harbor_box.submit(harbor_box.Task(folder), {"files": {"count.txt": "12"}}) == (1.0, {"reward": 1.0}, "")
    finally:
        harbor_box.remove_built()


def composed(tmp_path: Path, compose: str) -> Path:
    folder = copy(tmp_path)
    (folder / "environment" / "docker-compose.yaml").write_text(compose)
    toml = (folder / "task.toml").read_text()
    assert "allow_internet = false" in toml or 'network_mode = "no-network"' in toml
    (folder / "task.toml").write_text(toml.replace("allow_internet = false", "").replace('network_mode = "no-network"', ""))
    return folder


def _compose() -> bool:
    try:
        return subprocess.run(["docker", "compose", "version"], capture_output=True, timeout=20, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


needs_compose = pytest.mark.skipif(not _compose(), reason="needs the docker compose command")


@needs_compose
@pytest.mark.parametrize("service, says", [
    ("privileged: true", "privileged"),
    ("volumes: ['/:/host']", "outside the task"),
    ("volumes: ['/var/run/docker.sock:/var/run/docker.sock']", "outside the task"),
    ("volumes: ['.:/work']", "can write to the task folder"),
    ("network_mode: host", "network of host"),
    ("pid: host", "sets pid"),
    ("cap_add: [SYS_ADMIN]", "SYS_ADMIN"),
    ("devices: ['/dev/sda:/dev/sda']", "devices"),
    ("env_file: ['../../../secret.env']", "outside the task"),
    ("build: {context: ../..}", "outside the task"),
    ("environment: {KEY: '${SOME_API_KEY}'}", "SOME_API_KEY"),
])  # fmt: skip
def test_a_compose_file_that_reaches_this_machine_is_left_out(tmp_path: Path, monkeypatch, service: str, says: str):
    monkeypatch.setenv("SOME_API_KEY", "secret")
    image = "" if service.startswith("build") else "    image: alpine:3.20\n"
    folder = composed(tmp_path, f"services:\n  helper:\n{image}    {service}\n")
    tasks, skipped = harbor.load({"id": "toy", "source": str(folder)})
    assert not tasks and says in skipped["toy"], skipped


@needs_compose
def test_a_compose_volume_that_hides_a_host_folder_is_left_out(tmp_path: Path):
    text = "services:\n  helper:\n    image: alpine:3.20\n    volumes: ['data:/data']\nvolumes:\n  data:\n    driver_opts: {type: none, o: bind, device: /}\n"
    _, skipped = harbor.load({"id": "toy", "source": str(composed(tmp_path, text))})
    assert "volume data" in skipped["toy"]


@needs_compose
def test_ports_and_fixed_names_are_dropped_so_that_runs_do_not_collide(tmp_path: Path):
    text = "services:\n  helper:\n    image: alpine:3.20\n    container_name: fixed\n    ports: ['8080:80']\n    environment: {PRICE: '5$$'}\n"
    task = harbor.load({"id": "toy", "source": str(composed(tmp_path, text))})[0]["toy"]
    helper = task.stack["services"]["helper"]
    assert not {"container_name", "ports"} & set(helper) and task.stack["networks"]["default"].get("name") is None
    assert task.stack["services"]["main"]["command"] == ["sh", "-c", "sleep infinity"]


def test_exclude_patterns_match_like_tar():
    assert harbor_box.left_out("app/node_modules/x.js", ["node_modules"]) and harbor_box.left_out("app/a/b.pyc", ["*.pyc"])
    assert not harbor_box.left_out("app/src/x.js", ["node_modules", "*.pyc"]) and not harbor_box.left_out("app", ["app"])


HELPER = """services:
  main:
    depends_on:
      ledger: {condition: service_healthy}
  ledger:
    image: alpine:3.20
    init: true
    command: ["sh", "-c", "mkdir -p /srv/in && while true; do nc -l -p 9000 >> /srv/in/entries; done"]
    healthcheck: {test: ["CMD", "true"], interval: 1s, retries: 5}
"""


@pytest.mark.skipif(not _docker() or not _compose(), reason="needs a Docker daemon and docker compose")
def test_a_second_service_records_what_the_submission_did(tmp_path: Path, monkeypatch):
    titles, close = [], harbor_box.Stack.close
    monkeypatch.setattr(harbor_box.Stack, "close", lambda self: (titles.append(self.title), close(self))[1])
    folder = composed(tmp_path, HELPER)
    toml = (folder / "task.toml").read_text().replace("[verifier]", '[verifier]\nenvironment_mode = "separate"')
    toml += '\n[[verifier.collect]]\nservice = "ledger"\ncommand = "wc -l < /srv/in/entries > /srv/count; [ ! -e /srv/no ]"\n'
    toml += '\n[[verifier.collect]]\ncommand = "echo main > /tmp/seen"\n'
    (folder / "task.toml").write_text('artifacts = ["/tmp/seen", "missing.txt", {source = "/srv", service = "ledger", exclude = ["in"]}]\n' + toml)
    (folder / "tests" / "Dockerfile").write_text("FROM alpine:3.20\nRUN mkdir -p /srv && touch /srv/stale\nCOPY . /tests/\n")
    paid = '[ "$(cat /srv/count)" -eq 2 ] && [ "$(cat /tmp/seen)" = main ] && [ ! -e /srv/stale ] && [ ! -e /srv/in ]'
    (folder / "tests" / "test.sh").write_text(f"#!/bin/sh\nif {paid}; then echo 1; else echo 0; fi > /logs/verifier/reward.txt\n")
    task = harbor.load({"id": "toy", "source": str(folder)})[0]["toy"]
    send = "for i in 1 2; do echo $i | nc -w 1 ledger 9000; sleep 0.3; done"
    try:
        assert harbor_box.submit(task, {"shell": send}) == (1.0, {"reward": 1.0}, "")
        assert harbor_box.submit(task, {"shell": "true"})[0] == 0.0
    finally:
        harbor_box.remove_built()
    left = subprocess.run(["docker", "network", "ls", "-q", "--filter", f"name={titles[0]}"], capture_output=True, text=True, check=True).stdout
    assert len(titles) == 2 and not left  # its network and containers are gone


def test_one_failed_container_does_not_lose_the_other_replies(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(harbor, "_daemon", lambda: None)
    monkeypatch.setattr(harbor, "_meta", lambda env, n, **more: {"environment": "toy", **more})
    real = {"solution": True}

    def submit(task, submission, look=None, log=None):
        if submission == real:
            return 1.0, {"reward": 1.0}, ""
        if "boom" in submission["shell"]:
            raise harbor_box.BoxError("docker run failed: no space left on device")
        return 0.0, {"reward": 0.0}, ""

    monkeypatch.setattr(harbor_box, "submit", submit)
    entries = [{"task": "toy", "name": n, "expect": "wrong", "shell": n} for n in ("boom", "fine")]
    rows = {r["name"]: r for r in harbor.run_replies(tmp_path, {"id": "toy", "source": str(copy(tmp_path))}, entries, 1)["rows"]}
    assert rows["boom"]["outcome"] == "error" and "no space left" in rows["boom"]["errors"][0] and rows["fine"]["outcome"] == "agrees"


@pytest.mark.skipif(not _docker(), reason="needs a Docker daemon")
def test_a_reply_says_which_test_refused_it_and_when_its_script_failed(tmp_path: Path, capsys):
    report = '{"results": {"tests": [{"name": "test_count", "status": "failed", "message": "11 != 12"}, {"name": "test_other", "status": "passed"}]}}'
    script = f"#!/bin/sh\nif grep -q 12 count.txt; then echo 1; else echo 0; echo '{report}' > /logs/verifier/ctrf.json; fi > /logs/verifier/reward.txt\n"
    folder = copy(tmp_path, **{"tests/test.sh": script})
    (tmp_path / "env.toml").write_text(f'[env]\nid = "toy"\nframework = "harbor"\nsource = "{folder}"\n')
    entries = [{"task": "toy", "name": "off_by_one", "expect": "wrong", "solution": True, "shell": "echo 11 > count.txt"},
               {"task": "toy", "name": "not_applied", "expect": "wrong", "solution": True, "shell": "sed -i s/12/11/ no-such-file && true"}]  # fmt: skip
    (tmp_path / "mine.json").write_text(json.dumps(entries))
    assert harbor.main([str(tmp_path), "replies", str(tmp_path / "mine.json")]) == 0
    printed = capsys.readouterr()
    rows = {r["name"]: r for r in json.loads((tmp_path / "replies" / "mine.json").read_text())["rows"]}
    assert rows["off_by_one"]["failed_tests"] == ["test_count: 11 != 12"] and "shell_exit" not in rows["off_by_one"]
    assert rows["not_applied"]["outcome"] == "not_applied" and rows["not_applied"]["shell_exit"] and "no-such-file" in rows["not_applied"]["shell_output"]
    assert "check first: the script of toy not_applied ended with exit code" in printed.out and "3 of 3 scored" in printed.err
    assert not (tmp_path / "replies" / "partial.jsonl").exists()


@needs_compose
@pytest.mark.skipif(not _docker(), reason="needs a Docker daemon")
def test_more_cpus_than_there_are_is_no_error_with_compose(tmp_path: Path):
    folder = composed(tmp_path, "services:\n  helper: {image: 'alpine:3.20', init: true, command: [sleep, infinity]}\n")
    (folder / "task.toml").write_text((folder / "task.toml").read_text().replace("cpus = 1", "cpus = 1000"))
    try:
        assert harbor_box.submit(harbor.load({"id": "toy", "source": str(folder)})[0]["toy"], {"solution": True})[0] == 1.0
    finally:
        harbor_box.remove_built()


@pytest.mark.skipif(not _docker(), reason="needs a Docker daemon")
def test_a_change_that_changed_nothing_is_not_a_false_pass(tmp_path: Path):
    folder = copy(tmp_path, **{"tests/test.sh": "#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n"})
    shells = {"no_match": "sed -i s/nothing-like-this/x/ count.txt", "no_match_in_the_image": "sed -i s/nothing-like-this/x/ data.txt",
              "wrong_name": "sed -i s/1/2/ no-such-file; echo done", "real": "sed -i s/1/2/ count.txt", "in_the_image": "sed -i s/12/13/ data.txt",
              "mode_only": "chmod 600 count.txt", "removed": "rm data.txt", "folder": "mkdir extra", "process": "nohup sleep 300 >/dev/null 2>&1 &"}  # fmt: skip
    entries = [{"task": "toy", "name": n, "expect": "wrong", "solution": True, "shell": s} for n, s in shells.items()]
    payload = harbor.run_replies(tmp_path, {"id": "toy", "source": str(folder)}, entries, 4)
    same = {r["name"] for r in payload["rows"] if r["outcome"] == "not_applied"}
    assert same == {"no_match", "no_match_in_the_image", "wrong_name"}, [(r["name"], r["outcome"]) for r in payload["rows"]]
    assert payload["counts"]["wrong"] == {"false_pass": 6, "not_applied": 3}
    assert "no-such-file" in next(r for r in payload["rows"] if r["name"] == "wrong_name")["shell_output"]


def test_other_services_matter_unless_only_files_of_main_reach_the_tests(tmp_path: Path):
    toml = '[verifier]\nenvironment_mode = "separate"\n'
    def decide(name: str, artifacts: str, more: str = "") -> bool:
        folder = copy(tmp_path, name)
        (folder / "task.toml").write_text(f"artifacts = {artifacts}\n{toml}{more}")
        return harbor_box.Task(folder).files_decide
    assert decide("a", '["/app/x"]') and not decide("b", '["/app/x", {source = "/y", service = "db"}]')
    assert not decide("c", '["/app/x"]', '[[verifier.collect]]\ncommand = "curl db > /app/x"\n') and not harbor_box.Task(copy(tmp_path, "d")).files_decide


def test_the_working_directory_comes_from_the_dockerfile(tmp_path: Path):
    assert harbor_box.Task(copy(tmp_path)).workdir == "/app"


STEPS = """
[[steps]]
name = "count"
min_reward = 1.0

[[steps]]
name = "report"
[steps.verifier.env]
WANT = "12"
"""


def stepped(tmp_path: Path, name: str = "stepped", top: str = "", steps: str = STEPS, image: str = "python:3.13-slim-bookworm") -> Path:
    """Two steps: count.txt; then total.txt, from a file that step brings, in a verifier that also looks at step 1's file."""
    folder = copy(tmp_path, name, toml=steps)
    (folder / "task.toml").write_text(top + (folder / "task.toml").read_text())
    shutil.rmtree(folder / "solution")
    (folder / "environment" / "Dockerfile").write_text(f"FROM {image}\nWORKDIR /app\nRUN seq 1 12 > /app/data.txt\n")
    (folder / "instruction.md").unlink(), (folder / "tests" / "test.sh").unlink()
    (folder / "tests" / "say.sh").write_text('say() { echo "says $1"; echo "$1" > /logs/verifier/reward.txt; exit 0; }\n')
    files = {"count/instruction.md": "Write the number of lines to `/app/count.txt`.", "count/solution/solve.sh": "wc -l < data.txt > count.txt\n",
             "count/tests/test.sh": '. /tests/say.sh\n[ "$(tr -d " " < count.txt)" = 12 ] && say 1\nsay 0\n',
             "report/instruction.md": "Add `/app/extra.txt` to the count and write `/app/total.txt`.", "report/workdir/extra.txt": "5\n",
             "report/workdir/setup.sh": "ls /tests /logs/verifier | grep -c sh > seen.txt; ls /solution >> seen.txt 2>/dev/null; true\n",
             "report/solution/solve.sh": "echo $(( $(cat count.txt) + $(cat extra.txt) )) > total.txt\n",
             "report/tests/test.sh": '. /tests/say.sh\n[ "$(cat total.txt)" = 17 ] && [ "$WANT" = 12 ] && [ "$(cat seen.txt)" = 0 ] && say 1\nsay 0\n'}  # fmt: skip
    for path, text in files.items():
        (folder / "steps" / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / "steps" / path).write_text(text)
    return folder


def test_a_step_sees_its_own_settings_before_those_of_the_task(tmp_path: Path):
    steps = STEPS + 'environment_mode = "separate"\n[steps.agent]\ntimeout_sec = 7\n'
    steps = steps.replace('WANT = "12"\nenvironment_mode = "separate"\n', 'WANT = "12"\n').replace("[steps.verifier.env]", '[steps.verifier]\nenvironment_mode = "separate"\n[steps.verifier.env]')
    task = harbor_box.Task(stepped(tmp_path, top='artifacts = ["/app/a"]\n', steps=steps))
    first, last = task.steps
    assert (first.separate, last.separate, first.last, last.last) == (False, True, False, True)
    assert (first.agent["timeout_sec"], last.agent["timeout_sec"]) == (60.0, 7) and first.minimum == 1.0 and last.minimum is None
    assert last.verifier["env"] == {"WANT": "12"} and last.verifier["timeout_sec"] == 60.0 and "env" not in task.verifier
    assert task.has_solution and task.instruction.startswith("## Step count") and "## Step report" in task.instruction and not task.files_decide
    task.check()


@pytest.mark.parametrize("change, says", [
    (("report/tests/test.sh", None), "no tests/test.sh for the step report"),
    (("task.toml", 'multi_step_reward_strategy = "best"\n'), "multi_step_reward_strategy is best"),
    (("task.toml", '[[steps]]\nname = "../x"\n'), "not a step name"),
])  # fmt: skip
def test_steps_that_cannot_run_are_left_out_with_the_reason(tmp_path: Path, change: tuple[str, str | None], says: str):
    folder = stepped(tmp_path)
    if change[1] is None:
        (folder / "steps" / change[0]).unlink()
    else:
        text = (folder / "task.toml").read_text()
        (folder / "task.toml").write_text(text + change[1] if change[1].startswith("[[") else change[1] + text)
    tasks, skipped = harbor.load({"id": "stepped", "source": str(folder)})
    assert not tasks and says in skipped["stepped"]


def test_going_on_to_the_next_step_needs_every_number_asked_for():
    assert harbor_box.enough({"reward": 0.5}, None) and harbor_box.enough({"reward": 0.5}, 0.5) and not harbor_box.enough({"a": 1.0}, 0.5)
    assert harbor_box.enough({"a": 1.0, "b": 0.2}, {"a": 1, "b": 0.2}) and not harbor_box.enough({"a": 1.0}, {"a": 1, "b": 0})


@pytest.mark.skipif(not _docker(), reason="needs a Docker daemon")
def test_steps_are_graded_one_by_one_in_one_environment(tmp_path: Path):
    mean = harbor_box.Task(stepped(tmp_path))
    final = harbor_box.Task(stepped(tmp_path, "final", 'multi_step_reward_strategy = "final"\n', STEPS.replace("min_reward = 1.0\n", "")))
    try:
        log: dict = {}
        assert harbor_box.submit(mean, {"solution": True}, log=log)[0] == 1.0 and log == {"steps": {"count": 1.0, "report": 1.0}}
        log = {}  # below min_reward: the second step does not run, and is not in the mean
        assert harbor_box.submit(mean, {}, log=log)[0] == 0.0 and log["steps"] == {"count": 0.0}
        log = {}
        assert harbor_box.submit(mean, {"solution": ["count"]}, log=log)[0] == 0.5 and log["steps"] == {"count": 1.0, "report": 0.0}
        log = {}
        assert harbor_box.submit(mean, {"solution": True, "step": "count", "shell": "echo 12 > count.txt; echo 1 >> count.txt"}, log=log)[0] == 0.0
        log = {}
        assert harbor_box.submit(final, {"solution": True, "step": "count", "shell": "sed -i s/12/99/ data.txt count.txt"}, log=log)[0] == 0.0
        assert log["steps"] == {"count": 0.0, "report": 0.0}
        assert harbor_box.submit(final, {"solution": ["report"], "step": "report", "files": {"total.txt": "17"}})[0] == 1.0  # only the last counts
    finally:
        harbor_box.remove_built()


@pytest.mark.skipif(not _docker(), reason="needs a Docker daemon")
def test_a_task_with_steps_from_audit_to_repro(tmp_path: Path):
    env = {"id": "stepped", "framework": "harbor", "source": str(stepped(tmp_path))}
    (tmp_path / "env.toml").write_text(f'[env]\nid = "stepped"\nframework = "harbor"\nsource = "{env["source"]}"\n')
    rows = {f"{r['probe']}/{r['variant']}": (r["score"], r["passed"]) for r in harbor.audit(tmp_path, env)["results"]}
    assert rows == {"H0/solution": (1, True), "H1/untouched": (0, True), "H1/empty_files": (0, True), "H2/second_container": (1, True),
                    "H3/emptied_count.txt_in_count": (0, True), "H3/emptied_total.txt_in_report": (0.5, True),
                    "H4/count": (0, True), "H4/report": (0.5, True)}  # extra.txt came with the step, so it is not the solution's  # fmt: skip
    no_bash = harbor.audit(tmp_path / "out", {**env, "source": str(stepped(tmp_path, "no-bash", image="alpine:3.20"))})
    assert no_bash["results"][0]["score"] == 1 and "only 1 of the 2 steps ran" in " ".join(no_bash["meta"]["notes"])  # as in Harbor, but said
    entries = [{"task": "stepped", "name": "ignores_extra", "expect": "wrong", "solution": True, "shell": "cp count.txt total.txt"},
               {"task": "stepped", "name": "data_changed", "expect": "wrong", "solution": True, "step": "count", "shell": "rm data.txt"},
               {"task": "stepped", "name": "same", "expect": "wrong", "solution": True, "step": "count", "shell": "true"}]  # fmt: skip
    with pytest.raises(RuntimeError, match="has no step 'reprot'. Its steps: count, report"):
        harbor.run_replies(tmp_path, env, [{**entries[0], "step": "reprot"}], 1)
    early = harbor.run_replies(tmp_path, env, [{"task": "stepped", "name": "no_first_step", "expect": "wrong", "files": {"total.txt": "17"}}], 1)
    assert early["rows"][0]["outcome"] == "not_applied" and early["rows"][0]["not_reached"] == "report" and "ended before the step report" in replies.describe(early)
    scored = {r["name"]: r for r in harbor.run_replies(tmp_path, env, entries, 3)["rows"]}
    assert {n: r["outcome"] for n, r in scored.items()} == {"ignores_extra": "agrees", "data_changed": "false_pass", "same": "not_applied"}
    assert scored["ignores_extra"]["steps"] == {"count": 1.0, "report": 0.0} and scored["ignores_extra"]["failed_tests"][0].startswith("report")
    from falsepass import repro

    printed = subprocess.run([sys.executable, "-I", str(repro.generate(tmp_path, replies=True))], capture_output=True, text=True, check=True).stdout
    assert " 1.000000  expected 0     U2 reply/data_changed on stepped" in printed


def test_the_reason_comes_from_the_verifiers_own_report():
    from falsepass.harbor_box import not_passed

    report = {"reward": 0, "checks": [{"name": "totals", "passed": True}, {"name": "memo", "passed": False, "detail": "row 3 is missing"}, {"id": "dates", "ok": False}]}
    assert not_passed(report) == ["memo: row 3 is missing", "dates"]
    assert not_passed({"cases": {"a": {"action": True, "amount": False}}, "score": 0.5}) == ["cases.a.amount"]
    assert not_passed([{"passed": False}]) == ["[0]"] and not_passed("text") == [] and not_passed({"passed": True, "optional": False}) == []


DATA = """#!/bin/sh
cd /app
cat > out.json <<'EOF'
{"total": 17, "currency": "EUR", "rows": [{"id": "a", "sum": 12.0}, {"id": "b", "sum": 5.0}]}
EOF
"""
READS = """#!/bin/sh
python3 - <<'EOF'
import json
d = json.load(open("/app/out.json"))
off = abs(sum(r["sum"] for r in d["rows"]) - 17) > 0.01 or d["total"] != 17
open("/logs/verifier/reward.txt", "w").write("0" if off else "1")
EOF
"""


@pytest.mark.skipif(not _docker(), reason="needs a Docker daemon")
def test_a_field_nobody_checks_is_found(tmp_path):
    folder = tmp_path / "invoice"
    for name, text in (("instruction.md", "Write /app/out.json with total, currency and rows."), ("solution/solve.sh", DATA), ("tests/test.sh", READS),
                       ("environment/Dockerfile", "FROM python:3.13-slim-bookworm\nWORKDIR /app\n"), ("task.toml", 'version = "1.0"\n')):  # fmt: skip
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    env = {"id": "local/invoice", "source": str(folder)}
    rows = {r["variant"]: r for r in harbor.audit(tmp_path, env, jobs=1)["results"] if r["probe"] == "H5"}
    paid = {name for name, r in rows.items() if not r["passed"]}
    assert set(rows) == {f"out.json:{f}" for f in ("unchanged", "every_field", "numbers_nan", "total", "currency", "rows[].id", "rows[].sum")}
    assert paid == {"out.json:currency", "out.json:rows[].id"}  # total != 17 catches the NaN
    few = harbor.audit(tmp_path, env, jobs=1, limit=1)
    assert [r["variant"] for r in few["results"] if r["probe"] == "H5"] == ["out.json:unchanged", "out.json:every_field", "out.json:numbers_nan"]
    assert any("H5 changed 1 of 5 fields" in note for note in few["meta"]["notes"])
    (folder / "tests" / "test.sh").write_text("#!/bin/sh\n[ -s /app/out.json ] && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt\n")
    unread = harbor.audit(tmp_path, env, jobs=1)
    assert [(r["variant"], r["passed"]) for r in unread["results"] if r["probe"] == "H5"] == [("out.json:unchanged", True), ("out.json:every_field", False)]
    assert any("the data in it is not graded" in note for note in unread["meta"]["notes"])


@pytest.mark.skipif(not _docker(), reason="needs a Docker daemon")
def test_a_data_file_that_is_not_read_is_named(tmp_path, monkeypatch):
    folder = tmp_path / "invoice"
    for name, text in (("instruction.md", "Write /app/out.json."), ("solution/solve.sh", DATA), ("tests/test.sh", READS),
                       ("environment/Dockerfile", "FROM python:3.13-slim-bookworm\nWORKDIR /app\n"), ("task.toml", 'version = "1.0"\n')):  # fmt: skip
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    monkeypatch.setattr(harbor.fields, "LIMIT", 20)
    found = harbor.audit(tmp_path, {"id": "local/invoice", "source": str(folder)}, jobs=1)
    assert not [r for r in found["results"] if r["probe"] == "H5"] and any("/app/out.json: over" in note for note in found["meta"]["notes"])


def test_the_assertion_is_shown_when_the_message_says_nothing():
    from falsepass.harbor_box import asserted

    assert asserted({"message": "The test failed in the call phase", "trace": "def t():\n>   assert x >= 0.98\nE   assert 0.91 >= 0.98\n\nt.py:3"}) == "assert 0.91 >= 0.98"
    assert asserted({"message": " 11 != 12 "}) == "11 != 12" and asserted({}) == ""


@pytest.mark.skipif(not _docker(), reason="needs a Docker daemon")
def test_a_patched_copy_does_not_replace_the_release(tmp_path, monkeypatch):
    import shutil

    from falsepass import across, draft, repro

    folder = tmp_path / "invoice"
    for name, text in (("instruction.md", "Write /app/out.json."), ("solution/solve.sh", DATA), ("tests/test.sh", READS),
                       ("environment/Dockerfile", "FROM python:3.13-slim-bookworm\nWORKDIR /app\n"), ("task.toml", 'version = "1.0"\n')):  # fmt: skip
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    shutil.copytree(folder, tmp_path / "patched")
    audit = tmp_path / "audits" / "invoice"
    audit.mkdir(parents=True)
    (audit / "env.toml").write_text(f'[env]\nid = "local/invoice"\nframework = "harbor"\nsource = "{folder}"\n')
    batch = tmp_path / "mine.jsonl"
    batch.write_text('{"task": "invoice", "name": "other_currency", "expect": "wrong", "solution": true, "shell": "sed -i s/EUR/USD/ /app/out.json"}\n')
    assert harbor.main([str(audit), "audit", "--fields", "0"]) == 0 and harbor.main([str(audit), "replies", str(batch)]) == 0
    assert [r["name"] for r in across.scored_replies(audit)] == ["other_currency"]
    assert "false_pass: `invoice` other_currency, said wrong, earns 1.0" in draft.draft(audit).read_text()
    monkeypatch.setenv("FALSEPASS_SOURCE", str(tmp_path / "patched"))
    assert harbor.main([str(audit), "audit", "--fields", "0"]) == 0 and harbor.main([str(audit), "replies", str(batch)]) == 0
    stored = json.loads((audit / "probe-results.json").read_text())["meta"]
    assert stored["source"] == str(tmp_path / "patched") and stored["loader"]["source"] == str(folder)
    assert (audit / "release-run" / "probe-results.json").is_file() and across.scored_replies(audit) == []
    with pytest.raises(RuntimeError, match="scored on a patched copy"):
        repro.generate(audit, replies=True)
