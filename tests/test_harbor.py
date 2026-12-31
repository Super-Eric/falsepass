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
    ('[[steps]]\nname = "a"', "several steps"),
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
    copy(tmp_path / "set", "steps", toml='[[steps]]\nname = "a"')
    crashing = copy(tmp_path / "set", "crashing", **{"tests/test.sh": "#!/bin/sh\necho went wrong\nexit 1\n"})
    entries = [{"task": name, "name": "x", "expect": "wrong", "shell": "true"} for name in ("steps", "crashing")]
    env = {"id": "set", "source": str(crashing.parent)}
    rows = {r["task"]: r for r in harbor.run_replies(tmp_path, env, entries, 2)["rows"]}
    assert rows["steps"]["outcome"] == "not_run" and "several steps" in rows["steps"]["errors"][0]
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
