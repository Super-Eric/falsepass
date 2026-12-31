"""Local environments, install paths and the machine-readable outputs."""

import json
import tomllib
from pathlib import Path

from falsepass import cli, hub, report, verify


def write_env(root: Path, requirement: str = "verifiers>=0.3.1", layout: str = "flat") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "my-env"\nversion = "0.2.0"\ndependencies = ["{requirement}", "datasets"]\n'
    )
    code = "def load_environment(**kwargs):\n    return None\n"
    if layout == "flat":
        (root / "my_env.py").write_text(code)
    elif layout == "src":
        (root / "src" / "my_env").mkdir(parents=True)
        (root / "src" / "my_env" / "__init__.py").write_text(code)
    else:  # a module whose name differs from the package
        (root / "environment.py").write_text(code)
    return root


def test_verifiers_pin_keeps_a_floor_above_the_default():
    assert hub.verifiers_pin(">=0.3.0") == hub.DEFAULT_VERIFIERS
    assert hub.verifiers_pin(">=0.4.0") == "0.4.0"  # 0.3.1 would not install next to it
    assert hub.verifiers_pin("==0.2.5") == "0.2.5"
    assert hub.verifiers_pin(">=0.1.15.dev3") == "0.1.15.dev3"
    assert hub.declared_verifiers(["datasets", "verifiers[rl] >= 0.4.0", "verifiers-extra"]) == "verifiers[rl] >= 0.4.0"


def test_local_environment_is_described_from_its_pyproject(tmp_path: Path):
    for layout, module in (("flat", "my_env"), ("src", "my_env"), ("other", "environment")):
        info = hub.describe_local(write_env(tmp_path / layout, "verifiers>=0.4.0", layout))
        assert (info["id"], info["package"], info["version"], info["module"]) == ("local/my-env", "my-env", "0.2.0", module)
        assert info["verifiers"] == "0.4.0" and info["source"] == str((tmp_path / layout).resolve())


def test_init_on_a_folder_writes_an_env_toml_that_installs_the_folder(tmp_path: Path, monkeypatch):
    source = write_env(tmp_path / "work" / "my-env")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(source)]) == 0
    env = tomllib.loads((tmp_path / "audits/my-env/env.toml").read_text())["env"]
    assert env["source"] == str(source.resolve()) and "index" in env
    assert str(source.resolve()) in cli.install_args(env)
    assert cli.main(["init", "not-a-slug-or-folder"]) == 1


def test_a_checkout_runs_audits_with_itself():
    assert cli.self_install_args()[0] == "--with-editable"
    assert (Path(cli.self_install_args()[1]) / "falsepass" / "cli.py").is_file()


def test_verify_fix_raises_verifiers_when_the_patched_source_needs_it(tmp_path: Path):
    audit = tmp_path / "audit"
    audit.mkdir()
    (audit / "env.toml").write_text('[env]\nid = "o/my-env"\npackage = "my-env"\nversion = "0.2.0"\nverifiers = "0.3.1"\n')
    (audit / "repro.output.txt").write_text("# uv run -q --isolated --with verifiers==0.3.1 --with my-env==0.2.0 python r.py\nA\n")
    source = write_env(tmp_path / "patched", "verifiers>=0.4.0")
    command = verify.command_for(audit, "repro.py", source)
    assert "verifiers==0.4.0" in command and "verifiers==0.3.1" not in command
    (audit / "repro.output.txt").write_text("A\n")  # built from env.toml
    assert "verifiers==0.4.0" in verify.command_for(audit, "repro.py", source)
    source = write_env(tmp_path / "same", "verifiers>=0.3.0")
    assert "verifiers==0.3.1" in verify.command_for(audit, "repro.py", source)


def payload() -> dict:
    row = {"probe": "P5", "name": "shotgun", "variant": "all_in_one_slot", "expected": "zero", "example": "row-1",
           "score": 1.0, "passed": False, "detail": "expected zero, got 1.0", "completion": "1 2 3", "metrics": {},
           "errors": [], "answer_free": False, "completion_id": "c1"}  # fmt: skip
    ok = {**row, "probe": "P1", "name": "ground_truth", "variant": "reference", "expected": "full", "passed": True}
    return {"meta": {"environment": "local/my-env"}, "results": [row, ok], "static": [], "rewardlint": None}


def test_digest_lists_failing_probes_with_one_completion(tmp_path: Path, monkeypatch, capsys):
    digest = report.digest(payload())
    assert digest["headline"]["false_pass_ceiling"] == 1.0
    assert [(f["probe"], f["failed"], f["runs"], f["completion"]) for f in digest["failing"]] == [("P5", 1, 1, "1 2 3")]
    (tmp_path / "audits/my-env").mkdir(parents=True)
    (tmp_path / "audits/my-env/probe-results.json").write_text(json.dumps(payload()))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["results", "my-env", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["failing"][0]["variant"] == "all_in_one_slot"


def test_scan_json_on_the_bundled_toy_environment(capsys):
    assert cli.main(["scan", str(cli.demo_source()), "--json"]) == 0
    assert [h["rule"] for h in json.loads(capsys.readouterr().out)] == ["reference_substring_match"]


def test_scan_says_when_there_is_nothing_to_read(tmp_path: Path, capsys):
    assert cli.main(["scan", str(tmp_path / "no-such-folder")]) == 2
    assert "does not exist" in capsys.readouterr().err  # it printed "0 hint(s)"
    (tmp_path / "notes.txt").write_text("x")
    assert cli.main(["scan", str(tmp_path), "--json"]) == 2
    assert "no Python files" in capsys.readouterr().err


def test_verify_fix_lays_a_plain_folder_over_the_release(tmp_path: Path):
    """An audit's own `src/` has no pyproject.toml: the release stays installed (its
    dependencies are right) and the patched modules come first on PYTHONPATH."""
    audit = tmp_path / "audit"
    audit.mkdir()
    (audit / "env.toml").write_text('[env]\nid = "o/my-env"\npackage = "my-env"\nversion = "0.2.0"\nverifiers = "0.3.1"\n')
    (audit / "repro_auto.py").write_text("print('A')\n")
    assert verify.default_script(audit) == "repro_auto.py"
    (audit / "repro.py").write_text("print('A')\n")
    assert verify.default_script(audit) == "repro.py"
    plain = tmp_path / "src"
    (plain / "my_env").mkdir(parents=True)
    command = verify.command_for(audit, "repro.py", plain)
    assert command[:2] == ["env", f"PYTHONPATH={plain}"]
    assert "my-env==0.2.0" in command  # the release is kept
    (audit / "repro.output.txt").write_text("# uv run -q --isolated --with verifiers==0.3.1 --with my-env==0.2.0 python r.py\nA\n")
    command = verify.command_for(audit, "repro.py", plain)
    assert command[:2] == ["env", f"PYTHONPATH={plain}"] and "my-env==0.2.0" in command
    assert verify.command_for(audit, "repro.py", None)[0] == "uv"  # the unpatched baseline
    # A hand-written header: `python -I` (which ignores PYTHONPATH) and a note after the command.
    (audit / "repro.output.txt").write_text("# uv run -q --isolated --with my-env==0.2.0 python -I audits/audit/repro.py   "
                                            "(2026-11-15; run twice, second run identical: yes)\nA\n")
    command = verify.command_for(audit, "repro.py", plain)
    assert command[-2:] == ["python", str((audit / "repro.py").resolve())] and "-I" not in command
    assert verify.command_for(audit, "repro.py", None)[-2:] == ["-I", str((audit / "repro.py").resolve())]  # unpatched: kept


def test_verifiers_pin_respects_a_ceiling_below_the_default():
    releases = ["0.1.13", "0.1.14", "0.1.15", "0.1.15.dev3", "0.2.0", "0.3.1"]
    assert hub.verifiers_pin(">=0.1.14,<0.2", releases) == "0.1.15"
    assert hub.verifiers_pin("<0.2,>=0.1.14", []) == "0.1.14"  # offline: the floor
    assert hub.verifiers_pin("<=0.2.0", releases) == "0.2.0"
    assert hub.verifiers_pin(">=0.3.0,<0.5", releases) == hub.DEFAULT_VERIFIERS


def test_verifiers_pin_takes_the_newest_release_for_v1_tasksets():
    releases = ["0.2.1", "0.3.0", "0.3.1", "0.4.0", "0.4.1.dev3"]
    assert hub.verifiers_pin(">=0.3", releases, newest=True) == "0.4.0"  # built against 0.4: may not import under 0.3.1
    assert hub.verifiers_pin(">=0.3,<0.4", releases, newest=True) == "0.3.1"
    assert hub.verifiers_pin(">=0.3", releases) == hub.DEFAULT_VERIFIERS  # v0 keeps the known default
    assert hub.verifiers_pin("==0.3.1", releases, newest=True) == "0.3.1"
    assert hub.verifiers_pin(">=0.3", [], newest=True) == hub.DEFAULT_VERIFIERS  # offline


def test_wheel_data_files_are_kept_for_src_up_to_the_caps(monkeypatch):
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("pkg/__init__.py", "x = 1")
        archive.writestr("pkg/data/tasks.jsonl", '{"a": 1}\n')
        archive.writestr("pkg/data/big.json", "0" * 100)
        archive.writestr("pkg-1.0.dist-info/METADATA", "Name: pkg")
    opened = zipfile.ZipFile(io.BytesIO(buffer.getvalue()))
    monkeypatch.setattr(hub, "DATA_FILE_CAP", 50)
    assert set(hub.data_files(opened, opened.namelist())) == {"pkg/data/tasks.jsonl"}


def test_files_named_like_a_known_good_output_are_kept_whatever_their_suffix():
    """A repair task's grader compares against `_reference_good.ocio`: without it in src/, a
    reader of the source never sees the control. The broken inputs are kept too; compiled code is not."""
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("pkg/tasks/_reference_good.ocio", "roles: {}")
        archive.writestr("pkg/tasks/gold.exr", b"\x76\x2f\x31\x01")
        archive.writestr("pkg/tasks/broken.exr", b"\x00")
        archive.writestr("pkg/tasks/dangling_role.ocio", "roles: {}")
        archive.writestr("pkg/solution.py", "x = 1")
        archive.writestr("pkg/_speedups.cpython-312-darwin.so", b"\x00")
    opened = zipfile.ZipFile(io.BytesIO(buffer.getvalue()))
    kept = hub.data_files(opened, opened.namelist())
    assert set(kept) == {"pkg/tasks/_reference_good.ocio", "pkg/tasks/gold.exr", "pkg/tasks/broken.exr", "pkg/tasks/dangling_role.ocio"}
    assert hub.reference_files({**kept, "pkg/solution.py": b""}) == ["pkg/tasks/_reference_good.ocio", "pkg/tasks/gold.exr"]


def test_init_names_code_that_looks_like_a_solver():
    sources = {
        "pkg/bundle/gold/task-001.py": b"CALLS = []", "pkg/bundle/gold/task-002.py": b"CALLS = []",
        "pkg/baseline.py": b"def solve(prompt, use):\n    return use('x')\n",
        "pkg/env.py": b"class Task:\n    def reference_solution(self):\n        pass\n    def score(self):\n        pass\n",
        "pkg/tests/test_env.py": b"def solve():\n    pass\n",  # tests are left out
        "pkg/broken.py": b"def (:",  # unreadable code is skipped
        "pkg/solution.json": b"{}",  # not code: reference_files' business
    }
    assert hub.solver_code(sources) == ["pkg/bundle/gold/ (2 Python files)", "pkg/baseline.py:1 solve", "pkg/env.py:2 reference_solution"]
    assert hub.solver_code({"pkg/env.py": b"def score(reply):\n    return 1.0\n"}) == []


def test_discover_lists_openenv_spaces_from_the_hub_listing(monkeypatch):
    rows = [
        {"id": "a/old", "likes": 50, "lastModified": "2020-01-01T00:00:00.000Z", "tags": ["openenv", "docker"]},
        {"id": "b/quiet", "likes": 2, "lastModified": "2099-01-01T00:00:00.000Z", "tags": ["openenv", "region:us", "rl-environment"]},
        {"id": "c/liked", "likes": 9, "lastModified": "2099-01-02T00:00:00.000Z", "tags": ["openenv", "triage"]},
    ]
    seen = {}
    monkeypatch.setattr(hub, "_get", lambda url: seen.setdefault("url", url) and json.dumps(rows).encode())
    found = hub.discover_spaces(days=30, limit=10)
    assert [s["id"] for s in found] == ["c/liked", "b/quiet"] and found[0]["init"] == "hf:c/liked"
    assert found[1]["tags"] == ["rl-environment"] and "filter=openenv" in seen["url"]


def test_discover_gives_no_place_to_environments_whose_package_is_gone(monkeypatch, capsys):
    import subprocess
    import urllib.error

    from falsepass import cli

    listed = [{"environment": f"probe/gone-{i:02d}", "stars": 0, "updated_at": "2099-01-01T00:00:00Z"} for i in range(20)]
    listed += [{"environment": f"zoo/env-{i}", "stars": 0, "updated_at": "2099-01-01T00:00:00Z"} for i in range(5)]

    def prime_list(command, **_):  # one page of 25, then nothing; any other command prints nothing
        first = "-p" in command and command[command.index("-p") + 1] == "1"
        return subprocess.CompletedProcess(command, 0, json.dumps({"environments": listed if first else []}), "")

    monkeypatch.setattr(subprocess, "run", prime_list)

    listed.append({"environment": "zoo/http-404-pages", "stars": 9, "updated_at": "2099-01-01T00:00:00Z"})  # first in the listing

    def describe(env_id):
        if env_id.startswith("probe/"):
            raise urllib.error.HTTPError(env_id, 404, "Not Found", None, None)
        if env_id == "zoo/http-404-pages":  # "404" in a message is not the index answering 404
            raise RuntimeError(f"no wheels listed at https://hub.example/{env_id}/")
        return {"sources": {"m.py": b"import verifiers as vf\nclass E(vf.SingleTurnEnv): pass\nrow = {'answer': 'x'}\n"},
                "version": "0.1.0", "releases": ["0.1.0", "0.1.1"], "declared": "verifiers>=0.1"}

    monkeypatch.setattr(hub, "describe", describe)
    found = hub.discover(days=30, limit=3)
    # the listing's order, three places; an error that is not a 404 keeps its place and is shown
    assert [e["id"] for e in found if not e.get("gone")] == ["zoo/http-404-pages", "zoo/env-0", "zoo/env-1"]
    assert sum(1 for e in found if e.get("gone")) == 20 and all("404" in e["error"] for e in found if e.get("gone"))
    assert cli.main(["discover", "--days", "30", "--limit", "3"]) == 0
    out = capsys.readouterr().out
    assert "3 inspected; 2 maintained" in out and "probe/gone" not in out and "zoo/http-404-pages" in out
    assert "20 more are listed but can no longer be installed" in out and "owners: probe." in out


def test_local_folders_are_classified_and_the_build_version_names_the_checkout(tmp_path):
    from falsepass import __version__, build_version

    info = hub.describe_local(write_env(tmp_path / "env"))
    assert info["kind"]["generation"] in ("v0", "v1") and "automatic" in info["kind"]
    assert build_version().split("+")[0] == __version__


def test_python_follows_requires_python_only_when_it_rules_out_312():
    assert hub.python_for(">=3.13,<3.14") == "3.13"
    assert hub.python_for(">=3.10") == ""
    assert hub.python_for("<3.12,>=3.10") == "3.11"
    assert hub.python_for("") == ""


def test_wheel_module_prefers_the_one_named_after_the_package():
    assert hub.wheel_module(["cortifybench", "cortifybench_env"], "cortifybench-env") == "cortifybench_env"
    assert hub.wheel_module(["aevion_chess_env"], "aevion-chess-mate") == "aevion_chess_env"


def test_init_dir_puts_the_audit_elsewhere_and_says_so(tmp_path, monkeypatch, capsys):
    import json as _json
    from pathlib import Path as _Path

    from falsepass import cli

    toy = _Path(__file__).resolve().parent.parent / "examples" / "toy-env"
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(toy), "--dir", str(tmp_path / "elsewhere"), "--json"]) == 0
    out = _json.loads(capsys.readouterr().out)
    assert (tmp_path / "elsewhere" / "falsepass-toy-env" / "env.toml").is_file() and not (tmp_path / "audits").exists()
    assert out["next"] == f"falsepass audit {tmp_path / 'elsewhere' / 'falsepass-toy-env'}"


def test_a_hub_wheel_is_described_with_its_hash_and_project_urls(monkeypatch):
    import hashlib
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as wheel:
        wheel.writestr("demo/__init__.py", "def load_environment(): pass\n")
        wheel.writestr("demo-1.0.dist-info/METADATA", "Name: demo\nRequires-Dist: verifiers>=0.1.8\nProject-URL: Source, https://github.com/o/demo\n"
                                                      "\n# demo\n\n## Source\n\nhttps://github.com/o/monorepo (environments/demo)\n")
    data = buffer.getvalue()
    monkeypatch.setattr(hub, "_wheels", lambda env_id: ("index/", "demo", {"1.0": "wheel-url"}))
    monkeypatch.setattr(hub, "_get", lambda url: data)
    info = hub.describe("o/demo")
    assert info["wheel_sha256"] == hashlib.sha256(data).hexdigest()
    assert info["project_urls"] == ["Source, https://github.com/o/demo", "README: https://github.com/o/monorepo"]


def test_results_on_a_stopped_audit_prints_its_reason(tmp_path: Path, monkeypatch, capsys):
    from falsepass import cli

    monkeypatch.chdir(tmp_path)
    (tmp_path / "audits" / "demo").mkdir(parents=True)
    (tmp_path / "audits" / "demo" / "env.toml").write_text('[env]\nid = "o/demo"\n')
    (tmp_path / "audits" / "demo" / "stopped.md").write_text("# Audit stopped\n\nthe reward needs a solver: write an adapter\n")
    assert cli.main(["results", "demo"]) == 1
    err = capsys.readouterr().err
    assert "stopped" in err and "write an adapter" in err and "no completed audit yet" not in err


def test_init_policies_on_a_one_turn_taskset_without_tools_points_to_manual(tmp_path: Path, monkeypatch, capsys):
    source = write_env(tmp_path / "work" / "my-env", "verifiers>=0.4.0")
    (source / "my_env.py").write_text("from verifiers.v1 import Taskset\n\ndef reward(task, state):\n"
                                      "    return float(state.last_reply == task.data.answer)\n")  # fmt: skip
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(source), "--policies"]) == 0
    assert "`init --force --manual` writes the text adapter" in capsys.readouterr().err
    assert cli.main(["init", str(source), "--force", "--manual"]) == 0
    assert "--force --manual" not in capsys.readouterr().err



def test_init_says_when_a_v1_module_exports_no_taskset(tmp_path: Path, monkeypatch, capsys):
    """verifiers loads a v1 taskset through the module's `__all__`. Without it a normal run fails at
    load: `init` says so at once instead of "no adapter needed" (the audit finds the class itself)."""
    taskset = ("import verifiers.v1 as vf\n\nclass Demo(vf.Taskset):\n    pass\n\n"
               "def reward(task, state):\n    return float(state.last_reply == task.data.answer)\n")
    bare = write_env(tmp_path / "work" / "bare", "verifiers>=0.4.0")
    (bare / "my_env.py").write_text(taskset)
    exported = write_env(tmp_path / "work" / "exported", "verifiers>=0.4.0")
    (exported / "my_env.py").write_text(taskset + '\n__all__ = ["Demo"]\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(hub, "pypi_releases", lambda package: ["0.4.0", "0.4.1"])
    assert cli.main(["init", str(bare), "--name", "bare"]) == 0
    assert "the module my_env assigns no `__all__`" in capsys.readouterr().out
    assert cli.main(["init", str(bare), "--name", "bare", "--force", "--json"]) == 0
    assert "fails at load" in json.loads(capsys.readouterr().out)["warning"]
    assert cli.main(["init", str(exported), "--name", "exported", "--json"]) == 0
    assert "warning" not in json.loads(capsys.readouterr().out)
    assert hub.missing_export({"pkg/__init__.py": b"from .t import T\n__all__: list[str] = ['T']\n"}, "pkg") is False
    # verifiers reads the attribute: an export taken from a submodule or set inside a `try:` is there all the same
    assert hub.missing_export({"pkg/__init__.py": b"from .taskset import __all__\n"}, "pkg") is False
    assert hub.missing_export({"pkg/__init__.py": b"try:\n    __all__ = ['T']\nexcept ImportError:\n    pass\n"}, "pkg") is False
    assert hub.missing_export({"pkg/__init__.py": b"from .t import T\n# __all__ = ['T']\n"}, "pkg") is True
    assert hub.missing_export({"other.py": b""}, "pkg") is False  # the module's file was not read: nothing is claimed


def test_results_on_a_killed_audit_points_to_its_partial_rows(tmp_path: Path, monkeypatch, capsys):
    import json as _json

    from falsepass import cli

    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "audits" / "demo"
    folder.mkdir(parents=True)
    (folder / "env.toml").write_text('[env]\nid = "o/demo"\n')
    rows = [{"probe": "P1", "example": e, "expected": "full", "passed": True, "score": 1.0} for e in ("a", "b")]
    (folder / "partial-results.jsonl").write_text("".join(_json.dumps(r) + "\n" for r in rows))
    assert cli.main(["results", "demo"]) == 1
    assert "the rows it scored on 2 tasks" in capsys.readouterr().err


def test_index_requests_retry_on_rate_limits(monkeypatch):
    import io
    import urllib.error

    calls, waits = [], []

    class Answer(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def urlopen(request, timeout):
        calls.append(request.full_url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {"Retry-After": "1"} if len(calls) == 1 else {}, None)
        return Answer(b"ok")

    monkeypatch.setattr(hub.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("time.sleep", waits.append)
    assert hub._get("https://example.invalid/simple/") == b"ok"
    assert len(calls) == 3 and waits == [1.0, hub.RETRY_WAITS[1]]

    def not_found(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(hub.urllib.request, "urlopen", not_found)
    try:
        hub._get("https://example.invalid/x")
    except urllib.error.HTTPError as err:
        assert err.code == 404
    else:
        raise AssertionError("a 404 is not retried")


def test_the_commit_of_a_cloned_source_is_recorded(tmp_path: Path):
    import subprocess

    from falsepass import runner

    def git(*args, cwd):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=cwd, check=True, capture_output=True)

    clone = tmp_path / "space"
    clone.mkdir()
    assert runner.source_commit(str(clone)) == "" and runner.source_commit(None) == "" and runner.source_commit(str(tmp_path / "none")) == ""
    git("init", "-q", cwd=clone)
    (clone / "app.py").write_text("x = 1\n")
    git("add", "app.py", cwd=clone)
    git("commit", "-q", "-m", "first", cwd=clone)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=clone, capture_output=True, text=True).stdout.strip()
    assert runner.source_commit(str(clone)) == head
    (clone / "notes.txt").write_text("untracked\n")  # an untracked file (a cache) does not mark it
    assert runner.source_commit(str(clone)) == head
    (clone / "app.py").write_text("x = 2\n")
    assert runner.source_commit(str(clone)) == f"{head} with local changes"
    git("checkout", "-q", "app.py", cwd=clone)
    # bytecode the repository tracks is rewritten when the audit imports the code: not a change to the source
    (clone / "__pycache__").mkdir()
    (clone / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"old")
    git("add", "-f", "__pycache__/app.cpython-312.pyc", cwd=clone)
    git("commit", "-q", "-m", "bytecode", cwd=clone)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=clone, capture_output=True, text=True).stdout.strip()
    (clone / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"new")
    assert runner.source_commit(str(clone)) == head
    # a run on a local copy keeps the results stored for the release; a second such run leaves that copy alone
    out = tmp_path / "audit"
    out.mkdir()
    assert runner.keep_release_run(out, True) == ""  # nothing stored yet
    (out / "probe-results.json").write_text(json.dumps({"meta": {"environment": "x"}, "results": []}))
    (out / "summary.md").write_text("release")
    assert runner.keep_release_run(out, False) == "" and not (out / "release-run").exists()
    assert "kept in release-run/" in runner.keep_release_run(out, True) and (out / "release-run" / "summary.md").read_text() == "release"
    (out / "probe-results.json").write_text(json.dumps({"meta": {"environment": "x", "source": "/copy"}, "results": []}))
    (out / "summary.md").write_text("copy")
    assert runner.keep_release_run(out, True) == "" and (out / "release-run" / "summary.md").read_text() == "release"
    # A Git LFS file fetched in place of its pointer (init does that for a Space) is the commit's own content.
    (clone / ".gitattributes").write_text("*.bin filter=lfs diff=lfs merge=lfs -text\n")
    (clone / "data.bin").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 4\n")
    git("add", ".gitattributes", "data.bin", cwd=clone)
    git("-c", "filter.lfs.required=false", "commit", "-q", "-m", "data", cwd=clone)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=clone, capture_output=True, text=True).stdout.strip()
    (clone / "data.bin").write_text("DATA")
    assert runner.source_commit(str(clone)) == head
    (clone / "app.py").write_text("x = 3\n")
    assert runner.source_commit(str(clone)) == f"{head} with local changes"
    copy = clone / "kept-copy"  # a folder inside a repository that does not track it: that commit says nothing about it
    copy.mkdir()
    (copy / "env.py").write_text("y = 1\n")
    assert runner.source_commit(str(copy)) == ""
    header = report.summary({"meta": {"environment": "e", "date": "d", "falsepass": "0", "versions": {}, "python": "3", "examples": 1, "seed": 0,
                                      "max_reward": 1.0, "bad_tolerance": 0.0, "commit": f"{head} with local changes"},
                             "results": [], "rewardlint": None}).splitlines()[2]  # fmt: skip
    assert header.endswith(f"source at commit {head[:12]} with local changes")


def test_a_requirement_is_checked_the_way_pep_440_orders_versions():
    """`satisfies` decides whether an audit ran under a release the environment asks for. Zeros are
    padded (1.0 is 1.0.0), a pre-release sorts before its release, a post release after it."""
    met = [("1.0.0", "openenv==1.0"), ("1.0.0", "openenv<=1"), ("1.0.0", "openenv>=1.0.0rc1"), ("1.0.0", "openenv>=1.0.0.dev1"),
           ("1.0.0", "openenv>=v0.9"), ("1.0.0", "openenv[core]>=0.9.0"), ("1.0.0", "openenv>=0.9; python_version>='3.10'"),
           ("1.0.0", "openenv~=1.0"), ("1.0.5", "openenv~=1.0.0"), ("1.0.0", "openenv==1.*"), ("1.0.0.post1", "openenv>=1.0.0"),
           ("1.0.0+local", "openenv==1.0.0"), ("0.10.0", "openenv>=0.9"), ("1.0.0", "openenv")]  # fmt: skip
    unmet = [("1.0.0", "openenv>1.0"), ("1.0.0", "openenv!=1.0"), ("1.0.0", "openenv<1.0"), ("1.0.0rc1", "openenv>=1.0.0"),
             ("1.0.0.post1", "openenv==1.0.0"), ("1.0.0.post1", "openenv>1.0.0"), ("1.0.0.dev1", "openenv<1.0.0"),
             ("1.1.0", "openenv~=1.0.0"), ("2.0.0", "openenv~=1.0"), ("0.10.0", "openenv==0.1.*"), ("1.0.0", "openenv>=0.9,<1.0.0"),
             ("1.0.0", "openenv @ git+https://example.invalid/x.git"), ("1!1.0", "openenv>=2,<1!0")]  # fmt: skip
    assert [pair for pair in met if not hub.satisfies(*pair)] == []
    assert [pair for pair in unmet if hub.satisfies(*pair)] == []


def test_a_folder_with_no_audit_is_not_said_to_be_running_by_the_job_that_asks(tmp_path: Path, monkeypatch, capsys):
    """Started from the MCP server, `repro` is itself a running job in job.json. On a folder that has
    only `reach` results it said "an audit is still running"; it now says what is missing."""
    monkeypatch.chdir(tmp_path)
    audit = tmp_path / "audits" / "only-reach"
    (audit / "reach").mkdir(parents=True)
    (audit / "env.toml").write_text('[env]\nid = "local/x"\npackage = "x"\n')
    (audit / "reach" / "latest.json").write_text("{}")
    (audit / "job.json").write_text(json.dumps({"state": "running", "command": "repro", "pid": 1, "started": 0}))
    assert cli.main(["repro", "only-reach"]) == 1
    said = capsys.readouterr().err
    assert "still running" not in said and "has no completed audit yet" in said and "a reach row is checked by running the same reach call again" in said
    (audit / "job.json").write_text(json.dumps({"state": "running", "command": "audit", "pid": 1, "started": 0}))
    assert cli.main(["repro", "only-reach"]) == 1
    assert "an audit of only-reach is still running" in capsys.readouterr().err


def test_init_names_the_data_files_left_out_of_src(tmp_path: Path, monkeypatch, capsys):
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as wheel:
        wheel.writestr("demo/__init__.py", "def load_environment(): pass\n")
        wheel.writestr("demo/tasks.jsonl", "{}\n")
        wheel.writestr("demo/answers.jsonl", "0" * 2**20)
        wheel.writestr("demo/_native.so", "0" * 2**20)  # compiled code is never copied: not a data file
        wheel.writestr("demo-1.0.dist-info/METADATA", "Name: demo\nRequires-Dist: verifiers>=0.1.8\n\n# demo\n")
    monkeypatch.setattr(hub, "_wheels", lambda env_id: ("index/", "demo", {"1.0": "wheel-url"}))
    monkeypatch.setattr(hub, "_get", lambda url: buffer.getvalue())
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", "o/demo", "--json"]) == 0
    assert "data_left_out" not in json.loads(capsys.readouterr().out)
    monkeypatch.setattr(hub, "DATA_FILE_CAP", 1000)
    assert cli.main(["init", "o/demo", "--force", "--json"]) == 0
    told = json.loads(capsys.readouterr().out)
    assert told["data_left_out"] == [{"file": "demo/answers.jsonl", "bytes": 2**20}] and "size caps" in told["data_left_out_note"]
    assert not (tmp_path / "audits" / "demo" / "src" / "demo" / "answers.jsonl").exists()
    assert cli.main(["init", "o/demo", "--force"]) == 0
    assert "demo/answers.jsonl (1.0 MiB)" in capsys.readouterr().out


def test_init_does_not_call_a_multi_turn_environment_single_turn(tmp_path: Path, monkeypatch, capsys):
    source = write_env(tmp_path / "work" / "my-env", "verifiers>=0.1.8")
    (source / "my_env.py").write_text("import verifiers as vf\n\nclass Game(vf.MultiTurnEnv):\n    pass\n\n"
                                      "rows = [{'question': 'q', 'answer': '4'}]\n")  # fmt: skip
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(source)]) == 0
    said = capsys.readouterr().out
    assert "a multi-turn environment with reference answers" in said and "single-turn" not in said
    assert cli.main(["init", str(source), "--force", "--policies"]) == 0
    capsys.readouterr()
    assert cli.main(["init", str(source), "--force"]) == 0  # the adapter is still there, and the audit uses it
    said = capsys.readouterr().out
    assert "uses the adapter.py already in this folder" in said and "no adapter needed" not in said
    assert cli.main(["init", str(source), "--force", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["manual"] is True


def test_the_build_version_takes_no_commit_from_another_repository(tmp_path: Path):
    import subprocess

    from falsepass import __version__, build_version

    assert build_version(tmp_path) == __version__  # no repository: an installed release
    git = ["git", "-C", str(tmp_path), "-c", "user.name=a", "-c", "user.email=a@example.org"]
    subprocess.run([*git, "init", "-q"], check=True)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "falsepass"\n')  # a copy may bring this along
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    assert build_version(tmp_path) == f"{__version__}+copy"
    (tmp_path / "server.json").write_text('{"name": "io.github.someone/falsepass"}')
    head = subprocess.run([*git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert build_version(tmp_path) == f"{__version__}+{head}"


def test_renderers_is_pinned_for_the_verifiers_releases_it_broke(tmp_path: Path):
    env = {"package": "my-env", "version": "0.2.0"}
    pin = "renderers==0.4.1"
    assert all(pin in cli.install_args({**env, "verifiers": v}) for v in ("0.2.0", "0.4.0", "0.5.2"))
    assert not any(pin in cli.install_args({**env, "verifiers": v}) for v in ("0.1.14", "0.5.3", "0.6.0"))
    chosen = cli.install_args({**env, "verifiers": "0.4.0", "extra": ["renderers==0.3.0"]})
    assert pin not in chosen and "renderers==0.3.0" in chosen
    old = ["uv", "run", "--with", "verifiers==0.3.1", "--with", "my-env==0.2.0", "python", "r.py"]
    healed = verify.repinned(old)
    assert healed[2:6] == ["--with", "verifiers==0.3.1", "--with", pin] and verify.repinned(healed) == healed
    raised = [p.replace("verifiers==0.3.1", "verifiers==0.6.0") for p in healed]
    assert verify.repinned(raised) == [p.replace("verifiers==0.3.1", "verifiers==0.6.0") for p in old]


def test_the_releases_stop_survives_an_audit_of_a_patched_copy(tmp_path, monkeypatch):
    from falsepass import runner

    (tmp_path / "stopped.md").write_text("# Audit stopped\n\nthe grader may refuse correct answers\n")
    monkeypatch.delenv("FALSEPASS_AUDIT_SOURCE", raising=False)
    runner.keep_release_stop(tmp_path)
    assert (tmp_path / "stopped.md").is_file()
    monkeypatch.setenv("FALSEPASS_AUDIT_SOURCE", "/patched")
    runner.keep_release_stop(tmp_path)
    assert "refuse" in (tmp_path / "release-run" / "stopped.md").read_text() and not (tmp_path / "stopped.md").exists()
    (tmp_path / "stopped.md").write_text("# Audit stopped\n\nx · of a local copy: /patched\n\nother\n")
    runner.keep_release_stop(tmp_path)  # the copy's own stop does not replace the release's
    assert "refuse" in (tmp_path / "release-run" / "stopped.md").read_text()


def test_known_good_when_the_release_pays_no_correct_answer():
    from falsepass import verify

    patched = {"meta": {"tasks_counted": 5, "all_tasks": True}, "rows": [{"probe": "P1", "name": "ground_truth", "variant": "reference", "failed": 0, "tasks": 5, "failed_tasks": []}]}
    text = verify.describe_known_good(None, patched)
    assert "the release pays the stored answers nothing" in text and "not paid in full on 0 of 5" in text
