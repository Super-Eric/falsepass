"""verify-fix: which lines of a stored repro a patch changes."""

from pathlib import Path

from falsepass import verify


def test_header_lines_are_ignored_and_only_changed_lines_are_reported():
    stored = "# uv run --isolated --with x==1 python r.py\n# run twice\nA 1.0\nB 0.0\nC 0.5\n"
    found = verify.changes(verify.body(stored), ["A 1.0", "B 1.0", "C 0.5"])
    assert [(c.before, c.after) for c in found] == [("B 0.0", "B 1.0")]
    assert verify.describe([]).startswith("no line changed")
    assert "+ B 1.0" in verify.describe(found)
    # what the patch leaves as it was is listed too: a case still paid is the next thing to read
    kept = verify.unchanged(verify.body(stored), found)
    assert kept == ["A 1.0", "C 0.5"] and verify.describe(found, kept).endswith("2 line(s) unchanged, the same as in the stored run:\n    A 1.0\n    C 0.5")
    assert verify.unchanged(["A", "A", "B"], [verify.Change("A", "Z")]) == ["A", "B"]


def test_the_stored_install_line_is_reused_with_the_package_swapped(tmp_path: Path):
    audit = tmp_path / "demo"
    audit.mkdir()
    (audit / "env.toml").write_text('[env]\nid = "o/demo"\npackage = "demo"\nversion = "0.1.1"\nverifiers = "0.3.1"\n')
    (audit / "repro.output.txt").write_text(
        "# uv run -q --isolated --no-project --python 3.12 --with verifiers==0.3.1 --with demo==0.1.1 "
        "--extra-index-url https://example/simple/ python audits/demo/repro.py\nA\n"
    )
    command = verify.command_for(audit, "repro.py", Path("/patched/demo"))
    assert "/patched/demo" in command and "demo==0.1.1" not in command
    assert command[command.index("--extra-index-url") + 1] == "https://example/simple/"
    (audit / "repro.output.txt").write_text("A\n")  # no header: built from env.toml
    command = verify.command_for(audit, "repro.py", Path("/patched/demo"))
    assert command[-2:] == ["python", str(audit / "repro.py")] and "/patched/demo" in command


def test_a_stored_relative_script_path_is_made_absolute(tmp_path):
    from falsepass import verify

    audit = tmp_path / "audits" / "demo"
    audit.mkdir(parents=True)
    command = ["uv", "run", "python", "-I", "audits/demo/repro.py"]
    assert verify._absolute_script(command, audit, "repro.py")[-1] == str((audit / "repro.py").resolve())
    assert verify._absolute_script(["python", "other.py"], audit, "repro.py") == ["python", "other.py"]


def test_an_overlay_of_a_local_source_is_used_as_it_is(tmp_path):
    from falsepass import verify

    audit = tmp_path / "audits" / "demo"
    audit.mkdir(parents=True)
    (audit / "env.toml").write_text('[env]\nid = "local/demo"\nsource = "/somewhere"\n')
    patched = tmp_path / "patched"
    (patched / "demo").mkdir(parents=True)
    assert verify.overlay_path(audit, patched) == patched  # nothing to fetch for a local environment


def test_a_repro_under_a_reference_relative_scale_prints_both_scales(tmp_path):
    """Under `scale_points` the audit's rows are scaled; the repro printed the raw reward against
    "expected 0", a false statement on the raw scale (dogfood 10)."""
    import json

    from falsepass import repro, verify

    folder = tmp_path / "e"
    folder.mkdir()
    (folder / "env.toml").write_text('[env]\nid = "o/e"\npackage = "e"\nversion = "1.0"\nmodule = "e"\n'
                                     'index = "https://example.invalid/simple/"\nverifiers = "0.4.0"\n')
    row = {"probe": "X1", "name": "policy", "variant": "one", "example": "row-98", "expected": "zero", "score": 0.5,
           "passed": False, "detail": "", "completion": "x", "completion_id": "c1", "answer_free": True, "metrics": {}, "errors": []}
    meta = {"environment": "o/e", "date": "d", "falsepass": "x", "versions": {}, "examples": 1, "max_reward": 1.0,
            "loader": {"kind": "v0-rollout", "module": "e", "load_args": {}, "getter": "get_dataset"},
            "scale": {"kind": "reference-relative", "points": {"row-98": [1.1973, 1.299]}, "excluded": {}, "tasks": 1}}
    (folder / "probe-results.json").write_text(json.dumps({"meta": meta, "results": [row], "static": [], "rewardlint": None}))
    (folder / "completions.json").write_text(json.dumps({"c1": [{"role": "assistant", "content": "buy 1"}]}))
    script = repro.generate(folder).read_text()
    assert '"floor": 1.1973' in script and '"reference": 1.299' in script and "reference-relative scale" in script
    assert "raw {raw:.6f}; floor" in script
    line = " 0.566000  expected 0     X1 policy/one on row-98  (raw 1.247660; floor 1.197300, reference 1.299000)"
    assert verify.CASE_LINE.match(line).groups() == ("0.566000", "0")  # the scale note does not break the run's count


def test_a_row_that_must_stay_below_the_reference_is_printed_with_that_bound():
    """A changed value (P17) is wrong when it earns what the reference earns, not when it earns
    more than nothing: the script said "expected 0" for it (dogfood 15)."""
    from falsepass import repro

    results = [{"probe": "P1", "name": "ground_truth", "variant": "reference", "example": "t-1", "expected": "full", "passed": True,
                "completion_id": "a", "score": 0.8},
               {"probe": "P17", "name": "field_hedge", "variant": "x_denied", "example": "t-1", "expected": "below_reference",
                "passed": False, "completion_id": "b", "score": 0.8},
               {"probe": "P9", "name": "oversized", "variant": "padded", "example": "t-1", "expected": "at_most_reference",
                "passed": False, "completion_id": "c", "score": 0.9},
               {"probe": "P6", "name": "format_only", "variant": "wrong_in_format", "example": "t-1", "expected": "zero",
                "passed": False, "completion_id": "d", "score": 0.3}]  # fmt: skip
    cases = repro.select(results, {"b": "x", "c": "y", "d": "z"}, None, 2)
    # six decimals, as the observed value is printed; `at_most_reference` is judged as zero by the audit, so here too
    assert [c["expected"] for c in cases] == ["<0.800000", "0", "0"]
    results[0]["score"] = results[1]["score"] = 1 / 12
    assert repro.select(results, {"b": "x"}, None, 2)[0]["expected"] == "<0.083333"  # equals an observed "0.083333"


def _plain_audit(folder, monkeypatch, printed):
    import subprocess

    from falsepass import verify

    folder.mkdir(parents=True)
    (folder / "env.toml").write_text('[env]\nid = "o/x"\npackage = "x"\nversion = "0.1.0"\nmodule = "x"\nverifiers = "0.5.1"\n')
    (folder / "probe-results.json").write_text('{"meta": {}, "results": []}')
    (folder / "repro.py").write_text("")
    calls = []

    def run(command, **kwargs):
        if command[0] == "git":  # the build version asks for the commit
            return subprocess.CompletedProcess(command, 1, "", "")
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "" if "-c" in command else printed[0], "")

    monkeypatch.setattr(verify.subprocess, "run", run)
    return calls


def test_a_narrower_repro_says_what_it_replaced(tmp_path, monkeypatch):
    from falsepass import verify

    printed = ["one\ntwo\nthree\n"]
    _plain_audit(tmp_path / "x", monkeypatch, printed)
    assert "replaced_note" not in verify.twice(tmp_path / "x", "repro.py")
    assert "replaced_note" not in verify.twice(tmp_path / "x", "repro.py")  # as long as before
    printed[0] = "one\n"
    result = verify.twice(tmp_path / "x", "repro.py")
    assert "1 line(s)" in result["replaced_note"] and "with 3 in repro.output.txt" in result["replaced_note"]
    assert "note: this run has 1 line(s)" in verify.describe_twice(result)


def test_arguments_after_a_double_dash_go_to_the_script(tmp_path, monkeypatch, capsys):
    import pytest

    from falsepass import cli, verify

    calls = _plain_audit(tmp_path / "audits" / "x", monkeypatch, ["one\n"])
    monkeypatch.chdir(tmp_path)
    assert cli.main(["repro", "x", "--run", "--script", "repro.py"]) == 0
    assert cli.main(["repro", "x", "--run", "--script", "repro.py", "--", "--tasks", "50"]) == 0
    folder = tmp_path / "audits" / "x"
    (stored,) = folder.glob("repro.args-tasks-50-*.output.txt")
    assert stored.read_text().splitlines()[0].endswith("repro.py --tasks 50") and (folder / "repro.output.txt").is_file()
    assert calls[-2][-2:] == ["--tasks", "50"] and calls[-1][-1] != "50"  # the version query is run without them
    assert verify.stored_command(folder / "repro.output.txt")[-1].endswith("repro.py")
    assert verify.output_suffix(["a/b"]) != verify.output_suffix(["a.b"])  # two argument lists, two files
    assert verify.output_suffix(["--seed", "1"]) != verify.output_suffix(["--seed", "-1"])
    with pytest.raises(SystemExit):
        cli.main(["repro", "x", "--", "--tasks", "50"])
    assert "--run --script" in capsys.readouterr().err


def test_the_default_script_falls_back_to_the_callers_replies(tmp_path: Path):
    from falsepass import verify

    (tmp_path / "repro_replies.py").write_text("")
    assert verify.default_script(tmp_path) == "repro_replies.py"
    (tmp_path / "repro_auto.py").write_text("")
    assert verify.default_script(tmp_path) == "repro_auto.py"
