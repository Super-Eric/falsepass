"""`falsepass overview --by-probe`: which rows failed where, over audits on disk."""

import json
from pathlib import Path

from falsepass.cli import main as cli


def audit(root: Path, name: str, rows: list[tuple[str, str, str, float, bool]], replies: dict[str, list[tuple[str, str]]] | None = None) -> None:
    folder = root / "audits" / name
    (folder / "replies").mkdir(parents=True)
    results = [{"probe": p, "name": "probe", "variant": v, "example": "t1", "expected": e, "score": s, "passed": ok, "errors": [], "metrics": {}} for p, v, e, s, ok in rows]
    meta = {"environment": name, "date": "2026-12-31", "falsepass": "x", "examples": 1, "max_reward": 1.0, "versions": {}}
    if rows:
        (folder / "probe-results.json").write_text(json.dumps({"meta": meta, "results": results}))
    for file, found in (replies or {}).items():
        scored = [{"task": "t1", "name": n, "outcome": o, "score": 1.0} for n, o in found]
        (folder / "replies" / f"{file}.json").write_text(json.dumps({"rows": scored}))


def view(capsys, *more: str) -> dict:
    assert cli(["overview", "--by-probe", "--json", *more]) == 0
    return json.loads(capsys.readouterr().out)


def test_failing_rows_are_grouped_by_probe_over_all_audits(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    audit(tmp_path, "one", [("P1", "a", "zero", 1.0, False), ("P1", "b", "zero", 0.0, True), ("P2", "c", "full", 0.0, False)])
    audit(tmp_path, "two", [("P1", "a", "zero", 1.0, False)], {"latest": [("x", "false_pass")], "mine": [("x", "false_pass"), ("y", "agrees"), ("w", "same_as_reference")]})
    audit(tmp_path, "three", [], {"latest": [("z", "false_fail")]})
    (tmp_path / "audits" / "notes").mkdir()
    found = view(capsys)
    assert [a["audit"] for a in found["audits"]] == ["one", "three", "two"]
    assert [(g["probe"], [(a["audit"], a["failed"], a["runs"]) for a in g["audits"]]) for g in found["failing"]] == [
        ("P1", [("one", 1, 2), ("two", 1, 1)]), ("P2", [("one", 1, 1)])]  # fmt: skip
    replies = {a["audit"]: a["replies"] for a in found["audits"] if "replies" in a}
    assert replies["two"]["scored"] == 3 and [d["name"] for d in replies["two"]["disagreements"]] == ["x", "w"]  # latest.json is the same run again
    assert replies["three"]["outcomes"] == {"false_fail": 1}
    assert [a["audit"] for a in view(capsys, "two")["audits"]] == ["two"]
    assert cli(["overview", "--by-probe"]) == 0 and "P1 probe (expected zero): 2 audits" in capsys.readouterr().out
    assert cli(["overview", "--by-probe", "four"]) == 2 and "no such audit" in capsys.readouterr().err
