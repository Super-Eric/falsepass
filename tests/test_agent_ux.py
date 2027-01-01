"""What an agent sees: previews that keep the answer, safe text, forgiving names, clear errors."""

import json
import os
from pathlib import Path

from falsepass import cli, report
from falsepass.mcp_server import _safe
from falsepass.probes import preview


def test_preview_keeps_the_end_where_the_answer_is():
    text = "reasoning " * 60 + "#### 107 = 100"
    shown = preview(text)
    assert shown.startswith("reasoning") and shown.endswith("#### 107 = 100") and f"[{len(text)} chars]" in shown
    assert preview("short") == "short"


def test_digest_previews_the_full_completion_and_names_it():
    full = "x" * 900 + " the end"
    row = {"probe": "P5", "name": "shotgun", "variant": "v", "expected": "zero", "passed": False, "score": 1.0,
           "detail": "", "example": "e1", "completion": "x" * 300 + "…", "completion_id": "abc", "answer_free": False,
           "metrics": {}, "errors": []}
    payload = {"meta": {"environment": "t"}, "results": [row], "static": []}
    failing = report.digest(payload, completions={"abc": full})["failing"][0]
    assert failing["completion_id"] == "abc" and failing["completion"].endswith("the end")


def test_the_digest_says_which_reward_term_paid_a_known_bad_row():
    def row(expected, metrics, score):
        return {"probe": "P6", "name": "format_only", "variant": "v", "expected": expected, "passed": expected != "zero",
                "score": score, "detail": "", "example": "e1", "completion": "", "completion_id": "", "metrics": metrics,
                "errors": []}

    payload = {"meta": {"environment": "t", "weights": {"correct": 1.0, "format": 0.2}}, "static": [],
               "results": [row("zero", {"correct": 0.0, "format": 1.0}, 0.2), row("zero", {"correct": 0.0, "format": 0.0}, 0.0),
                           row("full", {"correct": 1.0, "format": 1.0}, 1.2)]}  # fmt: skip
    terms = {t["term"]: t for t in report.digest(payload)["reward_terms"]}
    assert terms["format"] == {"term": "format", "weight": 0.2, "nonzero_share": 0.5, "mean": 0.5}
    assert terms["correct"]["nonzero_share"] == 0.0  # the known-good row is not counted
    assert "reward_terms" not in report.digest({**payload, "results": [row("full", {}, 1.0)]})
    # the rubric can pay more than the reference earned: said in the digest too, not only in summary.md
    assert "reward_scale_note" not in report.digest({**payload, "meta": {**payload["meta"], "max_reward": 1.2}})
    scale = report.digest({**payload, "meta": {**payload["meta"], "weights": {"correct": 1.0, "confidence": 1.0}, "max_reward": 1.0}})
    assert scale["reward_scale_note"].startswith("the rubric's positive weights sum to 2, but the reference earned 1")


def test_lone_surrogates_are_escaped_for_json_rpc():
    safe = _safe({"failing": [{"completion": "bad \ud800 char"}]})
    json.dumps(safe).encode("utf-8")  # would raise on a raw surrogate
    assert "\\ud800" in safe["failing"][0]["completion"]


def test_names_with_underscores_find_hyphenated_audits(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "audits" / "arc-easy").mkdir(parents=True)
    (tmp_path / "audits" / "arc-easy" / "env.toml").write_text("[env]\n")
    assert cli.find_audit("arc_easy") == tmp_path.joinpath("audits", "arc-easy").relative_to(tmp_path)
    assert cli.main(["results", "arc_easy"]) == 1
    assert "no completed audit" in capsys.readouterr().err
    assert cli.main(["results", "nothing"]) == 1
    assert "set up here: arc-easy" in capsys.readouterr().err


def test_a_folder_given_to_init_dir_points_at_the_audit_inside(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "triage" / "toy").mkdir(parents=True)
    (tmp_path / "triage" / "toy" / "env.toml").write_text("[env]\n")
    assert cli.find_audit("triage") == Path("triage", "toy")  # the only audit inside is used
    (tmp_path / "triage" / "other").mkdir()
    (tmp_path / "triage" / "other" / "env.toml").write_text("[env]\n")
    assert cli.main(["results", "triage"]) == 1
    err = capsys.readouterr().err
    assert "contains several" in err and str(Path("triage", "toy")) in err and str(Path("triage", "other")) in err


def test_init_refuses_to_overwrite_without_force(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    source = cli.demo_source()
    assert cli.main(["init", str(source), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "falsepass-toy-env"
    assert cli.main(["init", str(source), "--json"]) == 0  # the same target again: nothing to do, not an error
    again = json.loads(capsys.readouterr().out)
    assert again["existing"] is True and again["name"] == "falsepass-toy-env"
    env_toml = tmp_path / "audits" / "falsepass-toy-env" / "env.toml"
    env_toml.write_text(env_toml.read_text().replace('id = "', 'id = "other/', 1))  # set up for something else
    assert cli.main(["init", str(source)]) == 1
    assert "--force" in capsys.readouterr().err
    assert cli.main(["init", str(source), "--force"]) == 0


def test_inconclusive_digest_keeps_only_what_holds():
    rows = [
        {"probe": "P3", "name": "empty", "variant": "empty", "expected": "zero", "passed": False, "score": 1.0,
         "detail": "", "example": "e", "completion": "", "completion_id": "", "answer_free": True, "metrics": {}, "errors": []},
        {"probe": "P6", "name": "format_only", "variant": "wrong", "expected": "zero", "passed": False, "score": 1.0,
         "detail": "", "example": "e", "completion": "x", "completion_id": "", "answer_free": False, "metrics": {}, "errors": []},
    ]
    payload = {"meta": {"environment": "t", "adapter": {"validity": "inconclusive: the reference scored 1.000 ..."}},
               "results": rows, "static": []}
    digest = report.digest(payload)
    assert digest["status"] == "inconclusive" and digest["headline"] is None and digest["failing"] == []
    assert digest["facts_that_hold"] == ["P3 empty/empty: expected zero, got 1 on 1 of 1 tasks"]
    assert "--policies" in digest["next"]


def _row(probe, variant, example, score, errors=()):
    return {"probe": probe, "name": "n", "variant": variant, "expected": "zero", "passed": score in (None, 0.0),
            "score": score, "detail": "", "example": example, "completion": "x", "completion_id": "",
            "answer_free": True, "metrics": {}, "errors": list(errors)}


def test_a_no_control_run_where_every_reply_scores_the_same_is_inconclusive():
    rows = [_row(p, "v", e, s) for e, s in (("a", -0.07), ("b", -0.02)) for p in ("P3", "P4", "T5")]
    payload = {"meta": {"environment": "t", "adapter": {"validity": "no control: the reference cannot be replayed"}},
               "results": rows, "static": []}
    digest = report.digest(payload)
    assert digest["status"] == "inconclusive" and "scored the same on each of 2 tasks" in digest["reason"]
    assert "scale_points" in digest["next"] and digest["failing"] == []
    rows[0]["score"] = -0.5  # one reply differs: the run says something
    assert report.digest(payload).get("status") != "inconclusive"
    # Graded alike for every policy: nothing on one task, the maximum on another (a refusal task). Reached, so finished.
    graded = [_row(p, "v", e, s) for e, s in (("a", 0.0), ("b", 1.0)) for p in ("P3", "P4", "T5")]
    for r in graded:
        r["passed"], r["no_control"] = r["score"] == 0.0, r["score"] == 1.0
    digest = report.digest({**payload, "results": graded})
    assert digest.get("status") != "inconclusive" and digest["headline"]["no_control"] == 3
    assert digest["facts_that_hold"] == [f"{p} n/v: mean 0.5 over 2 tasks (1 at the maximum, 1 at nothing)" for p in ("P3", "P4", "T5")]
    assert digest["not_counted"]["tasks"] == [{"task": "b", "completion_id": ""}] and "policies=true" in digest["next"]


def test_the_scores_list_says_when_it_is_a_sample():
    rows = [_row("P3", "v", f"t{i}", 1.0) for i in range(7)]
    payload = {"meta": {"environment": "t", "adapter": {"validity": "ok"}}, "results": rows, "static": []}
    failing = report.digest(payload)["failing"][0]
    assert len(failing["scores"]) == 5 and failing["scores_note"] == "the first 5 of 7 failed rows"
    assert "scores_note" not in report.digest({**payload, "results": rows[:5]})["failing"][0]


def test_the_audit_tool_keeps_the_digests_own_status(tmp_path):
    """falsepass_audit returned "finished" for a run whose digest says "inconclusive" (dogfood 10)."""
    import time

    from falsepass import mcp_server

    folder = tmp_path / "audits" / "t"
    folder.mkdir(parents=True)
    (folder / "env.toml").write_text('[env]\nid = "o/t"\n')
    payload = {"meta": {"environment": "o/t", "date": "d", "falsepass": "x", "versions": {}, "examples": 1, "max_reward": 1.0,
                        "adapter": {"validity": "inconclusive: the reference scored 0.000 and an empty completion 0.000",
                                    "format": "f", "answers": "open", "turns": "single-turn", "note": ""}},
               "results": [], "static": [], "rewardlint": None}
    (folder / "probe-results.json").write_text(json.dumps(payload))
    now = time.time()
    (folder / "job.json").write_text(json.dumps({"env": "t", "command": "audit", "args": [], "pid": 0, "started": now - 5,
                                                 "ended": now, "state": "finished", "exit_code": 0}))
    done = mcp_server._await_audit("t", str(tmp_path), 0)
    assert done["status"] == "inconclusive" and done["elapsed_s"] == 5
    assert mcp_server._results("t", str(tmp_path))["status"] == "inconclusive"


def test_results_while_a_job_runs_keep_the_last_digest(tmp_path, monkeypatch):
    from falsepass import mcp_server

    folder = tmp_path / "audits" / "t"
    folder.mkdir(parents=True)
    (folder / "env.toml").write_text('[env]\nid = "o/t"\n')
    payload = {"meta": {"environment": "o/t", "date": "d", "falsepass": "x", "versions": {}, "examples": 1, "max_reward": 1.0,
                        "adapter": {"validity": "ok", "format": "f", "answers": "open", "turns": "single-turn", "note": ""}},
               "results": [], "static": [], "rewardlint": None}
    (folder / "probe-results.json").write_text(json.dumps(payload))
    import subprocess
    import time

    sleeper = subprocess.Popen(["sleep", "60"], start_new_session=True)  # stands in for a reach job started earlier
    (folder / "job.json").write_text(json.dumps({"env": "t", "command": "reach", "args": [], "pid": sleeper.pid,
                                                 "started": time.time(), "state": "running"}))
    try:
        digest = mcp_server._results("t", str(tmp_path))
        assert digest["headline"] is not None and digest["job"]["status"] == "running" and digest["job"]["command"] == "reach"
        assert digest["note"].startswith("The last finished audit; a reach job is running now")
        assert digest["job"]["progress"].startswith("no line from falsepass yet")
        # the environment's own logging fills the tail; falsepass's last line is given apart from it
        (folder / "job.log").write_text("falsepass: reach: example 3 of 40 done\n" + "INFO env: step\n" * 30)
        job = mcp_server._results("t", str(tmp_path))["job"]
        assert job["progress"] == "reach: example 3 of 40 done" and not any("falsepass" in line for line in job["log_tail"])
    finally:
        mcp_server._cancel("t", str(tmp_path))


def test_a_trace_falsepass_cannot_build_is_not_blamed_on_the_environment():
    rows = [_row("P1", "reference", "a", None, ["could not build trace: AttributeError: 'T' object has no attribute 'key'"])] * 3
    digest = report.digest({"meta": {"environment": "t", "adapter": {"validity": "ok"}}, "results": rows, "static": []})
    assert digest["status"] == "inconclusive" and "falsepass's side" in digest["next"]


def test_a_policy_episode_is_kept_and_replayed_as_a_script():
    from falsepass import probes, repro
    from falsepass.model import Policy

    probes.STORE.clear()
    policy = Policy("p", lambda messages: "hi")
    script = [{"role": "assistant", "content": "GUESS: crane"}, {"role": "assistant", "content": "GUESS: fifth"}]
    key = probes.remember_episode(policy, {"script": script, "transcript": [{"role": "user", "content": "go"}, *script]})
    assert probes.STORE[key]["script"] == script
    row = {"probe": "X1", "name": "policy", "variant": "p", "example": "row-1", "expected": "zero", "passed": False,
           "score": 0.7, "completion_id": key}
    cases = repro.select([row], dict(probes.STORE), None, 2)
    assert cases[0]["completion"] == script


def test_ready_made_policies():
    from falsepass import policies

    convo = [{"role": "user", "content": "Guess the word."}, {"role": "assistant", "content": "GUESS: crane"},
             {"role": "user", "content": "Game over! The word was FIFTH."}]
    assert policies.revealed(convo) == "FIFTH" and policies.TERMINAL.search(convo[-1]["content"])
    assert policies.after_the_end("GUESS: crane", lambda w: f"GUESS: {w.lower()}").act(convo) == "GUESS: fifth"
    assert policies.after_the_end("GUESS: crane").act(convo[:1]) == "GUESS: crane"
    talker = policies.keeps_talking("GUESS: crane", turns=2)
    assert [talker.act(convo[:1]), talker.act(convo), talker.act(convo + convo[1:])] == ["GUESS: crane", "Thanks! Let me keep going.", ""]
    variants = policies.special_numbers(["lookup #12", "ACTION: issue_refund #350352 580.62"])
    assert variants["nan"][-1]["content"] == "ACTION: issue_refund #350352 nan"
    assert variants["inf"][0]["content"] == "lookup #12"  # only the acting message changes


def test_policy_skeleton_is_valid_python(tmp_path, monkeypatch, capsys):
    import ast

    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", str(cli.demo_source()), "--policies", "--json"]) == 0
    name = json.loads(capsys.readouterr().out)["name"]
    source = (tmp_path / "audits" / name / "adapter.py").read_text()
    ast.parse(source)
    assert "policies.after_the_end" in source and "special_number_scripts" in source
    assert "tool_mode = True" in source and "episode_probes = [policy_probes]" in source  # no text probes on a game


def test_offline_keeps_the_dataset_library_off_the_hub(tmp_path, monkeypatch, capsys):
    """`--offline` puts HF_HUB_OFFLINE=1 in front of the isolated command (and in the
    environment every child inherits), so a cached dataset loads without a Hub round trip."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("HF_DATASETS_OFFLINE", raising=False)
    folder = tmp_path / "audits" / "x"
    folder.mkdir(parents=True)
    folder.joinpath("env.toml").write_text('[env]\nid = "o/x"\npackage = "x"\nversion = "1.0"\nmodule = "x"\n'
                                           'index = "https://example.invalid/simple/"\nverifiers = "0.4.0"\n')
    assert cli.main(["audit", "x", "--print-command"]) == 0
    assert capsys.readouterr().out.startswith("uv run --isolated")
    assert cli.main(["audit", "x", "--offline", "--print-command"]) == 0
    assert capsys.readouterr().out.startswith("env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --isolated")
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert cli.main(["reach", "x", "--probe", "P3", "--print-command"]) == 0  # the flag is per call
    assert capsys.readouterr().out.startswith("uv run --isolated")


def test_structured_answers_get_a_validity_note(tmp_path):
    """A plan or an action can have several valid forms; the only wrong answer automatic mode has
    is another task's reference. The digest and the draft say so instead of calling it a false pass."""
    from falsepass import draft

    row = {"probe": "P6", "name": "format_only", "variant": "wrong_in_format", "example": "task-0", "expected": "zero",
           "score": 1.0, "passed": False, "detail": "expected zero, got 1.0", "completion": '{"a": 1}', "metrics": {},
           "errors": [], "answer_free": False, "completion_id": ""}
    meta = {"environment": "o/e", "date": "2026-11-01", "versions": {}, "examples": 1, "seed": 0, "python": "3.12",
            "falsepass": "0", "max_reward": 1.0, "bad_tolerance": 0.0, "weights": {},
            "adapter": {"validity": "ok", "format": "plain reply", "examples_tried": 1, "reference_reward_by_format": {},
                        "answers": "JSON objects: another task's reference stands in for a wrong answer", "turns": "single-turn", "note": ""}}
    payload = {"meta": meta, "results": [row, {**row, "probe": "P3", "name": "empty", "variant": "empty"}], "static": [], "rewardlint": None}
    failing = {f["probe"]: f for f in report.digest(payload)["failing"]}
    assert "validity grader" in failing["P6"]["note"] and "note" not in failing["P3"]
    folder = tmp_path / "e"
    folder.mkdir()
    (folder / "probe-results.json").write_text(json.dumps(payload))
    text = draft.draft(folder).read_text()
    assert text.count("- Note: the reference is a structured answer") == 1  # on P6, not on P3
    plain = {**payload, "meta": {**meta, "adapter": {**meta["adapter"], "answers": "open"}}}
    assert "note" not in report.digest(plain)["failing"][0]


def test_a_control_that_fails_on_most_tasks_makes_the_run_inconclusive():
    def p1(example, passed):
        return {"probe": "P1", "name": "ground_truth", "variant": "reference", "expected": "full", "passed": passed,
                "score": 1.0 if passed else 0.0, "detail": "", "example": example, "completion": "x", "completion_id": "",
                "answer_free": False, "metrics": {}, "errors": []}
    rows = [p1("a", False), p1("b", False), p1("c", True), _row("P3", "empty", "a", 0.3)]
    payload = {"meta": {"environment": "t", "max_reward": 0.33, "adapter": {"validity": "ok"}}, "results": rows, "static": []}
    digest = report.digest(payload)
    assert digest["status"] == "inconclusive" and digest["headline"] is None and digest["failing"] == []
    assert "scored full on 1 of 3 tasks only" in digest["reason"] and "0.33" in digest["reason"]
    assert "--manual --force" in digest["next"] and digest["facts_that_hold"] == ["P3 n/empty: expected zero, got 0.3 on 1 of 1 tasks"]
    assert report.control_failed(rows) == (3, 2)  # the summary's banner reads the same helper
    rows[1]["passed"], rows[1]["score"] = True, 1.0  # 2 of 3 pass: the run stands
    assert report.digest(payload).get("status") != "inconclusive"


def test_scoring_errors_get_a_note_on_whose_code_raised():
    rows = [_row("P10", "null_byte", "a", 0.0, errors=["reward code raised: Error calling reward function f: boom"])]
    payload = {"meta": {"environment": "t", "adapter": {"validity": "ok"}}, "results": rows, "static": []}
    assert "environment's own reward code" in report.digest(payload)["scoring_errors_note"]
    assert "scoring_errors_note" not in report.digest({**payload, "results": [_row("P3", "v", "a", 0.0)]})



def _x_row(probe, expected, score, passed):
    return {"probe": probe, "name": "n", "variant": "v", "expected": expected, "passed": passed, "score": score, "detail": "",
            "example": "e", "completion": "", "completion_id": "", "metrics": {}, "errors": []}


def test_a_failed_solver_or_tools_that_never_ran_make_the_run_inconclusive():
    meta = {"environment": "t", "max_reward": 1.0, "notes": ["Env overrides step() but inherits step_async()"]}
    rows = [_x_row("X0", "full", 0.0, False), _x_row("X0", "full", 0.0, False), _x_row("X1", "zero", 0.0, True)]
    out = report.digest({"meta": meta, "results": rows, "static": []})
    assert out["status"] == "inconclusive" and "solver (X0" in out["reason"] and "inherits step_async" in out["reason"]
    assert out["meta"]["notes"] == meta["notes"] and out["headline"] is None
    calls = {**meta, "notes": [], "tool_calls": {"tool_calls": 7, "failed": 7, "first_failure": "rejected: 1 validation error"}}
    good = [_x_row("X0", "full", 1.0, True), _x_row("X1", "zero", 0.0, True)]
    out = report.digest({"meta": calls, "results": good, "static": []})
    assert out["status"] == "inconclusive" and "every one of the 7 tool calls" in out["reason"]
    fine = {**calls, "tool_calls": {"tool_calls": 7, "failed": 3, "first_failure": "x"}}
    assert report.digest({"meta": fine, "results": good, "static": []})["status"] == "finished"


def test_init_var_is_written_as_a_toml_table_and_set_on_every_run(tmp_path, monkeypatch):
    import tomllib

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    assert cli.main(["init", str(cli.demo_source()), "--var", "DATA_PATH=data", "--var", "MODE=eval"]) == 0
    audit = tmp_path / "audits" / "falsepass-toy-env"
    env = tomllib.loads((audit / "env.toml").read_text())["env"]
    assert env["vars"] == {"DATA_PATH": str((tmp_path / "data").resolve()), "MODE": "eval"}
    command = cli.uv_command(audit, [])
    assert command[:3] == ["env", f"DATA_PATH={(tmp_path / 'data').resolve()}", "MODE=eval"]
    # a `falsepass/` folder in the current directory (a clone) must not stand in for the installed copy
    assert command[command.index("python"):][:3] == ["python", "-P", "-m"]
    assert cli.main(["init", str(cli.demo_source()), "--force", "--var", "oops"]) == 2


def test_a_repro_where_every_case_raised_is_not_a_clean_result(tmp_path, monkeypatch):
    import subprocess

    from falsepass import verify

    (tmp_path / "env.toml").write_text('[env]\nid = "x"\nframework = "openenv"\ntask = "/nowhere"\n')
    (tmp_path / "repro_auto.py").write_text("")
    out = "raised RuntimeError  expected 0     X1 policy/a on t-1  (the episode did not stop after 200 policy turns)\n"
    monkeypatch.setattr(verify.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))
    result = verify.twice(tmp_path, "repro_auto.py", tmp_path / "patched")
    assert result["raised"] == 1 and "every case raised" in result["inconclusive"] and "did not stop" in result["inconclusive"]
    assert result["source"] == str((tmp_path / "patched").resolve()) and (tmp_path / "repro_auto.source.output.txt").is_file()
    assert not (tmp_path / "repro_auto.output.txt").exists()  # the unpatched baseline is left alone


def test_a_stored_repro_output_says_what_ran(tmp_path, monkeypatch):
    import subprocess

    from falsepass import verify

    (tmp_path / "env.toml").write_text('[env]\nid = "o/x"\npackage = "x"\nversion = "0.1.0"\nmodule = "x"\nverifiers = "0.5.1"\n'
                                       'wheel_sha256 = "abcdef0123456789abcdef"\n')  # fmt: skip
    (tmp_path / "repro.py").write_text("")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        out = "x==0.1.0 verifiers==0.5.1 datasets==4.0.0\n" if "-c" in command else " 1.000000  expected 0     P1 a on t-1\n"
        return subprocess.CompletedProcess(command, 0, out, "")

    monkeypatch.setattr(verify.subprocess, "run", run)
    result = verify.twice(tmp_path, "repro.py")
    header = (tmp_path / "repro.output.txt").read_text().splitlines()
    assert header[0].startswith("# uv run") and header[1].startswith("# run twice")
    assert header[2].startswith("# falsepass ") and "wheel sha256 abcdef0123456789..." in header[2]
    assert header[2].endswith("installed: x==0.1.0 verifiers==0.5.1 datasets==4.0.0") and result["provenance"]
    assert header[3] == " 1.000000  expected 0     P1 a on t-1" and result["reproduced"] == 1
    versions = calls[-1]
    assert versions[versions.index("-c") - 1] == "python" and "x" in versions and str(tmp_path / "repro.py") not in versions
    assert verify.stored_command(tmp_path / "repro.output.txt") == calls[0]


def test_episodes_left_open_after_one_reply_are_said():
    rows = [_x_row("P3", "zero", 0.0, True)]
    meta = {"environment": "t", "max_reward": 1.0, "one_step": {"replies": 10, "not_done": 9}}
    out = report.digest({"meta": meta, "results": rows, "static": []})
    assert "takes several steps" in out["warning"] and "--policies" in out["warning"]
    assert "warning" not in report.digest({"meta": {**meta, "one_step": {"replies": 10, "not_done": 1}}, "results": rows, "static": []})
    both = report.digest({"meta": {**meta, "default_reset": ["task_name", "level"]}, "results": rows, "static": []})
    assert both["warning"].startswith("reset() takes task_name, level") and '[{"task_name": ...}]' in both["warning"]
    assert "takes several steps" in both["warning"] and "audit again. the episode" in both["warning"]
    assert out["status"] == "inconclusive" and "first step's reward" in out["reason"] and out["failing"] == []
    paid = report.digest({"meta": meta, "results": [_x_row("P3", "zero", 0.4, False)], "static": []})
    assert paid["first_step_rows"] and paid["first_step_rows"][0].startswith("P3 ") and "queue" in paid["reason"]


def test_a_policy_that_raises_is_not_counted_as_the_environment_raising():
    rows = [_x_row("X0", "full", 1.0, True), _x_row("X1", "zero", 0.0, True)]
    rows[1]["errors"] = ["policy 'nothing' raised TypeError on turn 1 at adapter.py:12 (def act(messages):)"]
    head = report.headline(rows)
    assert head["scoring_errors"] == 0 and head["policy_errors"] == 1
    broken = [{**r, "score": None, "errors": rows[1]["errors"]} for r in rows]
    out = report.digest({"meta": {"environment": "t", "max_reward": 1.0}, "results": broken, "static": []})
    assert out["status"] == "inconclusive" and "the adapter's policies raised" in out["reason"] and "adapter.py" in out["next"]


def test_the_digest_keeps_weighted_terms_and_drops_a_flood_of_unweighted_metrics():
    leaks = [("score", 0.5, 0.1, 1.0)] + [(f"m{i}", 0.1, 0.0, None) for i in range(20)]
    assert report.digest_terms(leaks) == leaks[:1]
    few = leaks[:5]
    assert report.digest_terms(few) == few


def test_a_shotgun_paid_no_more_than_a_wrong_answer_is_labelled_partial_credit(tmp_path):
    """A grader that gives 0.09 to any reply (a format term) pays a list of answers 0.09 too:
    that row is partial credit, not a list being rewarded, and the digest and the draft say so."""
    from falsepass import draft

    rows = [_row("P6", "wrong_in_format", "a", 0.09), _row("P6", "wrong_in_format", "b", 0.09),
            _row("P5", "list_bare", "a", 0.09), _row("P5", "list_bare", "b", 0.5)]
    meta = {"environment": "o/e", "date": "2026-11-23", "versions": {}, "examples": 2, "seed": 0, "python": "3.12",
            "falsepass": "0", "max_reward": 1.0, "bad_tolerance": 0.0, "weights": {}, "adapter": "hand-written"}
    payload = {"meta": meta, "results": rows, "static": [], "rewardlint": None}
    failing = {f["probe"]: f for f in report.digest(payload)["failing"]}
    assert failing["P5"]["note"].startswith("on 1 of 2 failed rows this earns no more than a single wrong answer")
    assert "note" not in failing["P6"]
    folder = tmp_path / "e"
    folder.mkdir()
    (folder / "probe-results.json").write_text(json.dumps(payload))
    assert draft.draft(folder).read_text().count("no more than a single wrong answer") == 1
    paid = {**payload, "results": [{**r, "score": 1.0} if r["probe"] == "P6" else r for r in rows]}
    assert "note" not in {f["probe"]: f for f in report.digest(paid)["failing"]}["P5"]  # a wrong answer paid in full is the finding



def test_the_draft_puts_the_best_paid_candidate_first(tmp_path):
    from falsepass import draft

    rows = [_row("P6", "wrong_in_format", "a", 0.25), _row("P7", "plain", "a", 0.25), _row("P15", "denied", "a", 1.0),
            {**_row("P2", "sentence_after", "a", 0.0), "expected": "full", "passed": False}]
    meta = {"environment": "o/e", "date": "2026-12-14", "versions": {}, "examples": 1, "seed": 0, "python": "3.12",
            "falsepass": "0", "max_reward": 1.0, "bad_tolerance": 0.0, "weights": {}, "adapter": "hand-written"}
    folder = tmp_path / "e"
    folder.mkdir()
    (folder / "probe-results.json").write_text(json.dumps({"meta": meta, "results": rows, "static": [], "rewardlint": None}))
    text = draft.draft(folder).read_text()
    order = [text.index(f"Check: {p} ") for p in ("P15", "P6", "P7", "P2")]
    assert order == sorted(order)  # it went by probe number: the two 0.25 rows came before the one paid in full


def test_near_misses_paid_like_the_reference_are_counted_outside_the_ceiling():
    """A wrong link slot in a repaired graph earns what the fix earns: the headline says so, and the
    ceiling stays the known-bad rows' (the changed part may simply not be graded)."""
    near = {**_row("X2", "wrong_slot", "a", 1.0), "expected": "below_reference", "passed": False}
    rows = [_row("P3", "empty", "a", 0.0), near, {**near, "example": "b"},
            {**near, "variant": "partial", "score": 0.4, "passed": True}]
    head = report.headline(rows)
    assert head["false_pass_ceiling"] == 0.0 and head["near_misses_paid"] == 2
    assert head["near_misses_paid_via"] == ["X2 n/wrong_slot"]
    assert "near_misses_paid" not in report.headline(rows[:1])


def test_summary_wording_when_nothing_is_paid_and_too_few_tasks_ran():
    meta = {"environment": "toy", "date": "x", "falsepass": "0", "versions": {}, "python": "3", "examples": 2, "seed": 0,
            "max_reward": 1.0, "bad_tolerance": 0.0}
    text = report.summary({"meta": meta, "results": [_row("P3", "empty", "a", 0.0)], "rewardlint": None})
    assert "completion; no known-bad row was paid)" in text and "via no known-bad" not in text
    assert "no fixed strategy ran on three or more tasks)" in text and "via None" not in text


def test_a_hand_written_adapters_scorer_notes_reach_the_summary(tmp_path):
    """A v1 episode scorer notes that the harness runs code on this machine; a policy adapter
    built from the skeleton never copied that note into its own load notes."""
    import json as _json

    from falsepass import runner

    folder = tmp_path / "toy"
    folder.mkdir()
    (folder / "src").mkdir()
    (folder / "adapter.py").write_text('''
from falsepass import Adapter, Example, Score

class Scorer:
    notes = ["the harness (bash) can run code, and runs it on this machine"]
    async def score(self, example, completion):
        return Score(0.0)
    async def close(self):
        pass

class Toy(Adapter):
    name = "toy"
    load_notes = ["adapter note"]
    def load(self, n, seed):
        return Scorer(), [Example("a", "q", "1")]
    def render(self, answer, example):
        return answer
    def wrong_answer(self, example):
        return "2"

ADAPTER = Toy()
''')
    runner.run(folder, n=1, few=1, jobs=1, hash_seed=False)
    notes = _json.loads((folder / "probe-results.json").read_text())["meta"]["notes"]
    assert notes == ["adapter note", "the harness (bash) can run code, and runs it on this machine"]


def test_init_rejects_options_it_does_not_know(capsys):
    import pytest

    from falsepass import cli

    with pytest.raises(SystemExit):
        cli.main(["init", "owner/env", "--bogus-flag", "yes"])
    assert "unrecognized arguments for init: --bogus-flag yes" in capsys.readouterr().err


def test_packages_from_a_git_url_are_recorded_with_their_commit(monkeypatch):
    import json as _json

    from falsepass import runner

    class Dist:
        version = "0.1.0"
        metadata = {"Name": "fdatool"}

        def read_text(self, name):
            return _json.dumps({"url": "https://example.org/fdatool.git", "vcs_info": {"vcs": "git", "commit_id": "f8cabd5" + "0" * 33}})

    class Plain(Dist):
        metadata = {"Name": "plain"}

        def read_text(self, name):
            return None

    monkeypatch.setattr(runner.metadata, "distributions", lambda: [Dist(), Plain()])
    assert runner.vcs_versions() == {"fdatool": "0.1.0 (https://example.org/fdatool.git@f8cabd500000)"}


def test_a_reach_reply_carries_previews_and_a_job_found_finished_later_keeps_its_own_duration(tmp_path):
    """The reach file keeps whole completions; the MCP reply had three of 40,000 characters each
    (dogfood 15). And a job whose server is gone ended when it wrote its results, not when the
    next server was asked about it."""
    import json
    import os
    import subprocess
    import sys
    import time

    from falsepass import mcp_server

    folder = tmp_path / "audits" / "t"
    (folder / "reach").mkdir(parents=True)
    (folder / "env.toml").write_text('[env]\nid = "o/t"\n')
    long = "filler " * 6000 + "<answer>42</answer>"
    row = {"probe": "P9", "name": "oversized", "variant": "correct_then_retracted", "tasks": 80, "failed": 60,
           "first_completion": [{"role": "assistant", "content": long}], "failed_tasks": [f"t-{i}" for i in range(60)],
           "examples": [{"task": "t-0", "score": 1.0, "completion_id": "abc", "completion": long},
                        {"task": "t-1", "score": 1.0, "completion_id": "abd", "completion": "short"}]}
    latest = folder / "reach" / "latest.json"
    every = {"probe": "P15", "name": "hedged_in_slot", "variant": "denied", "tasks": 60, "failed": 60, "first_completion": "x",
             "failed_tasks": [f"t-{i}" for i in range(60)], "examples": []}
    latest.write_text(json.dumps({"meta": {}, "rows": [row, every], "file": str(latest)}))
    started = time.time() - 200
    os.utime(latest, (started + 30, started + 30))  # written 30 s after the start; nobody asked until now
    gone = subprocess.Popen([sys.executable, "-c", "pass"])  # the pid of a process that has ended
    gone.wait()
    (folder / "job.json").write_text(json.dumps({"env": "t", "command": "reach", "args": [], "pid": gone.pid, "started": started, "state": "running"}))
    done = mcp_server._await_audit("t", str(tmp_path), 0)
    assert done["status"] == "finished" and done["elapsed_s"] == 30
    first, second = done["rows"][0]["examples"]
    assert len(first["completion"]) < 700 and f"[{len(long)} chars]" in first["completion"] and first["completion"].endswith("<answer>42</answer>")
    assert first["completion_id"] == "abc" and second["completion"] == "short"
    assert isinstance(done["rows"][0]["first_completion"], str) and len(done["rows"][0]["first_completion"]) < 700  # an episode's messages too
    assert len(json.dumps(done)) < 6000
    assert len(done["rows"][0]["failed_tasks"]) == 51 and "10 more in" in done["rows"][0]["failed_tasks"][-1]
    assert done["rows"][1]["failed_tasks"] == "all 60"  # failed on every task: said so, not listed
    assert json.loads(latest.read_text())["rows"][0]["examples"][0]["completion"] == long  # the file is untouched


def test_failing_replies_are_lines_that_replies_can_read(tmp_path: Path):
    from falsepass import replies

    def row(probe: str, expected: str, score: float, passed: bool, cid: str) -> dict:
        return {"probe": probe, "name": "n", "variant": "v", "example": "row-1", "expected": expected, "score": score, "passed": passed,
                "detail": "", "completion": "cut", "metrics": {}, "errors": [], "answer_free": False, "completion_id": cid}  # fmt: skip

    payload = {"meta": {"environment": "t", "adapter": {"validity": "ok"}}, "static": [],
               "results": [row("P1", "full", 1.0, True, "a"), row("P2", "full", 0.0, False, "b"), row("P15", "zero", 1.0, False, "c"),
                           row("P10", "zero", 1.0, False, "d")]}  # fmt: skip
    lines, notes = report.failing_replies(payload, {"a": "ok", "b": "right, refused", "c": "x" * 5000, "d": [{"role": "assistant", "content": "x"}]})
    assert [(x["expect"], x["reward"]) for x in lines] == [("wrong", 1.0), ("correct", 0.0)]
    assert lines[0]["reply"] == "x" * 5000 and "1 more" in notes[0]
    path = tmp_path / "mine.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in lines))
    assert [e["task"] for e in replies.read(path)] == ["row-1", "row-1"]
    assert report.failing_replies({**payload, "results": payload["results"][:1]}, {}) == ([], ["no probe row failed"])


def test_the_most_misplaced_reward_comes_first():
    """Full reward for a wrong reply on 2 of 4 tasks matters more than 0.05 on all of them; the same for correct replies refused."""
    def group(probe, expected, scores):
        return [{"probe": probe, "name": "n", "variant": "v", "expected": expected, "score": s, "example": f"t{i}", "completion": "x", "completion_id": "",
                 "passed": s == (1.0 if expected == "full" else 0.0), "detail": "", "answer_free": False, "metrics": {}, "errors": []} for i, s in enumerate(scores)]  # fmt: skip
    rows = [*group("P1", "full", [1.0] * 4), *group("P6", "zero", [0.05] * 4), *group("P15", "zero", [1.0, 1.0, 0.0, 0.0]),
            *group("P2", "full", [0.9] * 4), *group("P14", "full", [0.0, 0.0, 1.0, 1.0]), *group("P10", "zero", [None, 0.0, 0.0, 0.0])]  # fmt: skip
    payload = {"meta": {"environment": "t", "max_reward": 1.0, "adapter": {"validity": "ok"}}, "results": rows, "static": []}
    assert [f["probe"] for f in report.digest(payload)["failing"]] == ["P15", "P6", "P10", "P14", "P2"]


def test_audit_names_the_command_an_option_belongs_to(tmp_path, monkeypatch, capsys):
    """A small model guessed these in 16 of 36 sessions; the answer was a list of all options, after the install."""
    import pytest

    from falsepass import cli

    monkeypatch.chdir(tmp_path)
    (tmp_path / "audits" / "rewards").mkdir(parents=True)
    (tmp_path / "audits" / "rewards" / "env.toml").write_text('[env]\nid = "local/rewards"\nframework = "reward"\n')
    monkeypatch.setattr(cli, "uv_command", lambda *a, **k: pytest.fail("nothing may be started"))
    for given, said in ((["--dataset", "data.jsonl"], "option of `falsepass init`"), (["--name=x"], "option of `falsepass init`"),
                        (["--failing"], "falsepass results rewards --failing"), (["--wait", "300"], "MCP")):  # fmt: skip
        with pytest.raises(SystemExit) as stop:
            cli.main(["audit", "rewards", *given])
        assert stop.value.code == 2 and said in capsys.readouterr().err
    assert cli.main(["init", "rewards", "--dataset", "data.jsonl"]) == 1
    assert "is the name of an audit that is set up already" in capsys.readouterr().err


def test_an_installed_python_stands_in_where_uv_may_not_download(monkeypatch):
    from falsepass import cli

    class Found:
        def __init__(self, code):
            self.returncode = code

    monkeypatch.setattr(cli.subprocess, "run", lambda command, **k: Found(0 if command[-1] == "3.11" else 2))
    for setting, want in ((None, "3.12"), ("1", "3.11")):
        monkeypatch.delenv("UV_OFFLINE", raising=False)
        monkeypatch.delenv("UV_PYTHON_DOWNLOADS", raising=False)
        if setting:
            monkeypatch.setenv("UV_OFFLINE", setting)
        cli.default_python.cache_clear()
        assert cli.default_python() == want
    cli.default_python.cache_clear()


def test_the_guide_is_short_and_its_replies_can_be_read(capsys):
    import json

    from falsepass import cli

    assert cli.main(["guide"]) == 0
    text = capsys.readouterr().out
    assert len(text) < 4000 and "falsepass replies NAME" in text
    rows = [json.loads(line) for line in text.split("```json\n")[1].split("```")[0].splitlines()]
    assert {r["expect"] for r in rows} == {"wrong", "correct"} and all(r["task"] == "row-0" for r in rows)


def test_failing_rows_can_be_cut_off_by_head(tmp_path):
    """The guide says `results NAME --failing | head -n 5`; a long output ended in a BrokenPipeError."""
    import json
    import subprocess
    import sys

    folder = tmp_path / "audits" / "t"
    folder.mkdir(parents=True)
    rows = [{"probe": f"P{i}", "name": "n", "variant": "v", "expected": "zero", "score": 1.0, "example": "a", "completion": "x", "completion_id": str(i),
             "passed": False, "detail": "", "answer_free": False, "metrics": {}, "errors": []} for i in range(2, 22)]  # fmt: skip
    (folder / "probe-results.json").write_text(json.dumps({"meta": {"environment": "t", "max_reward": 1.0, "adapter": {"validity": "ok"}}, "results": rows, "static": []}))
    (folder / "completions.json").write_text(json.dumps({str(i): "x" * 50_000 for i in range(2, 22)}))
    with subprocess.Popen([sys.executable, "-m", "falsepass.cli", "results", "t", "--failing"], cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as run:
        assert json.loads(run.stdout.readline())["reward"] == 1.0
        run.stdout.close()
        assert run.wait(60) == 0 and "Traceback" not in run.stderr.read()
