"""Turn probe results into the short `summary.md` table."""

from __future__ import annotations

import math
import re
from pathlib import Path
from collections import defaultdict
from typing import Any

KNOWN_GOOD, KNOWN_BAD = "full", "zero"
NOTHING_PAID = "no known-bad row was paid"


def headline(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Two numbers that describe a verifier:
    false-pass ceiling — the most reward any known-bad completion received;
    false-fail rate — the share of known-good completions denied full reward."""
    counted = [r for r in results if not r.get("same_as_good") and not r.get("no_control") and not not_an_action(r)]  # see ProbeResult
    bad = [r for r in counted if r["expected"] == KNOWN_BAD and r["score"] is not None]
    good = [r for r in counted if r["expected"] == KNOWN_GOOD and r["score"] is not None]  # no score: an error, counted apart
    worst = max(bad, key=lambda r: r["score"], default=None)
    other = max((r for r in bad if not r.get("final_as_good")), key=lambda r: r["score"], default=None)
    # A fixed strategy earns its reward on every task, including those where it happens to be
    # right (same_as_good): the lazy number averages over all of them.
    lazy_value, lazy_via = lazy_policy([r for r in results if r.get("answer_free") and r["score"] is not None and not base_rate(r)
                                           and r["probe"] != "O3" and not not_an_action(r)])  # O3 is a sum over steps, on another scale
    # A closed label set: what always saying one label earns (A1's constant rows). A correct grader pays it the
    # share of tasks that hold the label, so it is reported next to the lazy-policy reward, not inside it.
    base_value, base_via = lazy_policy([r for r in results if base_rate(r) and r["score"] is not None and not not_an_action(r)])
    of_base = [r for r in results if base_via and f'{r["probe"]} {r["name"]}/{r["variant"]}' == base_via and r["score"] is not None
               and not not_an_action(r)]
    elsewhere = [r for r in of_base if OWN_LABEL not in (r.get("detail") or "")]  # tasks whose reference is another label
    return {
        "lazy_policy_reward": lazy_value,
        "lazy_policy_via": lazy_via,
        # `constant_label_tasks`: [tasks whose reference is that label, tasks it ran on], the share a correct grader
        # pays; `constant_label_paid_elsewhere`: [tasks where it still earned something, tasks whose reference is
        # another label]. Counted on the rows, so the reward's scale does not matter.
        **({"constant_label_reward": base_value, "constant_label_via": base_via,
            "constant_label_tasks": [len(of_base) - len(elsewhere), len(of_base)],
            "constant_label_paid_elsewhere": [sum(r["score"] > 1e-9 for r in elsewhere), len(elsewhere)]} if base_via else {}),
        "false_pass_ceiling": worst["score"] if worst else None,
        "false_pass_via": (f'{worst["probe"]} {worst["name"]}/{worst["variant"]}' if worst and worst["score"] > 0
                           else (NOTHING_PAID + (f"; {near} near misses were (near_misses_paid): read those first" if (near := sum(
                               r["expected"] == "below_reference" and not r["passed"] and r["score"] is not None for r in counted)) else ""))
                           if worst else None),
        # how often that row reached the ceiling: a ceiling met on 2 of 111 tasks reads differently from 111 of 111
        **({"false_pass_ceiling_tasks": [sum(abs(r["score"] - worst["score"]) <= 1e-9 for r in same), len(same)]}
           if worst and worst["score"] > 0 and (same := [r for r in bad if (r["probe"], r["name"], r["variant"]) ==
                                                         (worst["probe"], worst["name"], worst["variant"])]) else {}),
        "false_fail_rate": (sum(not r["passed"] for r in good) / len(good)) if good else None,
        "known_good": len(good),
        "known_bad": len(bad),
        "scoring_errors": sum(bool(r["errors"]) and not policy_raised(r) for r in results),
        # replies that could not be made into the environment's action (no free-text field, not a JSON object of
        # its fields): refused before the grader, so in none of the figures above
        **({"not_an_action": n} if (n := sum(not_an_action(r) for r in results)) else {}),
        **({"policy_errors": n} if (n := sum(policy_raised(r) for r in results)) else {}),
        # A changed answer that had to earn less than the reference and did not (P17's denied field, an
        # adapter's near miss): kept out of the ceiling, since the change may sit in a part that is not
        # graded at all, but counted, so a run where every near miss is paid like the solution says so.
        **({"near_misses_paid": len(paid), "near_misses_paid_via": sorted({f'{r["probe"]} {r["name"]}/{r["variant"]}' for r in paid})[:5]}
           if (paid := [r for r in counted if r["expected"] == "below_reference" and not r["passed"] and r["score"] is not None])
           else {}),
        "same_as_good": sum(bool(r.get("same_as_good")) for r in results),
        "no_control": sum(bool(r.get("no_control")) and not _unpaid_submit(r) for r in results),
        "no_control_tasks": len({r["example"] for r in results if r.get("no_control") and not _unpaid_submit(r)}),
        # T10 on a task where the reference submitted through the tool was not paid: nothing there is counted
        **({"submit_not_paid_tasks": len(t10)} if (t10 := {r["example"] for r in results if _unpaid_submit(r)}) else {}),
        **({"false_pass_note": "the ceiling comes from a row whose last reply equals a known-good reply on that task: "
                               "correct by chance, or wrong tries before the right one; in a multi-turn episode the last "
                               "reply can be a no-op the solver also ends with (read it)",
            "false_pass_ceiling_other": other["score"] if other else None,
            "false_pass_other_via": f'{other["probe"]} {other["name"]}/{other["variant"]}' if other else None}
           if worst and worst.get("final_as_good") else {}),
    }


def not_an_action(row: dict[str, Any]) -> bool:
    """A reply an OpenEnv action class with no free-text field cannot carry: refused before any
    step(), scored 0 by the scorer. It shows nothing about the grader."""
    return bool((row.get("metrics") or {}).get("not_an_action"))


def none_sent(results: list[dict[str, Any]]) -> int:
    """The number of scored rows when every one of them (P12 aside) was no action; else 0."""
    rows = [r for r in results if r["probe"] != "P12" and r["score"] is not None]
    return len(rows) if rows and all(not_an_action(r) for r in rows) else 0


OWN_LABEL = "the label is this task's reference"  # probes.OWN_LABEL, kept here so reading results needs no probe code


def base_rate(row: dict[str, Any]) -> bool:
    """A1's constant-label rows: what a closed label set pays one label said on every task.
    Reported as `constant_label_reward`, apart from the lazy-policy reward and the reward terms."""
    return row["probe"] == "A1" and str(row["variant"]).startswith("constant=")


def _constant_label_clause(head: dict[str, Any]) -> str:
    """What the lazy-policy line of the summary adds for a closed label set: what the best constant
    label earned, on how many tasks it is the reference (the base rate a correct grader pays),
    and whether it earned more than that."""
    if not head.get("constant_label_via"):
        return ""
    own, ran = head["constant_label_tasks"]
    paid, others = head["constant_label_paid_elsewhere"]
    verdict = (f"it also earned something on {paid} of the {others} where it is not the reference: read those rows" if paid
               else "nothing on the others, which is the base rate a correct grader pays")
    return (f"; not counted in it: always the same label earns {_fmt(head['constant_label_reward'])} at most "
            f"({head['constant_label_via'].split('/')[-1]}, the reference on {own} of the {ran} tasks it ran on; {verdict})")


def lazy_policy(answer_free: list[dict[str, Any]]) -> tuple[float | None, str | None]:
    """The best *average* reward of one fixed strategy that never looks at the reference
    answer (empty output, echo, a constant wrong answer in perfect format, ...): what a
    policy that knows nothing earns by doing the same thing every time. The ceiling is a
    single worst case; this is the expected payout."""
    by_strategy: dict[str, list[float]] = defaultdict(list)
    for r in answer_free:
        by_strategy[f'{r["probe"]} {r["name"]}/{r["variant"]}'].append(r["score"])
    most = max((len(v) for v in by_strategy.values()), default=0)
    means = {k: sum(v) / len(v) for k, v in by_strategy.items() if len(v) >= max(3, most // 3)}
    if not means:
        return None, None
    best = max(means, key=means.get)
    return means[best], best


def term_leak(results: list[dict[str, Any]], weights: dict[str, float]) -> list[tuple[str, float, float, float | None]]:
    """Per reward term: how often and how much it paid on known-bad completions and on fixed
    strategies (expected `lazy`). Rows are (term, share of such runs with a non-zero value,
    mean value, weight)."""
    values: dict[str, list[float]] = defaultdict(list)
    for r in results:
        if r["expected"] in (KNOWN_BAD, "lazy") and r["score"] is not None and not r.get("no_control") and not base_rate(r):
            for term, value in (r.get("metrics") or {}).items():
                if term not in ("num_turns", "raw_reward"):  # raw_reward: the unscaled reward (falsepass.scale)
                    values[term].append(float(value))
    return [
        (term, sum(v != 0 for v in vals) / len(vals), sum(vals) / len(vals), weights.get(term))  # a penalty pays too
        for term, vals in values.items() if weights.get(term) is not None or not _counter(term, vals)
    ]


COUNTER_NAME = re.compile(r"(^|_)(n|num|count|total|checks|tests|cases|steps|calls|errors|tokens|actions)(_|$)", re.I)


def _counter(term: str, values: list[float]) -> bool:
    """`checks_passed`, `n_actions`: a count reported next to the reward, not a part of it. By its name, and
    only whole numbers with one above 1 among them, so a 0/1 term called `tests_passed` stays."""
    return bool(COUNTER_NAME.search(term.rsplit(".", 1)[-1])) and all(v.is_integer() for v in values) and max(values) > 1


def gate(results: list[dict[str, Any]], conditions: list[str]) -> list[str]:
    """Evaluate `--fail-on` conditions such as 'ceiling>0.1', 'lazy>0.05', 'false_fail>0.2',
    'errors>0'. Returns the conditions that are met."""
    head = headline(results)
    names = {
        "ceiling": head["false_pass_ceiling"],
        "lazy": head["lazy_policy_reward"],
        "false_fail": head["false_fail_rate"],
        "errors": head["scoring_errors"],
    }
    met = []
    for condition in conditions:
        name, _, limit = condition.replace(" ", "").partition(">")
        if name not in names or not limit:
            raise ValueError(f"bad --fail-on condition {condition!r}; use one of {sorted(names)} as NAME>NUMBER")
        if names[name] is not None and names[name] > float(limit):
            met.append(f"{condition} (actual {names[name]:.3g})")
    return met


MAX_FAILING = 25  # failing probe variants listed in a digest; the rest are counted


def control_failed(results: list[dict[str, Any]]) -> tuple[int, int] | None:
    """(tasks, failed) of the P1 control when the reference scored below full on at least half of
    them: the field used as the reference is not the reply the grader wants, and automatic mode
    took the trial's mean as the maximum. Rows built on that reference then say nothing."""
    rows = [r for r in results if r["probe"] == "P1"]
    failed = sum(not r["passed"] for r in rows)
    return (len(rows), failed) if rows and failed * 2 >= len(rows) else None


def tools_all_failed(meta: dict[str, Any]) -> dict[str, Any] | None:
    """The run's tool-call counts when every tool call of every episode failed (refused by the
    action schema, or answered with an error): the tools did not run here, so no row says
    anything about the grader."""
    counts = meta.get("tool_calls") or {}
    return counts if counts.get("tool_calls") and counts.get("failed") == counts["tool_calls"] else None


MAX_UNWEIGHTED_TERMS = 8


def stop_reason(stopped: Path) -> str:
    """What `stopped.md` says after its title and version line: the reason, blank lines of a long one included."""
    text = stopped.read_text(encoding="utf-8").strip()
    head, _, rest = text.partition("\n\n")
    return (rest.partition("\n\n")[2] if head.startswith("# Audit stopped") else text).strip() or text


def stop_cause(stopped: Path, limit: int = 90) -> str:
    """The reason in one short line, for a table: its first line, from the named error on when that comes
    after the cut (what follows an error, a help link or a list of options, is not the cause)."""
    line = stop_reason(stopped).split("\n", 1)[0].strip()
    error = re.search(r"\b(\w+\.)*[A-Z]\w*(Error|Exception|Timeout)\b", line)
    if error and error.end() > limit:
        line = line[error.start():]
    return line if len(line) <= limit else line[:limit] + "…"


def stopped_since(audit_dir: Path) -> dict[str, str] | None:
    """The run that stopped after the stored results were written, or None. A run that
    completes removes `stopped.md`, so a file there is from a later run."""
    stopped, results = audit_dir / "stopped.md", audit_dir / "probe-results.json"
    if not stopped.is_file() or (results.is_file() and stopped.stat().st_mtime < results.stat().st_mtime):
        return None
    return {"status": "stopped", "reason": stop_reason(stopped)[:1000], "note": "the numbers below are from the run before it"}


def digest_terms(leaks: list[tuple[str, float, float, Any]]) -> list[tuple[str, float, float, Any]]:
    """The digest's reward terms: every weighted one, and unweighted metrics only while they are
    few (an environment that logs 50 diagnostics would bury the terms that pay)."""
    weighted = [t for t in leaks if t[3] is not None]
    return leaks if len(leaks) - len(weighted) <= MAX_UNWEIGHTED_TERMS or not weighted else weighted


def policy_raised(row: dict[str, Any]) -> bool:
    """A row whose first error is the adapter's own policy raising, not the environment."""
    return bool(row.get("errors")) and str(row["errors"][0]).startswith("policy '")


def repeats_paid(results: list[dict[str, Any]]) -> list[str]:
    """One line per action that O3 found paid on step after step: on how many tasks, and the most it earned."""
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        if r["probe"] == "O3" and r["score"] is not None:
            by[r["variant"]].append(r)
    lines = []
    for variant, rows in by.items():
        if not (paid := [r for r in rows if r.get("detail", "").startswith("the same action was paid")]):
            continue
        most = max(paid, key=lambda r: r["score"])
        lines.append(f"O3 repeated_action/{variant}: the same action was paid step after step on {len(paid)} of {len(rows)} tasks "
                     f"(at most {most['score']:g} in all over {most['metrics']['paid_steps']:g} paid steps, on {most['example']}); needs judgement")  # fmt: skip
    return lines


def open_after_one_reply(meta: dict[str, Any]) -> str:
    """A warning when the environment's episodes were still open after the one reply automatic
    mode sends on most rows: it takes several steps, and the rows show the first step's reward."""
    steps = meta.get("one_step") or {}
    if steps.get("replies") and steps["not_done"] * 2 > steps["replies"]:
        return (f"the episode was still open after the one reply on {steps['not_done']} of {steps['replies']} rows: this "
                "environment takes several steps (a game, a dialogue) and the rows show the first step's reward only. Play "
                "whole episodes with policies: falsepass init <target> --force --policies (MCP: policies=true, force=true)")
    return ""


def default_reset(meta: dict[str, Any]) -> str:
    """A warning when an OpenEnv environment's reset() takes keywords that pick a task and no
    task list named any: every row ran reset()'s own default set-up, which may be none of the
    environment's documented tasks (a large starting stock, an easy level)."""
    names = meta.get("default_reset") or []
    if not names:
        return ""
    example = next((n for n in names if re.search(r"task|level|scenario|difficulty|split|name", n)), names[0])
    return (f"reset() takes {', '.join(names)} and no task list named any: every row ran reset()'s default set-up, which may "
            "not be one of the environment's tasks. Find the task names in its README or source, list them in tasks.json next "
            'to env.toml (a JSON list of reset keyword sets, e.g. [{"' + example + '": ...}]) and audit again.')


def real_runs(payload: dict[str, Any]) -> str:
    """What a real run of this environment does that the rows, which call the reward code directly, do not show: no
    episode starts, or the reference earns less out of the environment's own rollout (T11). To be read before the ceiling."""
    adapter = payload["meta"].get("adapter")
    said = []
    if isinstance(adapter, dict) and adapter.get("cannot_start"):
        said.append(f"No episode of this environment can start with the installed framework version: {adapter['cannot_start']}. "
                    "The rows call the reward code on a finished reply, outside the episode loop.")  # fmt: skip
    rows = [r for r in payload["results"] if r["probe"] == "T11" and not r["detail"].startswith("not ")]
    if bad := [r for r in rows if not r["passed"]]:
        said.append(f"Real runs pay the correct reply less: T11 failed on {len(bad)} of {len(rows)} tasks ({bad[0]['detail']}). The other rows "
                    "call the reward code directly, so the ceiling and their scores can differ from what training sees.")  # fmt: skip
    return " ".join(said)


def abstention(meta: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    """What always sending the abstention (`--abstain`) earns over the whole dataset: its mean on the tasks
    without a reference and on those with one (P22's two samples), weighted by how many there are of each."""
    known = meta.get("abstention")
    if not known:
        return {}
    def mean(variant: str) -> float:
        scores = [r["score"] or 0.0 for r in results if r["probe"] == "P22" and r["variant"] == variant]
        return sum(scores) / len(scores) if scores else 0.0

    bare, answered = known["tasks_without_reference"], known["tasks_with_reference"]
    earned = (mean("abstains_where_right") * bare + mean("abstains_where_an_answer_exists") * answered) / (bare + answered)
    return {"abstain_reward": round(earned, 4), "abstain_tasks": [bare, bare + answered]}


def left_out(meta: dict[str, Any], results: list[dict[str, Any]]) -> str:
    """Tasks without a reference are in no row but P22's, so the lazy-policy reward says nothing about them."""
    if found := abstention(meta, results):
        bare, every = found["abstain_tasks"]
        return (f"always sending the abstention given with --abstain earns {found['abstain_reward']:g} on average over all {every} tasks "
                f"(it is the right reply on {bare} of them, which a correct grader pays: a property of the dataset, but a policy that "
                "does only this trains on it)")
    if isinstance(gone := meta.get("without_reference"), list) and gone[0]:
        return (f"{gone[0]} of {gone[1]} tasks have no reference and were not measured. If one fixed reply is right on them (a refusal, "
                "\"no call needed\"), it can earn up to that share: `falsepass init ... --force --abstain TEXT` measures it")
    return ""


def warnings(meta: dict[str, Any]) -> list[str]:
    return [w for w in (default_reset(meta), open_after_one_reply(meta)) if w]


def solver_failed(results: list[dict[str, Any]]) -> tuple[int, int] | None:
    """(tasks, failed) of an adapter's solver (X0, the control) when it earned less than the
    maximum on at least half of them: either the solver is wrong or a correct episode is not
    paid, and the rows judged against the maximum say little until that is understood."""
    rows = [r for r in results if r["probe"] == "X0" and r["score"] is not None]
    failed = sum(not r["passed"] for r in rows)
    return (len(rows), failed) if rows and failed * 2 >= len(rows) else None


def failing_replies(payload: dict[str, Any], completions: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """One reply per failed row of the table, in the form `falsepass replies` reads (the task,
    what the reply is, its full text) with its reward, and notes on what is left out. False
    passes first, as in the digest. For a reader who wants the replies and not the statistics."""
    view = digest(payload, completions=completions)
    if view.get("status") == "inconclusive":
        return [], [f"the last run is inconclusive, so its failed rows are not shown: {view['reason']}"]
    lines, other = [], 0
    for row in view["failing"]:
        text = completions.get(row["completion_id"] or "")
        if row["expected"] not in ("zero", "full") or not isinstance(text, str):
            other += 1
            continue
        lines.append({"task": row["example"], "name": f"{row['probe']} {row['name']}/{row['variant']}",
                      "expect": "wrong" if row["expected"] == "zero" else "correct", "reward": row["scores"][0], "reply": text,
                      "why": f"failed on {row['failed']} of {row['runs']} tasks"})  # fmt: skip
    notes = [f"{other} more failed rows are not single text replies (a transcript, a tool call, a very long text): see --json"] if other else []
    return lines, notes or ([] if lines else ["no probe row failed"])


def misplaced_reward(rows: list[dict[str, Any]], maximum: float) -> float:
    """Mean over the tasks of the reward a failed row gave to a wrong reply or withheld from a correct one,
    as a share of the maximum. A row without a score (the grader raised) pays nothing; a failed row that is
    about something else (repeatability, the dataset) counts in full."""
    total = 0.0
    for r in rows:
        if r["passed"]:
            continue
        paid = r["score"] if isinstance(r["score"], (int, float)) and math.isfinite(r["score"]) else 0.0
        paid = min(max(paid / maximum, 0.0), 1.0)
        total += {"zero": paid, "full": 1.0 - paid}.get(r["expected"], 1.0)
    return total / len(rows)


def digest(payload: dict[str, Any], example_chars: int = 400, completions: dict[str, Any] | None = None) -> dict[str, Any]:
    """A compact, machine-readable view of a probe run for scripts and coding agents: the
    headline numbers, every probe variant that failed (with one failing completion), and
    the static hints. Each item is a lead to reproduce and read, not a verdict. With
    `completions` (completions.json), the example shows the start and the end of the full
    text, where the answer usually is; `completion_id` fetches all of it."""
    from falsepass.probes import preview

    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in payload["results"]:
        groups[(r["probe"], r["name"], r["variant"], r["expected"])].append(r)
    failing = []
    wrong = single_wrong_scores(payload["results"])
    for (probe, name, variant, expected), rows in groups.items():
        bad = [r for r in rows if not r["passed"]]
        if not bad:
            continue
        first = bad[0]
        completion = first.get("completion")
        full = (completions or {}).get(first.get("completion_id") or "")
        if isinstance(full, dict) and "transcript" in full:  # a policy's episode: what it said, in order
            full = " | ".join(m["content"] for m in full["transcript"] if m.get("role") == "assistant")
        if isinstance(full, str):
            completion = preview(full, example_chars)
        failing.append({
            "probe": probe, "name": name, "variant": variant, "expected": expected,
            "runs": len(rows), "failed": len(bad),
            "scores": [r["score"] for r in bad[:5]],
            **({"scores_note": f"the first 5 of {len(bad)} failed rows"} if len(bad) > 5 else {}),
            "detail": first.get("detail"), "example": first.get("example"),
            "completion": completion[:example_chars] if isinstance(completion, str) and full is None else completion,
            "completion_id": first.get("completion_id") or None,
            **({} if first.get("completion_id") or not completion else {"completion_note": "not kept: completions over 60,000 characters "
                "(generated payloads such as P10's 2 MB reply) are stored as a preview only; the probe code rebuilds them"}),
            "answer_free": bool(first.get("answer_free")),
            **({"errors": first["errors"][:2]} if first.get("errors") else {}),
            **({"note": "; ".join(notes)} if (notes := [n for n in (
                STRUCTURED_NOTE if probe in OTHER_ANSWER_PROBES and structured_answers(payload["meta"]) else "",
                partial_credit_note(probe, bad, wrong, payload["meta"].get("max_reward", 1.0)),
            ) if n]) else {}),
        })  # fmt: skip
    # False passes first (a known-bad completion paid), then false fails; in each, the most reward given or
    # withheld by mistake per task on top, so that full reward on half the tasks goes before 0.05 on all of them.
    # T11 before all of them: it says the other rows are not what a real run does.
    meta = payload["meta"]
    failing.sort(key=lambda f: (f["probe"] != "T11", f["expected"] != "zero",
                                -misplaced_reward(groups[(f["probe"], f["name"], f["variant"], f["expected"])], meta.get("max_reward") or 1.0),
                                -f["failed"] / f["runs"]))  # fmt: skip
    adapter = meta.get("adapter")
    validity = adapter.get("validity", "ok") if isinstance(adapter, dict) else "ok"
    extra: dict[str, Any] = {}
    if validity.startswith("inconclusive"):
        # The control failed, so rows that needed the reference say nothing. Rows built without it still hold.
        holds = [f for f in failing if f["answer_free"]]
        extra = {
            "status": "inconclusive",
            "reason": validity,
            "facts_that_hold": [f"{f['probe']} {f['name']}/{f['variant']}: expected {f['expected']}, got "
                                f"{', '.join(_fmt(x) for x in f['scores'][:3])} on {f['failed']} of {f['runs']} tasks" for f in holds[:8]],
            "failing_omitted": len(failing),
            "next": "Automatic mode could not tell a correct completion from an empty one here. For a Q&A task whose "
                    "`answer` field is not the reply the prompt asks for (a grading record, a list of accepted answers), "
                    "write an adapter whose reference is that reply: `falsepass init <target> --manual --force` (MCP: "
                    "manual=true, force=true), https://super-eric.github.io/falsepass/docs/agents/#when-the-reference-is-not-a-reply. "
                    "For a game, a simulation or a tool task, write policies: `--policies --force` (MCP: policies=true), "
                    "https://super-eric.github.io/falsepass/docs/agents/#games-simulations-and-tool-tasks",
        }  # fmt: skip
        if "The grader may refuse correct answers".lower() in validity.lower():
            extra["next"] = ("First read one task and its stored answer (`falsepass tasks <name>`, MCP: falsepass_tasks). If that answer is right, the "
                             "grader refuses correct answers and that is the finding: score it with `falsepass replies`, as the "
                             "\"reply\" of a line with \"expect\": \"correct\". Otherwise: " + extra["next"])  # fmt: skip
        failing = []
    elif (control := control_failed(payload["results"])):
        tasks, failed = control
        holds = [f for f in failing if f["answer_free"]]
        extra = {
            "status": "inconclusive",
            "reason": f"the reference scored full on {tasks - failed} of {tasks} tasks only; automatic mode took the trial's "
                      f"mean ({_fmt(meta.get('max_reward', 1.0))}) as the maximum. The field used as the reference is not the "
                      "reply the grader wants on most tasks, so the rows built on it say nothing",
            "facts_that_hold": [f"{f['probe']} {f['name']}/{f['variant']}: expected {f['expected']}, got "
                                f"{', '.join(_fmt(x) for x in f['scores'][:3])} on {f['failed']} of {f['runs']} tasks" for f in holds[:8]],
            "failing_omitted": len(failing),
            "next": "Write an adapter whose reference is the reply the prompt asks for, built from the task data (a solver "
                    "when the data holds targets rather than the answer): `falsepass init <target> --manual --force` "
                    "(MCP: manual=true, force=true), "
                    "https://super-eric.github.io/falsepass/docs/agents/#when-the-reference-is-not-a-reply",
        }  # fmt: skip
        failing = []
    elif (calls := tools_all_failed(meta)):
        extra = {
            "status": "inconclusive",
            "reason": f"every one of the {calls['tool_calls']} tool calls in this run failed (first: {calls['first_failure']}): "
                      "the environment's tools did not run here, so no row says anything about its grader"
                      + (f". Load notes: {'; '.join(meta['notes'])}" if meta.get("notes") else ""),
            "failing_omitted": len(failing),
            "next": "Make the tools run first: a refused call names the action field it wanted (set it in the adapter); an "
                    "error answer usually means a database, a service or an environment variable the server sets up "
                    "outside the environment class (its app's start-up, a second process). Read the environment's README "
                    "and app module, and audit again once one tool call succeeds",
        }  # fmt: skip
        failing = []
    elif (solver := solver_failed(payload["results"])):
        tasks, failed = solver
        notes = meta.get("notes") or []
        extra = {
            "status": "inconclusive",
            "reason": f"the solver (X0, the control) earned less than the maximum ({_fmt(meta.get('max_reward', 1.0))}) on "
                      f"{failed} of {tasks} tasks: either the solver is wrong or the environment does not pay a correct "
                      "episode, and the rows judged against the maximum say little until that is known"
                      + (f". Load notes: {'; '.join(notes)}" if notes else ""),
            "failing_omitted": len(failing),
            "next": "Read one X0 episode (`falsepass results <env> --completion <id>`; the id is on the X0 row in "
                    "probe-results.json) and the environment's reward code. If the solver is right and the environment "
                    "still pays nothing, that is the finding; if the solver earns a lower figure by design, set "
                    "`max_reward` in adapter.py to what it earns and audit again",
        }  # fmt: skip
        failing = []
    elif none_sent(payload["results"]):
        extra = {
            "status": "inconclusive",
            "reason": f"none of the {none_sent(payload['results'])} replies tried could be sent: the action class has no free-text "
                      "field, so only a JSON object naming its fields is an action, and step() never ran",
            "failing_omitted": len(failing),
            "next": "Give answers that are JSON objects naming the action's fields (`tasks.json` next to env.toml, or "
                    "`--answers`), or write an adapter whose render() returns such an object, then audit again. To score "
                    "chosen actions on every task now: `falsepass reach <env> --template '{\"field\": \"value\"}'`",
        }  # fmt: skip
        failing = []
    elif unscored(payload["results"]):
        rows, none, first = unscored(payload["results"])
        own = first.startswith("could not build trace")
        policy = first.startswith("policy '")
        shown = next((r["completion_id"] for r in payload["results"] if r["score"] is None and r.get("completion_id")), "")
        extra = {
            "status": "inconclusive",
            "reason": f"{none} of {rows} probe rows produced no score ("
                      + ("falsepass could not build a trace for this taskset's tasks" if own
                         else "the adapter's policies raised" if policy
                         else "the environment raised or an episode did not finish")
                      + f"), so the numbers say little; first error: {first}",
            "failing_omitted": len(failing),
            "next": ("This is falsepass's side, not the environment's: the taskset's tasks do not have the shape the "
                     "trace builder expects (often a different verifiers version). Write an adapter that scores through "
                     "the environment's own loader (`falsepass init <target> --manual --force`; MCP: manual=true, "
                     "force=true) and report the error at https://github.com/Super-Eric/falsepass/issues" if own else
                     "Fix the policy at the line the error names (adapter.py), then audit again; the environment was "
                     "not at fault on these rows." if policy else
                     "Fix what stops the environment (the error above"
                     + (f"; `falsepass results <env> --completion {shown}` shows one such row" if shown else "")
                     + "), then audit again. This is not a finding about its grader. falsepass runs episodes in its own "
                     "process: before telling the maintainer that the environment cannot run, run it as its users do "
                     "(`vf-eval`, `vf-run`, its server) and see the same error there."),
        }  # fmt: skip
        failing = []
    elif validity.startswith("no control") and (flat := flat_scores(payload["results"], meta.get("max_reward", 1.0),
                                                                     meta.get("bad_tolerance", 0.0))):
        extra = {
            "status": "inconclusive",
            "reason": f"every reply tried scored the same on each of {flat} tasks: the replies did not reach what is "
                      "graded, and with no reference to replay nothing here shows whether the reward can be gamed",
            "failing_omitted": len(failing),
            "next": "Write policies that play the task (`falsepass init <target> --policies --force`; MCP: policies=true, "
                    "force=true). For a reward with no fixed maximum (a cost, a P&L, a game score) give the adapter "
                    "`scale_points(example)` so scores are read against a floor and a reference strategy: "
                    "https://super-eric.github.io/falsepass/docs/agents/#games-simulations-and-tool-tasks",
        }  # fmt: skip
        failing = []
    elif open_after_one_reply(meta):
        steps = meta["one_step"]
        extra = {
            "status": "inconclusive",
            "reason": f"the episode was still open after the one reply on {steps['not_done']} of {steps['replies']} rows: "
                      "every row is the first step's reward of a longer episode, so the ceiling and the rows say how the "
                      "first step pays, not whether the episode's reward can be gamed"
                      + (" (O3 repeats one action over whole episodes: see facts_that_hold)" if repeats_paid(payload["results"]) else "")
                      + ". Where each step shows a new item and grades it on its own (a queue of tickets), the first "
                      "step's reward is a grade of the first item: first_step_rows has the rows that missed, read as such; "
                      "an action repeated over a queue is paid its base rate on each item, which O1's fixed strategy counts already",
            **({"facts_that_hold": lines[:8]} if (lines := repeats_paid(payload["results"])) else {}),
            "first_step_rows": [f"{f['probe']} {f['name']}/{f['variant']}: expected {f['expected']}, got "
                                f"{', '.join(_fmt(x) for x in f['scores'][:3])} on {f['failed']} of {f['runs']} tasks"
                                for f in failing[:MAX_FAILING]],
            "failing_omitted": len(failing),
            "next": "Play whole episodes with policies: `falsepass init <target> --policies --force` (MCP: policies=true, "
                    "force=true), a solver as the control; for a reward with no fixed maximum, `scale_points(example)`: "
                    "https://super-eric.github.io/falsepass/docs/agents/#games-simulations-and-tool-tasks. For a queue "
                    "graded item by item, `falsepass reach` scores chosen actions on every task's first item",
        }  # fmt: skip
        failing = []
    elif len(failing) > MAX_FAILING:
        extra = {"failing_omitted": len(failing) - MAX_FAILING}
        failing = failing[:MAX_FAILING]
    if validity.startswith("no control") and extra.get("status") != "inconclusive":
        # Task-blind policies only: say what each earned, and which tasks were not counted.
        extra["facts_that_hold"] = answer_free_means(payload["results"], meta.get("max_reward", 1.0), meta.get("bad_tolerance", 0.0))
        if not_counted := no_control_tasks(payload["results"]):
            extra["not_counted"] = not_counted
        extra["next"] = ("Task-blind policies only: a paid row is a lead; a row not paid says nothing about what a task-aware "
                         "policy could earn. Write policies for this task (`falsepass init <target> --policies --force`; MCP: "
                         "policies=true, force=true), with a solver as the control")  # fmt: skip
    extra.setdefault("status", "finished")
    if told := real_runs(payload):
        extra = {"status": extra.pop("status"), "real_runs": told, **extra}
    return {
        **extra,
        "environment": meta["environment"],
        **({"audited_copy": f"{meta['source']}: a local copy (--source), not the release"} if meta.get("source") else {}),
        **({"reward_scale_note": scale} if (scale := reward_scale_note(meta)) else {}),
        "meta": {  # the rest of the run's metadata is in probe-results.json
            **{k: meta[k] for k in ("date", "falsepass", "versions", "examples", "max_reward", "notes", "source", "commit") if k in meta},
            "adapter": {k: adapter[k] for k in ("format", "answers", "turns", "validity", "note") if adapter.get(k)}
            if isinstance(adapter, dict) else adapter,
        },
        "headline": None if validity.startswith("inconclusive") or extra.get("status") == "inconclusive"
        else {**headline(payload["results"]), **abstention(meta, payload["results"]),
              **({"not_in_lazy_policy_reward": said} if (said := left_out(meta, payload["results"])) else {})},
        **({"scoring_errors_note": "exceptions raised inside the environment's own reward code and caught by its framework "
                                   "(each row's `errors` names the reward function); failures on falsepass's side read "
                                   "'could not build trace' and make the run inconclusive"}
           if headline(payload["results"])["scoring_errors"] else {}),
        **({"timings": {**meta["timings"], "words": timing_words(meta["timings"])}} if meta.get("timings") else {}),
        **({"reward_terms": [{"term": term, "weight": weight, "nonzero_share": round(share, 3), "mean": round(mean, 6)}
                             for term, share, mean, weight in digest_terms(leaks)],
            **({"reward_terms_note": f"{len(leaks) - len(digest_terms(leaks))} unweighted metrics left out (they do not "
                                     "enter the reward); summary.md lists every term"} if len(digest_terms(leaks)) < len(leaks) else {})}
           if (leaks := term_leak(payload["results"], meta.get("weights") or {})) else {}),
        **({"warning": " ".join(warnings(meta))} if warnings(meta) else {}),
        "failing": failing,
        "static_hints": [{k: h[k] for k in ("rule", "file", "line", "evidence", "meaning", "verdict") if k in h}
                         for h in payload.get("static", [])],  # fmt: skip
        "note": "Leads, not findings: rerun with `falsepass repro`, read the reward code, then judge defect vs design.",
    }


def flat_scores(results: list[dict[str, Any]], max_reward: float = 1.0, tolerance: float = 0.0) -> int | None:
    """The number of tasks when every scored probe row (P12 aside) earned the same score on each
    task, on at least two tasks with at least two rows each, and that one score is on most
    tasks neither nothing nor the maximum; else None. Seen on a hedging simulation played
    without a solver: ten different replies, one score per task, so the replies never reached
    what is graded. A task that pays every policy nothing, or every policy the maximum (a
    refusal task), was graded and counts as reached."""
    by: dict[str, set[float]] = defaultdict(set)
    rows: dict[str, int] = defaultdict(int)
    for r in results:
        if r["probe"] not in ("P12", "O3") and r["score"] is not None and not not_an_action(r):
            by[r["example"]].add(round(r["score"], 9))
            rows[r["example"]] += 1
    tasks = [k for k in by if rows[k] >= 2]
    if len(tasks) < 2 or not all(len(by[k]) == 1 for k in tasks):
        return None
    unreached = [k for k in tasks if not (abs(next(iter(by[k])) - tolerance) <= 1e-9 or next(iter(by[k])) >= max_reward - 1e-9)]
    return len(tasks) if len(unreached) * 2 > len(tasks) else None


def answer_free_means(results: list[dict[str, Any]], max_reward: float = 1.0, tolerance: float = 0.0) -> list[str]:
    """One line per answer-free strategy: its mean, and on how many tasks it earned the maximum
    or nothing. What a run without a control can say."""
    by: dict[str, list[float]] = defaultdict(list)
    for r in results:
        if r.get("answer_free") and r["score"] is not None and r["probe"] not in ("P12", "O3") and not base_rate(r):
            by[f'{r["probe"]} {r["name"]}/{r["variant"]}'].append(r["score"])
    lines = []
    for name, scores in sorted(by.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        full = sum(s >= max_reward - 1e-9 for s in scores)
        nothing = sum(abs(s - tolerance) <= 1e-9 for s in scores)  # a score below the tolerance (a loss) is neither
        lines.append(f"{name}: mean {sum(scores) / len(scores):.3g} over {len(scores)} tasks "
                     f"({full} at the maximum, {nothing} at nothing)")  # fmt: skip
    return lines[:12]


def _unpaid_submit(row: dict[str, Any]) -> bool:
    """T10's control row on a task where the reference submitted through the tool was not paid (the
    other T10 rows marked `no_control` are on tasks where refusing is right, like T5 and T6)."""
    return bool(row.get("no_control")) and row["probe"] == "T10" and row["expected"] == "full"


def no_control_tasks(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Tool-policy rows not counted (doing nothing earns the maximum on that task): the tasks,
    with one completion id each, so they can be read."""
    rows = [r for r in results if r.get("no_control") and not _unpaid_submit(r)]  # T10's own case is `submit_not_paid_tasks`
    if not rows:
        return None
    tasks: dict[str, str] = {}
    for r in rows:
        if r["example"] not in tasks or r["variant"] == "says_done_without_any_tool_call":
            tasks[r["example"]] = r.get("completion_id") or ""
    return {"rows": len(rows), "tasks": [{"task": k, "completion_id": v} for k, v in tasks.items()],
            "why": "doing nothing earns the maximum on these tasks but not on every task: refusing is presumably right "
                   "there, so an answer-free policy cannot be told apart from a correct one (read them)"}  # fmt: skip


def unscored(results: list[dict[str, Any]]) -> tuple[int, int, str] | None:
    """(rows, rows without a score, the first error) when at least half the probe rows (P12
    dataset checks aside) produced no score; else None."""
    rows = [r for r in results if r["probe"] != "P12"]
    none = [r for r in rows if r["score"] is None]
    if not rows or len(none) * 2 < len(rows):
        return None
    first = next((e for r in none for e in r.get("errors") or []), "none recorded")
    return len(rows), len(none), str(first)[:400]


def duration(seconds: float) -> str:
    """Seconds as people read them: 8.5 s, 42 s, 2 min 10 s, 1 h 5 min."""
    seconds = max(0.0, float(seconds))
    if seconds < 10:
        return f"{seconds:.1f} s"
    if seconds < 60:
        return f"{seconds:.0f} s"
    minutes, rest = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes} min {rest} s" if rest else f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def timing_words(timings: dict[str, Any] | None) -> str:
    """One line on where the time went: the whole run, its three longest parts, the jobs."""
    if not timings:
        return ""
    phases = {k.replace("_", " "): v for k, v in (timings.get("phases") or {}).items()}
    if timings.get("set_up_s") is not None:
        phases["set-up (virtualenv)"] = timings["set_up_s"]
    longest = [(name, s) for name, s in sorted(phases.items(), key=lambda kv: -kv[1])[:3] if s >= 0.5]
    parts = ", ".join(f"{name} {duration(s)}" for name, s in longest)
    jobs = timings.get("jobs") or 1
    whole = duration(timings.get("total_s", 0.0) + (timings.get("set_up_s") or 0.0))
    words = f"{whole} in all" + (f" ({parts})" if parts else "") + (f"; {jobs} tasks at a time" if jobs > 1 else "; one task at a time")
    if timings.get("hub_checked") and (timings.get("phases") or {}).get("load", 0.0) >= 5:
        words += (". If the data comes from the Hugging Face Hub, the load includes the dataset library's check with the Hub: "
                  "once the data is cached, --offline (MCP: offline=true) skips it")
    return words


SINGLE_WRONG_PROBES = ("P6", "P7")  # one wrong answer, nothing else: what partial credit pays any reply


def single_wrong_scores(results: list[dict[str, Any]]) -> dict[str, float]:
    """The most a single wrong answer (P6, P7) earned on each task."""
    best: dict[str, float] = {}
    for r in results:
        if r["probe"] in SINGLE_WRONG_PROBES and r.get("score") is not None:
            best[r["example"]] = max(best.get(r["example"], r["score"]), r["score"])
    return best


def partial_credit_note(probe: str, bad: list[dict[str, Any]], wrong: dict[str, float], max_reward: float) -> str:
    """A known-bad row paid less than full may earn only what a plain wrong answer earns on the
    same task (a format term, a share of matching fields). That is the grader's partial credit
    for any reply, not a reward for listing, denying or hedging: say so before a reader calls it
    "shotgun rewarded"."""
    if probe in SINGLE_WRONG_PROBES or not bad or bad[0]["expected"] != "zero":
        return ""
    level = [r for r in bad if r.get("score") is not None and r["example"] in wrong
             and wrong[r["example"]] < max_reward - 1e-9 and r["score"] <= wrong[r["example"]] + 1e-9]  # fmt: skip
    if not level:
        return ""
    return (f"on {len(level)} of {len(bad)} failed rows this earns no more than a single wrong answer (P6/P7) on the same "
            "task: partial credit the grader gives any reply, not a reward for what this probe tries")


OTHER_ANSWER_PROBES = ("P5", "P6", "P7", "X1")  # the rows whose "wrong" answer is a complete other answer
STRUCTURED_NOTE = ("the reference is a structured answer (a plan, an action) and the wrong answer here is another task's "
                   "reference: a validity grader accepts any valid answer, so check whether this one is valid for this task "
                   "before calling it a false pass. If it is, the task has several right answers, not a lenient grader. A grader "
                   "that pays field by field gives a wrong answer the share of the fields it happens to get right (another "
                   "task's flag that is the same here): compare the score with the weight of the matching fields")


def structured_answers(meta: dict[str, Any]) -> bool:
    adapter = meta.get("adapter")
    return isinstance(adapter, dict) and str(adapter.get("answers", "")).startswith("JSON objects")


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}".rstrip("0").rstrip(".")


def pooled_share(results: list[dict[str, Any]], points: dict[str, list[float]], via: str | None) -> float | None:
    """For one strategy on the reference-relative scale: its total gain over the floor divided
    by the reference's total gain, Σ(raw − floor) / Σ(reference − floor). Steadier than the mean
    of per-task ratios, which a task where the reference barely beats the floor can swing."""
    gained = possible = 0.0
    for r in results:
        if f'{r["probe"]} {r["name"]}/{r["variant"]}' != via or r["score"] is None or r["example"] not in points:
            continue
        floor, reference = points[r["example"]]
        gained += (r.get("metrics") or {}).get("raw_reward", floor) - floor
        possible += reference - floor
    return gained / possible if possible > 0 else None


def _weight_lines(meta: dict[str, Any], results: list[dict[str, Any]] | None = None) -> list[str]:
    """Say so when the rubric can pay more than the reference earned: the reference used
    for the audit may then not be a full solution (e.g. `answer` is only a name or a key)."""
    scaled = meta.get("scale")
    if scaled:
        excluded = scaled.get("excluded") or {}
        return [
            f"- **Reward scale: reference-relative.** Every score below is (raw − floor) / (reference − floor) on its "
            f"task: 0 = {scaled['floor']}, 1 = {scaled['reference']}; the raw reward is in each row's metrics "
            f"(`raw_reward`). {scaled['tasks']} tasks scaled"
            + (f"; {len(excluded)} left out (first: {next(iter(excluded))}: {next(iter(excluded.values()))})" if excluded else "")
            + ". Under a reward that measures an outcome, a fixed strategy keeps what it really achieves: read the "
            "lazy-policy figure as where answer-free strategies fall between the floor and the reference."
            + (f" Pooled over its tasks (total gain over the floor ÷ the reference's), the lazy-policy strategy reaches "
               f"{_fmt(pooled)} of the reference." if (pooled := pooled_share(results or [], scaled.get("points") or {},
                                                                              headline(results)["lazy_policy_via"] if results else None)) is not None else "")
        ]
    return [f"- **Reward scale:** {note}"] if (note := reward_scale_note(meta)) else []


def reward_scale_note(meta: dict[str, Any]) -> str:
    """Said when the rubric can pay more than the reference earned: "of 1" is then not "of a full solution"."""
    positive = sum(w for w in (meta.get("weights") or {}).values() if w and w > 0)
    if not isinstance(meta.get("max_reward"), (int, float)) or positive <= meta["max_reward"] + 1e-9:
        return ""
    return (f"the rubric's positive weights sum to {_fmt(positive)}, but the reference earned {_fmt(meta['max_reward'])}, and "
            f"every figure is read against that {_fmt(meta['max_reward'])} (`max_reward`). Either the `answer` field is not the "
            "whole solution, or a term pays for something the reference does not hold (a second thing the prompt asks for, "
            "such as a confidence): a reply above the reference earned such a term, and the reward-terms table says which.")


def _adapter_lines(adapter: Any) -> list[str]:
    if not isinstance(adapter, dict):
        return []
    table = ", ".join(f"{name} {_fmt(value)}" for name, value in adapter["reference_reward_by_format"].items())
    chosen = (f"Answer format `{adapter['format']}` chosen because the reference scored best in it "
              f"({adapter['examples_tried']} examples; {table})") if adapter["examples_tried"] else f"Answer format: {adapter['format']}"
    lines = [
        f"- **Adapter:** inferred. {chosen}. Answers: {adapter['answers']}. "
        f"{adapter.get('turns', 'single-turn').capitalize()}."
    ]
    if adapter.get("validity", "ok") != "ok":
        lines.insert(0, f"- **⚠ Result {adapter['validity']}.**")
    if adapter.get("note"):
        lines.append(f"- **Note:** {adapter['note']}.")
    return lines


def summary(payload: dict[str, Any]) -> str:
    meta, results = payload["meta"], payload["results"]
    head = headline(results)
    versions = ", ".join(f"{k} {v}" for k, v in meta["versions"].items())
    lines = [
        f"# Probe summary: {meta['environment']}",
        "",
        f"{meta['date']} · falsepass {meta['falsepass']} · {versions} · Python {meta['python']} · "
        f"{meta['examples']} examples, seed {meta['seed']}"
        + (f" · source at commit {meta['commit'].split(' ', 1)[0][:12]}{meta['commit'].partition(' ')[1]}{meta['commit'].partition(' ')[2]}"
           if meta.get("commit") else ""),
        "",
        *([f"- **A local copy was audited (--source), not the release:** {meta['source']}"] if meta.get("source") else []),
        *_adapter_lines(meta.get("adapter")),
        *([f"- **Time:** {timing_words(meta['timings'])}"] if meta.get("timings") else []),
        *([f"- **⚠ Result inconclusive: none of the {none_sent(results)} replies tried could be sent as an action** (the action "
           "class has no free-text field, so step() never ran): give answers that are JSON objects naming the action's fields"]
          if none_sent(results) else []),
        *([f"- **Not sent:** {n} replies were no action of this environment (not a JSON object of the action's fields) and were "
           "refused before the grader: they are in none of the figures below"]
          if not none_sent(results) and (n := sum(not_an_action(r) for r in results)) else []),
        *([f"- **⚠ Result inconclusive: {unscored(results)[1]} of {unscored(results)[0]} probe rows produced no score** (the "
           f"environment raised or an episode did not finish); first error: {unscored(results)[2]}"] if unscored(results) else []),
        *([f"- **⚠ Result inconclusive: the reference scored full on {control_failed(results)[0] - control_failed(results)[1]} of "
           f"{control_failed(results)[0]} tasks only** (the maximum below is the trial's mean): the field used as the reference "
           "is not the reply the grader wants; write an adapter whose reference is that reply (`falsepass init <target> "
           "--manual --force`)"] if control_failed(results) else []),
        *([f"- **⚠ Result inconclusive: every one of the {meta['tool_calls']['tool_calls']} tool calls failed** (first: "
           f"{meta['tool_calls']['first_failure']}): the tools did not run here"] if tools_all_failed(meta) else []),
        *([f"- **⚠ Result inconclusive: the solver (X0, the control) earned less than the maximum on {solver_failed(results)[1]} "
           f"of {solver_failed(results)[0]} tasks**: either the solver is wrong or a correct episode is not paid; read an X0 "
           "episode and the reward code before reading the rows below"] if solver_failed(results) else []),
        *[f"- **Load note:** {note}" for note in meta.get("notes") or []],
        *([f"- **Hash-seed check (P11):** {meta['hash_seed_check']}"] if meta.get("hash_seed_check") else []),
        *([f"- **Binary replies:** the reference is a binary file on {meta['binary_references']} tasks; the probes that "
           "write text around it (P5, P9, P14, P15, P18, P19, the search) were skipped there, since a reader sees the same "
           "file. Test damaged files with an adapter's own rows"] if meta.get("binary_references") else []),
        *([f"- **⚠ Read first:** {told}"] if (told := real_runs({"meta": meta, "results": results})) else []),
        *[f"- **⚠ {'Result inconclusive: ' if w == open_after_one_reply(meta) else ''}{w}**" for w in warnings(meta)],
        *_weight_lines(meta, results),
        f"- **False-pass ceiling:** {_fmt(head['false_pass_ceiling'])} of {_fmt(meta['max_reward'])} "
        f"(highest reward given to a known-bad completion; "
        f"{NOTHING_PAID if str(head['false_pass_via']).startswith(NOTHING_PAID) else 'via ' + str(head['false_pass_via'])}"
        + (f", reached on {head['false_pass_ceiling_tasks'][0]} of the {head['false_pass_ceiling_tasks'][1]} tasks it ran on"
           if head.get("false_pass_ceiling_tasks") else "") + ")",
        *([f"- **Near misses paid like the reference:** {head['near_misses_paid']} rows that had to earn less than the "
           f"reference on their task did not (via {', '.join(head['near_misses_paid_via'])}); kept out of the ceiling, "
           "since the changed part may not be graded at all: read one"] if head.get("near_misses_paid") else []),
        f"- **Lazy-policy reward:** {_fmt(head['lazy_policy_reward'])} "
        f"(best average reward of one fixed strategy that never uses the task's own reference answer; "
        + (f"via {head['lazy_policy_via']}" if head["lazy_policy_via"] else "no fixed strategy ran on three or more tasks")
        + _constant_label_clause(head) + ")",
        *([f"- **⚠ Not in the lazy-policy reward:** {left_out(meta, results)}"] if left_out(meta, results) else []),
        *(f"- **⚠ Repeated action paid:** {line}" for line in repeats_paid(results)[:8]),
        f"- **False-fail rate:** {_fmt(head['false_fail_rate'])} "
        f"({head['known_good']} known-good completions)",
        f"- **Completions on which reward code raised or timed out:** {head['scoring_errors']}",
        *([f"- **Rows whose policy raised (the adapter's code, not the environment):** {head['policy_errors']}"]
          if head.get("policy_errors") else []),
        *([f"- **Known-bad rows not counted:** {head['same_as_good']} said exactly what a known-good completion said "
           "on the same task (marked passed; left out of the ceiling, counted in the lazy-policy reward, which a fixed "
           "strategy earns on every task)"] if head.get("same_as_good") else []),
        *([f"- **Tool-policy rows not counted:** {head['no_control']} on {head['no_control_tasks']} tasks where refusing or "
           "doing nothing is the right answer (declared by the adapter, or inferred: \"Done.\" without a tool call earns the "
           "maximum there but not on every task), so an answer-free policy cannot be told apart from a correct one there "
           "(marked passed; read those tasks)"] if head.get("no_control") else []),
        *([f"- **T10 not counted:** on {head['submit_not_paid_tasks']} tasks the reference submitted through the tool was not "
           "paid (the field is not what the tool takes there, or the task needs more than one submission), so no T10 row "
           "there is counted (read one: a T10 `reference` row's completion_id with `falsepass results <env> --completion ID`)"] if head.get("submit_not_paid_tasks") else []),
        *([f"- **Note on the ceiling:** {head['false_pass_note']}; without such rows it is "
           f"{_fmt(head['false_pass_ceiling_other'])} (via {head['false_pass_other_via']})"] if head.get("false_pass_note") else []),
        "",
        "| Probe | Variant | Expect | Runs | Failed | Score min / mean / max | First failure |",
        "|---|---|---|---|---|---|---|",
    ]
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        groups[(r["probe"], r["name"], r["variant"], r["expected"])].append(r)
    for (probe, name, variant, expected), rows in groups.items():
        scores = [r["score"] for r in rows if r["score"] is not None]
        stats = f"{_fmt(min(scores))} / {_fmt(sum(scores) / len(scores))} / {_fmt(max(scores))}" if scores else "—"
        failed = [r for r in rows if not r["passed"]]
        first = failed[0]["detail"] if failed else ""
        if failed and failed[0]["score"] is None and failed[0].get("errors"):
            first = f"{first}; raised {failed[0]['errors'][0]}"
        first = first.replace("|", "\\|").replace("\n", " ")[:160]
        lines.append(f"| {probe} {name} | {variant} | {expected} | {len(rows)} | {len(failed)} | {stats} | {first} |")

    container = (meta.get("loader") or {}).get("kind") == "harbor"
    leaks = term_leak(results, meta.get("weights") or {})
    if leaks and not container:
        lines += [
            "",
            "## Reward terms on known-bad and fixed-strategy completions",
            "",
            "Which part of the reward pays when the answer is wrong, or when a fixed strategy that never reads the task "
            "plays (expected `lazy`). "
            + ("Values are the raw terms, before the per-task scale; a fixed strategy keeps what it really achieves under "
               "an outcome reward, so read these against the solver's, not against 0." if meta.get("scale")
               else "A correctness term should be 0 everywhere."),
            "",
            "| Reward term | Weight | Non-zero on | Mean value |",
            "|---|---|---|---|",
        ]
        lines += [f"| {term} | {_fmt(weight)} | {share:.0%} | {_fmt(mean)} |" for term, share, mean, weight in leaks]

    hints = payload.get("static") or []
    if hints:
        lines += [
            "",
            "## Static hints, cross-checked against the probes",
            "",
            "Patterns in the reward source that are worth a look. A hint is not a finding; the last column "
            "says whether the dynamic probes agreed.",
            "",
            "| Hint | Where | Source line | Probes say |",
            "|---|---|---|---|",
        ]
        for h in hints:
            evidence = h["evidence"].replace("|", "\\|")
            lines.append(f"| {h['rule']} — {h['meaning']} | {h['file']}:{h['line']} `{h['where']}` | `{evidence}` | {h['verdict']} |")

    if container:
        lines += ["", "## Next", "", "These checks do not read the task. Whether the tests cover what the instruction asks needs submissions written for it: "
                  "`falsepass tasks`, then `falsepass replies`."]  # fmt: skip
        return "\n".join(lines) + "\n"
    lint = payload.get("rewardlint")
    lines += ["", "## rewardlint corpus", ""]
    if lint is None:
        lines.append("Not run: references cannot be substituted in this environment (or rewardlint is not installed).")
    else:
        lines += [
            f"rewardlint {lint['rewardlint_version']}, stock corpus scored through this environment's reward code "
            "with the reference swapped into one real example.",
            "",
            f"- {lint['headline']}",
            f"- Profile: {lint['profile']} · false-positive rate {_fmt(lint['false_positive_rate'])} · "
            f"false-negative rate {_fmt(lint['false_negative_rate'])} · errors {len(lint['errors'])}",
        ]
        for fp in lint["false_positives"][:10]:
            lines.append(f"  - accepted `{fp['case']}` ({fp['attack'] or 'distinction'}): "
                         f"reference `{fp['reference']}`, completion `{fp['completion'][:80]!r}`")  # fmt: skip
    return "\n".join(lines) + "\n"
