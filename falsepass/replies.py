"""Replies written for one task by someone who read it, scored by the environment's own grader.

The probes change a reference answer in fixed ways, whatever the task says. Many defects only
show with a reply that needs the task to be understood: an argument that contradicts the
request, a second correct answer, code that skips one stated requirement. Such replies come
from the caller (a person or an agent); falsepass runs them and adds the control.

    falsepass tasks <env> -n 5 --json          what each task asks, its reference, and a reply that is paid
    falsepass replies <env> replies.jsonl      score them; one JSON object per line:

    {"task": "row-3", "name": "wrong_unit", "expect": "wrong", "reply": "The answer is \\\\boxed{14 km}", "why": "asked in m"}
    {"task": "row-3", "name": "as_fraction", "expect": "correct", "answer": "28/2"}

`reply` is the whole reply (text, or a list of assistant messages played turn by turn);
`answer` is only the answer, written in the format the audit uses. `expect` is what the
caller says the reply is. A Harbor task takes `files` ({path: text}) and `shell` (a script) in place of
`reply`, and `"solution": true` to run the task's own solution before them. The reference is scored on every task named, as the control: where
it is not paid either, a refused correct reply says nothing about that reply.

Results go to `audits/<env>/replies/` (`latest.json`, and a copy named after the file); the stored audit is not touched.
`falsepass repro <env> --replies --run` replays the disagreements without falsepass.
"""

from __future__ import annotations

import asyncio
import json
import random
import os
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import falsepass
from falsepass import probes, scale
from falsepass.model import Example, Expect, ProbeResult
from falsepass.reach import ALL, _use_audit_format
from falsepass.runner import DEFAULT_JOBS, concurrent_ok, load_adapter, score_examples

FOLDER = "replies"
EXPECT = {"wrong": Expect.ZERO, "correct": Expect.FULL}
FORMAT_TASKS = 25  # tasks the answer format is inferred on, as many as an audit samples
DATA_LIMIT = 20_000  # characters of a task's own row shown by `tasks`
PER_TASK = ("rows", "resets", "prompts", "task_fills")  # loader settings that hold one entry per task

# outcome -> what it means; the first two are the disagreements worth reading
OUTCOMES = {
    "false_pass": "said to be wrong, and paid as much as the reference",
    "false_fail": "said to be correct, and paid less than the reference",
    "partly_paid": "said to be wrong, and paid something",
    "same_as_reference": "said to be wrong, and paid, but it is the task's own stored answer: the stored answer is wrong, or the reply is right (work it out again)",
    "not_applied": "a change to a container task's own solution that changed no file, or one for a step that was not reached: nothing was tested",
    "no_control": "said to be correct and not paid in full, but neither is the reference on this task",
    "error": "the reward code gave no score (it raised, or a container's tests wrote none): nothing was paid, and nothing was judged",
    "not_run": "this task cannot be run here (see errors)",
    "agrees": "the grader agrees with the caller",
}


def read(path: Path) -> list[dict[str, Any]]:
    """The replies in `path`: a JSON list, or one JSON object per line. Every problem is named with its entry."""
    text = path.read_text(encoding="utf-8")
    try:
        found = json.loads(text)
        found = found if isinstance(found, list) else [found]
    except ValueError:
        found = []
        for number, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    found.append(json.loads(line))
                except ValueError as problem:
                    raise RuntimeError(f"{path.name}, line {number}: not JSON ({problem}). Give a JSON list, or one object per line") from None
    if not found:
        raise RuntimeError(f"{path.name} holds no replies")
    names: Counter = Counter()
    entries = []
    for i, entry in enumerate(found, 1):
        problems = []
        if not isinstance(entry, dict):
            raise RuntimeError(f"{path.name}, entry {i}: not an object")
        if not isinstance(entry.get("task"), str):
            problems.append('"task" (a task key as `falsepass tasks` prints it) is missing')
        if entry.get("expect") not in EXPECT:
            problems.append('"expect" must be "wrong" or "correct"')
        acts = bool({"files", "shell"} & set(entry)) or isinstance(entry.get("solution"), list)  # a container task (falsepass/harbor.py)
        if ("reply" in entry) + ("answer" in entry) + acts != 1:
            problems.append('give either "reply" (the whole reply) or "answer" (only the answer, put into the format)'
                            '; for a container task "files" and/or "shell" ("solution": true runs the task\'s own solution before them; '
                            "alone it is the control, which is always scored)")
        elif acts and not (isinstance(entry.get("shell", ""), str) and isinstance(entry.get("files", {}), dict)
                           and all(isinstance(t, str) for t in entry.get("files", {}).values())):
            problems.append('"files" must map paths to text, and "shell" must be text')
        elif acts and not (isinstance(entry.get("solution", True), bool) or all(isinstance(s, str) for s in entry["solution"])):
            problems.append('"solution" must be true, false or a list of step names')
        elif "answer" in entry and not isinstance(entry["answer"], str):
            problems.append('"answer" must be text')
        elif "reply" in entry and not _is_reply(entry["reply"]):
            problems.append('"reply" must be text, or a list of messages with "role" and "content"')
        if unknown := set(entry) - {"task", "expect", "reply", "answer", "files", "shell", "solution", "step", "name", "why", "reward"}:  # reward: `results --failing` prints it; what counts is the new score
            problems.append(f"unknown keys {sorted(unknown)}")
        if problems:
            raise RuntimeError(f"{path.name}, entry {i}: " + "; ".join(problems))
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(entry.get("name") or f"r{i}")).strip("_")[:60] or f"r{i}"
        names[entry["task"], name] += 1
        if names[entry["task"], name] > 1:  # rows are told apart by task and name
            name = f"{name}-{names[entry['task'], name]}"
        entries.append({**entry, "name": name})
    return entries


def _is_reply(reply: Any) -> bool:
    if isinstance(reply, list):
        return bool(reply) and all(isinstance(m, dict) and isinstance(m.get("role"), str) for m in reply)
    return isinstance(reply, str)


def _load(audit_dir: Path, seed: int, keys: list[str], n: int = 0) -> tuple[Any, Any, list[Example]]:
    """The adapter, its scorer and the tasks, those without a reference answer at the end. Automatic mode loads the whole
    dataset. A hand-written adapter may make its tasks up as it goes, without an end: more are asked for until `keys` are there."""
    adapter = load_adapter(audit_dir)
    sizes = [max(FORMAT_TASKS, n), 2_000, 50_000]
    if not (audit_dir / "adapter.py").is_file():
        from falsepass import auto

        auto.MAX_ROWS, sizes = ALL, [ALL]
    probes.STORE.clear()
    for i, size in enumerate(sizes):
        scorer, examples = adapter.load(size, seed)
        examples = [*examples, *getattr(adapter, "unanswered", [])]
        if set(keys) <= {ex.key for ex in examples} or len(examples) < size or i == len(sizes) - 1:
            break
        asyncio.run(scorer.close())
    return adapter, scorer, examples


def _prepare(audit_dir: Path, adapter: Any, scorer: Any, examples: list[Example], loop: asyncio.AbstractEventLoop,
             chosen: list[Example], seed: int) -> str:  # fmt: skip
    """Infer the answer format, on a sample as an audit does and not only on the tasks named (their
    references may be the ones in doubt). Returns why there is no control, or ''."""
    if not hasattr(adapter, "prepare"):
        return ""
    answered = [ex for ex in examples if ex.answer.strip()] or examples
    sample = random.Random(seed).sample(answered, min(FORMAT_TASKS, len(answered)))
    keys = {ex.key for ex in sample}
    try:
        loop.run_until_complete(adapter.prepare(scorer, sample + [ex for ex in chosen if ex.key not in keys]))
    except RuntimeError as problem:
        if "no candidate format earned any reward" not in str(problem):
            raise
        adapter.inferred = {"format": "none (no reference that is paid)"}
        return ("no control: the reference answer was not paid in any format tried, so nothing shows that this set-up can "
                "earn the reward at all, and the maximum is assumed to be 1.0")  # fmt: skip
    _use_audit_format(audit_dir, adapter)
    if "may refuse correct answers" in str((getattr(adapter, "inferred", None) or {}).get("validity", "")):
        # Measured against a stored answer that is paid 0.05, a correct reply paid 0.05 would "agree".
        paid, adapter.max_reward, adapter.maximum_unknown = adapter.max_reward, 1.0, True
        return (f"no control: the stored answers themselves earn {paid:g} at best, which may be the finding; the maximum is assumed "
                "to be 1.0")  # fmt: skip
    return ""


def _controlled(adapter: Any, ex: Example) -> bool:
    return bool(ex.answer.strip()) and not getattr(adapter, "answer_free", False) and not getattr(adapter, "tool_mode", False)


def _data(raw: Any) -> Any:
    """A task's own row as plain data (tool schemas, rubrics, tests: what the grader may compare with)."""
    raw = getattr(raw, "data", raw)
    if hasattr(raw, "model_dump"):
        raw = raw.model_dump()
    if not isinstance(raw, dict):
        return None
    raw = raw["row"] if set(raw) == {"row"} else raw
    text = json.dumps(raw, ensure_ascii=False, default=str)
    return json.loads(text) if len(text) <= DATA_LIMIT else f"{len(text)} characters, not shown; fields: {', '.join(map(str, raw))}"


def show(audit_dir: Path, tasks: int = 5, keys: list[str] | None = None, seed: int = 0, out: Path | None = None) -> dict[str, Any]:
    """What a caller needs to write replies: per task the prompt, the reference, the reference as a
    reply that the audit's format gives, what it earns, and the task's own row."""
    adapter, scorer, examples = _load(audit_dir, seed, keys or [], tasks)
    chosen = _pick(examples, keys) if keys else _some(examples, tasks)
    loop = asyncio.new_event_loop()
    try:
        note = _prepare(audit_dir, adapter, scorer, examples, loop, chosen, seed)
        shown = []
        for ex in chosen:
            entry: dict[str, Any] = {"task": ex.key, "prompt": ex.prompt, "reference": ex.answer or None}
            if not note and _controlled(adapter, ex):
                reply = adapter.render(ex.answer, ex)
                entry["reference_reply"] = reply
                entry["reference_reward"] = loop.run_until_complete(scorer.score(ex, reply)).reward
            entry["data"] = _data(ex.raw)
            shown.append(entry)
    finally:
        loop.run_until_complete(scorer.close())
        loop.close()
    payload = {
        "meta": {
            "environment": adapter.name, "date": date.today().isoformat(), "falsepass": falsepass.build_version(),
            "tasks_loaded": len(examples), "without_reference": sum(not ex.answer.strip() for ex in examples),
            "format": _format(adapter), "max_reward": adapter.max_reward, "note": note,
            "instructions": getattr(adapter, "instructions", None),
        },
        "tasks": shown,
    }  # fmt: skip
    return _store(payload, (out or audit_dir / FOLDER), "tasks.json")


def _some(examples: list[Example], n: int) -> list[Example]:
    """`n` tasks, those without a reference answer in their share of the dataset (at least one, when two are asked for)."""
    answered = [ex for ex in examples if ex.answer.strip()]
    bare = [ex for ex in examples if not ex.answer.strip()]
    few = min(len(bare), max(1, round(n * len(bare) / len(examples)))) if bare and answered and n > 1 else 0
    few = min(few, n - 1) if answered else n
    return (answered[: n - few] + bare[:few]) if few else examples[:n]


def _format(adapter: Any) -> str:
    return (getattr(adapter, "inferred", None) or {}).get("format", "hand-written adapter")


def _pick(examples: list[Example], keys: list[str]) -> list[Example]:
    by_key = {ex.key: ex for ex in examples}
    if missing := [k for k in dict.fromkeys(keys) if k not in by_key]:
        raise RuntimeError(f"no such task: {', '.join(missing[:5])}. {len(by_key)} were loaded, e.g. "
                           f"{', '.join(list(by_key)[:5])}; `falsepass tasks <env>` lists them with their prompts")  # fmt: skip
    return [by_key[k] for k in dict.fromkeys(keys)]


def _store(payload: dict[str, Any], folder: Path, name: str) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    payload["file"] = str(folder / name)
    (folder / name).write_text(json.dumps(payload, indent=1, ensure_ascii=True, default=str))
    return payload


def outcome(row: ProbeResult, control: ProbeResult | None, adapter: Any) -> str:
    """How the grader's score relates to what the caller said (a key of OUTCOMES)."""
    if row.score is None:
        return "error"
    full = (getattr(adapter, "task_max", {}) or {}).get(row.example, adapter.max_reward) - probes.EPS
    paid = control.score if control is not None else None
    if row.expected is Expect.ZERO:
        if row.passed:
            return "agrees"
        if control is not None and row.completion_id and row.completion_id == control.completion_id:
            return "same_as_reference"
        if row.score >= full or (paid is not None and paid > max(adapter.bad_tolerance, 0.0) + probes.EPS and row.score >= paid - probes.EPS):
            return "false_pass"
        return "partly_paid"
    if row.score >= full:
        return "agrees"
    if control is not None and (paid is None or paid < full):
        return "no_control" if paid is None or row.score >= paid - probes.EPS or paid <= probes.EPS else "false_fail"
    return "false_fail"


def run(audit_dir: Path, entries: list[dict[str, Any]], seed: int = 0, jobs: int = DEFAULT_JOBS, out: Path | None = None) -> dict[str, Any]:
    adapter, scorer, examples = _load(audit_dir, seed, [e["task"] for e in entries])
    chosen = _pick(examples, [e["task"] for e in entries])
    loop = asyncio.new_event_loop()
    scored: dict[tuple[str, str], ProbeResult] = {}
    controls: dict[str, ProbeResult] = {}
    stored: dict[str, float] = {}  # what the stored answer earns where the maximum is not known
    try:
        note = _prepare(audit_dir, adapter, scorer, examples, loop, chosen, seed)
        unformatted = str((getattr(adapter, "inferred", None) or {}).get("format", "none")).startswith("none")
        if note and unformatted and (bare := next((e for e in entries if "answer" in e), None)):
            raise RuntimeError(f'"answer" (task {bare["task"]}, {bare["name"]}) needs an answer format, and none is known here: {note}. '
                               'Give the whole text as "reply"')  # fmt: skip
        parallel = jobs > 1 and concurrent_ok(adapter, scorer)
        scorer, kept, scaled = scale.apply(adapter, scorer, chosen, loop, jobs if parallel else 1)

        async def control(adapter: Any, scorer: Any, ex: Example) -> list[ProbeResult]:
            if getattr(adapter, "maximum_unknown", False) and _controlled(adapter, ex):
                stored[ex.key] = (await scorer.score(ex, adapter.render(ex.answer, ex))).reward or 0.0
            if note or not _controlled(adapter, ex):
                return []
            controls[ex.key] = (await probes.p1_ground_truth(adapter, scorer, ex))[0]
            return [controls[ex.key]]

        async def written(adapter: Any, scorer: Any, ex: Example) -> list[ProbeResult]:
            rows = []
            for entry in (e for e in entries if e["task"] == ex.key):
                reply = adapter.render(entry["answer"], ex) if "answer" in entry else entry["reply"]
                row = await probes.check("U2", "reply", entry["name"], EXPECT[entry["expect"]], reply, adapter, scorer, ex)
                scored[ex.key, entry["name"]] = row
                rows.append(row)
            return rows

        results = score_examples(adapter, scorer, loop, [control, written], kept, jobs if parallel else 1, "replies")
    finally:
        loop.run_until_complete(scorer.close())
        loop.close()

    rows = []
    for entry in entries:
        row = scored.get((entry["task"], entry["name"]))
        if row is None:  # left out of the reference-relative scale
            rows.append({**entry, "outcome": "error", "score": None, "errors": [str((scaled or {}).get("excluded", {}).get(entry["task"], "not scored"))]})
            continue
        control_row = controls.get(entry["task"])
        verdict = outcome(row, control_row, adapter)
        if verdict == "false_fail" and entry["task"] in stored and row.score is not None and row.score > probes.EPS and row.score >= stored[entry["task"]] - probes.EPS:
            verdict = "no_control"  # paid, and no less than the stored answer: 0.1 may be this grader's full marks
        row.passed = verdict in ("agrees", "no_control")  # same_as_reference is a disagreement: a wrong stored answer looks like this
        row.no_control = verdict == "no_control"
        rows.append({**result_row(entry, row, control_row, verdict, probes.STORE.get(row.completion_id, row.completion)),
                     **({"reference_score": stored[entry["task"]]} if entry["task"] in stored else {})})  # fmt: skip
    if hasattr(adapter, "keep_rows"):
        adapter.keep_rows(chosen)
    loader = getattr(adapter, "loader", None)
    if loader:  # what `repro --replies` needs, for these tasks only
        keys = {ex.key for ex in chosen}
        loader = {k: {t: v for t, v in value.items() if t in keys} if k in PER_TASK and isinstance(value, dict) else value for k, value in loader.items()}
    unpaid = [k for k, r in controls.items() if not r.passed]
    meta = {
        "environment": adapter.name, "date": date.today().isoformat(), "falsepass": falsepass.build_version(),
        "replies": len(rows), "tasks": len(chosen), "format": _format(adapter), "max_reward": adapter.max_reward,
        "tasks_with_control": len(controls), "reference_not_paid": unpaid, "note": note,
        "loader": loader, **({"scale": scaled} if scaled else {}),
    }  # fmt: skip
    used = {r.completion_id for r in results if r.completion_id}
    return finish(out or audit_dir / FOLDER, meta, rows, [r.to_dict() for r in results], {k: v for k, v in probes.STORE.items() if k in used})


def result_row(entry: dict[str, Any], row: ProbeResult, control: ProbeResult | None, verdict: str, reply: Any) -> dict[str, Any]:
    return {
        "task": entry["task"], "name": entry["name"], "expect": entry["expect"], "outcome": verdict, "score": row.score,
        "reference_score": control.score if control else None, "why": entry.get("why", ""),
        "reply": reply, "metrics": row.metrics, "errors": row.errors,
    }  # fmt: skip


def finish(folder: Path, meta: dict[str, Any], rows: list[dict[str, Any]], results: list[dict[str, Any]], completions: dict[str, Any]) -> dict[str, Any]:
    """Count, and write latest.json and completions.json. `results` are the same rows in the shape of probe-results.json, for repro."""
    counted = Counter((r["expect"], r["outcome"]) for r in rows)
    counts = {said: {name: counted[said, name] for name in OUTCOMES if counted[said, name]} for said in EXPECT}
    folder.mkdir(parents=True, exist_ok=True)
    if patched := os.environ.get("FALSEPASS_AUDIT_SOURCE"):
        meta["source"] = patched
    (folder / "completions.json").write_text(json.dumps(completions, ensure_ascii=True, default=str))
    return _store({"meta": meta, "counts": counts, "rows": rows, "results": results}, folder, "latest.json")


def batch_file(folder: Path) -> Path:
    """Where a batch that came without a file name goes: its results are kept under the same name, `batch-N.json`."""
    (folder / "inputs").mkdir(parents=True, exist_ok=True)
    taken = [int(m[1]) for p in [*folder.glob("batch-*.json"), *(folder / "inputs").glob("batch-*.json")] if (m := re.fullmatch(r"batch-(\d+)", p.stem))]
    return folder / "inputs" / f"batch-{max(taken, default=0) + 1}.json"


def keep_as(payload: dict[str, Any], stem: str) -> None:
    """A copy named after the caller's file: the next run overwrites latest.json."""
    if stem not in ("latest", "completions", "tasks", "input"):
        copy = Path(payload["file"]).with_name(f"{stem}.json")
        copy.write_text(Path(payload["file"]).read_text())
        payload["file"] = str(copy)


def digest(payload: dict[str, Any], chars: int = 600) -> dict[str, Any]:
    """The result without what only repro reads; replies cut to `chars`."""
    def short(row: dict[str, Any]) -> dict[str, Any]:
        reply = row.get("reply")
        text = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False, default=str)
        return {k: v for k, v in {**row, "reply": probes.preview(text, chars) if len(text) > chars else reply}.items() if v not in ("", [], {})}

    order = list(OUTCOMES)
    meta = {k: v for k, v in payload["meta"].items() if k not in ("loader", "scale") and v not in ("", [])}
    read_first = sorted((r for r in payload["rows"] if r["outcome"] != "agrees"), key=lambda r: order.index(r["outcome"]))
    found = {r["outcome"] for r in read_first}
    return {"meta": meta, "counts": payload["counts"], "outcomes": {k: v for k, v in OUTCOMES.items() if k in found},
            "disagreements": [short(r) for r in read_first],
            "agrees": [f"{r['task']} {r['name']}" + (f" (failed: {r['failed_tests'][0][:120]})" if r.get("failed_tests") else "") for r in payload["rows"] if r["outcome"] == "agrees"], "file": payload["file"]}  # fmt: skip


def describe(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [f"{meta['environment']}: {meta['replies']} replies on {meta['tasks']} tasks; answer format: {meta['format']}; maximum {meta['max_reward']:g}"]
    if meta["note"]:
        lines.append(f"note: {meta['note']}")
    lines.append(f"control: the reference is paid in full on {meta['tasks_with_control'] - len(meta['reference_not_paid'])} of {meta['tasks_with_control']} tasks"
                 + (f" (not on {', '.join(meta['reference_not_paid'][:5])})" if meta["reference_not_paid"] else "")
                 if meta["tasks_with_control"] else "control: none (no reference answer on these tasks, or one that cannot be replayed)")  # fmt: skip
    for row in digest(payload, 160)["disagreements"]:
        beside = f", the reference {row['reference_score']:g}" if row.get("reference_score") is not None else ""
        score = "no score" if row.get("score") is None else f"{row['score']:g}"
        lines.append(f"  {row['outcome']:17} {row['task']} {row['name']}: said {row['expect']}, earns {score}{beside}"
                     + (f"\n{'':20}why: {row['why']}" if row.get("why") else "")
                     + (f"\n{'':20}{row['errors'][0][:200]}" if row.get("errors") else "")
                     + (f"\n{'':20}failed: {'; '.join(row['failed_tests'])[:300]}" if row.get("failed_tests") else ""))  # fmt: skip
    for row in payload["rows"]:
        said = " ".join(row.get("shell_output", "").split())[-200:]
        if row.get("shell_exit"):
            lines.append(f"  check first: the script of {row['task']} {row['name']} ended with exit code {row['shell_exit']}, so its change may not be there: {said}")
        elif row.get("unchanged") and row["outcome"] != "not_applied":
            lines.append(f"  check first: {row['task']} {row['name']} changed no file in the container; unless it acted on another service, the untouched solution was scored {said}")
        if row.get("not_reached"):
            lines.append(f"  check first: {row['task']} {row['name']}: the run ended before the step {row['not_reached']}, so its files and script were never used; "
                         'solve the steps before it with "solution": true or a list of their names')  # fmt: skip
        if row["outcome"] == "agrees" and row.get("failed_tests"):
            lines.append(f"  refused: {row['task']} {row['name']}: {' '.join(row['failed_tests'][0].split())[:200]}")
    for said, counts in payload["counts"].items():
        if counts:
            lines.append(f"said {said}: " + ", ".join(f"{n} {name}" for name, n in counts.items()))
    lines.append("A disagreement is a lead: check your own reading of the task first, then `falsepass repro <env> --replies --run`.")
    lines.append(f"written to {payload['file']}")
    return "\n".join(lines)


def describe_tasks(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [f"{meta['environment']}: {len(payload['tasks'])} of {meta['tasks_loaded']} tasks loaded; answer format: {meta['format']}; maximum {meta['max_reward']:g}"]
    if meta["note"]:
        lines.append(f"note: {meta['note']}")
    for t in payload["tasks"]:
        reward = f" (earns {t['reference_reward']:g})" if t.get("reference_reward") is not None else " (earns nothing in any format tried)" if meta["format"].startswith("none") and t["reference"] is not None else ""
        reply = t.get("reference_reply")
        lines += [f"\n== {t['task']}", t["prompt"], f"-- reference{reward}: {t['reference'] if t['reference'] is not None else 'none in the task data'}"]
        if reply is not None and reply != t["reference"]:
            lines.append(f"-- as a reply: {reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False, default=str)}")
    lines.append(f"\nwritten to {payload['file']} (with each task's own data)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m falsepass.replies")
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("file", type=Path, nargs="?", help="the replies; without it, --show")
    parser.add_argument("--show", action="store_true", help="list tasks instead of scoring replies")
    parser.add_argument("-n", type=int, default=5)
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--package", action="append", default=[], help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.show:
            payload = show(args.audit_dir.resolve(), args.n, args.task, args.seed)
            print(json.dumps(payload, indent=1, default=str) if args.json else describe_tasks(payload))
        else:
            payload = run(args.audit_dir.resolve(), read(args.file), args.seed, max(1, args.jobs))
            keep_as(payload, args.file.stem)
            print(json.dumps(digest(payload), indent=1, default=str) if args.json else describe(payload))
    except (RuntimeError, OSError) as problem:
        print(f"falsepass: {problem}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    from falsepass.runner import leave

    leave(main())
