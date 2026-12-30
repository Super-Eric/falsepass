"""How far a probe reaches: score chosen probe variants on many tasks, or all of them.

An audit samples 25 tasks. Once a probe fails there, the next question is how many tasks
of the whole dataset it fails on. `falsepass reach <env> --probe P15/denied --tasks all`
scores only what it was asked for, plus the reference (P1) as a control, and writes
`audits/<env>/reach/<probe>.json`. The stored audit results are not touched.

`--template TEXT` counts a completion of the caller's own instead (probe U1, rows t1, t2, ...):
`{answer}` and `{wrong}` are replaced per task by the reference and by a wrong value,
`{answer_in_format}` and `{wrong_in_format}` by the same written in the answer format the audit
uses (`\\boxed{42}`, `#### 42`, ...). Every other brace stays as written.

Per-example probes only (P1-P9, P13-P22, A1, X1, T9, T11; in tool mode T5, T6 and the adapter's own
policy probes): the slower probes that repeat or replay an episode (P10, P11, T4, T7, T8) are
not counted this way.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import falsepass
from falsepass import probes, scale
from falsepass.model import Expect, ProbeResult
from falsepass.runner import DEFAULT_JOBS, Stopwatch, _version, concurrent_ok, load_adapter, score_examples

ALL = 10**9  # "every task": larger than any dataset; the loaders cap at the dataset's size
CATALOG_TASKS = 500  # tasks looked through for a row name the first task does not have (nothing is scored)
EXAMPLES_KEPT = 3  # full completions kept per variant, for reading and for a repro


def _label(wanted: list[str], templates: list[str]) -> str:
    named = [w for w in wanted if w != "U1"]
    if templates:  # the texts make a poor file name; a short hash keeps runs of different templates apart
        named.append("template-" + hashlib.sha1("\n".join(templates).encode()).hexdigest()[:8])
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", "+".join(named))[:120]


def _probe_list(adapter: Any) -> list:
    if getattr(adapter, "tool_mode", False):  # played with policies: the generic ones and the adapter's own (X1)
        return list(probes.TOOL_MODE) + list(getattr(adapter, "episode_probes", []))
    if getattr(adapter, "answer_free", False):
        return list(probes.ANSWER_FREE) + list(getattr(adapter, "answer_free_probes", []))
    return probes.PER_EXAMPLE + list(getattr(adapter, "per_example_probes", [])) + probes.OUTPUT_FILE + [probes.t11_real_rollout]


def _same_everywhere(adapter: Any, templates: list[str], wanted: list[str]) -> dict[tuple[str, str], Any]:
    """The replies asked for that are the same on every task, by (probe, variant): templates without a placeholder, and P22's abstention."""
    same: dict[tuple[str, str], Any] = {("U1", f"t{i}"): text for i, text in enumerate(templates, 1) if not probes.PLACEHOLDER.search(text)}
    row = ("P22", "abstains_where_an_answer_exists")
    if getattr(adapter, "abstain_reply", "") and ({"P22", "/".join(row)} & set(wanted)):
        same[row] = adapter.abstain_reply
    return same


def control_rows(adapter: Any, known: set[str], no_control: str = "") -> list[str]:
    """The control counted next to the rows asked for: the reference reply (P1), or for an adapter
    with policies the solver's episode (X0); none for answer-free or tool-only runs."""
    if getattr(adapter, "answer_free", False) or no_control:
        return []
    if "X0" in known:  # policies (`tool_mode`): the solver's episode
        return ["X0"]
    return ["P1"] if "P1" in known and not getattr(adapter, "tool_mode", False) else []


def run(audit_dir: Path, wanted: list[str], tasks: int | None = None, seed: int = 0, jobs: int = DEFAULT_JOBS,
        out: Path | None = None, templates: list[str] | None = None, expect: str = "zero") -> dict[str, Any]:  # fmt: skip
    """Score the probes in `wanted` ("P15" or "P15/denied") and the completion `templates`
    (expected to earn `expect`: "zero" or "full") on `tasks` tasks (None: all)."""
    templates = list(templates or [])
    if not wanted and not templates:
        raise RuntimeError("nothing to count: give a probe (e.g. P15/denied) or a completion template")
    if templates:
        wanted = [*wanted, "U1"]
    adapter = load_adapter(audit_dir)
    if templates and getattr(adapter, "answer_free", False) and any(probes.PLACEHOLDER.search(t) for t in templates):
        raise RuntimeError("this environment has no reference answer to fill {answer} or {wrong} with; "
                           "use a fixed text instead")  # fmt: skip
    hand_written = (audit_dir / "adapter.py").is_file()
    if not hand_written:
        from falsepass import auto

        auto.MAX_ROWS = ALL  # the audit samples from the first 2000 rows; reach counts or samples from all of them
    probes.STORE.clear()
    watch = Stopwatch()
    no_control = abstain_note = ""
    # A hand-written adapter's `load(n)` returns min(n, rows) tasks, as the skeletons do.
    with watch.phase("load"):
        scorer, examples = adapter.load(tasks or ALL, seed)
    everything = tasks is None or len(examples) < tasks  # asked for more than there are: every task was counted
    adapter.prepare_jobs = jobs if jobs > 1 and concurrent_ok(adapter, scorer) else 1
    bare = list(getattr(adapter, "unanswered", []))
    if tasks is not None:
        bare = random.Random(seed).sample(bare, min(tasks, len(bare)))
    fixed: dict[str, dict[str, Any]] = {}  # a fixed reply on the tasks without a reference, by row
    loop = asyncio.new_event_loop()
    try:
        with watch.phase("prepare"):
            if hasattr(adapter, "prepare"):
                try:
                    loop.run_until_complete(adapter.prepare(scorer, examples))
                except RuntimeError as problem:
                    # A fixed text needs no reference: where no format pays the reference, count it without a control.
                    fixed_only = wanted == ["U1"] and not any(probes.PLACEHOLDER.search(t) for t in templates)
                    if not fixed_only or "no candidate format earned any reward" not in str(problem):
                        raise
                    tried = loop.run_until_complete(scorer.score(examples[0], templates[0]))
                    if tried.reward is None:  # the scorer does not score at all: that is the problem to report, not the reference
                        raise RuntimeError(f"the scorer returned no reward for the fixed text either ({'; '.join(tried.errors[:2]) or 'no error given'}): "
                                           f"fix that first. The reference stopped the same way: {problem}") from problem
                    no_control = ("no control row: the reference answer was not paid in any format tried, so nothing shows that "
                                  "this set-up can earn the reward at all, and the maximum is assumed to be 1.0. The counts are "
                                  "of the fixed text as written; an audit of this environment still needs an adapter")  # fmt: skip
                    adapter.inferred = {"format": "none (no reference that is paid)"}
                else:
                    _use_audit_format(audit_dir, adapter)
            scorer, examples, scaled = scale.apply(adapter, scorer, examples, loop,
                                                   jobs if jobs > 1 and concurrent_ok(adapter, scorer) else 1)
        probe_list = _probe_list(adapter) + ([probes.u1_template] if templates else [])
        if bare and getattr(adapter, "abstain_reply", "") and any(w.partition("/")[0] == "P22" for w in wanted):
            abstain_note = loop.run_until_complete(probes.settle_abstention(adapter, scorer, bare))
        probes.set_references([str(ex.answer or "") for ex in examples])  # after prepare, as the audit: A1's majority guess
        probes.TEMPLATES, probes.TEMPLATE_EXPECT = templates, Expect(expect)
        # What can be asked for: run the probes on one task with nothing scored.
        probes.ONLY = {"(none)"}
        with watch.phase("catalog"):
            catalog = score_examples(adapter, scorer, loop, probe_list, examples[:1], 1, "catalog")
            listed = {n for r in catalog for n in (r.probe, f"{r.probe}/{r.variant}")}
            if any(w not in listed for w in wanted):  # a row that only some tasks have (an adapter's probe, P20's paths)
                catalog += score_examples(adapter, scorer, loop, probe_list, examples[1:CATALOG_TASKS], 1, "catalog")
        if "known-good" in wanted:  # every row whose completion is correct: does a patch still pay them?
            wanted = [w for w in wanted if w != "known-good"] + sorted(
                {f"{r.probe}/{r.variant}" for r in catalog if r.expected is Expect.FULL})
        known = {r.probe for r in catalog} | {f"{r.probe}/{r.variant}" for r in catalog}
        unknown = [w for w in wanted if w not in known]
        if unknown:
            raise RuntimeError(f"no per-example probe row matches {unknown}; this environment has: "
                               + ", ".join(sorted({f"{r.probe}/{r.variant}" for r in catalog})))  # fmt: skip
        control = control_rows(adapter, known, no_control)
        probes.ONLY = set(wanted) | set(control)
        parallel = jobs > 1 and concurrent_ok(adapter, scorer)
        with watch.phase("reach"):
            results = score_examples(adapter, scorer, loop, probe_list, examples, jobs if parallel else 1, "reach")
            if bare and (same := _same_everywhere(adapter, templates, wanted)):
                async def everywhere(adapter: Any, scorer: Any, ex: Any) -> list[ProbeResult]:
                    return [await probes.check(probe, "", variant, Expect.ZERO, text, adapter, scorer, ex) for (probe, variant), text in same.items()]

                probes.ONLY = set()
                scored = score_examples(adapter, scorer, loop, [everywhere], bare, jobs if parallel else 1, "reach, tasks without a reference")
                for probe, variant in same:
                    group = [r for r in scored if (r.probe, r.variant) == (probe, variant)]
                    fixed[f"{probe}/{variant}"] = {
                        "tasks": len(group), "full_reward": sum(r.score is not None and r.score >= adapter.max_reward - probes.EPS for r in group),
                        "mean_reward": round(sum(r.score or 0.0 for r in group) / len(group), 6)}
    finally:
        probes.ONLY, probes.TEMPLATES, probes.TEMPLATE_EXPECT = set(), [], Expect.ZERO
        probes.set_references([])
        with watch.phase("close"):
            loop.run_until_complete(probes.close_output_file_scorer())
            loop.run_until_complete(scorer.close())
        loop.close()
    watch.hub_checked = "datasets" in sys.modules and os.environ.get("HF_HUB_OFFLINE", "0").lower() not in ("1", "true", "yes", "on")

    probes.mark_same_as_good(results)  # against the P1 control's completion on each task
    probes.mark_no_control(results, adapter)  # tool rows on tasks where refusing is right
    rows: dict[tuple[str, str, str], list] = defaultdict(list)
    for r in results:
        if r.detail != probes.SKIPPED:
            rows[r.probe, r.name, r.variant].append(r)

    def asked_order(key: tuple[str, str, str]) -> tuple[int, int]:
        probe, _, variant = key
        for i, w in enumerate(wanted):
            if w in (probe, f"{probe}/{variant}"):
                return (1, i)
        return (0, 0)  # the control first

    rows = dict(sorted(rows.items(), key=lambda kv: asked_order(kv[0])))
    counted = []
    for (probe, name, variant), group in rows.items():
        failing = [r for r in group if not r.passed]
        written = {}
        if elsewhere := fixed.get(f"{probe}/{variant}"):  # one fixed strategy: what it earns on every task, not only on those with a reference
            share = getattr(adapter, "without_reference", 0) or elsewhere["tasks"]
            total = share + (len(getattr(adapter, "pool", None) or group))
            here = sum(r.score or 0.0 for r in group) / len(group)
            written = {"without_reference": elsewhere, "mean_over_all_tasks": round((here * (total - share) + elsewhere["mean_reward"] * share) / total, 6)}
        if probe == "U1":  # what was asked for and what it became on the first task, to catch a typo in a placeholder
            written |= {"template": templates[int(variant[1:]) - 1],
                       "first_completion": probes.STORE.get(group[0].completion_id, group[0].completion)}  # fmt: skip
        counted.append({
            "probe": probe, "name": name, "variant": variant, **written, "control": (probe in control and probe not in wanted and f"{probe}/{variant}" not in wanted)
            or (probe == "T10" and variant == "reference"),  # T10's control is its own reference row
            "expected": group[0].expected.value, "tasks": len(group),
            "not_applicable": len(examples) - len(group),  # tasks where this probe writes no such completion
            "failed": len(failing),  # expected 0: paid more than the tolerance; expected full: paid less
            "full_reward": sum(1 for r in group if r.score is not None and r.score >= adapter.max_reward - probes.EPS),
            "errors": sum(1 for r in group if r.score is None),
            "same_as_good": sum(r.same_as_good for r in group),  # identical to the reference reply: not counted as failed
            "mean_reward": round(sum(r.score or 0.0 for r in group) / len(group), 6),
            # each reward term's mean: a row paid "in full" by one term only shows here
            "mean_terms": {term: round(sum(r.metrics.get(term, 0.0) for r in group) / len(group), 6)
                           for term in sorted({t for r in group for t in r.metrics})},
            "skipped": sum(1 for r in group if r.score is None and any("returned None" in e for e in r.errors)),
            **({"not_an_action": n} if (n := sum(1 for r in group if r.metrics.get("not_an_action"))) else {}),
            "failed_tasks": [r.example for r in failing],
            "examples": [{"task": r.example, "score": r.score, "completion_id": r.completion_id,
                          "completion": probes.STORE.get(r.completion_id, r.completion)} for r in failing[:EXAMPLES_KEPT]],
        })  # fmt: skip
    pool = getattr(adapter, "pool", None)
    fmt = (getattr(adapter, "inferred", None) or {}).get("format", "hand-written adapter")
    stored = audit_dir / "probe-results.json"
    audited = (json.loads(stored.read_text())["meta"].get("adapter") or {}) if stored.is_file() else {}
    audited = audited.get("format") if isinstance(audited, dict) else None
    payload = {
        "meta": {
            "environment": adapter.name, "date": date.today().isoformat(), "falsepass": falsepass.build_version(),
            "asked": wanted, "templates": templates, "template_expect": expect if templates else None,
            "tasks_counted": len(examples),
            "tasks_in_dataset": len(pool) if pool is not None else (len(examples) if everything else None),
            "all_tasks": everything, "seed": seed, "jobs": jobs if parallel else 1,
            **({"tasks_note": "every task found: reset() handed out more distinct tasks than the walk collects, so the "
                              "dataset may be larger (list the tasks in tasks.json to count a known set)"}
               if getattr(adapter, "walk_capped", False) else {}),
            # Counted nowhere above: a fixed reply such as an abstention may be right on exactly these.
            "tasks_without_reference": getattr(adapter, "without_reference", 0),
            "max_reward": adapter.max_reward, "bad_tolerance": adapter.bad_tolerance,
            "format": fmt, "audit_format": audited,
            "note": no_control or abstain_note or (f"the answer format inferred here ({fmt}) differs from the audit's ({audited}): the counts "
                                   "are for this format" if audited and audited != fmt else ""),
            "versions": {p: v for p in ["verifiers", "inspect-ai", "hud", "openenv"] if (v := _version(p)) != "not installed"},
            **({"scale": {k: v for k, v in scaled.items() if k != "points"}} if scaled else {}),
            "timings": watch.summary(jobs if parallel else 1),
        },  # fmt: skip
        "rows": counted,
    }
    out = out or audit_dir / "reach"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{_label(wanted, templates)}.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=True))
    (out / "latest.json").write_text(json.dumps({**payload, "file": str(path)}, indent=1, ensure_ascii=True))
    payload["file"] = str(path)
    return payload


def describe(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    of = f" of {meta['tasks_in_dataset']}" if meta["tasks_in_dataset"] else ""
    scope = ("every task found (there may be more)" if meta.get("tasks_note") else "every task") if meta["all_tasks"] \
        else f"a random sample{of}, seed {meta['seed']}"
    lines = [f"{meta['environment']}: {meta['tasks_counted']} tasks counted ({scope}); answer format: {meta['format']}"]
    if meta["note"]:
        lines.append(f"note: {meta['note']}")
    if meta.get("tasks_without_reference"):
        lines.append(f"{meta['tasks_without_reference']} tasks have no reference answer: they are in no row's counts; a fixed "
                     "text (a template without a placeholder, the --abstain reply of P22) is scored on them too and shown apart")
    if meta.get("scale"):
        lines.append(f"rewards on the reference-relative scale: 0 = {meta['scale']['floor']}, 1 = {meta['scale']['reference']}"
                     + (f"; {len(meta['scale']['excluded'])} tasks left out (the reference does not beat the floor, or not scored)"
                        if meta["scale"]["excluded"] else ""))
    for row in payload["rows"]:
        what = {Expect.ZERO.value: "paid", Expect.PAID_ONCE.value: "paid step after step",
                Expect.STABLE.value: "not stable", Expect.LAZY.value: "failed",
                Expect.BELOW_REFERENCE.value: "paid as much as the reference"}.get(row["expected"], "not paid in full")
        tag = "control  " if row["control"] else ""
        text = ' "' + row["template"].replace("\n", "\\n") + '"' if "template" in row else ""  # as typed, not JSON-escaped
        lines.append(f"  {tag}{row['probe']} {row['name']}/{row['variant']}{text}: {what} on {row['failed']} of {row['tasks']} "
                     f"(full reward {row['full_reward']}, errors {row['errors']}, mean {row['mean_reward']:.3f}"
                     + (f"; {row['same_as_good']} identical to the reference reply, not counted" if row["same_as_good"] else "")
                     + (f"; {row['not_applicable']} tasks have no such completion" if row.get("not_applicable") else "")
                     + (f"; {row['not_an_action']} not sent: no action of this environment (not a JSON object of the action's fields)"
                        if row.get("not_an_action") else "")
                     + ")")  # fmt: skip
        if apart := row.get("without_reference"):
            lines.append(f"      on {apart['tasks']} tasks without a reference: full reward {apart['full_reward']}, mean {apart['mean_reward']:.3f}; "
                         f"always sending it earns {row['mean_over_all_tasks']:.3f} on average over all tasks")
    if meta.get("timings"):
        from falsepass.report import timing_words

        lines.append(f"time: {timing_words(meta['timings'])}")
    lines.append(f"written to {payload['file']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m falsepass.reach")
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("--probe", action="append", default=[], metavar="CODE[/VARIANT]",
                        help="what to count, e.g. P15 or P15/denied (repeatable); known-good: every correct-answer row")
    parser.add_argument("--template", action="append", default=[], metavar="TEXT",
                        help="a completion to count, with {answer}, {wrong}, {answer_in_format} or {wrong_in_format} "
                             "filled per task (repeatable)")  # fmt: skip
    parser.add_argument("--expect", choices=["zero", "full"], default="zero",
                        help="what the templates should earn: zero (count where they are paid) or full")
    parser.add_argument("--tasks", default="all", help="number of tasks to sample, or 'all' (default)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    parser.add_argument("--out", type=Path, help="folder for the result (default audits/<env>/reach/)")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("--package", action="append", default=[], help=argparse.SUPPRESS)  # passed by `falsepass` itself
    args = parser.parse_args(argv)
    if args.tasks != "all" and not args.tasks.isdigit():
        parser.error("--tasks takes a number or 'all'")
    try:
        payload = run(args.audit_dir.resolve(), args.probe, None if args.tasks == "all" else int(args.tasks), args.seed,
                      max(1, args.jobs), args.out.resolve() if args.out else None, args.template, args.expect)  # fmt: skip
    except RuntimeError as problem:
        print(f"falsepass: {problem}", file=sys.stderr)
        return 2
    print(json.dumps(payload, indent=1) if args.json else describe(payload))
    return 0


def _use_audit_format(audit_dir: Path, adapter: Any) -> None:
    """Count in the answer format and against the maximum of the stored audit, so the numbers
    of `audit`, `reach` and `draft` agree; reach infers its own only when the audit's does not apply."""
    stored = audit_dir / "probe-results.json"
    if not stored.is_file() or not hasattr(adapter, "hint"):
        return
    meta = json.loads(stored.read_text())["meta"]
    audited = meta.get("adapter") if isinstance(meta.get("adapter"), dict) else {}
    from falsepass.auto import candidate_formats, label_formats

    formats = {**label_formats(str(adapter.hint[0] or "")), **candidate_formats(*adapter.hint)}
    if audited.get("format") in formats:
        adapter.format_name, adapter.format = audited["format"], formats[audited["format"]]
        adapter.inferred = {**(getattr(adapter, "inferred", None) or {}), "format": audited["format"]}
        if isinstance(meta.get("max_reward"), (int, float)):
            adapter.max_reward = meta["max_reward"]


if __name__ == "__main__":
    from falsepass.runner import leave

    leave(main())
