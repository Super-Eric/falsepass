"""One view over many audits: which probe fails where, and what the caller's own replies showed.

    falsepass overview --by-probe [AUDIT ...] [--json]

`overview` without it keeps its one row per environment. Read from what is on disk; nothing is run.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from falsepass import report
from falsepass.replies import FOLDER

DISAGREES = ("false_pass", "false_fail", "partly_paid", "same_as_reference")
OWN = ("latest.json", "tasks.json", "completions.json", "input.json")  # what falsepass itself names; the rest are copies per input file
SHOWN = 5


def folders(names: list[str], root: Path) -> list[Path]:
    """The named audits (a name under `root`, or a path), or every folder under `root` that holds a run."""
    if not names:
        found = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
        return [p for p in found if (p / "probe-results.json").is_file() or (p / FOLDER / "latest.json").is_file()]
    found = [path if (path := root / name).is_dir() else Path(name) for name in names]
    if missing := [str(p) for p in found if not p.is_dir()]:
        raise RuntimeError(f"no such audit: {', '.join(missing)}")
    return found


def scored_replies(folder: Path) -> list[dict[str, Any]]:
    """The caller's replies, each once: a file scored twice counts as it came out last, and `latest.json` only if no copy is there.
    Batches scored on a patched copy (`--source`) are left out."""
    kept = sorted((p for p in (folder / FOLDER).glob("*.json") if p.name not in OWN), key=lambda p: p.stat().st_mtime)
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    for path in kept or [p for p in [folder / FOLDER / "latest.json"] if p.is_file()]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("meta", {}).get("source"):  # a patched copy's: not what the release does
            continue
        for row in payload.get("rows") or []:
            rows[path.stem, str(row.get("task")), str(row.get("name"))] = {**row, "file": path.name}
    return list(rows.values())


def by_probe(paths: list[Path]) -> dict[str, Any]:
    audits, probes = [], defaultdict(list)
    for folder in paths:
        entry: dict[str, Any] = {"audit": folder.name}
        if (stored := folder / "probe-results.json").is_file():
            payload = json.loads(stored.read_text(encoding="utf-8"))
            meta, head = payload["meta"], report.headline(payload["results"])
            entry |= {"environment": meta["environment"], "date": meta.get("date"), "falsepass": meta.get("falsepass"), "tasks": meta.get("examples"),
                      **{k: head[k] for k in ("false_pass_ceiling", "lazy_policy_reward", "false_fail_rate", "scoring_errors")}}  # fmt: skip
            if warned := report.warnings(meta):
                entry["warning"] = " ".join(warned)
            groups = defaultdict(list)
            for row in payload["results"]:
                groups[row["probe"], row["name"], row["expected"]].append(row)
            for key, rows in groups.items():
                if failed := [r for r in rows if not r["passed"]]:
                    variants = sorted({r["variant"] for r in failed})
                    probes[key].append({"audit": folder.name, "failed": len(failed), "runs": len(rows), "variants": variants[:SHOWN],
                                        **({"more_variants": len(variants) - SHOWN} if len(variants) > SHOWN else {}),
                                        "tasks": sorted({str(r["example"]) for r in failed})[:SHOWN]})  # fmt: skip
        if rows := scored_replies(folder):
            counts: dict[str, int] = defaultdict(int)
            for row in rows:
                counts[row["outcome"]] += 1
            entry["replies"] = {"scored": len(rows), "outcomes": dict(sorted(counts.items())),
                                "disagreements": [{k: r.get(k) for k in ("task", "name", "outcome", "score", "file")} for r in rows if r["outcome"] in DISAGREES]}
        audits.append(entry)
    failing = [{"probe": p, "name": n, "expected": e, "audits": rows} for (p, n, e), rows in probes.items()]
    failing.sort(key=lambda g: (-len(g["audits"]), g["probe"], g["name"]))
    return {"audits": audits, "failing": failing, "note": "Leads, not findings: `falsepass results <audit>` shows the rows, `falsepass repro <audit>` replays them."}


def describe(view: dict[str, Any]) -> str:
    lines = [f"{len(view['audits'])} audits", ""]
    if any("environment" in a for a in view["audits"]):
        lines += ["| Audit | Tasks | False-pass ceiling | Lazy-policy reward | False-fail rate | Scoring errors |", "|---|---|---|---|---|---|"]
        lines += [f"| {a['audit']} | {a['tasks']} | {report._fmt(a['false_pass_ceiling'])} | {report._fmt(a['lazy_policy_reward'])} | "
                  f"{report._fmt(a['false_fail_rate'])} | {a['scoring_errors']} |" for a in view["audits"] if "environment" in a]  # fmt: skip
        lines += ["", *(f"warning, {a['audit']}: {a['warning']}" for a in view["audits"] if a.get("warning"))]
    lines += ["Rows that failed, by probe:" if view["failing"] else "No probe row failed."]
    for group in view["failing"]:
        lines.append(f"  {group['probe']} {group['name']} (expected {group['expected']}): {len(group['audits'])} audits")
        for a in group["audits"]:
            more = f" and {a['more_variants']} more" if a.get("more_variants") else ""
            lines.append(f"    {a['audit']}: {a['failed']} of {a['runs']} rows; {', '.join(a['variants'])}{more}")
    if with_replies := [a for a in view["audits"] if a.get("replies")]:
        lines += ["", "Your own replies:"]
        for a in with_replies:
            lines.append(f"  {a['audit']}: {a['replies']['scored']} scored; " + ", ".join(f"{n} {k}" for k, n in a["replies"]["outcomes"].items()))
            lines += [f"    {d['outcome']:<11} {d['task']} {d['name']}: earns {d['score']}" for d in a["replies"]["disagreements"]]
    return "\n".join([*lines, "", view["note"]])
