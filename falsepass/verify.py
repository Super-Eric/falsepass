"""`falsepass verify-fix <env> --source DIR` — does a patch fix what the report says, and only that?

Reruns a stored repro script with the environment installed from a patched local folder
and compares its output, line by line, with the stored `*.output.txt`. A fix is ready
to send when exactly the lines of the finding change and every other line is
byte-identical.

The install line comes from the first header line of the stored output (`# uv run ...`),
which records how the stored run was made, with the environment package swapped for the
patched folder. Without such a header it is built from `env.toml`.

A patched folder without a `pyproject.toml` (an audit's own `src/`, unpacked from the Hub
wheel) is laid over the released package instead: the release stays installed, so its
dependencies are right, and the folder goes first on `PYTHONPATH`. With no stored output
yet, the unpatched script is run once first and its output stored as the baseline.
"""

from __future__ import annotations

import difflib
import hashlib
import re
import shlex
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Change:
    before: str | None  # None: line added by the patch
    after: str | None  # None: line removed by the patch


def body(text: str) -> list[str]:
    """Output lines without the header lines a stored run starts with."""
    lines = text.splitlines()
    while lines and lines[0].startswith("# "):
        lines.pop(0)
    return lines


def changes(before: list[str], after: list[str]) -> list[Change]:
    found: list[Change] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        old, new = before[i1:i2], after[j1:j2]
        for k in range(max(len(old), len(new))):
            found.append(Change(old[k] if k < len(old) else None, new[k] if k < len(new) else None))
    return found


def stored_command(output: Path) -> list[str] | None:
    first = output.read_text().splitlines()[:1]
    if first and first[0].startswith("# uv run"):
        # A hand-written header may end in a note after the command: "...repro.py   (2026-11-15; run twice ...)".
        return shlex.split(re.split(r"\s{2,}\(", first[0][2:], maxsplit=1)[0])
    return None


def _without_isolation(command: list[str]) -> list[str]:
    """`python -I` ignores PYTHONPATH, so an overlay would never be imported: drop the flag."""
    out, after_python = [], False
    for part in command:
        if after_python and part == "-I":
            after_python = False
            continue
        after_python = Path(part).name.startswith("python") and not part.endswith(".py")
        out.append(part)
    return out


def source_floor(source: Path) -> str | None:
    """The lowest verifiers version the patched source accepts, from its pyproject.toml."""
    import re

    from falsepass.hub import declared_verifiers

    pyproject = source / "pyproject.toml"
    if not pyproject.is_file():
        return None
    requirement = declared_verifiers(tomllib.loads(pyproject.read_text()).get("project", {}).get("dependencies", []))
    floor = re.search(r"(?:>=|==)\s*([\w.]+)", requirement)
    return floor.group(1) if floor else None


def patched(command: list[str], env: dict, source: Path) -> list[str]:
    """The same command with the environment package taken from `source`. If the source
    now needs a newer verifiers than the stored run used, that newer version is pinned:
    a repository's main branch often moves ahead of the release that was audited."""
    from falsepass.hub import newer

    release = f"{env['package']}=={env['version']}"
    floor = source_floor(source)
    out, swapped = [], False
    for i, part in enumerate(command):
        if part == release and i and command[i - 1] == "--with":
            out.append(str(source))
            swapped = True
        elif part.startswith("verifiers==") and floor and newer(floor, part.removeprefix("verifiers==")):
            out.append(f"verifiers=={floor}")
        else:
            out.append(part)
    if not swapped:
        at = out.index("python") if "python" in out else len(out)
        out[at:at] = ["--with", str(source)]
    return out


def repinned(command: list[str]) -> list[str]:
    """A stored command with the renderers release its verifiers version needs (see `cli.renderers_pin`): one written before
    renderers 0.5.0 has none, and one whose verifiers was raised by `patched` may no longer want it."""
    from falsepass.cli import renderers_pin

    version = next((p.removeprefix("verifiers==") for p in command if p.startswith("verifiers==")), None)
    if version is None:
        return command
    pin = renderers_pin(version)
    out = list(command)
    if "renderers==0.4.1" in out and not pin:
        at = out.index("renderers==0.4.1")
        del out[at - 1 : at + 1]
    elif pin and not any(p.startswith("renderers") for p in out):
        at = out.index(f"verifiers=={version}") + 1
        out[at:at] = pin
    return out


def default_script(audit_dir: Path) -> str:
    """`repro.py` (hand-written) if there is one, else what `falsepass repro` or `falsepass repro --replies` wrote."""
    return next((name for name in ("repro.py", "repro_auto.py", "repro_replies.py") if (audit_dir / name).is_file()), "repro.py")


def overlay(source: Path | None) -> bool:
    """A folder of modules without packaging: laid over the release via PYTHONPATH."""
    return source is not None and source.is_dir() and not (source / "pyproject.toml").is_file()


def overlay_path(audit_dir: Path, source: Path) -> Path:
    """The PYTHONPATH folder for an overlay. `init` copies only source text into src/, so a
    patched copy of it lacks the package's data files (a JSON task bank next to the
    modules), and laid over the release it hides them. Those files are added from the
    release wheel, in a temporary copy; `source` itself is not touched."""
    import shutil
    import tempfile

    env = tomllib.loads((audit_dir / "env.toml").read_text())["env"]
    if env.get("source") or "/" not in env.get("id", "") or not env.get("version"):
        return source
    from falsepass.hub import release_files

    try:
        files = release_files(env["id"], env["version"])
    except Exception:  # noqa: BLE001 - offline: run the overlay as it is
        return source
    missing = {n: data for n, data in files.items()
               if (source / n.split("/")[0]).is_dir() and not (source / n).exists()}  # fmt: skip
    if not missing:
        return source
    merged = Path(tempfile.mkdtemp(prefix="falsepass-overlay-")) / source.name
    shutil.copytree(source, merged)
    for name, data in missing.items():
        (merged / name).parent.mkdir(parents=True, exist_ok=True)
        (merged / name).write_bytes(data)
    return merged


def _absolute_script(command: list[str], audit_dir: Path, script: str) -> list[str]:
    """A stored command names the script as it was run (often relative to the repository
    root); point it at the script in the audit folder so it runs from any directory."""
    name = Path(script).name
    return [str((audit_dir / script).resolve()) if part.endswith(name) and Path(part).name == name else part
            for part in command]  # fmt: skip


def command_for(audit_dir: Path, script: str, source: Path | None) -> list[str]:
    """The command that runs `script` with the environment taken from `source` (None: the
    release, unpatched)."""
    from falsepass.cli import install_args

    env = tomllib.loads((audit_dir / "env.toml").read_text())["env"]
    output = audit_dir / (Path(script).stem + ".output.txt")
    stored = stored_command(output) if output.is_file() else None
    openenv = env.get("framework") in ("openenv", "reward")  # read in place, not installed: FALSEPASS_SOURCE names the patched copy
    package = None if source is None or overlay(source) or openenv else source
    if stored:
        command = _absolute_script(repinned(patched(stored, env, package) if package else stored), audit_dir, script)
    else:
        from falsepass.hub import newer

        floor = source_floor(package) if package else None
        if floor and env.get("verifiers") and newer(floor, env["verifiers"]):
            env = {**env, "verifiers": floor}
        from falsepass.cli import default_python, env_vars

        command = [
            *(["env", *env_vars(env)] if env_vars(env) else []),
            "uv", "run", "-q", "--isolated", "--no-project", "--python", env.get("python") or default_python(),
            *install_args(env, package), "python", str((audit_dir / script).resolve()),
        ]  # fmt: skip
    if source is not None and openenv:
        return ["env", f"FALSEPASS_SOURCE={source.resolve()}", *command]
    return ["env", f"PYTHONPATH={overlay_path(audit_dir, source)}", *_without_isolation(command)] if overlay(source) else command


CASE_LINE = re.compile(r"\s*(\S+(?: \S+)?)\s+expected (\S+)\s")  # a line of a script `falsepass repro` wrote


def baseline(audit_dir: Path, script: str) -> tuple[Path, str, int]:
    """Run the unpatched script once and store its output, headed by the command."""
    output = audit_dir / (Path(script).stem + ".output.txt")
    command = command_for(audit_dir, script, None)
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode == 0:
        output.write_text(f"# {shlex.join(command)}\n" + done.stdout)
    return output, done.stderr[-2000:], done.returncode


# Run in the repro's own virtualenv: the environment package (or every distribution the
# script's install names) with its resolved version, then those packages' direct requirements.
_VERSIONS = r"""
import importlib.metadata as m, re, sys
names = [n for n in sys.argv[1:] if n]
seen, out = set(), []
def add(name):
    key = re.sub(r"[-_.]+", "-", name).lower()
    if key in seen:
        return None
    seen.add(key)
    try:
        dist = m.distribution(name)
    except m.PackageNotFoundError:
        return None
    out.append(f"{dist.metadata['Name']}=={dist.version}")
    return dist
for name in names:
    dist = add(name)
    for req in (dist.requires or []) if dist else []:
        if "extra ==" not in req:
            add(re.match(r"[A-Za-z0-9._-]+", req).group(0))
print(" ".join(out))
"""


def what_ran(audit_dir: Path, command: list[str], source: Path | None) -> str:
    """One header line for a stored repro output: the falsepass build, the audited bytes (wheel
    hash or the folder's git commit) and the versions the repro's virtualenv resolved for the
    environment and its direct requirements. Install flags pin the environment; this line
    pins what came with it. '' when nothing could be read; never stops a repro."""
    from falsepass import build_version
    from falsepass.runner import source_commit

    env = tomllib.loads((audit_dir / "env.toml").read_text())["env"]
    parts = [f"falsepass {build_version()}"]
    if source is not None:
        parts.append(f"environment from {source}" + (f" @ {c}" if (c := source_commit(str(source))) else ""))
    elif env.get("wheel_sha256"):
        parts.append(f"wheel sha256 {env['wheel_sha256'][:16]}...")
    elif folder := env.get("source") or env.get("task"):
        if commit := source_commit(str(folder)):
            parts.append(f"source @ {commit}")
    script = command[-1] if command and command[-1].endswith(".py") else None
    if script and "python" in command:
        at = len(command) - 1 - command[::-1].index("python")
        names = [env.get("package", ""), "verifiers", "openenv-core", "openenv", "trl", "inspect-ai", "hud-python"]
        try:
            done = subprocess.run([*command[:at + 1], "-c", _VERSIONS, *names], capture_output=True, text=True,
                                  timeout=600, check=False)  # fmt: skip
            if done.returncode == 0 and done.stdout.strip():
                parts.append("installed: " + done.stdout.strip().splitlines()[-1])
        except (OSError, subprocess.TimeoutExpired):
            pass
    return "; ".join(parts)


def output_suffix(script_args: list[str]) -> str:
    """`.args-n-50-3f2a1c` for `-- -n 50`: a run with arguments is stored apart, since verify-fix reruns the script
    without any. The hash keeps `--seed 1` and `--seed -1` in two files."""
    if not script_args:
        return ""
    slug = re.sub(r"[^A-Za-z0-9_=]+", "-", " ".join(script_args)).strip("-")[:60]
    return f".args-{slug}-{hashlib.sha256(chr(0).join(script_args).encode()).hexdigest()[:6]}"


def replaced_note(output: Path, lines: list[str], generated: bool = True) -> str:
    """What to say when a run printed fewer lines than the stored one it takes the place of (a repro
    limited to some probes, or to fewer rows each): '' otherwise."""
    if not output.is_file():
        return ""
    old = output.read_text(encoding="utf-8", errors="replace")
    before = body(old)
    if len(before) <= len(lines):
        return ""
    date = re.search(r"^# run twice on (\S+?),", old, re.M)
    return (f"this run has {len(lines)} line(s) and replaced a stored output{f' of {date.group(1)}' if date else ''} with {len(before)} "
            f"in {output.name}; the longer one is not kept. "
            + ("Run `falsepass repro` again without the narrower --probe or --per-group to have it back" if generated
               else "If the script was not changed to print less, find out what is missing"))  # fmt: skip


def twice(audit_dir: Path, script: str, source: Path | None = None, script_args: list[str] | None = None) -> dict:
    """Run the script twice, each time in a fresh `uv run --isolated` virtualenv, compare
    stdout and store the first run under a header that says whether the second was identical
    (what makes a repro count). With `source`, the environment comes from that patched copy
    and the output is stored apart (`<script>.source.output.txt`), so the unpatched baseline
    verify-fix compares against stays; so it is with `script_args`, handed to the script
    (`<script>.args-n-50-<hash>.output.txt`). Writes `repro-run.json` with the summary."""
    import json
    from datetime import date

    audit_dir = audit_dir.resolve()
    source = Path(source).resolve() if source is not None else None
    script_args = script_args or []
    output = audit_dir / (Path(script).stem + output_suffix(script_args) + (".source" if source else "") + ".output.txt")
    without_args = command_for(audit_dir, script, source)
    command = [*without_args, *script_args]
    runs = []
    for n in (1, 2):
        print(f"falsepass: repro: run {n} of 2 of {script}, in a fresh virtualenv", file=sys.stderr, flush=True)
        runs.append(subprocess.run(command, capture_output=True, text=True, check=False))
    first, second = runs
    result: dict = {"script": script, "command": shlex.join(command), "exit_codes": [r.returncode for r in runs],
                    **({"source": str(source)} if source else {})}
    if first.returncode != 0 or not first.stdout.strip():
        result.update(identical=False, error=f"the first run exited {first.returncode}", stderr=first.stderr[-2000:])
    else:
        same = first.stdout == second.stdout and second.returncode == 0
        digest = hashlib.sha256(first.stdout.encode()).hexdigest()[:12]
        provenance = what_ran(audit_dir, without_args, source)
        replaced = replaced_note(output, first.stdout.splitlines(), Path(script).name == "repro_auto.py")
        output.write_text(f"# {shlex.join(command)}\n# run twice on {date.today().isoformat()}, each in a fresh "
                          f"`uv run --isolated` virtualenv (stderr dropped); second run identical: {'yes' if same else 'NO'} "
                          f"({len(first.stdout.encode())} bytes, sha256 {digest}...)\n"
                          + (f"# {provenance}\n" if provenance else "") + first.stdout)  # fmt: skip
        if provenance:
            result["provenance"] = provenance
        if replaced:
            result["replaced_note"] = replaced
        lines = first.stdout.splitlines()
        result.update(identical=same, output=str(output), lines=len(lines),
                      differences=[f"{c.before!r} -> {c.after!r}" for c in changes(lines, second.stdout.splitlines())][:20])  # fmt: skip
        stored = audit_dir / "probe-results.json"
        top = json.loads(stored.read_text())["meta"].get("max_reward", 1.0) if stored.is_file() else 1.0
        cases = [m.groups() for line in lines if (m := CASE_LINE.match(line))]
        if notes := [line for line in lines if line.startswith("note: ")]:  # e.g. a row the audit's adapter had changed
            result["notes"] = notes[:20]
        if cases:  # a script `falsepass repro` wrote: observed, expected, case
            def wrong(observed: str, expected: str) -> bool:
                try:
                    value = float(observed)
                except ValueError:
                    return False  # "raised ...": counted apart, it may be the script failing rather than the grader
                if expected.startswith("<"):  # must earn less than the reference did on that task (both printed with six decimals)
                    return value >= float(expected[1:]) - 1e-9
                return value > 1e-9 if expected == "0" else value < top - 1e-9

            raised = sum(1 for o, _ in cases if o.startswith("raised"))
            result.update(cases=len(cases), reproduced=sum(wrong(o, e) for o, e in cases), raised=raised)
            if Path(script).name == "repro_auto.py":  # the script `falsepass repro` wrote, not one written by hand
                result["cases_note"] = ("the script holds the first failing rows of each probe variant, not every task; "
                                        "`falsepass reach <env> <probe>` counts a form on the whole dataset")
            if raised == len(cases):
                first_raise = next(line for line in lines if CASE_LINE.match(line) and line.strip().startswith("raised"))
                result["inconclusive"] = (f"every case raised, so nothing was reproduced (first: {first_raise.strip()[:300]}): "
                                          "the script or the environment's set-up fails, not necessarily the grader")
    (audit_dir / "repro-run.json").write_text(json.dumps(result, indent=1))
    return result


def describe_known_good(release: dict | None, patched: dict) -> str:
    """Correct-answer rows (from two `reach --probe known-good` runs): what the patch stops paying."""
    if release is None:
        return "\n".join([f"correct answers, on {patched['meta']['tasks_counted']} tasks: the release pays the stored answers nothing in any format; with the patch:",
                          *(f"  {r['probe']} {r['name']}/{r['variant']}: not paid in full on {r['failed']} of {r['tasks']}" for r in patched["rows"])])  # fmt: skip
    before = {(r["probe"], r["variant"]): r for r in release["rows"]}
    every = "every task found; there may be more" if patched["meta"].get("tasks_note") else "every task"
    rows = [f"correct answers, on {patched['meta']['tasks_counted']} tasks ({every if patched['meta']['all_tasks'] else 'a sample'}):"]
    worse = 0
    for r in patched["rows"]:
        old = before.get((r["probe"], r["variant"]))
        lost = sorted(set(r["failed_tasks"]) - set(old["failed_tasks"] if old else []))
        gained = sorted(set(old["failed_tasks"] if old else []) - set(r["failed_tasks"]))
        worse += bool(lost)
        mark = "  now refused on " + ", ".join(lost[:10]) + (f" and {len(lost) - 10} more" if len(lost) > 10 else "") if lost else ""
        mark += f"  (now paid on {len(gained)} it refused before)" if gained else ""
        rows.append(f"  {r['probe']} {r['name']}/{r['variant']}: not paid in full on {old['failed'] if old else '?'} -> {r['failed']} of {r['tasks']}{mark}")
    forms = ", ".join(f"{r['probe']} {r['variant']}" for r in patched["rows"])
    rows.append(f"the patch stops paying none of the {len(patched['rows'])} correct form(s) checked ({forms}); a correct "
                "form not in this list was not checked" if not worse
                else f"the patch refuses correct answers the release pays, in {worse} row(s): read them before sending it")
    return "\n".join(rows)


def describe_twice(result: dict) -> str:
    if result.get("error"):
        return f"{result['script']}: {result['error']}; nothing stored. End of stderr:\n{result.get('stderr', '')}"
    rows = [f"{result['script']}: ran twice, second run identical: {'yes' if result['identical'] else 'NO'}; "
            f"stored in {result['output']} ({result['lines']} lines)"]
    if "cases" in result:
        rows.append(f"{result['reproduced']} of {result['cases']} cases still miss what a correct verifier gives "
                    "(expected 0 but paid, expected full but not paid in full, expected less than the reference "
                    "but paid as much)")
        if result.get("raised"):
            rows.append(f"{result['raised']} of {result['cases']} cases raised in both runs: read the exception line; it may be the "
                        "script's own setup (a task that did not come back) rather than the reward code, and is not a repro")  # fmt: skip
    rows += [f"  differs: {d}" for d in result["differences"]]
    rows += result.get("notes", [])
    if result.get("replaced_note"):
        rows.append(f"note: {result['replaced_note']}")
    return "\n".join(rows)


def run(audit_dir: Path, source: Path, script: str = "repro.py") -> tuple[list[Change], str, int]:
    """Run the patched repro; return the changed lines, its stderr tail and exit code."""
    output = audit_dir / (Path(script).stem + ".output.txt")
    if not output.is_file():
        raise FileNotFoundError(f"no stored output {output} to compare with")
    done = subprocess.run(command_for(audit_dir, script, source), capture_output=True, text=True, check=False)
    return changes(body(output.read_text()), body(done.stdout)), done.stderr[-2000:], done.returncode


def unchanged(before: list[str], found: list[Change]) -> list[str]:
    """The stored lines the patched run printed again, in their order."""
    gone: dict[str, int] = {}
    for c in found:
        if c.before is not None:
            gone[c.before] = gone.get(c.before, 0) + 1
    kept = []
    for line in before:
        if gone.get(line, 0) > 0:
            gone[line] -= 1
        else:
            kept.append(line)
    return kept


def describe(found: list[Change], kept: list[str] | None = None) -> str:
    if not found:
        return "no line changed: the patch does not touch anything this repro measures"
    rows = [f"{len(found)} line(s) changed:"]
    for c in found:
        rows.append(f"  - {c.before}" if c.before is not None else "  - (none)")
        rows.append(f"  + {c.after}" if c.after is not None else "  + (none)")
    if kept:  # what the patch leaves as it was: a case still paid is the next thing to read
        rows.append(f"{len(kept)} line(s) unchanged, the same as in the stored run:")
        rows += [f"    {line}" for line in kept[:12]] + ([f"    ... and {len(kept) - 12} more"] if len(kept) > 12 else [])
    return "\n".join(rows)
