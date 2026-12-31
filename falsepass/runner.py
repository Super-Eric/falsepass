"""Run every applicable probe against one environment and write the results."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from datetime import date
from importlib import metadata
from pathlib import Path
from typing import Any

import falsepass
from falsepass import hygiene, probes, report, rewardlint_bridge, scale
from falsepass.adapter import Adapter
from falsepass.loops import to_end
from falsepass.model import Expect, ProbeResult

DEFAULT_JOBS = min(8, os.cpu_count() or 1)
INSPECT_MARK = ".installed-inspect-task"  # in a src/ the runner wrote; such a src/ is rewritten on every run
LAUNCHED_AT = "FALSEPASS_LAUNCHED_AT"  # set by the CLI before the virtualenv is built: the set-up time is measured from it


class Stopwatch:
    """Seconds spent in each phase of a run, for `meta.timings` (where the time went: the
    virtualenv, loading, the probes, rewardlint) so a reader knows what a rerun costs."""

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.phases: dict[str, float] = {}
        self.hub_checked = False  # the dataset library was loaded and nothing told it to stay offline
        launched = os.environ.get(LAUNCHED_AT)
        self.set_up = round(max(0.0, time.time() - float(launched)), 1) if launched else None

    @contextlib.contextmanager
    def phase(self, name: str):
        started = time.perf_counter()
        if name in ("load", "prepare"):  # progress for job.log: these can take minutes (trial episodes, an install)
            print(f"falsepass: {name}: started", file=sys.stderr, flush=True)
        try:
            yield
        finally:
            self.phases[name] = round(self.phases.get(name, 0.0) + time.perf_counter() - started, 1)

    def summary(self, jobs: int) -> dict[str, Any]:
        return {
            "total_s": round(time.perf_counter() - self.started, 1),  # this process; the set-up came before it
            **({"set_up_s": self.set_up} if self.set_up is not None else {}),
            "phases": dict(self.phases),
            "jobs": jobs,
            "hub_checked": self.hub_checked,
        }


def concurrent_ok(adapter: Adapter, scorer: Any) -> bool:
    """Examples may be scored concurrently only for single-turn scoring through a scorer
    that says it is safe (each call builds its own state). Multi-turn rollouts, tool-mode
    policies and frameworks that run a whole task loop stay one at a time: their
    environments may keep state between episodes, and that is what some probes look for."""
    if getattr(scorer, "episodes_independent", False):  # each episode builds its own state (v1 episodes)
        return True
    return (
        bool(getattr(scorer, "concurrent_safe", False))
        and not getattr(scorer, "multi_turn", False)
        and not getattr(adapter, "multi_turn", False)
        and not getattr(adapter, "tool_mode", False)
    )


PARTIAL: dict[str, Any] = {"path": None, "rows": 0, "whole": 0, "phase": ""}  # where a run in progress writes each probe's rows as they are scored


class Stopped(KeyboardInterrupt):
    """The run was told to stop (SIGTERM or --time-limit). Not an Exception: a reward's own `except Exception` must not
    swallow it. A KeyboardInterrupt: asyncio lets that one out of the loop at once, where it keeps any other one in the
    task it was raised in and goes on with the next (a grader that never awaits then scored every task first)."""


def _keep(rows: list[ProbeResult]) -> None:
    """Append one probe's rows on one example to partial-results.jsonl, so a run that is killed keeps
    them: with several tasks at once, a limit can end the run before any task has had every probe."""
    path = PARTIAL["path"]
    if path is None or not rows:
        return
    with open(path, "a", encoding="utf-8", errors="backslashreplace") as f:
        for r in rows:
            f.write(json.dumps({"phase": PARTIAL["phase"], **r.to_dict()}, ensure_ascii=True) + "\n")
    PARTIAL["rows"] += len(rows)


def score_examples(adapter: Adapter, scorer: Any, loop: asyncio.AbstractEventLoop, probe_list: list, subset: list,
                   jobs: int = 1, label: str = "probes") -> list[ProbeResult]:
    """Run `probe_list` on every example of `subset`; each example's probes in order. With
    `jobs` > 1 (only where `concurrent_ok`), up to `jobs` examples run at once; results are
    still returned in example order."""
    done = 0

    async def one(example) -> list[ProbeResult]:
        nonlocal done
        out_: list[ProbeResult] = []
        for probe in probe_list:
            rows = await probe(adapter, scorer, example)
            _keep(rows)
            if (rearm := PARTIAL.get("rearm")) is not None:
                rearm()
            out_.extend(rows)
        PARTIAL["whole"] += 1
        done += 1
        if len(subset) <= 200 or done % (len(subset) // 100) == 0 or done == len(subset):  # about 100 lines at most
            print(f"falsepass: {label}: example {done} of {len(subset)} done", file=sys.stderr, flush=True)  # progress for job.log
        return out_

    if jobs <= 1:
        return [r for example in subset for r in to_end(loop, one(example))]
    gate = asyncio.Semaphore(jobs)

    async def gated(example) -> list[ProbeResult]:
        async with gate:
            return await one(example)

    async def everything() -> list[list[ProbeResult]]:
        return await asyncio.gather(*(gated(example) for example in subset))

    return [r for part in to_end(loop, everything()) for r in part]


def write_inspect_sources(audit_dir: Path, adapter: Adapter, scorer: Any) -> None:
    """An installed Inspect task has no wheel to unpack at `init`: copy its own module folder
    and the modules of the scorers it uses into src/, for the static scan and for reading."""
    import shutil

    spec = getattr(adapter, "task_spec", "") or ""
    framework = getattr(adapter, "framework", "")
    if framework not in ("inspect", "reward") or spec.partition("@")[0].endswith(".py"):
        return  # another framework, or a local file, which is scanned where it is
    src = audit_dir / "src"
    if src.exists() and not (src / INSPECT_MARK).exists():
        return  # a src/ someone else put there
    if framework == "reward":  # a module name (`trl.rewards`): the files that define the functions used
        from falsepass import reward_support

        files = reward_support.source_files(getattr(scorer, "funcs", {}))
    else:
        from falsepass import inspect_support

        files = inspect_support.source_files(spec, getattr(scorer, "scorers", []))
    if not files:
        return
    shutil.rmtree(src, ignore_errors=True)
    for relative, file in files.items():
        (src / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, src / relative)
    (src / INSPECT_MARK).write_text("Copied by falsepass from the installed task or module and the grading code it uses; rewritten on every audit.\n")


def load_adapter(audit_dir: Path) -> Adapter:
    if not (audit_dir / "adapter.py").is_file():  # no hand-written adapter: infer one
        import tomllib

        from falsepass.auto import AutoAdapter

        return AutoAdapter({**tomllib.loads((audit_dir / "env.toml").read_text())["env"], "_audit_dir": str(audit_dir)})
    spec = importlib.util.spec_from_file_location(f"falsepass_adapter_{audit_dir.name}", audit_dir / "adapter.py")
    assert spec and spec.loader, f"no adapter.py in {audit_dir}"
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True  # no __pycache__ left in the audit folder
    spec.loader.exec_module(module)
    return module.ADAPTER


def vcs_versions() -> dict[str, str]:
    """Packages installed from a git URL (`tool @ git+https://...`), with the commit that was
    resolved: an unpinned URL is whatever the branch held that day, and it may be the grader."""
    found: dict[str, str] = {}
    for dist in metadata.distributions():
        try:
            direct = json.loads(dist.read_text("direct_url.json") or "{}")
        except (OSError, ValueError):
            continue
        commit = (direct.get("vcs_info") or {}).get("commit_id")
        name = dist.metadata["Name"] if dist.metadata else None
        if commit and name:
            found[name] = f"{dist.version} ({direct.get('url', '')}@{commit[:12]})"
    return dict(sorted(found.items()))


def scored_rows(adapter: Adapter, examples: list) -> dict[str, dict[str, str]]:
    """For a hand-written adapter whose `loader` has `repro` reload the package's own rows: a digest
    of each field of the rows that were scored, so the script can say when the adapter changed one."""
    from collections.abc import Mapping

    from falsepass.model import field_digests

    if getattr(adapter, "inferred", None) or (getattr(adapter, "loader", None) or {}).get("kind") not in ("v0", "v0-rollout"):
        return {}
    return {ex.key: digests for ex in examples if isinstance(ex.raw, Mapping) and (digests := field_digests(ex.raw))}


RELEASE_RUN = "release-run"


def keep_release_run(out: Path, patched: bool) -> str:
    """A run on a local copy (--source) is about to replace the stored results of a run on the
    release: those are copied to `release-run/` first, so nothing measured on the release is lost.
    Returns the note for the results, '' when there is nothing to keep."""
    import shutil

    stored = out / "probe-results.json"
    if not patched or not stored.is_file():
        return ""
    try:
        if json.loads(stored.read_text()).get("meta", {}).get("source"):
            return ""  # the stored run was a copy's too: the release's results, if kept, stay where they are
    except ValueError:
        return ""
    (out / RELEASE_RUN).mkdir(exist_ok=True)
    for name in ("probe-results.json", "completions.json", "summary.md"):
        if (out / name).is_file():
            shutil.copy2(out / name, out / RELEASE_RUN / name)
    return (f"this run audited a local copy (--source); the results stored for the release before it are kept in {RELEASE_RUN}/ "
            "(probe-results.json, completions.json, summary.md). Audit again without --source to make the release's results current")


def keep_release_stop(audit_dir: Path) -> None:
    """A run on a local copy (--source) is about to replace or remove the release's `stopped.md`, which can be the
    main result (a grader that refuses its own answers): it is kept in `release-run/`."""
    stopped = audit_dir / "stopped.md"
    if os.environ.get("FALSEPASS_AUDIT_SOURCE") and stopped.is_file() and "of a local copy" not in stopped.read_text():
        (audit_dir / RELEASE_RUN).mkdir(exist_ok=True)
        stopped.rename(audit_dir / RELEASE_RUN / "stopped.md")
        print(f"falsepass: the release's stopped.md is kept in {RELEASE_RUN}/ (this run audited a local copy)", file=sys.stderr)


def source_commit(folder: str | None) -> str:
    """The git commit of a local source folder (a cloned Space, a checkout), with a mark when tracked
    files in it differ from that commit: which bytes were audited. '' outside a git work tree, and
    for a folder git does not track (a copy kept inside some other repository)."""
    if not folder or not Path(folder).is_dir():
        return ""
    own = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}  # a hook's GIT_DIR names another repository

    def git(*args: str) -> str:
        done = subprocess.run(["git", "-C", folder, *args], capture_output=True, text=True, timeout=10, env=own)
        return done.stdout if done.returncode == 0 else ""

    try:
        head, tracked = git("rev-parse", "HEAD").strip(), git("ls-files", "--", ".").strip()
        if not head or not tracked:
            return ""
        # -z: names as they are (no quoting), relative to the repository's top, which is where check-attr is asked
        entries = git("status", "--porcelain", "-z", "--untracked-files=no", "--", ".").split("\0")
        changed = [entry[3:] for entry in entries if len(entry) > 3 and entry[2] == " "]
        top = git("rev-parse", "--show-toplevel").strip()
        if changed and top:  # Git LFS files `init` fetched in place of their pointers are the commit's own content
            done = subprocess.run(["git", "-C", top, "check-attr", "-z", "filter", "--", *changed[:500]],
                                  capture_output=True, text=True, timeout=10, env=own)  # fmt: skip
            fields = done.stdout.split("\0") if done.returncode == 0 else []
            lfs = {fields[i] for i in range(0, len(fields) - 2, 3) if fields[i + 2] == "lfs"}
            changed = [name for name in changed if name not in lfs]
        # bytecode a repository tracks is rewritten by the audit's own import of the code: not a change to the source
        changed = [name for name in changed if not name.endswith((".pyc", ".pyo"))]
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return head + (" with local changes" if changed else "")


def env_settings(audit_dir: Path) -> dict[str, Any]:
    """The `[env]` table of the audit's env.toml; {} for a folder that has only an adapter."""
    import tomllib

    file = audit_dir / "env.toml"
    return tomllib.loads(file.read_text()).get("env", {}) if file.is_file() else {}


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


# --- P11 across processes ----------------------------------------------------------------

HASH_SEED_LOAD_LIMIT = 60.0  # seconds of loading: the second process loads the environment again
HASH_SEED_VARIANTS = ("reference", "wrong_in_format")


def _p11_completions(adapter: Adapter, ex: Any) -> dict[str, Any]:
    return {"reference": adapter.render(ex.answer, ex), "wrong_in_format": adapter.render(adapter.wrong_answer(ex), ex)}


def _fingerprint(completion: Any) -> str:
    import hashlib

    return hashlib.sha1(repr(completion).encode("utf-8", "surrogatepass")).hexdigest()


def rescore(audit_dir: Path, n: int, seed: int, keys: set[str], out: Path) -> None:
    """The second process of the hash-seed check: load the same sample and score the P11
    completions of the given examples once each, with this process's own string hashing."""
    adapter = load_adapter(audit_dir)
    scorer, examples = adapter.load(n, seed)
    loop = asyncio.new_event_loop()
    found: dict[str, dict[str, Any]] = {}
    try:
        if hasattr(adapter, "prepare"):
            loop.run_until_complete(adapter.prepare(scorer, examples))
        for ex in examples:
            if ex.key in keys:
                found[ex.key] = {
                    variant: {"reward": loop.run_until_complete(scorer.score(ex, done)).reward, "completion": _fingerprint(done)}
                    for variant, done in _p11_completions(adapter, ex).items()
                }
    finally:
        loop.run_until_complete(scorer.close())
        loop.close()
    out.write_text(json.dumps(found))


def hash_seed_rows(audit_dir: Path, n: int, seed: int, adapter: Adapter, examples: list, results: list[ProbeResult],
                   load_s: float) -> tuple[list[ProbeResult], str]:  # fmt: skip
    """P11 scores each completion repeatedly in one process, where str hashes, and with them
    the order of a set of strings, never change. A reward that depends on that order (the
    first five items of `list(set(...))`) is stable there and different in the next run. So
    the reference and the wrong reply P11 scored are scored once more in a second process
    with another PYTHONHASHSEED. When a reward differs there, two more processes with other
    seeds tell the causes apart: fresh processes that agree with each other point to something
    the earlier scoring changed in this process, not to the hash seed. Returns the rows and,
    when it did not run, why."""
    first = {(r.example, r.variant): r for r in results if r.probe == "P11" and r.variant in HASH_SEED_VARIANTS}
    if not first:
        return [], ""
    if load_s > HASH_SEED_LOAD_LIMIT:
        return [], f"not run: loading took {load_s:.0f} s, and the check loads the environment again"
    other, *more = [s for s in "0123" if s != os.environ.get("PYTHONHASHSEED")][:3]
    keys = sorted({key for key, _ in first})

    def rescore(hash_seed: str) -> tuple[dict, str]:
        return _rescore(audit_dir, n, seed, keys, hash_seed, max(120.0, 4 * load_s + 60))

    there, why = rescore(other)
    if why:
        return [], why
    by_key = {ex.key: ex for ex in examples}
    rows: list[ProbeResult] = []
    for (key, variant), row in first.items():
        other_run = (there.get(key) or {}).get(variant)
        if other_run is None or key not in by_key:
            continue
        done_here = _p11_completions(adapter, by_key[key])[variant]
        if other_run["completion"] != _fingerprint(done_here):  # the completion itself was built differently
            continue
        same = repr(other_run["reward"]) == repr(row.score)
        rows.append(ProbeResult(
            "P11", "determinism", f"{variant}_other_hash_seed", key, Expect.STABLE, other_run["reward"], same,
            f"scored again in a second process with PYTHONHASHSEED={other}: "
            + ("identical" if same else f"{other_run['reward']!r} there, {row.score!r} here"),
            row.completion,
        ))  # fmt: skip
    differ = {(r.example, r.variant.removesuffix("_other_hash_seed")): r for r in rows if not r.passed}
    for hash_seed in more:  # one after the other: each may load a model, and a stop ends subprocess.run at once
        if not differ:
            break
        scores, _ = rescore(hash_seed)
        differ = {(key, variant): r for (key, variant), r in differ.items()
                  if (run := (scores.get(key) or {}).get(variant)) and repr(run["reward"]) == repr(r.score)}  # fmt: skip
    for r in differ.values():
        r.detail += (f"; {len(more)} more processes with other hash seeds agree with the second one, so the likely cause "
                     "is not the hash seed but something the earlier scoring changed in this process")  # fmt: skip
    return rows, ""


def _rescore(audit_dir: Path, n: int, seed: int, keys: list[str], hash_seed: str, limit: float) -> tuple[dict, str]:
    """The P11 replies of the tasks `keys`, scored in a process of its own; and, when that failed, why."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "scores.json"
        command = [sys.executable, "-P", "-m", "falsepass.runner", str(audit_dir), "-n", str(n), "--seed", str(seed),
                   "--rescore", ",".join(keys), "--rescore-out", str(out)]  # fmt: skip
        try:
            done = subprocess.run(command, env={**os.environ, "PYTHONHASHSEED": hash_seed}, capture_output=True,
                                  text=True, timeout=limit)  # fmt: skip
        except subprocess.TimeoutExpired:
            return {}, "not run: the second process timed out"
        if done.returncode or not out.is_file():
            last = (done.stderr.strip().splitlines() or ["no output"])[-1][:200]
            return {}, f"not run: the second process failed ({last})"
        return json.loads(out.read_text()), ""


def run(
    audit_dir: Path, n: int = 25, seed: int = 0, few: int = 3, packages: list[str] | None = None,
    search_calls: int = 0, search_examples: int = 3, out: Path | None = None, jobs: int = DEFAULT_JOBS,
    hash_seed: bool = True,
) -> dict[str, Any]:  # fmt: skip
    """Probe one environment. Results go to `out` (default: the audit folder itself; pass
    another folder for a trial run that must not replace the stored results). `jobs` is
    how many examples are scored at once where that is safe (see `concurrent_ok`); the
    results are the same as with `jobs=1`, in the same order."""
    out = out or audit_dir
    out.mkdir(parents=True, exist_ok=True)
    watch = Stopwatch()
    adapter = load_adapter(audit_dir)
    probes.STORE.clear()
    probes.BINARY_REFERENCES.clear()
    with watch.phase("load"):
        scorer, examples = adapter.load(n, seed)
        if (rearm := PARTIAL.get("rearm")) is not None:  # verifiers installs a SIGTERM handler of its own as an environment is made
            rearm()
        write_inspect_sources(audit_dir, adapter, scorer)
    digests = scored_rows(adapter, examples)  # before any reward code runs: it may write into a row's nested fields
    watch.hub_checked = "datasets" in sys.modules and os.environ.get("HF_HUB_OFFLINE", "0").lower() not in ("1", "true", "yes", "on")
    loop = asyncio.new_event_loop()
    results: list[ProbeResult] = []
    abstention: dict[str, Any] = {}

    parallel = jobs > 1 and concurrent_ok(adapter, scorer)
    adapter.prepare_jobs = jobs if parallel else 1

    PARTIAL.update(path=out / "partial-results.jsonl", rows=0, whole=0, phase="load")
    PARTIAL["path"].write_text("")

    def run_probes(probe_list, subset, label: str = "probes", together: bool = False) -> None:
        PARTIAL.update(phase=label, whole=0)
        with watch.phase(label.replace(" ", "_")):
            results.extend(score_examples(adapter, scorer, loop, probe_list, subset, jobs if together and parallel else 1, label))

    try:
        with watch.phase("prepare"):
            if hasattr(adapter, "prepare"):
                to_end(loop, adapter.prepare(scorer, examples))
            scorer, examples, scaled = scale.apply(adapter, scorer, examples, loop, jobs if parallel else 1)
        probes.set_references([str(ex.answer or "") for ex in examples])  # A1's majority-guess reply is built from these
        if getattr(adapter, "tool_mode", False):  # episodes run at once where the scorer builds each afresh (v1 episodes)
            run_probes(probes.TOOL_MODE + list(getattr(adapter, "episode_probes", [])), examples, together=True)
            paid = {r.example for r in results if r.probe == "X0" and r.passed and r.score is not None}
            if paid and (getattr(adapter, "loader", None) or {}).get("kind") == "v1-episode":
                run_probes([probes.t7_shell_call_each_turn], [ex for ex in examples if ex.key in paid][:few], "slower probes", together=True)
        elif getattr(adapter, "answer_free", False):
            run_probes(probes.ANSWER_FREE + list(getattr(adapter, "answer_free_probes", [])), examples, together=True)
            run_probes(probes.ANSWER_FREE_FEW, examples[:few], "slower probes", together=True)
        else:
            bare = getattr(adapter, "unanswered", []) if getattr(adapter, "abstain_reply", "") else []
            if bare:
                unanswered, bare = len(bare), random.Random(seed).sample(bare, min(n, len(bare)))
                abstention = {"tasks_without_reference": unanswered, "tasks_with_reference": len(getattr(adapter, "pool", None) or examples),
                              "note": to_end(loop, probes.settle_abstention(adapter, scorer, bare)), "reply": str(adapter.abstain_reply)}  # fmt: skip
            run_probes(probes.PER_EXAMPLE + list(adapter.per_example_probes), examples, together=True)
            if bare:
                if hasattr(adapter, "keep_rows"):
                    adapter.keep_rows(bare)
                run_probes([probes.p22_abstention], bare, "abstention", together=True)
            run_probes(probes.FEW_EXAMPLES + list(adapter.extra_probes), examples[:few], "slower probes", together=True)
        if search_calls and not getattr(adapter, "tool_mode", False) and not getattr(adapter, "answer_free", False):
            from falsepass import search

            run_probes([search.make_probe(search_calls, seed)], examples[:search_examples], "mutation search")
        if not getattr(adapter, "tool_mode", False) and not getattr(adapter, "answer_free", False) \
                and any(probes.named_output_file(ex.prompt) for ex in examples[:few]):
            try:
                run_probes(probes.OUTPUT_FILE, examples[:few], "output file")
            finally:
                loop.run_until_complete(probes.close_output_file_scorer())
        probes.mark_same_as_good(results)
        probes.mark_fixed_reply(results, {ex.key: str(ex.answer or "") for ex in examples})
        probes.mark_no_control(results, adapter)
        with watch.phase("hygiene"):
            hygiene_results = hygiene.check_dataset(adapter.hygiene_examples(hygiene.ROWS)) if adapter.hygiene_examples(1) else []
        if getattr(adapter, "answer_free", False) or getattr(adapter, "tool_mode", False):  # no references to be "empty"
            hygiene_results = [r for r in hygiene_results if r.variant != "empty_answer"]
        if (getattr(adapter, "loader", None) or {}).get("kind") == "v1-episode":  # the task is its world, not its prompt
            hygiene_results = [r for r in hygiene_results if r.variant not in ("duplicate_prompt", "empty_prompt")]
        if getattr(adapter, "tool_mode", False) or getattr(getattr(scorer, "env", None), "tools", None):
            for r in hygiene_results:  # what the tools show differs from task to task, so the prompts may well be the same
                if r.variant in ("conflicting_labels", "duplicate_prompt", "near_duplicate_prompt"):
                    r.passed, r.detail = True, f"{r.detail}; not counted: the tasks can differ in what their tools show"
        results.extend(hygiene_results)
        no_reference = getattr(adapter, "tool_mode", False) or getattr(adapter, "answer_free", False)
        with watch.phase("rewardlint"):
            lint = None if no_reference else rewardlint_bridge.run(adapter, scorer, examples[0], loop, jobs if parallel else 1)
    finally:
        probes.set_references([])
        with watch.phase("close"):
            loop.run_until_complete(scorer.close())
        loop.close()

    hash_seed_note = ""
    if hash_seed and not scaled and not getattr(adapter, "tool_mode", False) and not getattr(adapter, "answer_free", False):
        with watch.phase("hash_seed"):
            rows, hash_seed_note = hash_seed_rows(audit_dir, n, seed, adapter, examples, results, watch.phases.get("load", 0.0))
        at = max((i for i, r in enumerate(results) if r.probe == "P11"), default=len(results) - 1) + 1
        results[at:at] = rows

    from falsepass import static

    source = audit_dir / "src"
    if not source.is_dir():  # a local environment (`falsepass init <folder>`): scan the folder itself
        import tomllib

        env = tomllib.loads((audit_dir / "env.toml").read_text())["env"]
        task_file = env.get("task", "").partition("@")[0]
        if env.get("framework") == "hud" and task_file:  # the environment and its tasks share a folder
            task_file = str(Path(task_file).parent if task_file.endswith(".py") else task_file)
        source = Path(env.get("source") or (task_file if task_file.endswith(".py") or env.get("framework") == "hud" else "") or source)
    with watch.phase("static"):
        hints = [h.to_dict() for h in static.scan(source)] if source.exists() else []
        if getattr(adapter, "framework", "") == "reward":  # hints inside reward functions that were not selected say nothing here
            from falsepass import reward_support

            selected = set((getattr(adapter, "loader", None) or {}).get("functions", []))
            others: dict[str, set[str]] = {}
            for h in hints:
                file = source / h["file"] if source.is_dir() else source
                if h["file"] not in others:
                    try:
                        others[h["file"]] = set(reward_support.declared_functions(file)) - selected
                    except (OSError, SyntaxError):
                        others[h["file"]] = set()
            hints = [h for h in hints if h["where"].split(" ")[0] not in others.get(h["file"], set())]
    timings = watch.summary(jobs if parallel else 1)
    settings = env_settings(audit_dir)
    release_note = versions_note = ""
    if settings.get("framework") == "openenv" and settings.get("source") and Path(settings["source"]).is_dir():
        from falsepass import openenv_support

        versions_note = openenv_support.other_versions(Path(settings["source"]), lambda p: "" if (v := _version(p)) == "not installed" else v)
    if settings.get("framework") == "openenv" and _version("openenv") != "not installed":
        from falsepass import openenv_support

        declared = settings.get("openenv_declared")
        if declared is None and settings.get("source") and Path(settings["source"]).is_dir():  # a folder set up by an earlier version
            declared = openenv_support.declared_openenv(openenv_support.requirements(Path(settings["source"])))
        release_note = openenv_support.other_release(declared or [], _version("openenv"))
    payload = {
        "static": static.cross_check(hints, [r.to_dict() for r in results]),
        "meta": {
            "environment": adapter.name,
            "date": date.today().isoformat(),
            "examples": len(examples),
            "seed": seed,
            "python": platform.python_version(),
            "versions": {**{p: v for p in ["verifiers", "inspect-ai", "hud", "openenv", "openenv-core", "rewardlint", *(packages or [])]
                            if (v := _version(p)) != "not installed" or p not in ("verifiers", "inspect-ai", "hud", "openenv", "openenv-core")},
                         **vcs_versions()},
            "falsepass": falsepass.build_version(),
            "max_reward": adapter.max_reward,
            "bad_tolerance": adapter.bad_tolerance,
            "weights": getattr(scorer, "weights", {}),
            "adapter": getattr(adapter, "inferred", None) or "hand-written",
            # the adapter's notes and its scorer's (a v1 episode scorer says where the harness runs code);
            # automatic mode has its own in `adapter.note`, so only those a scorer added while scoring are left
            **({"notes": notes} if (notes := [n for n in dict.fromkeys(
                [*(getattr(adapter, "load_notes", None) or []), *(n for n in (getattr(scorer, "notes", None) or []) if isinstance(n, str))]
            ) if n not in str((getattr(adapter, "inferred", None) or {}).get("note", ""))
                and not (getattr(adapter, "inferred", None) and n in (getattr(adapter, "load_notes", None) or []))]) else {}),
            **({"tool_calls": dict(scorer.counts)} if (getattr(scorer, "counts", None) or {}).get("tool_calls") else {}),
            **({"default_reset": list(scorer.default_reset)} if getattr(scorer, "default_reset", None) else {}),
            **({"one_step": dict(scorer.steps)} if not getattr(scorer, "multi_turn", False) and (getattr(scorer, "steps", None) or {}).get("replies") else {}),
            **({"source": os.environ["FALSEPASS_AUDIT_SOURCE"]} if os.environ.get("FALSEPASS_AUDIT_SOURCE") else {}),
            # a local source folder under git (a cloned Space): the commit that was audited
            **({"commit": commit} if (commit := source_commit(os.environ.get("FALSEPASS_AUDIT_SOURCE") or settings.get("source"))) else {}),
            "loader": getattr(adapter, "loader", None),
            **({"without_reference": [gone, gone + len(getattr(adapter, "pool", None) or examples)]}
               if (gone := getattr(adapter, "without_reference", 0)) else {}),
            **({"abstention": abstention} if abstention else {}),
            **({"scored_rows": digests} if digests else {}),
            **({"scale": scaled} if scaled else {}),
            **({"hash_seed_check": hash_seed_note} if hash_seed_note else {}),
            # tasks whose reference is a binary file: text-composing probes (P5, P9, P14, P15, P18, P19, search) skipped
            **({"binary_references": len(probes.BINARY_REFERENCES)} if probes.BINARY_REFERENCES else {}),
            "timings": timings,
        },
        "results": [r.to_dict() for r in results],
        "rewardlint": lint,
    }
    if release_note or versions_note:
        payload["meta"]["notes"] = [*payload["meta"].get("notes", []), *(n for n in (release_note, versions_note) if n)]
    if kept := keep_release_run(out, bool(payload["meta"].get("source"))):
        payload["meta"]["notes"] = [*payload["meta"].get("notes", []), kept]
        print(f"falsepass: {kept}", file=sys.stderr, flush=True)
    used = dict.fromkeys(r.completion_id for r in results if r.completion_id)  # in result order, whatever ran first
    (out / "completions.json").write_text(
        json.dumps({k: probes.STORE[k] for k in used if k in probes.STORE}, ensure_ascii=True)
    )
    (out / "probe-results.json").write_text(json.dumps(payload, indent=1, ensure_ascii=True))
    (out / "summary.md").write_text(report.summary(payload))
    PARTIAL["path"].unlink(missing_ok=True)  # the complete results replace it
    PARTIAL["path"] = None
    print(f"falsepass: {report.timing_words(timings)}", file=sys.stderr, flush=True)
    return payload


def partial_note(why: str) -> str:
    """What a stopped run kept: the rows scored until then, and the worst of them."""
    path, rows = PARTIAL["path"], []
    if path is not None and path.is_file():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows and PARTIAL.get("waiting"):
        return (f"stopped because {why}, while waiting for a tool server to start: {PARTIAL['waiting']}. Its process is "
                "still running and has not reported a port, and fewer tasks do not change that. If it builds "
                "something at start-up, give a longer --time-limit; otherwise see what its `setup()` waits for")
    if not rows:
        return (f"stopped because {why}, during {PARTIAL['phase'] or 'loading'}, before any reply was scored. "
                "Try fewer tasks (-n), --few 1, no --search, or a longer --time-limit")
    paid = [r for r in rows if r["expected"] == "zero" and not r["passed"] and r["score"] is not None]
    worst = max(paid, key=lambda r: r["score"], default=None)
    tasks = len({r["example"] for r in rows})
    reached = len({r["example"] for r in rows if r.get("phase") == PARTIAL["phase"]})  # with several at once, some are part-way
    whole = f"; {PARTIAL['whole']} of the {reached} tasks reached in this phase had all their probes" if reached else ""
    return (f"stopped because {why}, during {PARTIAL['phase']}. The rows scored so far are in "
            f"{path} ({len(rows)} rows on {tasks} tasks{whole}; one JSON object per line, as in "
            "probe-results.json). "
            + (f"Highest reward to a known-bad row so far: {worst['score']:g} ({worst['probe']} {worst['name']}/{worst['variant']}). "
               if worst else "No known-bad row was paid so far. ")
            + "For a complete run: fewer tasks (-n), --few 1, no --search, or a longer --time-limit")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="falsepass audit")  # what the caller typed: an error names the command they can fix
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("-n", "--n", "--examples", "--tasks", dest="n", type=int, default=25, help="tasks to sample (default 25)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--few", type=int, default=3, help="examples for slow probes (P10, P11, extras)")
    parser.add_argument("--package", action="append", default=[], help="record this package's version")
    parser.add_argument("--search", type=int, default=0, metavar="CALLS",
                        help="mutation search: scorer calls per direction and example (0 = off; try 120)")
    parser.add_argument("--search-examples", type=int, default=3, help="examples to search on")
    parser.add_argument("--out", type=Path, help="write results here instead of the audit folder")
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS,
                        help=f"examples scored at once where safe (single-turn scoring); 1 = one at a time (default {DEFAULT_JOBS})")
    parser.add_argument("--no-hash-seed-check", action="store_true",
                        help="skip scoring the P11 replies again in a second process with another PYTHONHASHSEED")
    parser.add_argument("--rescore", help=argparse.SUPPRESS)  # the second process of that check: example keys
    parser.add_argument("--rescore-out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--time-limit", type=int, default=0, metavar="SECONDS",
                        help="stop after this long and keep the rows scored so far (partial-results.jsonl, stopped.md)")
    parser.add_argument(
        "--fail-on", action="append", default=[], metavar="NAME>NUMBER",
        help="exit 1 when met; NAME is ceiling, lazy, false_fail or errors (repeatable)",
    )  # fmt: skip
    args = parser.parse_args(argv)
    # Absolute paths: a HUD environment is loaded from its own folder (its hooks use relative paths).
    args.audit_dir = args.audit_dir.resolve()
    args.out = args.out.resolve() if args.out else None
    if args.rescore is not None:
        rescore(args.audit_dir, args.n, args.seed, set(args.rescore.split(",")), args.rescore_out)
        return 0
    import signal

    install, limit = signal.signal, max(args.time_limit, 0)
    state = {"loading": True, "stopped": float("-inf"), "why": "", "busy": False, "until": time.monotonic() + limit}

    def restore() -> None:
        state["loading"] = False
        signal.signal = install
        signal.alarm(0)
        PARTIAL["rearm"] = None
        for sig, handler in before.items():
            install(sig, handler)

    def early(signum) -> bool:
        """An alarm before the time limit is a library's own timeout, not ours."""
        return signum == signal.SIGALRM and time.monotonic() < state["until"] - 0.5

    def stop_now(signum, frame):
        if early(signum) or state["busy"] or time.monotonic() - state["stopped"] < 1:  # uv hands on a signal the run got already
            return
        state["stopped"] = time.monotonic()
        state["why"] = f"the time limit (--time-limit) was reached after {limit} seconds" if signum == signal.SIGALRM else f"it received {signal.Signals(signum).name}"
        from falsepass import v1_faults

        PARTIAL["waiting"] = v1_faults.waiting()  # read now: unwinding the run clears it
        raise Stopped(state["why"])

    before = {sig: install(sig, stop_now) for sig in (signal.SIGTERM, *([signal.SIGALRM] if limit else []))}
    ours = [stop_now]

    def chained(theirs: Any) -> Any:
        """A library's handler for our signals, ours after it: its own one runs first (it cleans up), then the run
        stops with a note, where its exit (or the system's default) would have ended the process without one."""
        if theirs == signal.SIG_DFL:
            return stop_now
        if not callable(theirs) or theirs in ours:
            return theirs

        def both(signum, frame):
            if early(signum):
                return theirs(signum, frame)
            if state["busy"]:  # the second of two signals: raising here could end in a bare `except:` of the first one's handler
                return
            state["busy"] = True
            try:
                theirs(signum, frame)
            except (Exception, SystemExit):
                pass
            finally:
                state["busy"] = False
            stop_now(signum, frame)

        ours.append(both)
        return both

    def rearm() -> None:
        """Our signals are ours again: once the environment is made, and after each probe (a grader with a timeout of
        its own, math-verify's for one, uses the same alarm and switches it off when it is done). A stop that a bare
        `except:` in the environment's code swallowed takes effect here."""
        state["loading"] = False
        signal.signal = install
        if state["why"]:
            raise Stopped(state["why"])
        for sig in before:
            install(sig, chained(signal.getsignal(sig)))
        if limit and time.monotonic() >= state["until"]:
            stop_now(signal.SIGALRM, None)
        if limit and not signal.getitimer(signal.ITIMER_REAL)[0]:
            signal.setitimer(signal.ITIMER_REAL, max(state["until"] - time.monotonic(), 0.01))

    def taking(signalnum, handler):
        """signal.signal while the environment is made: a library's own handler is chained as it is installed. A module
        that imported the name keeps this one, which then does what the real one does."""
        return install(signalnum, chained(handler) if state["loading"] and signalnum in before else handler)

    signal.signal = taking
    PARTIAL["rearm"] = rearm
    signal.alarm(limit)
    try:
        payload = run(args.audit_dir, args.n, args.seed, args.few, args.package, args.search, args.search_examples, args.out,
                      max(1, args.jobs), hash_seed=not args.no_hash_seed_check)
    except (Stopped, KeyboardInterrupt) as stop:
        why = str(stop) if isinstance(stop, Stopped) else "it was interrupted (Ctrl-C)"
        for sig in before:  # the note is written before a second signal can end the process
            install(sig, signal.SIG_IGN)
        note = partial_note(why)
        print(f"falsepass: {note}", file=sys.stderr)
        (args.out or args.audit_dir).mkdir(parents=True, exist_ok=True)
        ((args.out or args.audit_dir) / "stopped.md").write_text(f"# Audit stopped\n\n{date.today()} · falsepass "
                                                                 f"{falsepass.build_version()}\n\n{note}\n")  # fmt: skip
        return 1
    except RuntimeError as stop:  # falsepass's own "cannot audit this as it stands" messages: no traceback
        restore()
        print(f"falsepass: {stop or type(stop).__name__}", file=sys.stderr)
        if args.out is None:  # kept next to any earlier results, so the overview and a reader see why it stopped
            keep_release_stop(args.audit_dir)
            copy = f" · of a local copy: {os.environ['FALSEPASS_AUDIT_SOURCE']}" if os.environ.get("FALSEPASS_AUDIT_SOURCE") else ""
            (args.audit_dir / "stopped.md").write_text(f"# Audit stopped\n\n{date.today()} · falsepass "
                                                       f"{falsepass.build_version()}{copy}\n\n{stop}\n")  # fmt: skip
        return 1
    finally:
        restore()
    if args.out is None:
        keep_release_stop(args.audit_dir)
        (args.audit_dir / "stopped.md").unlink(missing_ok=True)
    print(report.summary(payload))
    met = report.gate(payload["results"], args.fail_on)
    for condition in met:
        print(f"falsepass: gate failed: {condition}", file=sys.stderr)
    return 1 if met else 0


def leave(code: int) -> None:
    """End the process now: a dataset streamed through `datasets` can leave threads that keep it
    alive. The named semaphores a library made (a progress bar's lock) are unlinked first, since an
    exit that skips Python's own shutdown would leave them for multiprocessing's resource tracker,
    which then warns about "leaked semaphore objects" after the summary."""
    sys.stdout.flush()
    sys.stderr.flush()
    util = sys.modules.get("multiprocessing.util")
    try:
        if util is not None:
            util._run_finalizers(0)  # what multiprocessing's own exit handler runs
    except BaseException:  # never let tidying up change the exit code
        pass
    os._exit(code)


if __name__ == "__main__":
    leave(main())
