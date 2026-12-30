"""`falsepass upstream <env>` — where does this environment's source live, and is it what we audited?

A fix can only be offered upstream when the source is in a public repository and that
repository still holds the code that was audited. This finds candidate repositories on
GitHub (repositories the package itself names: its project URLs and any github.com link in
its source or docstrings; then code search for the package name in a pyproject.toml and for
distinctive identifiers),
compares every audited source file with the repository's default branch (line endings
ignored), and reports what a contributor needs to know: default branch, licence, last
push, open pull requests, and how many recently merged pull requests came from outside.

Read-only GitHub API calls through the `gh` CLI; nothing is written anywhere.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tomllib
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class GitHub(Protocol):
    def api(self, path: str, raw: bool = False) -> Any: ...


class GhCli:
    """`gh api`, with waits for GitHub's code-search limit (about ten queries a minute)."""

    def api(self, path: str, raw: bool = False) -> Any:
        import time

        command = ["gh", "api", "-X", "GET", path]
        if raw:
            command[2:2] = ["-H", "Accept: application/vnd.github.raw"]
        for attempt in range(3):
            done = subprocess.run(command, capture_output=True, text=True, check=False)
            limited = "rate limit" in done.stderr.lower() or "PROTOCOL_ERROR" in done.stderr
            if done.returncode == 0 or not limited:
                break
            time.sleep(20 * (attempt + 1))
        if done.returncode != 0:
            raise RuntimeError(done.stderr.strip()[:300] or f"gh api {path} failed")
        return done.stdout if raw else json.loads(done.stdout)


def normalise(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").split("\n")).strip()


def related(upstream: str, audited: str) -> bool:
    """Whether two versions of a file share enough lines to be the same module: at least a third of the audited
    file's distinct non-blank lines occur in the upstream one. A file that merely has the same name fails this."""
    lines = {line.strip() for line in audited.splitlines() if line.strip()}
    if not lines:
        return True
    present = {line.strip() for line in upstream.splitlines() if line.strip()}
    return len(lines & present) * 3 >= len(lines)


@dataclass
class Match:
    repo: str
    prefix: str = ""  # where the audited tree sits inside the repository
    cut: str = ""  # a folder of the audited package the repository does not have (`pkg/bundled/`)
    same: list[str] = field(default_factory=list)
    differ: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unrelated: list[str] = field(default_factory=list)  # a file of the same name whose content shares little with the audit
    facts: dict[str, Any] = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        if not self.same and not self.differ:
            return "no audited file found" + (" (a file of the same name is unrelated)" if self.unrelated else "")
        if not self.differ and not self.missing:
            return "identical to the audit"
        if self.same:
            return "partly changed since the audit"
        return "rewritten since the audit"


SOURCE_FILES = {".py", ".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs", ".rs", ".go", ".java", ".lean", ".sh", ".sql"}


def audited_files(src: Path) -> dict[str, str]:
    """The audited code, whatever its language (a grader can be TypeScript behind a Python loader).
    Files without content are left out: an empty `__init__.py` is the same in every repository."""
    files = {}
    for path in sorted(src.rglob("*")):
        parts = path.relative_to(src).parts
        if path.suffix.lower() not in SOURCE_FILES or not path.is_file() or any(p in ("__pycache__", "node_modules", ".git") for p in parts):
            continue
        with path.open(encoding="utf-8", errors="replace", newline="") as opened:
            if (text := opened.read()).strip():
                files["/".join(parts)] = text
    return files


GITHUB_REPO = re.compile(r"github\.com[/:]([A-Za-z0-9-]+)/([A-Za-z0-9._-]+)")
NOT_A_REPO = {"sponsors", "orgs", "settings", "features", "topics", "marketplace", "apps", "login"}


def declared(src: Path, project_urls: list[str]) -> list[str]:
    """Repositories the package names itself (project URLs, links in its source, docstrings
    or README), in order of first mention. A link may point at a dependency rather than the
    source; `compare` sorts that out."""
    texts = list(project_urls)
    texts += [p.read_text(errors="replace") for p in sorted(src.rglob("*")) if p.is_file() and p.suffix in (".py", ".md", ".toml", ".txt")]
    found: list[str] = []
    for text in texts:
        for owner, repo in GITHUB_REPO.findall(text):
            name = f"{owner}/{repo.rstrip('.').removesuffix('.git')}"
            if owner.lower() not in NOT_A_REPO and name.lower() not in (f.lower() for f in found):
                found.append(name)
    return found


COMMON_NAMES = {"load_environment", "main", "Task", "Taskset", "Env", "Config", "setup", "score", "reward", "parse"}


EXPORTED = re.compile(r"^export (?:default )?(?:async )?(?:function|class|const|interface|type) (\w+)", re.M)


def _mostly_python(files: dict[str, str]) -> bool:
    return 2 * sum(path.endswith(".py") for path in files) >= len(files)


def identifiers(files: dict[str, str], count: int = 3) -> list[str]:
    """The most distinctive class and function names in the audited source, which a code
    search can find verbatim: of its Python files, or of the others when those are the larger part."""
    import ast

    names: list[str] = []
    python = _mostly_python(files)
    for path, text in files.items():
        if not python:
            if not path.endswith(".py"):
                names += [n for n in EXPORTED.findall(text) if n not in COMMON_NAMES]
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and node.name not in COMMON_NAMES:
                names.append(node.name)
    # Public names first (a search for them is less noisy), then the longest.
    return sorted(set(names), key=lambda n: (n.startswith("_"), -len(n), n))[:count]


def candidates(gh: GitHub, package: str, module: str, owner: str, files: dict[str, str], limit: int = 10) -> list[str]:
    """Repositories that may hold the source, the Hub owner's own first."""
    found: list[str] = []
    queries = [f"search/code?q={package}+filename:pyproject.toml&per_page={limit}"]
    if module and module != package:
        queries.append(f"search/code?q={module}+filename:pyproject.toml&per_page={limit}")
    language = "+language:python" if _mostly_python(files) else ""
    queries += [f"search/code?q={name}{language}&per_page={limit}" for name in identifiers(files)]
    for query in queries:
        try:
            items = gh.api(query).get("items", [])
        except RuntimeError:
            continue
        for item in items:
            name = (item.get("repository") or item).get("full_name")
            if name and name not in found:
                found.append(name)
    return sorted(found, key=lambda r: r.split("/")[0].lower() != owner.lower())[: 2 * limit]


def packaging(gh: GitHub, repo: str, tree: list[str], prefix: str, branch: str) -> dict[str, Any]:
    """Version and dependencies the repository's pyproject.toml declares next to the code.
    The code can match a release while its packaging has moved on (same Python files,
    but a dependency declared only upstream)."""
    import tomllib

    path = prefix + "pyproject.toml"
    if path not in tree:
        return {}
    try:
        project = tomllib.loads(gh.api(f"repos/{repo}/contents/{path}?ref={branch}", raw=True)).get("project", {})
    except (RuntimeError, ValueError):
        return {}
    return {"upstream_version": project.get("version"), "upstream_dependencies": project.get("dependencies", [])}


def compare(gh: GitHub, repo: str, files: dict[str, str]) -> Match:
    match = Match(repo)
    try:
        info = gh.api(f"repos/{repo}")
        branch = info["default_branch"]
        listed = gh.api(f"repos/{repo}/git/trees/{branch}?recursive=1")["tree"]
        tree = {t["path"]: t.get("sha", "") for t in listed if t["type"] == "blob"}
    except (RuntimeError, KeyError) as exc:
        match.facts["error"] = str(exc)
        return match
    pairs = placements(list(files), list(tree))
    best: tuple[int, int, int] | None = None
    for cut, prefix in pairs:
        same, differ, missing, unrelated = [], [], [], []
        for rel, text in files.items():
            path = prefix + rel[len(cut):]
            if not rel.startswith(cut) or path not in tree:
                missing.append(rel)
                continue
            if tree[path] == blob_sha(text):  # git's own checksum: nothing to fetch
                same.append(rel)
                continue
            upstream = gh.api(f"repos/{repo}/contents/{urllib.parse.quote(path)}?ref={branch}", raw=True)
            if normalise(upstream) == normalise(text):
                same.append(rel)
            elif related(upstream, text):
                differ.append(rel)
            else:
                unrelated.append(rel)  # the same file name, another module: not evidence of the source
        if cut and not any(len({x.strip() for x in files[f].splitlines() if x.strip()}) >= 5 for f in same + differ):
            continue  # found under another folder by its name alone: a file of a few lines proves nothing
        if best is None or (len(same), len(differ), -len(prefix)) > best:
            best = (len(same), len(differ), -len(prefix))
            match.prefix, match.cut, match.same, match.differ, match.missing, match.unrelated = prefix, cut, same, differ, missing, unrelated
    if best is None:
        match.missing = list(files)
    if match.same or match.differ:  # three more calls, of use only for the repository a fix would go to
        match.facts = facts(gh, repo, info)
        match.facts |= packaging(gh, repo, list(tree), match.prefix, branch)
    return match


def placements(files: list[str], tree: list[str]) -> list[tuple[str, str]]:
    """Where the audited files may sit in a repository: (folder of the audit left out, folder of the
    repository put in its place), those that find the most files first, at most five. Usually nothing is
    left out; a package that bundles another tree (`pkg/bundled/scoring/check.ts`) has it at `scoring/check.ts`."""
    by_name: dict[str, list[str]] = {}
    for path in tree:
        by_name.setdefault(path.rsplit("/", 1)[-1], []).append(path)
    votes: Counter[tuple[str, str]] = Counter()
    for rel in files:
        parts = rel.split("/")
        for path in by_name.get(parts[-1], []):
            there = path.split("/")
            shared = 1
            while shared < min(len(parts), len(there)) and parts[-shared - 1] == there[-shared - 1]:
                shared += 1
            votes[("".join(f"{p}/" for p in parts[:-shared]), "".join(f"{p}/" for p in there[:-shared]))] += 1
    most = max(votes.values(), default=0)
    # Several copies of the tree (a development folder and a published one) tie: `compare` takes the one with the
    # most files identical to the audit, then the shortest path.
    return sorted((p for p, n in votes.items() if n == most), key=lambda p: (len(p[0]), len(p[1])))[:5]


def blob_sha(text: str) -> str:
    data = text.encode()
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def facts(gh: GitHub, repo: str, info: dict[str, Any]) -> dict[str, Any]:
    out = {
        "default_branch": info.get("default_branch"),
        "licence": (info.get("license") or {}).get("spdx_id") or "none",
        "pushed": (info.get("pushed_at") or "")[:10],
        "archived": bool(info.get("archived")),
        "issues_enabled": bool(info.get("has_issues")),
    }
    try:
        out["open_prs"] = len(gh.api(f"repos/{repo}/pulls?state=open&per_page=100"))
        merged = [p for p in gh.api(f"repos/{repo}/pulls?state=closed&per_page=60") if p.get("merged_at")]
        inside = {"OWNER", "MEMBER", "COLLABORATOR"}
        out["merged_recently"] = len(merged)
        out["merged_from_outside"] = sum(1 for p in merged if p.get("author_association") not in inside)
    except RuntimeError:
        pass
    return out


def source_of(audit_dir: Path, env: dict[str, Any]) -> tuple[Path, str, str]:
    """(audited source folder, package name to search for, owner to try first). An OpenEnv
    audit keeps the Space's clone where env.toml's `source` (or `task`) points, usually
    `space/`; its id is `hf/<owner>/<space>`."""
    if env.get("framework") == "openenv":
        where = env.get("source") or env.get("task") or "space"
        folder = Path(where) if Path(where).is_absolute() else audit_dir / where
        parts = env["id"].split("/")
        return folder, parts[-1], parts[-2] if len(parts) > 2 else parts[0]
    return audit_dir / "src", env["package"], env["id"].split("/")[0]


def hosted_space(env_id: str) -> str:
    """The Space's own page for an OpenEnv audit id (`hf/owner/space`), else ''."""
    parts = env_id.split("/")
    return f"https://huggingface.co/spaces/{parts[1]}/{parts[2]}" if len(parts) == 3 and parts[0] == "hf" else ""


def locate(audit_dir: Path, gh: GitHub | None = None, repo: str | None = None, limit: int = 10) -> list[Match]:
    """Candidate repositories, best match first. Each match's facts carry the audited
    release's version (`audited_version`) next to the upstream pyproject's."""
    gh = gh or GhCli()
    env = tomllib.loads((audit_dir / "env.toml").read_text())["env"]
    src, package, owner = source_of(audit_dir, env)
    files = audited_files(src)
    if not files:
        raise RuntimeError(f"no audited source files under {src}")
    named = declared(src, env.get("project_urls", []))
    if repo:
        return [_dated(compare(gh, repo, files), env)]
    with ThreadPoolExecutor(6) as pool:
        matches = list(pool.map(lambda r: compare(gh, r, files), named))
        # A repository the package names that holds every file, half of them or more as they were: no need to search. (One
        # that holds only some of them may be where a helper was copied from.)
        if not any(len(m.same) + len(m.differ) >= len(files) and len(m.same) * 2 >= len(files) for m in matches):
            searched = candidates(gh, package, env.get("module", ""), owner, files, limit)
            matches += pool.map(lambda r: compare(gh, r, files), [r for r in searched if r.lower() not in {n.lower() for n in named}])
    found = sorted((m for m in matches if m.same or m.differ), key=lambda m: (len(m.same), -len(m.differ)), reverse=True)
    # Nothing found: what became of the repositories the package names itself. A search hit without the files is no answer.
    return [_dated(m, env) for m in found or [m for m in matches if m.repo in named]]


def _dated(match: Match, env: dict[str, Any]) -> Match:
    match.facts["audited_version"] = env.get("version", "")  # an OpenEnv Space need not declare one
    return match


def describe(matches: list[Match]) -> str:
    if not matches:
        return "no repository found that holds the audited files (the package names none; the search hits do not have them)"
    rows = []
    if not any(m.same or m.differ for m in matches):
        rows.append("no repository found that holds the audited files; looked at, because the package or --repo names them:")
    for m in matches:
        f = m.facts
        where = f"path {m.prefix or '/'}" + (f" for the package's {m.cut}" if m.cut else "")
        counts = f"  ({where}: {len(m.same)} same, {len(m.differ)} differ, {len(m.missing)} missing)" if m.same or m.differ else ""
        rows.append(f"{m.repo}  {m.verdict}{counts}")
        if m.differ:
            rows.append(f"    differ: {', '.join(m.differ)}")
        if m.unrelated:
            rows.append(f"    same name, unrelated content: {', '.join(m.unrelated)}")
        if f.get("upstream_version") or f.get("upstream_dependencies"):
            audited = f.get("audited_version")  # '' for a Space that declares none: nothing to compare with
            moved = bool(audited) and f.get("upstream_version") not in (None, audited)
            against = f"audited release {audited}{', DIFFERENT' if moved else ''}" if audited else "the audited source declares no version"
            rows.append(
                f"    packaging: upstream pyproject version {f.get('upstream_version')} ({against}), "
                f"dependencies {f.get('upstream_dependencies')}"
            )
        if "error" in f:
            rows.append(f"    {f['error']}")
        elif "default_branch" in f:
            rows.append(
                f"    default branch {f['default_branch']}, licence {f['licence']}, last push {f['pushed']}"
                + (", ARCHIVED" if f["archived"] else "")
                + (f", {f['open_prs']} open PRs" if "open_prs" in f else "")
                + (f", {f['merged_from_outside']} of the last {f['merged_recently']} merged PRs from outside" if "merged_recently" in f else "")
            )
    return "\n".join(rows)
