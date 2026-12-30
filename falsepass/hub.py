"""Look up what `falsepass init` needs from the Environments Hub package index."""

from __future__ import annotations

import hashlib
import io
import re
import tomllib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HUB = "https://hub.primeintellect.ai"
DEFAULT_VERIFIERS = "0.3.1"


RETRY_WAITS = (2.0, 5.0, 15.0, 30.0)  # seconds before each retry of a rate-limited or unavailable index


def _get(url: str) -> bytes:
    """GET with retries on 429 and 5xx (several audits started at once share the index's rate
    limit), honouring a numeric Retry-After up to a minute."""
    import time

    for wait in (*RETRY_WAITS, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "falsepass"}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as err:
            if wait is None or (err.code != 429 and err.code < 500):
                raise
            after = (err.headers.get("Retry-After") or "").strip() if err.headers else ""
            time.sleep(min(float(after), 60.0) if after.replace(".", "", 1).isdigit() else wait)
    raise AssertionError("unreachable")


def _version_key(version: str) -> tuple:
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"[.\-+]", version))


def verifiers_pin(specifier: str, releases: list[str] | None = None, newest: bool = False) -> str:
    """The verifiers version to install for a declared requirement such as `>=0.3.0`.
    An exact pin is the only version that installs. Environments built for a 0.1.15.dev
    build do not import under 0.3.x: keep their own floor. A ceiling below the default
    (`>=0.1.14,<0.2`) takes the newest release under it (`releases`, else PyPI's list),
    or the floor when the list cannot be read. With `newest` (v1 tasksets, written for
    the current API) the newest release the requirement allows is taken instead of the
    default. Otherwise the default."""
    exact = re.search(r"==\s*([\w.]+)", specifier)
    bound = re.search(r">=\s*([\w.]+)", specifier)
    ceiling = re.search(r"<(=?)\s*([\w.]+)", specifier)
    if exact:
        return exact.group(1)
    under_default = bool(ceiling) and not _below(DEFAULT_VERIFIERS, ceiling.group(2), ceiling.group(1) == "=")
    if under_default or newest:
        if releases is None:
            try:
                releases = pypi_releases("verifiers")
            except Exception:  # noqa: BLE001 - offline: the floor or the default is the best guess left
                releases = []
        floor = bound.group(1) if bound else "0"
        fitting = [
            r for r in releases
            if re.fullmatch(r"[0-9.]+", r) and not newer(floor, r)
            and (not ceiling or _below(r, ceiling.group(2), ceiling.group(1) == "="))
        ]  # fmt: skip
        if fitting:
            return max(fitting, key=_version_key)
    if bound and (".dev" in bound.group(1) or newer(bound.group(1), DEFAULT_VERIFIERS)):
        return bound.group(1)  # a floor above the default is the oldest version that installs
    if under_default and bound:
        return bound.group(1)
    return DEFAULT_VERIFIERS


def _below(version: str, ceiling: str, inclusive: bool) -> bool:
    return not newer(version, ceiling) and (inclusive or version != ceiling)


def python_for(requires: str) -> str:
    """The Python to run an environment with when its `Requires-Python` rules out 3.12
    (e.g. `>=3.13,<3.14`); '' when 3.12 is fine."""
    def allowed(minor: int) -> bool:
        for op, version in re.findall(r"(>=|<=|==|!=|~=|>|<)\s*([0-9][0-9.*]*)", requires):
            parts = [int(p) for p in version.split(".")[:2] if p.isdigit()] + [0]
            want, have = (parts[0], parts[1]), (3, minor)
            ok = {">=": have >= want, "<=": have <= want, ">": have > want, "<": have < want,
                  "==": have == want, "!=": have != want, "~=": have >= want}[op]  # fmt: skip
            if not ok:
                return False
        return True

    if allowed(12):
        return ""
    return next((f"3.{m}" for m in (13, 11, 14, 10) if allowed(m)), "")


def pypi_releases(package: str) -> list[str]:
    import json

    return list(json.loads(_get(f"https://pypi.org/pypi/{package}/json"))["releases"])


def pypi_version(package: str) -> str:
    """The latest release of `package` on PyPI, to pin an audit to."""
    import json

    return json.loads(_get(f"https://pypi.org/pypi/{package}/json"))["info"]["version"]


def newer(version: str, than: str) -> bool:
    try:
        return _version_key(version) > _version_key(than)
    except TypeError:  # a pre-release tag compared with a number
        return False


_PEP440 = re.compile(
    r"v?(?:(?P<epoch>\d+)!)?(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>\d*))?"
    r"(?:-(?P<post_bare>\d+)|[-_.]?(?P<post>post|rev|r)[-_.]?(?P<post_n>\d*))?"
    r"(?:[-_.]?(?P<dev>dev)[-_.]?(?P<dev_n>\d*))?(?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?$"
)
_INF = float("inf")


def _pep440(version: str) -> dict | None:
    """The parts of a PEP 440 version, None for text that is not one."""
    found = _PEP440.match(version.strip().lower())
    if not found:
        return None
    release = [int(p) for p in found["release"].split(".")]
    while len(release) > 1 and release[-1] == 0:
        release.pop()
    letter = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}.get(found["pre"] or "", found["pre"])
    pre = (letter, int(found["pre_n"] or 0)) if letter else None
    post = int(found["post_bare"] or found["post_n"] or 0) if (found["post_bare"] or found["post"]) else None
    dev = int(found["dev_n"] or 0) if found["dev"] else None
    return {"epoch": int(found["epoch"] or 0), "release": tuple(release), "pre": pre, "post": post, "dev": dev,
            "local": found["local"] or "", "given": tuple(int(p) for p in found["release"].split("."))}  # fmt: skip


def _pep440_key(v: dict) -> tuple:
    """Sort key: a dev release before its pre-releases, those before the release, a post release after it."""
    if v["pre"] is None and v["post"] is None and v["dev"] is not None:
        pre: tuple = (0,)
    elif v["pre"] is None:
        pre = (2,)
    else:
        pre = (1, *v["pre"])
    return (v["epoch"], v["release"], pre, -1 if v["post"] is None else v["post"], _INF if v["dev"] is None else v["dev"])


def satisfies(version: str, requirement: str) -> bool:
    """Whether `version` meets the version part of a requirement such as `openenv>=0.4.2,<1`
    (the comparison operators of PEP 440, pre-releases allowed; a URL requirement is met by no
    release, and a version or clause that cannot be read counts as not met)."""
    text = requirement.split(";")[0]
    if "@" in text:
        return False
    have = _pep440(version)
    if have is None:
        return False
    key = _pep440_key(have)
    public = (have["epoch"], have["release"], have["pre"], have["post"], have["dev"])
    for op, wanted in re.findall(r"(===|==|!=|>=|<=|~=|>|<)\s*([\w.*+!-]+)", text):
        if op == "===":
            ok = version.strip().lower() == wanted.strip().lower()
        elif wanted.endswith(".*"):
            want = _pep440(wanted[:-2])
            if want is None or op not in ("==", "!="):
                return False
            padded = have["given"] + (0,) * (len(want["given"]) - len(have["given"]))
            ok = (have["epoch"] == want["epoch"] and padded[: len(want["given"])] == want["given"]) == (op == "==")
        else:
            want = _pep440(wanted)
            if want is None:
                return False
            other = _pep440_key(want)
            same = public == (want["epoch"], want["release"], want["pre"], want["post"], want["dev"]) and (
                not want["local"] or want["local"] == have["local"])  # fmt: skip
            base = (have["epoch"], have["release"]) == (want["epoch"], want["release"])
            if op == "==":
                ok = same
            elif op == "!=":
                ok = not same
            elif op == ">=":
                ok = key >= other
            elif op == "<=":
                ok = key <= other
            elif op == ">":  # not a post release of the version named, unless that is one itself
                ok = key > other and not (base and have["post"] is not None and want["post"] is None)
            elif op == "<":  # not a pre-release of the version named, unless that is one itself
                ok = key < other and not (base and (have["pre"] or have["dev"] is not None) and not (want["pre"] or want["dev"] is not None))
            else:  # ~=X.Y.Z: >=X.Y.Z and ==X.Y.*
                prefix = want["given"][:-1]
                padded = have["given"] + (0,) * (len(prefix) - len(have["given"]))
                ok = len(want["given"]) > 1 and key >= other and have["epoch"] == want["epoch"] and padded[: len(prefix)] == prefix
        if not ok:
            return False
    return True


def declared_verifiers(dependencies: list[str]) -> str:
    """The verifiers requirement among `dependencies`, e.g. `verifiers>=0.4.0`, or ''."""
    return next((d.strip() for d in dependencies if re.match(r"verifiers\s*(\[|[<>=!~;]|$)", d.strip())), "")


def describe_local(path: Path) -> dict:
    """What `falsepass init` needs for an environment in a local folder (its pyproject.toml).

    For authors auditing their own environment before publishing it: the folder is
    installed as it is on every run, so edits are picked up without a new release."""
    path = path.resolve()
    project = tomllib.loads((path / "pyproject.toml").read_text()).get("project", {})
    package = project.get("name") or path.name
    requirement = declared_verifiers(project.get("dependencies", []))
    code = local_sources(path)
    kind = classify(code) if code else None
    if kind and kind["generation"] == "v1" and missing_export(code, local_module(path, package)):
        kind["export_missing"] = True
    return {
        "id": f"local/{package}",
        "package": package,
        "version": project.get("version", "0"),
        "module": local_module(path, package),
        "index": "",
        "verifiers": verifiers_pin(re.sub(r"^verifiers\s*(\[[^\]]*\])?", "", requirement), newest=bool(kind) and kind["generation"] == "v1"),
        "python": python_for(project.get("requires-python", "")),
        "declared": requirement,
        "source": str(path),
        "kind": kind,
    }


def missing_export(sources: dict[str, bytes], module: str) -> bool:
    """True when a v1 package's top-level module never names `__all__` (assigned, imported from a
    submodule, set inside a `try:`): verifiers loads a taskset through that export, so a run
    addressed by the package's id fails at load. False when the module's file is not among
    `sources` (nothing to read)."""
    if not module:
        return False
    for name in (f"{module}/__init__.py", f"{module}.py", f"src/{module}/__init__.py", f"src/{module}.py"):
        if name in sources:
            code = re.sub(rb"(?m)^\s*#.*$", b"", sources[name])
            return not re.search(rb"\b__all__\b", code)
    return False


def local_sources(path: Path, limit: int = 200) -> dict[str, bytes]:
    """The Python files of a local environment folder (tests, builds and hidden folders left
    out), by relative path, for `classify`."""
    found: dict[str, bytes] = {}
    for file in sorted(path.rglob("*.py")):
        parts = file.relative_to(path).parts
        if any(p.startswith(".") or p in ("tests", "test", "build", "dist", "__pycache__") for p in parts):
            continue
        found[str(file.relative_to(path))] = file.read_bytes()
        if len(found) >= limit:
            break
    return found


def wheel_module(top_level: list[str], package: str) -> str:
    """The environment's module among a wheel's top-level modules: the one named after the
    package (verifiers imports `cortifybench_env` for `cortifybench-env`), else the first."""
    name = package.replace("-", "_").lower()
    return name if name in top_level else top_level[0] if top_level else package


def local_module(path: Path, package: str) -> str:
    """The importable module of a local environment: the package name with underscores if
    such a module exists, otherwise the first module that defines `load_environment`."""
    name = package.replace("-", "_")
    for root in (path, path / "src"):
        if (root / f"{name}.py").is_file() or (root / name / "__init__.py").is_file():
            return name
    for file in sorted(path.rglob("*.py")):
        parts = file.relative_to(path).parts
        if any(p.startswith(".") or p in ("tests", "build", "dist") for p in parts):
            continue
        if re.search(r"^def load_environment\(", file.read_text(errors="replace"), re.M):
            stem = parts[:-1] if file.name == "__init__.py" else (*parts[:-1], file.stem)
            return ".".join(p for p in stem if p != "src")
    return name


def _wheels(env_id: str) -> tuple[str, str, dict[str, str]]:
    """The Hub index of `owner/environment`, its package name, and wheel URLs by version."""
    index = f"{HUB}/{env_id}/install/simple/"
    packages = re.findall(r'<a href="([^"]+)">([^<]+)</a>', _get(index).decode())
    if not packages:
        raise RuntimeError(f"no package found at {index}")
    package_url, package = packages[0]
    wheels = {
        match.group(2): match.group(1)
        for match in re.finditer(r'<a href="([^"#]+\.whl)[^"]*">[^<]*?-([0-9][^-]*)-[^<]*</a>', _get(package_url).decode())
    }
    if not wheels:
        raise RuntimeError(f"no wheels listed at {package_url}")
    return index, package, wheels


SOURCE_SUFFIXES = (".py", ".toml", ".md")
# Besides the source, every file of the wheel goes to src/ up to the caps (task banks, answer
# keys, a repair task's broken inputs and known-good outputs), except compiled code.
COMPILED_SUFFIXES = (".pyc", ".pyo", ".so", ".pyd", ".dylib", ".dll")
DATA_FILE_CAP = 8 * 1024 * 1024  # one data file
DATA_TOTAL_CAP = 32 * 1024 * 1024  # all of them together


# A file named like a known-good output (`_reference_good.ocio`, `gold.exr`, `expected_output.mp4`):
# kept whatever its suffix, since a repair or render task's control is often exactly that file.
REFERENCE_NAME = re.compile(r"reference|gold|expected|known[_-]?good|solution", re.IGNORECASE)


def is_reference_file(name: str) -> bool:
    base = name.rsplit("/", 1)[-1]
    return not base.endswith((".py", ".pyc")) and bool(REFERENCE_NAME.search(base))


def reference_files(sources: dict[str, bytes]) -> list[str]:
    """The files kept in `src/` that look like known-good outputs: a candidate control."""
    return sorted(n for n in sources if is_reference_file(n))


SOLVER_DIR = re.compile(r"^(gold|golds|solutions?|oracles?|reference_solutions?|known_good)$", re.IGNORECASE)
SOLVER_DEF = re.compile(r"^(solve|solver|oracle\w*|baseline\w*|\w+_solution|solution|gold_\w+|expert_policy|reference_policy|"
                        r"optimal_policy|scripted_solution)$")


def solver_code(sources: dict[str, bytes]) -> list[str]:
    """Code in the package that looks like it solves the tasks: Python files under a folder named
    `gold`, `solutions`, `oracle` (one line per folder, with the count), and functions or methods
    named like a solver (`solve`, `oracle_*`, `baseline*`, `*_solution`), as `file:line name`.
    Tests are left out. A candidate control for `init --policies` (the template's `solver()`):
    the automatic run of a tool taskset has none of its own. Over 82 stored package sources, 4
    had such code, each a real solver or oracle."""
    import ast

    folders: dict[str, int] = {}
    defs: list[str] = []
    for name, data in sorted(sources.items()):
        parts = name.split("/")
        if not name.endswith(".py") or any(p in ("tests", "test") or p.startswith("test_") for p in parts):
            continue
        at = next((i for i, part in enumerate(parts[:-1]) if SOLVER_DIR.match(part)), None)
        if at is not None:
            folder = "/".join(parts[: at + 1]) + "/"
            folders[folder] = folders.get(folder, 0) + 1
            continue
        try:
            tree = ast.parse(data)
        except (SyntaxError, ValueError):
            continue
        defs += [f"{name}:{node.lineno} {node.name}" for node in ast.walk(tree)
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and SOLVER_DEF.match(node.name)]  # fmt: skip
    return [f"{folder} ({n} Python file{'s' if n > 1 else ''})" for folder, n in folders.items()] + defs


def data_files(archive: zipfile.ZipFile, names: list[str]) -> dict[str, bytes]:
    """The wheel's data files (task banks, answer keys, prompt texts, a repair task's broken
    inputs and known-good outputs: every file but source and compiled code) for `src/`,
    smallest first, up to the caps: a patched copy of `src/`
    then runs without the release's data being filled in, and a reviewer can read what the
    grader compares against."""
    infos = sorted((archive.getinfo(n) for n in names if ".dist-info" not in n and not n.endswith("/")
                    and not n.endswith(SOURCE_SUFFIXES + COMPILED_SUFFIXES)),
                   key=lambda i: i.file_size)  # fmt: skip
    found: dict[str, bytes] = {}
    total = 0
    for info in infos:
        if info.file_size > DATA_FILE_CAP or total + info.file_size > DATA_TOTAL_CAP:
            break
        found[info.filename] = archive.read(info.filename)
        total += info.file_size
    return found


def data_left_out(archive: zipfile.ZipFile, names: list[str], kept: dict[str, bytes]) -> list[dict]:
    """The data files `data_files` left out because of the caps, with their sizes."""
    return [{"file": n, "bytes": archive.getinfo(n).file_size} for n in names
            if ".dist-info" not in n and not n.endswith("/") and not n.endswith(SOURCE_SUFFIXES + COMPILED_SUFFIXES) and n not in kept]


def release_files(env_id: str, version: str) -> dict[str, bytes]:
    """Every file of a released wheel except its metadata, by path."""
    _, _, wheels = _wheels(env_id)
    archive = zipfile.ZipFile(io.BytesIO(_get(wheels[version])))
    return {n: archive.read(n) for n in archive.namelist() if ".dist-info/" not in n and not n.endswith("/")}


def describe(env_id: str, version: str | None = None) -> dict:
    """Package name, version, importable module, verifiers pin and source files for `owner/environment`."""
    index, package, wheels = _wheels(env_id)
    version = version or max(wheels, key=_version_key)
    if version not in wheels:
        raise RuntimeError(f"version {version} not found; available: {sorted(wheels, key=_version_key)}")

    wheel = _get(wheels[version])
    archive = zipfile.ZipFile(io.BytesIO(wheel))
    names = archive.namelist()
    metadata = archive.read(next(n for n in names if n.endswith(".dist-info/METADATA"))).decode()
    top_level = sorted({n.split("/")[0].removesuffix(".py") for n in names if ".dist-info" not in n and n.endswith(".py")})
    requirement = re.search(r"^Requires-Dist: verifiers(\[[^\]]*\])?[ \t]*(.*)$", metadata, re.M)
    requires_python = re.search(r"^Requires-Python:[ \t]*(.*)$", metadata, re.M)
    project_urls = re.findall(r"^Project-URL: (.+)$", metadata, re.M)
    # the README is the metadata's body: a "## Source" line there names the repository too
    body = metadata.split("\n\n", 1)[1] if "\n\n" in metadata else ""
    project_urls += [f"README: {u}" for u in dict.fromkeys(re.findall(r"https?://github\.com/[\w.-]+/[\w.-]+", body))]
    sources = {n: archive.read(n) for n in names if ".dist-info" not in n and n.endswith(SOURCE_SUFFIXES)}
    sources.update(data_files(archive, names))
    pin = verifiers_pin(requirement.group(2) if requirement else "", newest=classify(sources)["generation"] == "v1")
    return {
        "sources": sources,
        "releases": sorted(wheels, key=_version_key),
        "project_urls": project_urls,
        "wheel_sha256": hashlib.sha256(wheel).hexdigest(),  # which bytes were audited, for the report
        "id": env_id,
        "package": package,
        "version": version,
        "module": wheel_module(top_level, package),
        "index": index,
        "verifiers": pin,
        "python": python_for(requires_python.group(1)) if requires_python else "",
        "declared": f"verifiers{requirement.group(1) or ''}{requirement.group(2)}".strip() if requirement else "",
        **({"extra": urls} if (urls := url_requirements(metadata)) else {}),
        **({"data_left_out": left} if (left := data_left_out(archive, names, sources)) else {}),
    }


def url_requirements(metadata: str) -> list[str]:
    """Requirements the wheel names by URL (`tool @ git+https://...`): the package index cannot
    resolve them, so they are passed to the installer as they are (markers dropped)."""
    return [line.split(";")[0].strip() for line in re.findall(r"^Requires-Dist:[ \t]*(.+ @ .+)$", metadata, re.M)]


INFRASTRUCTURE = {
    # "harbor" alone also matched a street name and a hostname in task data: require the code forms.
    "sandbox": r"SandboxEnv|PythonEnv|prime_sandboxes|CliAgentEnv|HarborEnv|HarborTaskset|(?:from|import) harbor\b|NEEDS_CONTAINER\s*=\s*True"
               r"|docker_image|image_prefix|image_template|[\"']docker[\"']|import modal",
    "tools": r"ToolEnv|StatefulToolEnv|MCPEnv|BrowserEnv|vf\.Toolset|@vf\.tool",
    "llm judge": r"JudgeRubric|vf\.Judge|judge_model|JudgeConfig",
    "api key": r"API_KEY|api_key_var|OPENAI_|ANTHROPIC_",
}


HTTP_CLIENT = r"\brequests\.(?:get|post|put|patch|request|Session)\b|\bhttpx\.(?:get|post|put|request|Client|AsyncClient)\b" \
              r"|aiohttp\.ClientSession|\burlopen\(|websockets?\.connect"
# Hosts that serve data, packages or documentation, not a service that takes part in an episode.
DATA_HOSTS = ("huggingface.co", "hf.co", "github.com", "githubusercontent.com", "pypi.org", "pythonhosted.org", "arxiv.org",
              "example.com", "example.org", "kaggle.com", "zenodo.org", "readthedocs.io", "wikipedia.org")


def outside_service(code: str) -> list[str]:
    """Hosts an environment's code may call while it runs: an HTTP client in the source and a
    URL that is not local and not a data or documentation host. A game server, a judge service
    or a live API decides the outcome there, and an audit must not reach it (falsepass blocks
    outside hosts during v1 episodes)."""
    if not re.search(HTTP_CLIENT, code):
        return []
    hosts = set(re.findall(r"https?://([A-Za-z0-9.-]+\.[A-Za-z]{2,})", code))
    return sorted(h for h in hosts if not h.endswith(DATA_HOSTS) and h not in ("localhost",))


def task_data_fields(sources: dict[str, bytes]) -> dict[str, list[str]]:
    """The annotated fields of the package's task-data classes (a subclass of verifiers'
    `TaskData`, or any class named `*TaskData` / `*Data`), read from the source: where a
    hand-written adapter finds the expected values (`verdad: list[dict]`, `answer: str`)."""
    import ast

    found: dict[str, list[str]] = {}
    for name, content in sources.items():
        if not name.endswith(".py"):
            continue
        try:
            tree = ast.parse(content.decode(errors="replace"))
        except SyntaxError:
            continue
        for node in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
            bases = " ".join(ast.unparse(b) for b in node.bases)
            if "TaskData" in bases or node.name.endswith(("TaskData", "Data")):
                fields = [f"{item.target.id}: {ast.unparse(item.annotation)}" for item in node.body
                          if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)]  # fmt: skip
                if fields:
                    found[node.name] = fields
    return found


def code_without_docstrings(sources: dict[str, bytes]) -> str:
    """The package's Python code with docstrings and comments blanked out, the lines kept where they
    are (a multi-line signature stays multi-line), so text that only describes a reply is not read as
    code. A file that does not parse is kept as it is."""
    import ast
    import io
    import tokenize

    parts = []
    for name, content in sources.items():
        if not name.endswith(".py"):
            continue
        text = content.decode(errors="replace")
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, MemoryError):  # deep or long generated code: read as text
            parts.append(text)
            continue
        lines = text.splitlines()
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body
                    and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):  # fmt: skip
                for i in range(body[0].lineno - 1, (body[0].end_lineno or body[0].lineno)):
                    lines[i] = ""
        try:
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                if token.type == tokenize.COMMENT:
                    row, col = token.start
                    lines[row - 1] = lines[row - 1][:col]
        except (tokenize.TokenError, IndentationError, SyntaxError):
            pass
        parts.append("\n".join(lines))
    return "\n".join(parts)


def classify(sources: dict[str, bytes]) -> dict:
    """What kind of environment a wheel contains, read from its source text only."""
    code = "\n".join(content.decode(errors="replace") for name, content in sources.items() if name.endswith(".py"))
    generation = "v1" if "verifiers.v1" in code else "dev" if re.search(r"vf\.Taskset\[", code) else "v0"
    if re.search(r"SingleTurnEnv", code):
        turns = "single-turn"
    elif re.search(r"MultiTurnEnv|TextArenaEnv|env_response", code):
        turns = "multi-turn"
    else:
        # v1: the harness decides the turn structure; a reward on the last reply is single-answer
        turns = "single-turn" if generation == "v1" and "last_reply" in code else "unknown"
    needs = [name for name, pattern in INFRASTRUCTURE.items() if re.search(pattern, code)]
    services = outside_service(code)
    if services:
        needs.append("outside service")
    lines = sum(content.count(b"\n") for name, content in sources.items() if name.endswith(".py"))
    # A usable reference: an `answer` field on the task data, or rows built with a non-empty answer.
    # Read from the code alone: a docstring that shows `{"answer": ...}` or a local `answer = parse(reply)`
    # is not a reference (2026-12-14: `init` promised an automatic run on such a package that then stopped).
    bare = code_without_docstrings(sources)
    has_reference = bool(
        re.search(r"^\s+answer\s*:\s*(str|int|float)", bare, re.M)
        or re.search(r"[\"']answer[\"']\s*:(?!\s*[\"']{2}\s*[,}\n])", bare)
        or re.search(r"\banswer=(?!=)(?!\s*[\"']{2}\s*[,)\n])", bare)  # a keyword argument, not a local variable
        # a task-data field named for its role and its content (`gold_policy: str`, `reference_sql: str`)
        or re.search(r"^\s+\w*(?:gold|golden|reference|solution|canonical|expected)\w*\s*:\s*(?:str|int|float|dict|list)\b", bare, re.M | re.I)
    )
    automatic = generation in ("v0", "v1") and turns in ("single-turn", "multi-turn") and not needs and has_reference
    return {"generation": generation, "turns": turns, "needs": needs, "python_lines": lines,
            "has_reference": has_reference, "automatic": automatic, "outside_hosts": services,
            **({"wraps": wraps} if (wraps := wrapped_packages(sources)) and lines < 120 else {})}


def wrapped_packages(sources: dict[str, bytes]) -> list[str]:
    """Top-level packages a short wheel imports its environment from (not the standard library,
    not verifiers, not its own modules): its tasks and grader live there, out of sight of a
    reading of the wheel's own source."""
    import sys

    own = {name.split("/")[0].removesuffix(".py") for name in sources}
    found: list[str] = []
    for name, content in sources.items():
        if not name.endswith(".py"):
            continue
        for top in re.findall(r"^\s*(?:from|import)\s+([A-Za-z_]\w*)", content.decode(errors="replace"), re.M):
            if top not in found and top not in own and top not in sys.stdlib_module_names \
                    and top not in ("verifiers", "datasets", "openai", "pydantic", "numpy", "__future__"):
                found.append(top)
    return found


SPACES_API = "https://huggingface.co/api/spaces"
DISCOVER_WORKERS = 6  # environments described at once (one wheel download each)


def discover_spaces(days: int = 90, limit: int = 40, tag: str = "openenv") -> list[dict]:
    """OpenEnv environments on the Hugging Face Hub: Spaces tagged `openenv`, updated within
    `days`, most liked first. The public listing only; nothing is cloned or run."""
    import json
    from datetime import datetime, timedelta, timezone

    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    url = f"{SPACES_API}?filter={tag}&sort=lastModified&direction=-1&limit={min(max(limit * 4, 100), 1000)}"
    rows = json.loads(_get(url).decode())
    recent = [r for r in rows if (r.get("lastModified") or "")[:10] >= cutoff
              and r.get("sdk") != "static" and "static" not in (r.get("tags") or [])]  # a static site serves no environment
    recent.sort(key=lambda r: (-(r.get("likes") or 0), r["id"]))
    return [
        {"id": r["id"], "likes": r.get("likes") or 0, "updated": (r.get("lastModified") or "")[:10],
         "tags": [t for t in r.get("tags", []) if t != tag and not t.startswith("region:") and t not in ("docker", "space")][:5],
         "init": f"hf:{r['id']}"}
        for r in recent[:limit]
    ]  # fmt: skip


def same_name(name: str) -> list[str]:
    """Hub environments whose name contains `name`, for a slug that does not exist; [] without the `prime` CLI."""
    import json
    import subprocess

    try:
        out = subprocess.run(["prime", "env", "list", "--search", name, "-n", "5", "--output", "json"], capture_output=True, text=True, timeout=20)
        rows = json.loads(out.stdout).get("environments", [])
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    return [r["environment"] for r in rows if name.lower().replace("_", "-") in r["environment"].lower().replace("_", "-")]


def discover(days: int = 90, min_releases: int = 2, limit: int = 40, min_stars: int = 0, search: str = "") -> list[dict]:
    """Public Hub environments with a maintenance record: updated within `days` and at
    least `min_releases` published versions. Uses the `prime` CLI for the listing. `search`: name or
    description contains it, whatever the date."""
    import json
    import subprocess
    from datetime import datetime, timedelta, timezone

    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    recent: list[dict] = []
    for page in range(1, 30):
        out = subprocess.run(
            ["prime", "env", "list", "--sort", "updated_at", "--order", "desc", "-n", "100", "-p", str(page), "--output", "json",
             *(["--search", search] if search else [])],
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        rows = json.loads(out).get("environments", [])
        fresh = [r for r in rows if search or r["updated_at"][:10] >= cutoff]
        recent += fresh
        if len(fresh) < len(rows) or not rows:
            break
    recent = [r for r in recent if r.get("stars", 0) >= min_stars]
    recent.sort(key=lambda r: (-r.get("stars", 0), r["environment"]))

    def inspect(row: dict) -> dict:
        entry = {"id": row["environment"], "stars": row.get("stars", 0), "updated": row["updated_at"][:10],
                 "description": (row.get("description") or "")[:100]}  # fmt: skip
        try:
            info = describe(row["environment"])
            entry.update(classify(info["sources"]))
            entry.update(version=info["version"], releases=len(info["releases"]), verifiers=info["declared"],
                         active=len(info["releases"]) >= min_releases)  # fmt: skip
        except Exception as exc:  # no wheel, private index, network
            entry.update(error=f"{type(exc).__name__}: {exc}"[:120], active=False, automatic=False)
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
                entry["gone"] = True  # listed, but its package index is gone: deleted or never published
        return entry

    from concurrent.futures import ThreadPoolExecutor

    # A listed environment whose index answers 404 cannot be installed by anyone: it takes no place
    # among the `limit` inspected (in one listing 114 of 211 entries were deleted test packages, 84 in a row).
    found: list[dict] = []
    with ThreadPoolExecutor(max_workers=DISCOVER_WORKERS) as pool:
        for start in range(0, len(recent), DISCOVER_WORKERS):
            wanted = limit - sum(1 for e in found if not e.get("gone"))
            if wanted <= 0:
                break
            for entry in pool.map(inspect, recent[start:start + DISCOVER_WORKERS]):
                if entry.get("gone") or sum(1 for e in found if not e.get("gone")) < limit:
                    found.append(entry)
    return found
