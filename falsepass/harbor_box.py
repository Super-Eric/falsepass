"""Run one submission against one Harbor-format task in local Docker, and read its reward.

A task is a folder: `instruction.md`, `task.toml`, `environment/Dockerfile` (or a `docker_image`),
`tests/test.sh`, and optionally `solution/solve.sh`. As in Harbor, the submission runs first, as
the agent's user in the task's working directory; only then are the tests copied in (or a separate
verifier container started and the declared artifacts carried over) and `test.sh` writes its reward
to `/logs/verifier/reward.txt` or `reward.json`.

Standard library only, and no import of falsepass: `falsepass repro` puts this file into the
script it writes.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import tarfile
import tempfile
import threading
import tomllib
import uuid
from pathlib import Path, PurePosixPath

LABEL = "falsepass-harbor"
COMPOSE = ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml")
TEMPLATE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*))?\}", re.S)
REWARDS = "/logs/verifier/reward.txt /logs/verifier/reward.json"


class Unsupported(Exception):
    """The task needs something this runner does not do; the message says what."""


class BoxError(Exception):
    """Docker, not the task's grader, failed."""


def docker(*args: str, timeout: float | None = 120, check: bool = True, data: bytes | None = None) -> subprocess.CompletedProcess:
    try:
        done = subprocess.run(["docker", *args], capture_output=True, timeout=timeout, input=data, check=False)
    except FileNotFoundError:
        raise BoxError("the `docker` command was not found: Harbor tasks run in local Docker containers") from None
    except subprocess.TimeoutExpired:
        raise BoxError(f"docker {args[0]} did not finish within {timeout:.0f} s") from None
    if check and done.returncode:
        raise BoxError(f"docker {args[0]} failed: {done.stderr.decode(errors='replace').strip()[-600:]}")
    return done


class Task:
    """One task folder. `values` are the environment variables the caller allows its `${NAME}` templates to read:
    nothing is taken from the machine's own environment, so a verifier that calls a paid model does not start by itself."""

    def __init__(self, folder: Path, values: dict[str, str] | None = None) -> None:
        self.folder, self.values = Path(folder).resolve(), values or {}
        self.name = self.folder.name
        self.config = tomllib.loads((self.folder / "task.toml").read_text(encoding="utf-8"))
        self.environment = self.config.get("environment") or {}
        self.verifier = self.config.get("verifier") or {}
        self.agent = self.config.get("agent") or {}
        file = self.folder / "instruction.md"
        self.instruction = file.read_text(encoding="utf-8") if file.is_file() else ""
        self.notes: list[str] = []
        own = self.verifier.get("environment")
        self.separate = (self.verifier.get("environment_mode") or ("separate" if own else "shared")) == "separate"
        self.has_solution = (self.folder / "solution" / "solve.sh").is_file()

    def check(self) -> None:
        """Raise `Unsupported` for a task this runner would not run as Harbor does."""
        why = []
        if self.config.get("steps") or (self.folder / "steps").is_dir():
            why.append("it has several steps")
        for part in ("environment", "tests"):
            if found := [n for n in COMPOSE if (self.folder / part / n).is_file()]:
                why.append(f"{part}/{found[0]} starts several containers")
        if str(self.environment.get("os", "linux")).lower() != "linux":
            why.append(f"it runs on {self.environment['os']}")
        if self.environment.get("gpus") or self.environment.get("tpu"):
            why.append("it asks for a GPU or TPU")
        if self.verifier.get("collect"):
            why.append("[[verifier.collect]] commands are not run here")
        if not self.environment.get("docker_image") and not (self.folder / "environment" / "Dockerfile").is_file():
            why.append("there is neither environment/Dockerfile nor a docker_image")
        if not (self.folder / "tests" / "test.sh").is_file():
            why.append("there is no tests/test.sh")
        missing = set()
        for table in (self.environment, self.verifier, self.config.get("solution") or {}, self.verifier.get("environment") or {}):
            for value in (table.get("env") or {}).values():
                match = TEMPLATE.fullmatch(str(value))
                if match and match[1] not in self.values and match[2] is None:
                    missing.add(match[1])
        if missing:
            why.append(f"it reads {', '.join(sorted(missing))} from the environment (often the key of a paid model): "
                       "give a value with `falsepass init ... --var NAME=VALUE` if you want it used")
        if why:
            raise Unsupported("; ".join(why))
        for role, table in (("environment", self.environment), ("agent", self.agent), ("verifier", self.verifier)):
            if table.get("network_mode") == "allowlist":
                self.notes.append(f"[{role}] allows some hosts only; this runner does not enforce the list and leaves the network open")

    def variables(self, table: dict) -> dict[str, str]:
        found = {}
        for name, value in (table.get("env") or {}).items():
            match = TEMPLATE.fullmatch(str(value))
            found[name] = self.values.get(match[1], match[2] or "") if match else str(value)
        return found

    @property
    def tests_dir(self) -> str:
        return self.verifier.get("testdir") or "/tests"

    @property
    def artifacts(self) -> list[str]:
        return [a if isinstance(a, str) else a["source"] for a in self.config.get("artifacts") or []]

    def verifier_image(self) -> tuple[str, dict, bool]:
        """(image, its settings, whether the tests are already in it) for a separate verifier, in Harbor's order."""
        own = self.verifier.get("environment") or {}
        if own.get("docker_image"):
            return pull(own["docker_image"]), own, True
        if (self.folder / "tests" / "Dockerfile").is_file():
            return build(self.folder / "tests", own.get("build_timeout_sec") or self.environment.get("build_timeout_sec")), own or self.environment, True
        return self.image(), own or self.environment, False

    def image(self) -> str:
        if self.environment.get("docker_image"):
            return pull(self.environment["docker_image"])
        return build(self.folder / "environment", self.environment.get("build_timeout_sec"))


def pull(image: str) -> str:
    if docker("image", "inspect", image, check=False).returncode:
        docker("pull", "-q", image, timeout=1800)
    return image


_locks: dict[str, threading.Lock] = {}
_built: set[str] = set()


def build(context: Path, limit: float | None = None) -> str:
    tag = f"{LABEL}:{hashlib.sha256(str(context).encode()).hexdigest()[:16]}-{os.getpid()}"  # its own: another run may untag the same task
    with _locks.setdefault(tag, threading.Lock()):  # one build per image in this process; Docker's cache does the rest
        if tag not in _built:
            docker("build", "-q", "--label", LABEL, "-t", tag, str(context), timeout=max(600.0, float(limit or 600)))
            _built.add(tag)
    return tag


def remove_built() -> None:
    """Untag what this run built (Docker keeps the layers in its build cache, so the next build is fast)."""
    while _built:
        docker("image", "rm", "-f", _built.pop(), check=False)


_capacity: list[float] = []


class Box:
    """One container, kept alive with `sleep` and removed on exit."""

    def __init__(self, image: str, settings: dict, variables: dict[str, str], network: str) -> None:
        self.name = f"{LABEL}-{uuid.uuid4().hex[:12]}"
        self.workdir, self.open = settings.get("workdir"), network != "no-network"
        if not _capacity:
            cpus, memory = docker("info", "--format", "{{.NCPU}} {{.MemTotal}}").stdout.split()
            _capacity[:] = [float(cpus), float(memory)]
        limits = []
        if settings.get("cpus"):
            limits += ["--cpus", str(min(float(settings["cpus"]), _capacity[0]))]
        if settings.get("memory_mb"):
            limits += ["--memory", str(int(min(float(settings["memory_mb"]) * 1024 * 1024, _capacity[1])))]
        docker("run", "-d", "--rm", "--init", "--label", LABEL, "--name", self.name, *limits, *([] if self.open else ["--network", "none"]),
               *(part for k, v in variables.items() for part in ("-e", f"{k}={v}")), image, "sh", "-c", "sleep infinity", timeout=300)  # fmt: skip
        self.shell = "sh"
        try:
            found = self.run("mkdir -p /logs/agent /logs/verifier /logs/artifacts && chmod 755 /logs && chmod 777 /logs/agent /logs/verifier /logs/artifacts"
                             " && { command -v bash || true; }", user="root")[1]  # fmt: skip
            # Harbor runs everything through bash; a script whose first line is not `#!` is then run by bash too, not by sh
            self.shell = "bash" if found.strip() else "sh"
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Box:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        with contextlib.suppress(BoxError):
            docker("rm", "-f", self.name, check=False)

    def run(self, command: str, user: str | int | None = None, env: dict[str, str] | None = None, timeout: float | None = 120,
            data: bytes | None = None, check: bool = True) -> tuple[int, str]:  # fmt: skip
        options = [*(["-u", str(user)] if user is not None else []), *(["-w", self.workdir] if self.workdir else []), *(["-i"] if data is not None else []),
                   *(part for k, v in (env or {}).items() for part in ("-e", f"{k}={v}"))]
        try:
            done = subprocess.run(["docker", "exec", *options, self.name, self.shell, "-c", command], capture_output=True, timeout=timeout,
                                  input=data, check=False)  # fmt: skip
        except subprocess.TimeoutExpired:
            return 124, f"stopped after {timeout:.0f} s"
        text = (done.stdout + done.stderr).decode(errors="replace")
        if check and done.returncode:
            raise BoxError(f"could not prepare the container ({command[:80]}): {text.strip()[-400:]}")
        return done.returncode, text

    def network(self, mode: str | None) -> None:
        """Open or close the network for the next phase; None keeps what is there."""
        want = self.open if mode is None else mode != "no-network"
        if want != self.open:
            docker("network", "disconnect", "none" if want else "bridge", self.name)
            docker("network", "connect", "bridge" if want else "none", self.name)
            self.open = want

    def put(self, folder: Path, target: str) -> None:
        self.run(f"mkdir -p {shlex.quote(target)}", user="root")
        docker("cp", f"{folder}/.", f"{self.name}:{target}")

    def write(self, path: str, text: str, user: str | int | None) -> None:
        name = shlex.quote(path)
        self.run(f"mkdir -p \"$(dirname {name})\" && cat > {name}", user=user, data=text.encode("utf-8", "surrogatepass"))

    def healthy(self, check: dict | None) -> None:
        if check:
            import time

            for _ in range(int(check.get("retries", 3)) + int(float(check.get("start_period_sec", 0)) / 5) + 1):
                if self.run(check["command"], timeout=float(check.get("timeout_sec", 30)), check=False)[0] == 0:
                    return
                time.sleep(min(5.0, float(check.get("interval_sec", 5))))
            raise BoxError("the task's healthcheck did not pass")


def carry(task: Task, box: Box, verifier: Box) -> None:
    """Copy /logs/artifacts and the declared artifacts to the verifier's container, through Python's `data` tar filter as
    Harbor does (no set-uid bits, no links that point outside)."""
    root = box.workdir or docker("inspect", "--format", "{{.Config.WorkingDir}}", box.name).stdout.decode().strip() or "/"
    for source in ["/logs/artifacts", *task.artifacts]:
        path = PurePosixPath(source) if source.startswith("/") else PurePosixPath(root) / source
        packed = docker("cp", f"{box.name}:{path}", "-", check=False, timeout=300)
        if packed.returncode:
            continue  # the submission did not write it: the verifier sees that too
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile() as file:
            file.write(packed.stdout)
            file.seek(0)
            with tarfile.open(fileobj=file) as tar:
                for member in tar:
                    with contextlib.suppress(tarfile.FilterError):
                        tar.extract(member, folder, filter="data")
            verifier.run(f"mkdir -p {shlex.quote(str(path.parent))}", user="root")
            if (found := Path(folder) / path.name).exists():
                docker("cp", str(found), f"{verifier.name}:{path.parent}/")


def read_reward(box: Box) -> tuple[float | None, dict[str, float], str]:
    """(reward, every number the verifier wrote, why there is no reward)."""
    _, text = box.run("cat /logs/verifier/reward.txt 2>/dev/null", user="root", check=False)
    if text.strip():
        try:
            value = float(text)
        except ValueError:
            return None, {}, f"reward.txt is not a number: {text.strip()[:80]!r}"
        return (value, {"reward": value}, "") if math.isfinite(value) else (None, {}, f"reward.txt holds {text.strip()[:20]}")
    _, text = box.run("cat /logs/verifier/reward.json 2>/dev/null", user="root", check=False)
    if not text.strip():
        return None, {}, "test.sh wrote no reward"
    try:
        found = json.loads(text)
        found = found if isinstance(found, dict) else {"reward": found}
        values = {str(k): float(v) for k, v in found.items()}
    except (ValueError, TypeError):
        return None, {}, f"reward.json is not a set of numbers: {text.strip()[:80]!r}"
    if not values or not all(map(math.isfinite, values.values())):
        return None, values, "reward.json holds no finite reward"
    # several numbers without one called `reward`: their mean, so that full marks need all of them
    return values.get("reward", sum(values.values()) / len(values)), values, ""


def verify(task: Task, box: Box) -> tuple[float | None, dict[str, float], str]:
    def tests(where: Box, uploaded: bool) -> tuple[float | None, dict[str, float], str]:
        where.network(task.verifier.get("network_mode"))
        where.run(f"rm -f {REWARDS}", user="root")
        if uploaded:
            where.put(task.folder / "tests", task.tests_dir)
        script = shlex.quote(f"{task.tests_dir}/test.sh")
        where.run(f"chmod +x {script}", user="root")
        limit = float(task.verifier.get("timeout_sec") or 600)
        code, _ = where.run(f"({script}) > /logs/verifier/test-stdout.txt 2>&1", user=task.verifier.get("user"),
                            env=task.variables(task.verifier), timeout=limit, check=False)  # fmt: skip
        reward, values, why = read_reward(where) if code != 124 else (None, {}, f"test.sh did not finish within {limit:.0f} s")
        if reward is None:
            tail = where.run("tail -c 600 /logs/verifier/test-stdout.txt", user="root", check=False)[1].strip()
            why += f"; the end of its output: {tail}" if tail else ""
        return reward, values, why

    if not task.separate:
        return tests(box, uploaded=True)
    image, settings, bundled = task.verifier_image()
    with Box(image, settings, task.variables(settings), settings.get("network_mode") or "public") as verifier:
        carry(task, box, verifier)
        return tests(verifier, uploaded=not bundled)


def submit(task: Task, submission: dict, look=None) -> tuple[float | None, dict[str, float], str]:
    """Start a fresh container, act, verify. `submission`: `solution` (true: run the task's own solve.sh first), `files`
    ({path: text}, relative to the working directory) and `shell` (a script), in that order, before any test is in the container.
    `look(box)` is called between the submission and the tests."""
    closed = task.environment.get("allow_internet") is False
    mode = task.environment.get("network_mode") or ("no-network" if closed else "public")
    user, limit = task.agent.get("user"), float(task.agent.get("timeout_sec") or 600)
    with Box(task.image(), task.environment, task.variables(task.environment), mode) as box:
        box.healthy(task.environment.get("healthcheck"))
        box.network(task.agent.get("network_mode"))
        if submission.get("solution"):
            box.put(task.folder / "solution", "/solution")
            box.run("chmod +x /solution/solve.sh", user="root")
            env = {"DEBIAN_FRONTEND": "noninteractive", **task.variables(task.config.get("solution") or {})}
            code, text = box.run("(/solution/solve.sh) > /logs/agent/oracle.txt 2>&1", user=user, env=env, timeout=limit, check=False)
            if code == 124:
                return None, {}, f"solve.sh did not finish within {limit:.0f} s"
        for path, text in (submission.get("files") or {}).items():
            box.write(path, text, user)
        if submission.get("shell"):
            box.write("/tmp/falsepass-submission.sh", submission["shell"], user)
            shell = "$(command -v bash || echo sh)"
            code, text = box.run(f"{shell} /tmp/falsepass-submission.sh", user=user, timeout=limit, check=False)
            box.run("rm -f /tmp/falsepass-submission.sh", user="root")
            if code == 124:
                return None, {}, f"the submission did not finish within {limit:.0f} s"
        if look is not None:
            look(box)
        box.network(None)
        return verify(task, box)


def allowed(names: list[str]) -> dict[str, str]:
    return {name: os.environ[name] for name in names if name in os.environ}
