"""Run one submission against one Harbor-format task in local Docker, and read its reward.

A task is a folder: `instruction.md`, `task.toml`, `environment/Dockerfile` (or a `docker_image`),
`tests/test.sh`, and optionally `solution/solve.sh`. As in Harbor, the submission runs first, as
the agent's user in the task's working directory; only then are the tests copied in (or a separate
verifier container started and the declared artifacts carried over) and `test.sh` writes its reward
to `/logs/verifier/reward.txt` or `reward.json`. A task with `[[steps]]` does this once per step in
one environment that is kept between them.

Standard library only, and no import of falsepass: `falsepass repro` puts this file into the
script it writes.
"""

from __future__ import annotations

import contextlib
import copy as copying
import fnmatch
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
COMPOSE = "docker-compose.yaml"  # the only name Harbor reads
MAIN = "main"  # the service the submission runs in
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
        self.instruction = self.read("instruction.md")
        self.notes: list[str] = []
        own = self.verifier.get("environment")
        self.separate = (self.verifier.get("environment_mode") or ("separate" if own else "shared")) == "separate"
        self.solution, self.tests = self.folder / "solution", [self.folder / "tests"]
        self.graders = [(own or {}, self.folder / "tests")]  # where a separate verifier's image may be defined, first match wins
        self.collect = [c for c in self.verifier.get("collect") or [] if self.separate]  # Harbor grades with them in a separate verifier only
        self.stack: dict | None = None  # the services of environment/docker-compose.yaml, set by `check`
        self.step: str | None = None
        self.setup: Path | None = None  # what a step puts into the working directory before it starts
        self.last, self.minimum, self.ready = True, None, None
        self.steps = [self]
        if listed := self.config.get("steps") or []:
            self.steps = [self.view(step, step is listed[-1]) for step in listed]
            self.instruction = "\n\n".join(f"## Step {step.step}\n\n{step.instruction.strip()}" for step in self.steps)
        self.has_solution = all((step.solution / "solve.sh").is_file() for step in self.steps)

    def read(self, name: str) -> str:
        file = self.folder / name
        return file.read_text(encoding="utf-8") if file.is_file() else ""

    def view(self, step: dict, last: bool) -> Task:
        """The task as one of its steps sees it: the step's own settings before the task's, its tests laid over the shared ones."""
        name = str(step["name"])
        if not name.strip(". ") or re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
            raise Unsupported(f"{name!r} is not a step name")
        one, folder = copying.copy(self), self.folder / "steps" / name
        agent, verifier = step.get("agent") or {}, step.get("verifier") or {}
        one.step, one.last, one.minimum, one.ready = name, last, step.get("min_reward"), step.get("healthcheck")
        one.instruction = self.read(f"steps/{name}/instruction.md")
        one.agent = {**self.agent, **agent}
        one.verifier = {**self.verifier, **verifier, "env": {**(self.verifier.get("env") or {}), **(verifier.get("env") or {})}}
        own = verifier.get("environment")
        mode = verifier.get("environment_mode") or ("separate" if own else None)
        one.separate = mode == "separate" if mode else self.separate
        one.collect = [c for c in [*(self.verifier.get("collect") or []), *(verifier.get("collect") or [])] if one.separate]
        one.tests, one.graders = [self.folder / "tests", folder / "tests"], [(own or {}, folder / "tests"), *self.graders]
        one.solution = folder / "solution" if (folder / "solution").is_dir() else self.solution
        one.setup = folder / "workdir" if (folder / "workdir").is_dir() else None
        one.config = {**self.config, "artifacts": [*(self.config.get("artifacts") or []), *(step.get("artifacts") or [])]}
        one.steps = [one]
        return one

    def check(self) -> None:
        """Raise `Unsupported` for a task this runner would not run as Harbor does."""
        why = []
        if any((folder / COMPOSE).is_file() for step in self.steps for folder in step.tests):
            why.append(f"tests/{COMPOSE} starts several containers")
        if self.steps[0].step and len({step.step.casefold() for step in self.steps}) < len(self.steps):
            why.append("two steps have the same name")
        if (strange := self.config.get("multi_step_reward_strategy")) not in (None, "mean", "final"):
            why.append(f"its multi_step_reward_strategy is {strange}")
        if str(self.environment.get("os", "linux")).lower() != "linux":
            why.append(f"it runs on {self.environment['os']}")
        if self.environment.get("gpus") or self.environment.get("tpu"):
            why.append("it asks for a GPU or TPU")
        if not self.environment.get("docker_image") and not (self.folder / "environment" / "Dockerfile").is_file():
            why.append("there is neither environment/Dockerfile nor a docker_image")
        if bare := [step.step for step in self.steps if not any((folder / "test.sh").is_file() for folder in step.tests)]:
            why.append("there is no tests/test.sh" + (f" for the step {bare[0]}" if bare[0] else ""))
        missing = set()
        for table in (self.environment, self.config.get("solution") or {}, *(t for step in self.steps for t in (step.verifier, *(own for own, _ in step.graders)))):
            for value in (table.get("env") or {}).values():
                match = TEMPLATE.fullmatch(str(value))
                if match and match[1] not in self.values and match[2] is None:
                    missing.add(match[1])
        if missing:
            why.append(f"it reads {', '.join(sorted(missing))} from the environment (often the key of a paid model): "
                       "give a value with `falsepass init ... --var NAME=VALUE` if you want it used")
        if (self.folder / "environment" / COMPOSE).is_file() and not why:
            closed = [step for step in self.steps for t in (self.environment, step.agent, *([] if step.separate else [step.verifier]))
                      if t.get("network_mode") == "no-network" or t.get("allow_internet") is False]  # fmt: skip
            if closed:
                why.append("it cuts the network of several containers")
            else:
                try:
                    self.stack = services(self)
                except (Unsupported, BoxError) as problem:
                    why.append(f"environment/{COMPOSE}: {problem}")
        for name in {a["service"] for step in self.steps for a in step.artifacts} | {c.get("service") or MAIN for step in self.steps for c in step.collect}:
            if not why and name != MAIN and name not in (self.stack or {}).get("services", {}):
                why.append(f"it reads files of a service `{name}` that is not there")
        if why:
            raise Unsupported("; ".join(why))
        tables = {"environment": [self.environment], "agent": [s.agent for s in self.steps], "verifier": [s.verifier for s in self.steps]}
        for role, found in tables.items():
            if any(table.get("network_mode") == "allowlist" for table in found):
                self.notes.append(f"[{role}] allows some hosts only; this runner does not enforce the list and leaves the network open")

    def variables(self, table: dict) -> dict[str, str]:
        found = {}
        for name, value in (table.get("env") or {}).items():
            match = TEMPLATE.fullmatch(str(value))
            found[name] = self.values.get(match[1], match[2] or "") if match else str(value)
        return found

    @property
    def files_decide(self) -> bool:
        """Whether nothing but files of `main` reaches the tests: a separate verifier that is given no more."""
        return len(self.steps) == 1 and not self.step and self.separate and not self.collect and all(a["service"] == MAIN for a in self.artifacts)

    @property
    def workdir(self) -> str | None:
        """Where a submission starts: from task.toml, or the last WORKDIR of the Dockerfile; None when the base image decides."""
        file = self.folder / "environment" / "Dockerfile"
        found = re.findall(r"^\s*WORKDIR\s+(\S+)", file.read_text(encoding="utf-8"), re.M | re.I) if file.is_file() else []
        return self.environment.get("workdir") or (found[-1].strip("\"'") if found and found[-1].strip("\"'").startswith("/") else None)

    @property
    def tests_dir(self) -> str:
        return self.verifier.get("testdir") or "/tests"

    @property
    def artifacts(self) -> list[dict]:
        """Every declared artifact as {source, service, exclude}."""
        entries = [{"source": a} if isinstance(a, str) else a for a in self.config.get("artifacts") or []]
        return [{"source": a["source"], "service": a.get("service") or MAIN, "exclude": a.get("exclude") or []} for a in entries]

    def verifier_image(self) -> tuple[str, dict, bool]:
        """(image, its settings, whether the tests are already in it) for a separate verifier, in Harbor's order."""
        settings = next((own for own, _ in self.graders if own), self.environment)
        for own, folder in self.graders:
            if own.get("docker_image"):
                return pull(own["docker_image"]), settings, True
            if (folder / "Dockerfile").is_file():
                return build(folder, settings.get("build_timeout_sec") or self.environment.get("build_timeout_sec")), settings, True
        return self.image(), settings, False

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


# What a service in a task's Compose file may set. Everything else (host folders, devices, privileged mode, Docker's socket,
# the host's network) could reach the machine this runs on, so the task is left out and the setting named.
SERVICE = set("annotations build cap_add cap_drop command container_name cpus cpu_shares depends_on deploy dns domainname entrypoint env_file environment "
              "expose extra_hosts group_add healthcheck hostname image init labels links logging mem_limit mem_reservation memswap_limit network_mode "
              "networks pids_limit platform ports pull_policy read_only restart shm_size stdin_open stop_grace_period stop_signal tmpfs tty ulimits "
              "user volumes working_dir".split())  # fmt: skip
BUILD = {"context", "dockerfile", "dockerfile_inline", "args", "target", "no_cache", "labels", "pull", "shm_size", "tags", "additional_contexts"}
CAPABILITIES = {"SYS_PTRACE", "NET_ADMIN", "NET_RAW", "NET_BIND_SERVICE", "SYS_NICE", "SYS_RESOURCE", "IPC_LOCK"}
HOST = ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY", "XDG_RUNTIME_DIR")


def services(task: Task) -> dict:
    """The task's Compose project as Docker reads it, checked and without what would tie it to this machine (published
    ports, fixed names)."""
    folder = task.folder / "environment"
    limits = {}
    if task.environment.get("cpus"):
        limits["cpus"] = str(task.environment["cpus"])
    if task.environment.get("memory_mb"):
        limits["memory"] = str(int(float(task.environment["memory_mb"]) * 1024 * 1024))
    image = task.environment.get("docker_image")
    main = {"command": ["sh", "-c", "sleep infinity"], "init": True, **({"image": image} if image else {"build": {"context": str(folder)}}),
            **({"deploy": {"resources": {"limits": limits}}} if limits else {})}  # fmt: skip
    given = task.variables(task.environment)
    with tempfile.TemporaryDirectory() as temporary:
        first, last = Path(temporary) / "first.json", Path(temporary) / "last.json"
        first.write_text(json.dumps({"services": {MAIN: main}}))  # the task's own file may override this, as in Harbor
        last.write_text(json.dumps({"services": {MAIN: {"environment": {k: v.replace("$", "$$") for k, v in given.items()}}}}))
        try:  # `${NAME}` in the file is filled from the values given for the audit, never from this machine's environment
            done = subprocess.run(
                ["docker", "compose", "--project-directory", str(folder), "-p", LABEL, "-f", str(first), "-f", str(folder / COMPOSE), "-f", str(last),
                 "config", "--format", "json", "--no-env-resolution"],
                capture_output=True, timeout=60, check=False, env={**{k: os.environ[k] for k in HOST if k in os.environ}, **task.values, **given})  # fmt: skip
        except FileNotFoundError:
            raise BoxError("the `docker` command was not found") from None
        except subprocess.TimeoutExpired:
            raise BoxError("`docker compose config` did not finish") from None
    said = done.stderr.decode(errors="replace").strip()
    if done.returncode:
        raise Unsupported(f"Docker Compose does not read it: {said[-300:]}")
    if unset := sorted(set(re.findall(r'"?([A-Za-z_][A-Za-z0-9_]*)\\?"? variable is not set', said))):
        raise Unsupported(f"it reads {', '.join(unset)} from the environment: give a value with `falsepass init ... --var NAME=VALUE`")
    project = json.loads(done.stdout)

    def inside(path: str, what: str) -> None:
        if not Path(path).resolve().is_relative_to(folder):
            raise Unsupported(f"{what} is outside the task: {path}")

    for name, service in project["services"].items():
        for key in ("container_name", "ports", "logging", "pull_policy"):
            service.pop(key, None)
        if other := sorted(k for k, v in service.items() if k not in SERVICE and v):
            raise Unsupported(f"service {name} sets {', '.join(other)}, which is not allowed here")
        if more := sorted({str(c).upper().removeprefix("CAP_") for c in service.get("cap_add") or []} - CAPABILITIES):
            raise Unsupported(f"service {name} asks for the capabilities {', '.join(more)}")
        mode = service.get("network_mode") or ""
        if mode not in ("", "none", "bridge") and not mode.startswith("service:"):
            raise Unsupported(f"service {name} uses the network of {mode}")
        if (((service.get("deploy") or {}).get("resources") or {}).get("reservations") or {}).get("devices"):
            raise Unsupported(f"service {name} asks for a device")
        for file in service.get("env_file") or []:
            inside(file["path"] if isinstance(file, dict) else file, f"env_file of {name}")
        for volume in service.get("volumes") or []:
            if volume.get("type") == "bind":
                inside(volume["source"], f"a folder mounted in {name}")
                if not volume.get("read_only"):
                    raise Unsupported(f"service {name} can write to the task folder through a mount")
            elif volume.get("type") not in ("volume", "tmpfs"):
                raise Unsupported(f"service {name} mounts a {volume.get('type')}")
        if made := service.get("build"):
            if other := sorted(k for k, v in made.items() if k not in BUILD and v):
                raise Unsupported(f"the build of {name} sets {', '.join(other)}, which is not allowed here")
            made.pop("tags", None)
            inside(made["context"], f"the build context of {name}")
            if "dockerfile_inline" not in made:
                inside(str(Path(made["context"]) / made.get("dockerfile", "Dockerfile")), f"the Dockerfile of {name}")
            for context in (made.get("additional_contexts") or {}).values():
                if not context.startswith(("service:", "docker-image://")):
                    inside(context, f"a build context of {name}")
        service["labels"] = {**(service.get("labels") or {}), LABEL: "1"}
    for kind in ("networks", "volumes"):
        for name, entry in (project.get(kind) or {}).items():
            if entry and (entry.get("external") or entry.get("driver_opts") or entry.get("driver") not in (None, "", "bridge", "local")):
                raise Unsupported(f"{kind[:-1]} {name} is not one of its own")
            (entry or {}).pop("name", None)  # fixed by Compose; each run gets its own
    project.pop("name", None)
    return project


def compose(project: dict, name: str, *args: str, timeout: float) -> str:
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "compose.json"
        file.write_text(json.dumps(project))
        return docker("compose", "-p", name, "-f", str(file), *args, timeout=timeout).stdout.decode(errors="replace")


def build_stack(task: Task) -> dict:
    """The project with every image built once in this process and named."""
    base = f"{LABEL}:{hashlib.sha256(str(task.folder).encode()).hexdigest()[:16]}-{os.getpid()}"
    made = {name: f"{base}-{name}" for name, service in task.stack["services"].items() if service.get("build")}
    with _locks.setdefault(base, threading.Lock()):
        if not _built.issuperset(made.values()):
            tagged = {k: {**v, "image": made[k]} if k in made else v for k, v in task.stack["services"].items()}
            compose({**task.stack, "services": tagged}, base.replace(":", "-"), "build", "-q",
                    timeout=max(1200.0, float(task.environment.get("build_timeout_sec") or 600)))  # fmt: skip
            _built.update(made.values())
    ready = {k: {**{key: value for key, value in v.items() if key != "build"}, "image": made[k]} if k in made else v for k, v in task.stack["services"].items()}
    return {**task.stack, "services": ready}


def remove_built() -> None:
    """Untag what this run built (Docker keeps the layers in its build cache, so the next build is fast)."""
    while _built:
        docker("image", "rm", "-f", _built.pop(), check=False)


_capacity: list[float] = []


def capacity() -> list[float]:
    """CPUs and memory of the Docker daemon; it refuses a container that asks for more."""
    if not _capacity:
        cpus, memory = docker("info", "--format", "{{.NCPU}} {{.MemTotal}}").stdout.split()
        _capacity[:] = [float(cpus), float(memory)]
    return _capacity


class Box:
    """One container, kept alive with `sleep` and removed on exit."""

    def __init__(self, image: str, settings: dict, variables: dict[str, str], network: str) -> None:
        self.name = f"{LABEL}-{uuid.uuid4().hex[:12]}"
        self.workdir, self.open = settings.get("workdir"), network != "no-network"
        limits = []
        if settings.get("cpus"):
            limits += ["--cpus", str(min(float(settings["cpus"]), capacity()[0]))]
        if settings.get("memory_mb"):
            limits += ["--memory", str(int(min(float(settings["memory_mb"]) * 1024 * 1024, capacity()[1])))]
        docker("run", "-d", "--rm", "--init", "--label", LABEL, "--name", self.name, *limits, *([] if self.open else ["--network", "none"]),
               *(part for k, v in variables.items() for part in ("-e", f"{k}={v}")), image, "sh", "-c", "sleep infinity", timeout=300)  # fmt: skip
        self.image = image
        self.prepare()

    def prepare(self) -> None:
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


class Stack(Box):
    """The containers of a task with a Compose file; the submission runs in the one called `main`."""

    def __init__(self, task: Task) -> None:
        self.project = build_stack(task)
        for service in self.project["services"].values():
            for limits in (service, ((service.get("deploy") or {}).get("resources") or {}).get("limits") or {}):
                if float(limits.get("cpus") or 0) >= capacity()[0]:
                    del limits["cpus"]  # Compose refuses even the exact number of CPUs there are; no limit is the same
        self.title, self.workdir, self.open = f"{LABEL}-{uuid.uuid4().hex[:12]}", task.environment.get("workdir"), True
        self.name = ""
        try:
            compose(self.project, self.title, "up", "-d", "--wait", "--no-build", timeout=1200)
            self.name = self.container(MAIN)
            self.image = self.project["services"][MAIN]["image"]
        except BaseException:
            self.close()
            raise
        self.prepare()

    def container(self, service: str) -> str:
        return compose(self.project, self.title, "ps", "-aq", service, timeout=60).split()[0]

    def service(self, name: str) -> Box:
        """Another container of the task, for its collect commands and artifacts."""
        other = Box.__new__(Box)
        other.name, other.workdir, other.open, other.shell = self.container(name), None, True, "sh"
        return other

    def network(self, mode: str | None) -> None:
        """Always open: `Task.check` leaves out tasks that close it."""

    def close(self) -> None:
        with contextlib.suppress(BoxError):
            compose(self.project, self.title, "down", "-v", "--remove-orphans", "-t", "1", timeout=180)


def start(task: Task) -> Box:
    if task.stack:
        return Stack(task)
    closed = task.environment.get("allow_internet") is False
    return Box(task.image(), task.environment, task.variables(task.environment), task.environment.get("network_mode") or ("no-network" if closed else "public"))


def left_out(name: str, patterns: list[str]) -> bool:
    """Whether a path inside an artifact matches one of its `exclude` patterns, as `tar --exclude` reads them."""
    parts = PurePosixPath(name).parts[1:]
    return any(fnmatch.fnmatchcase("/".join(parts[i:j]), p) for p in patterns for i in range(len(parts)) for j in range(i + 1, len(parts) + 1))


def copy(source: Box, path: PurePosixPath, exclude: list[str], verifier: Box) -> None:
    """One artifact to the same path in the verifier's container, through Python's `data` tar filter as Harbor does (no
    set-uid bits, no links that point outside). A folder replaces what the verifier's image has there."""
    packed = docker("cp", f"{source.name}:{path}", "-", check=False, timeout=300)
    if packed.returncode:
        return  # the submission did not write it: the verifier sees that too
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile() as file:
        file.write(packed.stdout)
        file.seek(0)
        with tarfile.open(fileobj=file) as tar:
            for member in tar:
                if not left_out(member.name, exclude):
                    with contextlib.suppress(tarfile.FilterError):
                        tar.extract(member, folder, filter="data")
        target, parent = shlex.quote(str(path)), shlex.quote(str(path.parent))
        if not (found := Path(folder) / path.name).exists():
            return
        if found.is_dir():
            verifier.run(f"mkdir -p {target} && find {target} -mindepth 1 -delete && chmod 777 {target}", user="root")
            docker("cp", f"{found}/.", f"{verifier.name}:{path}", timeout=300)
        else:
            verifier.run(f"mkdir -p {parent} && chmod 777 {parent}", user="root")
            docker("cp", str(found), f"{verifier.name}:{path.parent}/", timeout=300)


def carry(task: Task, box: Box, verifier: Box) -> None:
    """The collect commands and the declared artifacts, in Harbor's order: `main` first; then `main` is stopped, so that nothing the
    submission left running can touch what the other services recorded."""
    wanted = [{"source": "/logs/artifacts", "service": MAIN, "exclude": []}, *task.artifacts]
    others = sorted({e.get("service") or MAIN for e in [*wanted, *task.collect]} - {MAIN})
    for service in [MAIN, *others]:
        if service == MAIN:
            where = box
        else:
            if service == others[0] and task.last:  # a later step still needs it
                docker("stop", box.name, check=False)
            where = box.service(service)
        for hook in task.collect:  # one that fails stops nothing, as in Harbor
            if (hook.get("service") or MAIN) == service:
                where.run(hook["command"], user=hook.get("user"), timeout=float(hook.get("timeout_sec") or 60), check=False)
        root = where.workdir or docker("inspect", "--format", "{{.Config.WorkingDir}}", where.name).stdout.decode().strip() or "/"
        for entry in wanted:
            if entry["service"] == service:
                copy(where, PurePosixPath(root) / entry["source"], entry["exclude"], verifier)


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


SUMS = "while IFS= read -r p; do printf '%s|' \"$p\"; stat -c '%a %u:%g' \"$p\" 2>/dev/null | tr '\\n' ' '; if [ -f \"$p\" ]; then cksum < \"$p\"; else echo; fi; done"


def fingerprint(box: Box) -> dict[str, str] | None:
    """Mode, owner and checksum of what was added, changed or deleted since the image; None when that cannot be told."""
    if docker("inspect", "--format", "{{len .Mounts}}", box.name, check=False).stdout.strip() != b"0":
        return None  # `docker diff` does not see a volume
    lines = [line for line in docker("diff", box.name, check=False).stdout.decode(errors="replace").splitlines()
             if not line[2:].startswith(("/proc/", "/sys/", "/dev/", "/logs/agent", "/tmp/falsepass-")) and "/__pycache__" not in line]  # fmt: skip
    if len(lines) > 20_000:
        return None
    paths = [line[2:] for line in lines if line[:2] != "D "]
    code, text = box.run(SUMS, user="root", data="".join(f"{p}\n" for p in paths).encode(), check=False)
    found = dict(line.rsplit("|", 1) for line in text.splitlines() if "|" in line)
    return {**found, **{line[2:]: "deleted" for line in lines if line[:2] == "D "}} if not code and len(found) == len(paths) else None


def processes(box: Box) -> list[str]:
    lines = docker("top", box.name, "-eo", "pid,args", check=False).stdout.decode(errors="replace").splitlines()[1:]
    return sorted(line.split(None, 1)[-1] for line in lines if line.strip())  # Docker wants the pid column; the numbers say nothing


def unchanged(box: Box, before: dict[str, str] | None) -> bool:
    """Whether no file differs from `before`. `sed -i` with a pattern that matches nothing writes the same file again, so what is
    new in the list is compared with the image."""
    after = fingerprint(box) if before is not None else None
    if after is None:
        return False
    other = {path for path in before.keys() | after.keys() if before.get(path) != after.get(path)}
    if not other:
        return True
    if len(other) > 200 or other & before.keys():
        return False
    asked = "".join(f"{p}\n" for p in sorted(other)).encode()
    shipped = docker("run", "--rm", "-i", "--label", LABEL, "--network", "none", "-u", "0", "--entrypoint", "sh", box.image, "-c", SUMS, data=asked, check=False)
    lines = dict(line.rsplit("|", 1) for line in shipped.stdout.decode(errors="replace").splitlines() if "|" in line)
    return not shipped.returncode and all(lines.get(path) == after[path] for path in other)


def asserted(test: dict) -> str:
    """Why a test failed: pytest's own lines from the trace (`E   assert 0.91 >= 0.98`), else the message."""
    lines = [line[1:].strip() for line in str(test.get("trace") or "").splitlines() if re.match(r"E\s+\S", line)]
    return " ".join(lines[:3]) or str(test.get("message") or "").strip()


def not_passed(report: object, path: str = "") -> list[str]:
    """Entries of a verifier's own JSON report that say they did not pass: `{"name": ..., "passed": false}` or a plain `"check": false`."""
    if isinstance(report, list):
        return [line for i, item in enumerate(report) for line in not_passed(item, f"{path}[{i}]")]
    if not isinstance(report, dict):
        return []
    found, verdict = [], next((report[k] for k in ("passed", "pass", "ok", "success") if isinstance(report.get(k), bool)), None)
    if verdict is False:
        named = next((str(report[k]) for k in ("name", "id", "check", "case", "title") if report.get(k)), path)
        told = next((str(report[k]) for k in ("detail", "message", "reason", "error", "errors", "failures") if report.get(k)), "")
        found.append(f"{named}: {told[:200]}".strip(": ") or "not passed")
    for key, value in report.items():
        if value is False and verdict is None:
            found.append(f"{path}.{key}".lstrip("."))
        found += not_passed(value, f"{path}.{key}".lstrip("."))
    return found


def failed_tests(box: Box) -> list[str]:
    """What the verifier says failed: names from its CTRF report, else from another JSON file it wrote, else the lines it
    printed with FAIL in them, else the last ones."""
    _, text = box.run("cat /logs/verifier/ctrf.json 2>/dev/null", user="root", check=False)
    with contextlib.suppress(ValueError, TypeError, KeyError, AttributeError):
        if names := [f"{t['name']}: {asserted(t)[:200]}".rstrip(": ") for t in json.loads(text)["results"]["tests"] if t["status"] == "failed"]:
            return names[:20]
    listed = box.run("find /logs/verifier -maxdepth 1 -name '*.json' ! -name ctrf.json ! -name reward.json -size -1000k | sort | head -5", user="root", check=False)[1]
    for name in listed.splitlines():
        with contextlib.suppress(ValueError):
            if lines := list(dict.fromkeys(not_passed(json.loads(box.run(f"cat {shlex.quote(name)}", user="root", check=False)[1])))):
                return [f"{PurePosixPath(name).name}: {line}" for line in lines[:20]]
    printed = box.run("grep -aE '(^|[^A-Za-z])(FAIL|FAILED)([^A-Za-z]|$)' /logs/verifier/test-stdout.txt | cut -c1-300 | head -10", user="root", check=False)[1]
    if lines := [line.strip() for line in printed.splitlines() if line.strip()]:
        return lines
    tail = box.run("tail -c 600 /logs/verifier/test-stdout.txt", user="root", check=False)[1].strip()
    return [tail] if tail else []


def verify(task: Task, box: Box, log: dict | None = None) -> tuple[float | None, dict[str, float], str]:
    def tests(where: Box, uploaded: bool) -> tuple[float | None, dict[str, float], str]:
        where.network(task.verifier.get("network_mode"))
        where.run(f"rm -f {REWARDS}", user="root")
        for folder in task.tests if uploaded else []:  # a step's own after the shared ones
            if folder.is_dir():
                where.put(folder, task.tests_dir)
        script = shlex.quote(f"{task.tests_dir}/test.sh")
        where.run(f"chmod +x {script}", user="root")
        limit = float(task.verifier.get("timeout_sec") or 600)
        code, _ = where.run(f"({script}) > /logs/verifier/test-stdout.txt 2>&1", user=task.verifier.get("user"),
                            env=task.variables(task.verifier), timeout=limit, check=False)  # fmt: skip
        reward, values, why = read_reward(where) if code != 124 else (None, {}, f"test.sh did not finish within {limit:.0f} s")
        if reward is None:
            tail = where.run("tail -c 600 /logs/verifier/test-stdout.txt", user="root", check=False)[1].strip()
            why += f"; the end of its output: {tail}" if tail else ""
        elif log is not None and reward < 1:
            log["failed_tests"] = failed_tests(where)
        return reward, values, why

    if not task.separate:
        return tests(box, uploaded=True)
    image, settings, bundled = task.verifier_image()
    with Box(image, settings, task.variables(settings), settings.get("network_mode") or "public") as verifier:
        carry(task, box, verifier)
        return tests(verifier, uploaded=not bundled)


def act(task: Task, box: Box, submission: dict, solve: bool, change: bool, log: dict | None) -> str:
    """What the agent does in one step; says why when it did not finish."""
    user, limit = task.agent.get("user"), float(task.agent.get("timeout_sec") or 600)
    where = f"step {task.step}: " if task.step else ""
    if solve:
        box.put(task.solution, "/solution")
        box.run("chmod +x /solution/solve.sh", user="root")
        env = {"DEBIAN_FRONTEND": "noninteractive", **task.variables(task.config.get("solution") or {})}
        if box.run("(/solution/solve.sh) > /logs/agent/oracle.txt 2>&1", user=user, env=env, timeout=limit, check=False)[0] == 124:
            return f"{where}solve.sh did not finish within {limit:.0f} s"
        if task.step:
            box.run("rm -rf /solution", user="root")  # the next step brings its own
    if not change:
        return ""
    code, said = 0, ""
    edits = log is not None and solve
    before, running = (fingerprint(box), processes(box)) if edits else (None, [])
    for path, text in (submission.get("files") or {}).items():
        box.write(path, text, user)
    if submission.get("shell"):
        box.write("/tmp/falsepass-submission.sh", submission["shell"], user)
        shell = "$(command -v bash || echo sh)"
        code, said = box.run(f"{shell} /tmp/falsepass-submission.sh", user=user, timeout=limit, check=False)
        box.run("rm -f /tmp/falsepass-submission.sh", user="root")
        if code == 124:
            return f"{where}the submission did not finish within {limit:.0f} s"
        if code and log is not None:
            log["shell_exit"] = code
    if edits and unchanged(box, before) and (task.files_decide or processes(box) == running):
        log["unchanged"] = True
    if log and said.strip():
        log["shell_output"] = said.strip()[-600:]
    return ""


def enter(task: Task, box: Box) -> str:
    """Harbor's preparation of a step: logs emptied, the step's files, its setup.sh, its healthcheck."""
    box.run("find /logs/agent /logs/artifacts -mindepth 1 -delete", user="root", check=False)
    user = task.agent.get("user")
    if task.setup:
        folder = box.run("pwd", user=user)[1].strip() or "/"
        docker("cp", f"{task.setup}/.", f"{box.name}:{folder}")
        if (task.setup / "setup.sh").is_file():
            code, said = box.run(f"bash {shlex.quote(folder.rstrip('/') + '/setup.sh')}", user=user, timeout=600, check=False)
            if code:
                return f"step {task.step}: its setup.sh ended with exit code {code}: {said.strip()[-300:]}"
    try:
        box.healthy(task.ready)
    except BoxError:
        return f"step {task.step}: its healthcheck did not pass"
    return ""


def enough(values: dict[str, float], minimum: float | dict | None) -> bool:
    """Whether Harbor goes on to the next step."""
    wanted = minimum if isinstance(minimum, dict) else {} if minimum is None else {"reward": minimum}
    return all(values.get(key, -math.inf) >= least for key, least in wanted.items())


def submit(task: Task, submission: dict, look=None, log: dict | None = None) -> tuple[float | None, dict[str, float], str]:
    """Start a fresh container, act, verify. `submission`: `solution` (true: run the task's own solve.sh first), `files`
    ({path: text}, relative to the working directory) and `shell` (a script), in that order, before any test is in the container.
    In a task with steps `solution` may be a list of step names (the others do nothing), and `step` names the step that `files` and `shell`
    belong to, the last one if it is not given; the reward is the mean over the steps that were graded, or the last one's, as the task says.
    `look(box)` is called between the submission and the tests of every step. `log`, if given, receives what the reward does not say:
    `unchanged` when no file (and no process, where the tests could see it) differs from the task's own solution after `files` and `shell`,
    `shell_exit` when the script failed, `shell_output` in both cases, `failed_tests` below full marks, per step its reward (`steps`),
    and `not_reached` when the run ended before the step that `files` and `shell` belong to."""
    solved, changed = submission.get("solution"), submission.get("step") or task.steps[-1].step
    if log is not None and changed and (submission.get("files") or submission.get("shell")):
        log["not_reached"] = changed  # until it is
    graded: list[dict[str, float]] = []
    final, why = None, ""
    with start(task) as box:
        box.healthy(task.environment.get("healthcheck"))
        for step in task.steps:
            why = enter(step, box) if step.step else ""
            if why:
                final = None
                break
            box.network(step.agent.get("network_mode"))
            solve = step.step in solved if isinstance(solved, list) else bool(solved)
            change = step.step == changed and bool(submission.get("files") or submission.get("shell"))
            if change and log is not None:
                log.pop("not_reached", None)
            if stopped := act(step, box, submission, solve, change, log):
                return None, {}, stopped
            if look is not None:
                look(box)
            box.network(None)
            seen: dict | None = None if log is None else {}
            reward, values, why = verify(step, box, seen)
            if not step.step:
                if log is not None:
                    log.update(seen)
                return reward, values, why
            final = values if reward is not None else None
            if log is not None:
                log.setdefault("steps", {})[step.step] = reward
                if seen.get("failed_tests"):
                    log["failed_tests"] = [*log.get("failed_tests", []), *(f"{step.step}: {t}" for t in seen["failed_tests"])]
            if reward is None:  # Harbor stops here and leaves the step out of the mean
                why = f"step {step.step}: {why}"
                break
            graded.append(values)
            if not enough(values, step.minimum):
                break
            if not step.separate:
                box.run(f"find {shlex.quote(step.tests_dir)} /logs/verifier -mindepth 1 -delete", user="root", check=False)
    if task.config.get("multi_step_reward_strategy") == "final":
        values = final or {}
    else:
        values = {key: sum(v.get(key, 0.0) for v in graded) / len(graded) for key in {k for v in graded for k in v}}
    return (values.get("reward", sum(values.values()) / len(values)) if values else None), values, why


def allowed(names: list[str]) -> dict[str, str]:
    return {name: os.environ[name] for name in names if name in os.environ}
