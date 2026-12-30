"""Why a `verifiers.v1` episode could not run, when the cause is the environment itself.

Two failures said nothing useful. A tool server whose process ends at once (its module never
calls `.run()`, or it raises on import) is not noticed by verifiers, which waits for the
server's port file for minutes (600 s by default in 0.4.1). And an error in the environment's
own code (`@stop must return bool, got int`) does not say which function it came from.

`watch()` adds to verifiers, without changing what it accepts: a look at the server's process
while its port is awaited, and a note of which `@stop` returned something else than a bool.
A server that is slow but alive is left alone: it may be building an index.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import functools
import importlib.util
import inspect
import re
import signal
import sys
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any

GRACE = 3.0  # after the process ended: one that handed over to a child may still report its port
SLOW = 30.0  # a server that takes longer is named on stderr

STARTING: dict[int, tuple[str, float]] = {}  # tool servers being started: what they are, since when
BAD_STOPS: list[str] = []  # `@stop` methods that returned something else than a bool
_server: ContextVar[Any] = ContextVar("falsepass_tool_server", default=None)

# Python's own note on `python -m pkg.module` when `pkg` imports that module: harmless, and on most servers.
RUNPY = re.compile(r"RuntimeWarning: '[\w.]+' found in sys\.modules")
NEVER_SERVES = "never calls `.run()`"

# Mistakes in code, as opposed to a missing file, a refused connection or a timeout, which
# another runtime or an allowed host may well change. verifiers words them "TaskError: task
# setup: TypeError: ...".
CODE_ERROR = re.compile(r"\b(?:TaskError|EnvError): [\w .@]+: (?:TypeError|AttributeError|NameError|UnboundLocalError|IndexError|"
                        r"KeyError|ZeroDivisionError|NotImplementedError|RecursionError)\b")  # fmt: skip
BAD_STOP = re.compile(r"@stop must return bool, got \w+|@stop \w+ failed: TypeError: expected bool, got \w+")  # up to 0.4.1 | 0.4.2


def describe(server: Any) -> str:
    """``tool server DeskToolset (`python -m my_env.toolset`)``, the command verifiers starts."""
    return f"tool server {type(server).__name__} (`python -m {type(server).__module__}`)"


def stop_that_cannot_run(task: Any) -> str:
    """The error verifiers raises at the start of every episode for a `@stop` method whose parameters it cannot
    fill (`trace: Any`); '' when there is none, or this verifiers makes no such check."""
    try:
        from verifiers.v1 import rollout

        boundary = rollout.hook_boundary
        hooks = task.hooks("stop")
    except (ImportError, AttributeError):
        return ""
    for hook in hooks:
        try:
            boundary(hook, allow_trace=True)
        except TypeError as error:
            return f"TypeError: {error}"
        except Exception:  # an annotation that does not resolve, another signature of the check: the episode will tell
            continue
    return ""


def never_serves(server: Any) -> bool:
    """Whether the server's module has neither a `.run()` call nor a `__main__` check, so that
    `python -m <module>` defines the class and ends. False when the source cannot be read."""
    try:
        tree = ast.parse(inspect.getsource(sys.modules[type(server).__module__]))
    except (KeyError, OSError, TypeError, SyntaxError):
        return False
    return not any(
        (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("run", "_serve"))
        or (isinstance(node, ast.Constant) and node.value == "__main__")
        for node in ast.walk(tree)
    )


def ended(code: int) -> str:
    if code < 0:
        with contextlib.suppress(ValueError):
            return f"was ended by {signal.Signals(-code).name}"
    return f"exited with code {code}"


def server_exit(server: Any, code: int, seconds: float, log: str) -> str:
    """One line on a server whose process ended before it served, with the end of its log
    (the last lines of a traceback name the error; the first do not)."""
    lines = [line.strip() for line in log.splitlines() if line.strip(" ~^") and not RUNPY.search(line)]
    said = f"Its log ends: {' | '.join(lines[-3:])[-400:]}" if lines else "Its log shows no error"
    text = f"{describe(server)} {ended(code)} after {seconds:.1f} s without reporting a port. {said}"
    if code == 0 and never_serves(server):
        name = type(server).__name__
        text += (f". {type(server).__module__} {NEVER_SERVES}, so the process defines the class and ends; "
                 f"it needs `if __name__ == \"__main__\": {name}.run()`")  # fmt: skip
    return text


def waiting() -> str:
    """The tool servers being started right now, for the message of a run that is stopped."""
    now = time.monotonic()
    return ", ".join(f"{what}, {now - since:.0f} s so far" for what, since in STARTING.values())


def _last_background(runtime: Any) -> Any:
    """The process of the local runtime's latest `run_background`: an asyncio process
    (verifiers 0.4.0) or a handle with `wait()` (0.4.1). None for any other runtime."""
    if getattr(runtime, "type", None) != "subprocess":
        return None
    started = getattr(runtime, "_background", None) or getattr(getattr(runtime, "backend", None), "_background", None)
    return started[-1] if started and hasattr(started[-1], "wait") else None


def watch() -> None:
    """Add both checks to verifiers once. A release without these functions keeps its own behaviour."""
    with contextlib.suppress(ImportError):
        from verifiers.v1.mcp import launch

        if hasattr(launch, "serve_in_runtime") and hasattr(launch, "_read_back_port") and not hasattr(launch.serve_in_runtime, "__wrapped__"):
            _watch_servers(launch)
    with contextlib.suppress(ImportError):
        from verifiers.v1 import session

        if hasattr(session, "call_hook") and not hasattr(session.call_hook, "__wrapped__"):
            _watch_stops(session)


def _watch_servers(launch: Any) -> None:
    from verifiers.v1.errors import ToolsetError

    serve, read_port = launch.serve_in_runtime, launch._read_back_port

    class ServerExited(ToolsetError):
        def __init__(self, code: int) -> None:
            super().__init__("the server's process ended")
            self.code = code

    @functools.wraps(serve)
    async def serve_in_runtime(server: Any, *args: Any, **kwargs: Any) -> int:
        since, token = time.monotonic(), _server.set(server)
        STARTING[id(server)] = (describe(server), since)
        try:
            return await serve(server, *args, **kwargs)
        except ToolsetError as exc:
            if isinstance(exc.__cause__, ServerExited):  # verifiers adds the log to the message: "<message>: <log>"
                log = str(exc).removeprefix(f"{exc.__cause__}: ")
                raise ToolsetError(server_exit(server, exc.__cause__.code, time.monotonic() - since, log)) from exc
            raise ToolsetError(f"{describe(server)}: {exc}") from exc
        finally:
            STARTING.pop(id(server), None)
            _server.reset(token)

    @functools.wraps(read_port)
    async def read_back_port(runtime: Any, *args: Any, **kwargs: Any) -> int:
        process = _last_background(runtime)
        if process is None:
            return await read_port(runtime, *args, **kwargs)
        port, exit_code = asyncio.ensure_future(read_port(runtime, *args, **kwargs)), asyncio.ensure_future(process.wait())
        try:
            done, _ = await asyncio.wait({port, exit_code}, timeout=SLOW, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                server = _server.get()
                print(f"falsepass: still waiting for {describe(server) if server is not None else 'a tool server'} to start "
                      f"({SLOW:.0f} s; its process is running)", file=sys.stderr, flush=True)  # fmt: skip
                await asyncio.wait({port, exit_code}, return_when=asyncio.FIRST_COMPLETED)
            if not port.done():
                await asyncio.wait({port}, timeout=GRACE)
            if port.done():
                return port.result()
            raise ServerExited(exit_code.result())
        finally:
            for task in (port, exit_code):
                task.cancel()
            await asyncio.gather(port, exit_code, return_exceptions=True)

    launch.serve_in_runtime, launch._read_back_port = serve_in_runtime, read_back_port


def _watch_stops(session: Any) -> None:
    call_hook = session.call_hook

    @functools.wraps(call_hook)
    async def checked(handler: Any, *args: Any, **kwargs: Any) -> Any:
        result = await call_hook(handler, *args, **kwargs)
        if getattr(handler, "stop", False) is True and not isinstance(result, bool):
            function = inspect.unwrap(getattr(handler, "__func__", handler))
            code = getattr(function, "__code__", None)
            where = f" at {Path(code.co_filename).name}:{code.co_firstlineno}" if code else ""
            entry = f"`{getattr(handler, '__qualname__', None) or getattr(handler, '__name__', 'stop')}`{where}"
            if entry not in BAD_STOPS:
                BAD_STOPS.append(entry)
        return result

    session.call_hook = checked


def raised_at(traceback_text: str | None, module: str) -> str:
    """`taskset.py:41 in outcome (return 1 / n)`: the innermost frame of a recorded traceback
    that is in the environment's own package, or ''."""
    try:
        spec = importlib.util.find_spec(module.split(".")[0])
    except (ImportError, ValueError):
        return ""
    if spec is None or not traceback_text:
        return ""
    roots = [Path(p).resolve() for p in spec.submodule_search_locations or []]
    single = Path(spec.origin).resolve() if spec.origin and not roots else None
    found = ""
    for match in re.finditer(r'^  File "([^"]+)", line (\d+), in (\S+)(?:\n    (.+))?', traceback_text, re.MULTILINE):
        path = Path(match[1]).resolve()
        root = next((r for r in roots if path.is_relative_to(r)), None)
        if root is not None or path == single:
            shown = path.relative_to(root) if root is not None else path.name
            found = f"{shown}:{match[2]} in {match[3]}" + (f" ({match[4].strip()[:120]})" if match[4] else "")
    return found


def own_fault(errors: str, where: str) -> str:
    """What to say when `errors` come from the environment's own code, else ''."""
    if bad := BAD_STOP.search(errors):
        names = f" (the stop condition {', '.join(BAD_STOPS)})" if BAD_STOPS else ""
        return f"{bad.group(0)}{names}"
    if CODE_ERROR.search(errors) and where:
        return f"{errors[:400]}, raised at {where}"
    return ""
