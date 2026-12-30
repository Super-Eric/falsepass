"""Ends what an audit started when the audit itself was killed.

verifiers starts tool servers in sessions of their own, so they outlive a run that gets SIGKILL (a
crashed terminal, an agent's hard time-out): nothing in the killed process can stop them. This file is
run as a small process next to the audit. Twice a second it notes the process groups started by the
audit; when the audit is gone it ends those that are still there. Standard library only: it is started
by its path, in the environment's virtualenv.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

EVERY = 0.5  # seconds between two looks
PATIENCE = 2.0  # between SIGTERM and SIGKILL


def table() -> dict[int, tuple[int, int, str]]:
    """pid -> (parent, process group, start time); {} where `ps` cannot say."""
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,pgid=,lstart="], capture_output=True, text=True, check=False, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    rows = (line.split(None, 3) for line in out.splitlines())
    return {int(r[0]): (int(r[1]), int(r[2]), r[3].strip()) for r in rows if len(r) == 4}


def groups(root: int, now: dict[int, tuple[int, int, str]]) -> dict[int, str]:
    """Leaders of process groups among the descendants of `root`, with their start times (a pid can be used again)."""
    found, reached = [root], {root}
    for one in found:  # grows while it is read
        new = [pid for pid, (parent, _, _) in now.items() if parent == one and pid not in reached]
        found += new
        reached.update(new)
    return {pid: now[pid][2] for pid in found[1:] if now[pid][1] == pid and pid != os.getpid()}


def end(noted: dict[int, str]) -> None:
    for sig, patience in ((signal.SIGTERM, PATIENCE), (signal.SIGKILL, 0.0)):
        now = table()
        left = [pid for pid, since in noted.items() if pid in now and now[pid][1] == pid and now[pid][2] == since]
        for pid in left:
            with contextlib.suppress(OSError):
                os.killpg(pid, sig)
        if not left:
            return
        time.sleep(patience)


def start() -> subprocess.Popen | None:
    """A guard for this process, or None where there are no process groups."""
    if os.name != "posix":
        return None
    try:
        return subprocess.Popen([sys.executable, "-P", str(Path(__file__).resolve()), str(os.getpid())], stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)  # fmt: skip
    except OSError:
        return None


def main(parent: int) -> None:
    noted: dict[int, str] = {}
    while os.getppid() == parent:
        noted.update(groups(parent, table()))
        time.sleep(EVERY)
    end(noted)


if __name__ == "__main__":
    main(int(sys.argv[1]))
