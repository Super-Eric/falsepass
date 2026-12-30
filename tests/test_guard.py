"""The guard ends the process groups an audit started when the audit was killed, and only those."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from falsepass import guard

pytestmark = pytest.mark.skipif(os.name != "posix", reason="process groups")

AUDIT = """
import subprocess, sys, time
sys.path.insert(0, {root!r})
from falsepass import guard
g = guard.start()
server = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
print(server.pid, g.pid, flush=True)
time.sleep(120)
"""


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def gone(pid: int, seconds: float = 15.0) -> bool:
    until = time.monotonic() + seconds
    while alive(pid) and time.monotonic() < until:
        time.sleep(0.1)
    return not alive(pid)


def test_a_server_of_a_killed_audit_is_ended():
    audit = subprocess.Popen([sys.executable, "-c", AUDIT.format(root=str(Path(guard.__file__).parents[1]))], stdout=subprocess.PIPE, text=True)
    server, watcher = map(int, audit.stdout.readline().split())
    time.sleep(3 * guard.EVERY + 0.5)  # the guard has seen the server
    assert alive(server) and alive(watcher)
    audit.kill()  # SIGKILL: nothing in the audit can run any more
    audit.wait()
    assert gone(server) and gone(watcher)


def test_only_process_groups_of_the_audit_are_noted_and_a_reused_pid_is_left_alone():
    now = {10: (1, 10, "a"), 11: (10, 10, "a"), 12: (11, 12, "b"), 13: (12, 12, "b"), 20: (1, 20, "c")}
    assert guard.groups(10, now) == {12: "b"}  # 11 shares the audit's group, 13 its server's, 20 is somebody else's
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        guard.end({other.pid: "another start time"})
        assert other.poll() is None
    finally:
        os.killpg(other.pid, signal.SIGKILL)
        other.wait()
