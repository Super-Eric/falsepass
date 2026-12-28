"""Running a batch of scoring work on the run's event loop so that a stop is a stop."""

from __future__ import annotations

import asyncio
from typing import Any


def to_end(loop: asyncio.AbstractEventLoop, work: Any) -> Any:
    """What `work` returns. When the run is stopped, what is still queued is cancelled: the loop runs once more to close
    the environment, and would score the rest then."""
    try:
        return loop.run_until_complete(work)
    except BaseException as stop:
        if isinstance(stop, KeyboardInterrupt):  # no "exception was never retrieved" with a traceback for each task it ended
            loop.set_exception_handler(lambda loop, context: None)
        for task in asyncio.all_tasks(loop):
            task.cancel()
        raise
