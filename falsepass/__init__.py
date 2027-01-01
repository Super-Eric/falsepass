"""falsepass — probe RL environment verifiers for false passes and false fails.

The verifier is the system under test. falsepass feeds it completions whose
correctness is known in advance (the reference answer, an empty string, a
well-formatted wrong answer, ...) and reports every case where the reward
disagrees with what a correct grader would return. No model rollouts.
"""

from pathlib import Path

from falsepass.adapter import Adapter
from falsepass.model import Completion, Example, Expect, ProbeResult, Score
from falsepass import hygiene, probes, report  # noqa: E402,F401

__all__ = ["Adapter", "Completion", "Example", "Expect", "ProbeResult", "Score"]
__version__ = "0.28.1"

if _started := __import__("os").environ.get("FALSEPASS_STARTED_FILE"):  # the CLI's run in an audit's virtualenv got as far as this import
    try:
        open(_started, "w").close()
    except OSError:
        pass


def build_version(root: Path | None = None) -> str:
    """`0.8.0`, or `0.8.0+<commit>` when falsepass runs from a git checkout rather than a
    release (`+<commit>.dirty` with uncommitted changes), so a log says which build ran.

    The commit is the tool's own only in the tool's own repository, which is told by its MCP Registry entry,
    `server.json`, next to the package. A falsepass/ folder copied into another repository gives `+copy`: that
    repository's commit says nothing about the tool, and the copy need not be the release."""
    import subprocess

    root = root or Path(__file__).resolve().parent.parent
    if not (root / ".git").exists():
        return __version__
    try:
        own = '/falsepass"' in (root / "server.json").read_text(encoding="utf-8")
    except OSError:
        own = False
    if not own:
        return f"{__version__}+copy"
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return __version__
    if head.returncode != 0 or not head.stdout.strip():
        return __version__
    return f"{__version__}+{head.stdout.strip()}{'.dirty' if dirty.stdout.strip() else ''}"
