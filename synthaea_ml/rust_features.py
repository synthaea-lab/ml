"""Feature vectors computed by the agent, through `agent ml-features`.

The agent scores with its own Rust extractors, so the training asks the same code for its
vectors instead of keeping a Python copy held equal by golden files. Each call starts one
child process and streams JSON Lines through it; the child needs no agent install or
configuration file.

The binary is `$SYNTHAEA_AGENT`, else `agent` on the `PATH`. Build it in the agent repo with
`cargo build --release -p agent`.

Only the `cmdline` and `correlation` extractors are exported so far; the others are still
`synthaea_ml.features.*`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from synthaea_ml.data.records import CorrelationVector

__all__ = [
    "AGENT_ENV",
    "AgentNotFoundError",
    "RustFeaturesError",
    "agent_binary",
    "cmdline_features",
    "correlation_vectors",
]

AGENT_ENV = "SYNTHAEA_AGENT"


class RustFeaturesError(RuntimeError):
    """`agent ml-features` exited with an error."""


class AgentNotFoundError(RustFeaturesError):
    """There is no agent binary to ask."""


def agent_binary() -> Path:
    """The agent executable: `$SYNTHAEA_AGENT`, else `agent` on the `PATH`."""
    override = os.environ.get(AGENT_ENV)
    if override:
        path = Path(override)
        if not path.is_file():
            raise AgentNotFoundError(f"{AGENT_ENV}={override} is not a file")
        return path
    found = shutil.which("agent")
    if found is None:
        raise AgentNotFoundError(
            f"no agent binary: set {AGENT_ENV} or put `agent` on the PATH "
            "(cargo build --release -p agent, in the agent repo)"
        )
    return Path(found)


def _run(args: Sequence[str], stdin: str = "") -> str:
    proc = subprocess.run(  # noqa: S603 - the binary is the one the operator named
        [str(agent_binary()), "ml-features", *args],
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        raise RustFeaturesError(
            f"agent ml-features {' '.join(args)} exited {proc.returncode}: {proc.stderr.strip()}"
        )
    return proc.stdout


def cmdline_features(cmdlines: Sequence[str]) -> list[list[float]]:
    """The 9 command-line features of each string (argv separated by NUL), in order."""
    if not cmdlines:
        return []
    stdin = "".join(json.dumps(c) + "\n" for c in cmdlines)
    rows = [json.loads(line) for line in _run(["cmdline"], stdin).splitlines()]
    if len(rows) != len(cmdlines):
        raise RustFeaturesError(f"asked for {len(cmdlines)} vectors, got {len(rows)}")
    return rows


def correlation_vectors(
    events: Path, window_s: float = 60.0, min_events: int = 1
) -> list[CorrelationVector]:
    """One correlation vector per process of an `events.jsonl` capture, in pid order, each over
    the process's window at its last event."""
    out = _run(
        ["correlation", "--events", str(events), "--window", repr(window_s)]
        + ["--min-events", str(min_events)]
    )
    return [json.loads(line) for line in out.splitlines()]
