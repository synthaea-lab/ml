"""Feature vectors computed by the agent, through `agent ml-features`.

The agent scores with its own Rust extractors, so the training asks the same code for its
vectors instead of keeping a Python copy held equal by golden files. There is one definition of
every feature and the events are parsed once, by the agent's `schema::Event`.

Two ways to call it, by how much is asked at once:

- **Batches** (`cmdline_features`, `lineage_features`, `rarity_features`) and **captures**
  (`incarnation_records`, `correlation_vectors`, `behavior_vectors`) start one child process,
  stream the whole input through it and return. Use them to build a dataset.
- **One at a time** (`cmdline_vector`, `lineage_vector`, `t1_vector`) go through a child process
  kept open for the run, with the answers cached. Use them where a score is asked per mutated
  string, as the robustness evaluation does thousands of times.

The binary is `$SYNTHAEA_AGENT`, else `agent` on the `PATH`; build it in the agent repository with
`cargo build --release -p agent`. It needs neither an install nor a configuration file.
"""

from __future__ import annotations

import atexit
import functools
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO, TypedDict, cast

from synthaea_ml.data.canonical import ml_cmdline_from_record
from synthaea_ml.data.records import CorrelationVector
from synthaea_ml.feature_names import CORRELATION_FEATURE_NAMES

__all__ = [
    "AGENT_ENV",
    "AgentNotFoundError",
    "RustFeaturesError",
    "agent_binary",
    "behavior_vectors",
    "cmdline_features",
    "cmdline_vector",
    "correlation_vectors",
    "feature_info",
    "incarnation_records",
    "lineage_features",
    "lineage_vector",
    "rarity_features",
    "t1_vector",
    "t1_vectors",
]

AGENT_ENV = "SYNTHAEA_AGENT"

logger = logging.getLogger(__name__)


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


def _command(args: Sequence[str]) -> list[str]:
    return [str(agent_binary()), "ml-features", *args]


def _run(args: Sequence[str], stdin: str = "") -> str:
    proc = subprocess.run(  # noqa: S603 - the binary is the one the operator named
        _command(args),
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
    # What the agent read, wrote and skipped ("... 3 lines skipped ..."): the capture ops say it
    # on stderr, the only place a line it could not parse is still mentioned.
    for line in proc.stderr.splitlines():
        logger.info("%s", line)
    return proc.stdout


def _lines(text: str) -> list[Any]:
    return [json.loads(line) for line in text.splitlines()]


def _dump(values: Sequence[object]) -> str:
    return "".join(json.dumps(v) + "\n" for v in values)


def _batch(args: Sequence[str], values: Sequence[object]) -> list[list[float]]:
    if not values:
        return []
    rows = _lines(_run(args, _dump(values)))
    if len(rows) != len(values):
        raise RustFeaturesError(f"asked for {len(values)} vectors, got {len(rows)}")
    return cast("list[list[float]]", rows)


class _Worker:
    """One `agent ml-features <kind>` child kept open: a line in, a line out."""

    def __init__(self, args: Sequence[str]) -> None:
        self._args = list(args)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    def _start(self) -> subprocess.Popen[str]:
        proc = subprocess.Popen(  # noqa: S603 - the binary is the one the operator named
            _command(self._args),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        atexit.register(self.close)
        return proc

    def ask(self, value: object) -> list[float]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = self._start()
            proc = self._proc
            stdin, stdout = cast("TextIO", proc.stdin), cast("TextIO", proc.stdout)
            stdin.write(json.dumps(value) + "\n")
            stdin.flush()
            answer = stdout.readline()
            if not answer:
                stderr = cast("TextIO", proc.stderr).read().strip()
                self._proc = None
                raise RustFeaturesError(f"agent ml-features {' '.join(self._args)}: {stderr}")
            return cast("list[float]", json.loads(answer))

    def close(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            cast("TextIO", proc.stdin).close()
            proc.wait(timeout=10)


_CMDLINE_WORKER = _Worker(["cmdline"])
_LINEAGE_WORKER = _Worker(["lineage"])


def cmdline_features(cmdlines: Sequence[str]) -> list[list[float]]:
    """The 9 command-line features of each string (argv separated by NUL), in order."""
    return _batch(["cmdline"], list(cmdlines))


@functools.lru_cache(maxsize=1 << 16)
def _cached_cmdline(cmdline: str) -> tuple[float, ...]:
    return tuple(_CMDLINE_WORKER.ask(cmdline))


def cmdline_vector(cmdline: str) -> list[float]:
    """The 9 command-line features of one string, through a child kept open (and cached)."""
    return list(_cached_cmdline(cmdline))


def _parent_fields(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "parent_comm": record.get("parent_comm"),
        "parent_image_path": record.get("parent_image_path"),
    }


def lineage_features(records: Sequence[Mapping[str, Any]]) -> list[list[float]]:
    """The 6 lineage features of each record (`parent_comm`, `parent_image_path`)."""
    return _batch(["lineage"], [_parent_fields(r) for r in records])


def lineage_vector(record: Mapping[str, Any]) -> list[float]:
    """The 6 lineage features of one record, through a child kept open."""
    return _LINEAGE_WORKER.ask(_parent_fields(record))


def rarity_features(
    requests: Sequence[Mapping[str, Any]], snapshots: Sequence[Mapping[str, Any]]
) -> list[list[float]]:
    """The 2 rarity features of each request `{sha256, snapshot, min_hosts}`.

    `snapshot` is the `id` of one of `snapshots` (`{id, hosts_covered, common}`), or `None` when
    no snapshot was published yet.
    """
    if not requests:
        return []
    with tempfile.TemporaryDirectory() as directory:
        snapshot_file = Path(directory) / "snapshots.jsonl"
        snapshot_file.write_text(_dump(list(snapshots)), encoding="utf-8")
        rows = _lines(_run(["rarity", "--snapshots", str(snapshot_file)], _dump(list(requests))))
    if len(rows) != len(requests):
        raise RustFeaturesError(f"asked for {len(requests)} vectors, got {len(rows)}")
    return cast("list[list[float]]", rows)


def _context(record: Mapping[str, Any]) -> list[float]:
    """A record's `correlation_features`, or an empty window's zeros when it carries none (the
    context stays fixed so a score delta can only come from the fields a mutator rewrote)."""
    context = record.get("correlation_features")
    if context is None:
        return [0.0] * len(CORRELATION_FEATURE_NAMES)
    if len(context) != len(CORRELATION_FEATURE_NAMES):
        raise ValueError(
            f"correlation_features must have {len(CORRELATION_FEATURE_NAMES)} values, "
            f"got {len(context)}"
        )
    return [float(v) for v in context]


def t1_vector(record: Mapping[str, Any]) -> list[float]:
    """The 17 T1 features of one exec record: its command line's 9, then its window context's 8."""
    return [*cmdline_vector(ml_cmdline_from_record(dict(record))), *_context(record)]


def t1_vectors(records: Sequence[Mapping[str, Any]]) -> list[list[float]]:
    """`t1_vector` of each record, the command lines asked in one batch."""
    cmd = cmdline_features([ml_cmdline_from_record(dict(r)) for r in records])
    return [[*c, *_context(r)] for c, r in zip(cmd, records, strict=True)]


class SnapshotVector(TypedDict):
    """One row of `correlation_snapshots`: one process incarnation's vector at one instant."""

    pid: int
    generation: int | None
    ts_ns: int
    features: list[float]
    feature_names: list[str]


def correlation_vectors(
    events: Path, window_s: float = 60.0, min_events: int = 1
) -> list[CorrelationVector]:
    """One correlation vector per process of an `events.jsonl` capture, in pid order, each over
    the process's window at its last event."""
    out = _run(
        ["correlation", "--events", str(events), "--window", repr(window_s)]
        + ["--min-events", str(min_events)]
    )
    return cast("list[CorrelationVector]", _lines(out))


def correlation_snapshots(
    events: Path,
    window_s: float = 60.0,
    min_events: int = 1,
    connect_instants: int = 40,
    regular_instants: int = 25,
) -> list[SnapshotVector]:
    """The correlation vector of every process incarnation `(pid, generation)` at several
    instants of its life, grouped by incarnation and ascending in time.

    The instants are the first `connect_instants` connections, `regular_instants` evenly spaced
    events and the last event, so a process is seen the way the agent scores it while it runs, not
    only once at its end (a score that tips mid-process is invisible to `correlation_vectors`).
    The vector at an instant covers the incarnation's events of the `window_s` ending there."""
    out = _run(
        ["snapshots", "--events", str(events), "--window", repr(window_s)]
        + ["--min-events", str(min_events)]
        + ["--connect-instants", str(connect_instants)]
        + ["--regular-instants", str(regular_instants)]
    )
    return cast("list[SnapshotVector]", _lines(out))


def correlation_snapshots_v2(
    events: Path,
    window_s: float = 60.0,
    min_events: int = 1,
    connect_instants: int = 40,
    regular_instants: int = 25,
) -> list[SnapshotVector]:
    """The 31-feature T2 v2 correlation vector of every process incarnation `(pid, generation)`
    at several instants of its life, computed over the correlated `EventBus` event set."""
    out = _run(
        ["snapshots-v2", "--events", str(events), "--window", repr(window_s)]
        + ["--min-events", str(min_events)]
        + ["--connect-instants", str(connect_instants)]
        + ["--regular-instants", str(regular_instants)]
    )
    return cast("list[SnapshotVector]", _lines(out))


def incarnation_records(
    events: Path,
    window_s: float | None = 60.0,
    min_events: int = 1,
    *,
    require_exec: bool = False,
) -> list[dict[str, Any]]:
    """One record per process incarnation `(pid, process_generation)` of a capture.

    A record has the incarnation's identity, `correlation_features` (8) and, when it exec'd, the
    exec's `image_path`, `cmdline`, `argv`, `parent_comm`, `parent_image_path` and `features` (the
    17 T1 features). With `window_s` the window ends at the incarnation's last event and holds its
    pid's events from `window_s` earlier; with `None` it is the incarnation's own events, all of
    them. `require_exec` leaves out the incarnations that never exec'd.
    """
    args = ["incarnations", "--events", str(events), "--min-events", str(min_events)]
    if window_s is not None:
        args += ["--window", repr(window_s)]
    if require_exec:
        args.append("--require-exec")
    return cast("list[dict[str, Any]]", _lines(_run(args)))


def behavior_vectors(events: Path, window_s: float = 60.0) -> dict[int, list[list[float]]]:
    """The 9 behaviour features of the LLR calibration: per pid, one vector per window of
    `window_s` seconds."""
    out = _run(["behavior", "--events", str(events), "--window", repr(window_s)])
    return {row["pid"]: row["vectors"] for row in _lines(out)}


@functools.lru_cache(maxsize=1)
def feature_info() -> dict[str, Any]:
    """The agent's feature names and lineage word lists (`agent ml-features names`)."""
    return cast("dict[str, Any]", json.loads(_run(["names"])))
