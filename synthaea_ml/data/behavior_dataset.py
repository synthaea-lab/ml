"""Builds the T1 training set from a raw agent capture (issue #617).

Input: the agent's own `events.jsonl` (`crates/schema::Event` JSON: identity nested under
`meta`, lineage beside the command line), captured over a normal-activity session. Output:
one exec record per **process incarnation** `(pid, process_generation)`, carrying the
command line, the parent lineage and `correlation_features`: the eight window features of
that process, computed over `[last_ts - window, last_ts]` exactly like
`aggregate_correlation` (the 2026-09-02 "most complete instant for a PID" decision) and filtered
by incarnation like `EventBus::events_for_pid` (#590), so a recycled pid's earlier life never
feeds the next one.

The agent builds the records (`agent ml-features incarnations`, through
`synthaea_ml.rust_features`): its own `schema::Event` parser and the extractors it scores with.

A process with no exec in the capture has no command line and no lineage to score, so it
yields no record.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from synthaea_ml.rust_features import incarnation_records
from synthaea_ml.units import NS_PER_SECOND

DEFAULT_WINDOW_NS = 60 * NS_PER_SECOND


def load_records(
    path: Path, window_ns: int = DEFAULT_WINDOW_NS, min_events: int = 1
) -> list[dict[str, Any]]:
    """One exec record per process incarnation of a capture, with its correlation context.

    Args:
        path: The agent's `events.jsonl`.
        window_ns: Correlation window ending at the incarnation's last event.
        min_events: Skip an incarnation with fewer events than this in its window.

    Raises:
        FileNotFoundError: `path` does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"capture not found: {path}")
    records = incarnation_records(path, window_ns / NS_PER_SECOND, min_events, require_exec=True)
    for record in records:
        # The T1 vector is rebuilt from the command line and `correlation_features`, so a record
        # keeps the shape it had before the agent computed it.
        record.pop("features", None)
    return records
