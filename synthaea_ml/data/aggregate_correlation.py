"""Aggregates `events.jsonl` into a training set for the correlation scorer (2nd ML scorer).

Reads a raw event log (`events.jsonl`, produced by `edr-cli capture-events` or
`edr-cli run`) and produces **one feature vector per PID**: for each PID, the window is
reconstructed as it would be at its last appearance — all of its events within
`[last_ts - window, last_ts]` — mirroring the eviction semantics of
`synthaea_correlator::EventBus` (`cutoff = latest_ns - window_ns`, keep `ts >= cutoff`). The vectors
are computed by the agent (`agent ml-features correlation`, through `synthaea_ml.rust_features`),
the code the agent scores with.

One vector per PID (not one per fixed time step): decision of 2026-09-02 with Nikolas —
the most complete instant for a PID, and the simplest to align with the Rust side.

This script does **not** do a benign/malicious split: the 2nd scorer's Isolation Forest is
unsupervised, it trains on a benign baseline alone (cf. `train_correlation.py`).
`calibrate_llr.py` (Bayesian filter) is the one that needs the split — don't mix them up.

Output: JSON-Lines, one `{"pid", "features": [...], "feature_names": [...]}` object per line.

Usage (from the repository root):
    python -m synthaea_ml.data.aggregate_correlation \
        [--events events.jsonl] --out <dataset-dir>/correlation_train.jsonl
        [--window 60] [--min-events 1]

then `python -m synthaea_ml.data.manifest write --baseline-filename correlation_train.jsonl
...` in `<dataset-dir>` and train with `train_correlation --dataset <dataset-dir>`.

Without `--out`, the vectors go to `LEGACY_OUT_PATH` inside the package, where
`train_correlation` run without options reads them. That default is deprecated.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from synthaea_ml.data.manifest import CORRELATION_DATASET_FILENAME
from synthaea_ml.rust_features import correlation_vectors

__all__ = ["LEGACY_OUT_PATH", "main", "parse_args", "run"]

LEGACY_OUT_PATH = Path(__file__).parents[1] / "training" / "data" / CORRELATION_DATASET_FILENAME
"""Where the vectors go without `--out`, and where `train_correlation` run without options
reads them. Deprecated: it lies inside the package source tree."""


@dataclass(frozen=True)
class AggregateCorrelationArgs:
    """The parsed command line of a run."""

    events: Path
    out: Path
    window_s: float
    min_events: int


def parse_args(argv: Sequence[str] | None = None) -> AggregateCorrelationArgs:
    """The run's options from `argv` (the process's arguments when `None`)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--events", type=Path, default=Path("events.jsonl"))
    parser.add_argument(
        "--out",
        type=Path,
        help=(
            f"vectors file to write, normally <dataset-dir>/{CORRELATION_DATASET_FILENAME} "
            "(deprecated default: inside the package, where train_correlation without "
            "options reads it)"
        ),
    )
    parser.add_argument(
        "--window",
        type=float,
        default=60.0,
        help="correlation window in seconds (default 60 = CorrelationEngine::new)",
    )
    parser.add_argument(
        "--min-events",
        type=int,
        default=1,
        help="skip PIDs with fewer than N events in the window",
    )
    args = parser.parse_args(argv)
    out = args.out
    if out is None:
        warnings.warn(
            f"aggregate_correlation without --out writes into the package ({LEGACY_OUT_PATH}); "
            f"pass --out <dataset-dir>/{CORRELATION_DATASET_FILENAME}. The default will be "
            "removed in the next release.",
            FutureWarning,
            stacklevel=2,
        )
        out = LEGACY_OUT_PATH
    return AggregateCorrelationArgs(
        events=args.events, out=out, window_s=args.window, min_events=args.min_events
    )


def run(args: AggregateCorrelationArgs) -> int:
    """Write one correlation vector per PID of the event log; returns the exit status, 1 when
    the log has no usable event."""
    if not args.events.exists():
        print(
            f"[error] {args.events} not found — run `edr-cli capture-events` first.",
            file=sys.stderr,
        )
        return 1
    vectors = correlation_vectors(args.events, args.window_s, args.min_events)
    if not vectors:
        print("[error] no usable events in the log.", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for v in vectors:
            f.write(json.dumps(v) + "\n")

    print(
        f"{len(vectors)} vectors "
        f"(1 per PID, window {args.window_s:g}s, min-events {args.min_events}) → {args.out}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Aggregate an event log from the command line `argv`; returns the exit status."""
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
