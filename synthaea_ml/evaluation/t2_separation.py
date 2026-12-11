"""Measures how well the T2 correlation model separates attack processes from benign ones.

`t2_score_bins` asks what the score says bin by bin. This module asks the question the T2 has to
answer to earn its place: **at a fixed rate of flagged benign processes, how many attack
processes does the model flag?** A model is judged by that rate, not by its AUC alone, because a
false flag is what put `dnf`, `pip` and `npm` over the alert line before the ML term was capped.

Three choices make the number mean something:

- **Per instant, not once.** The agent scores a process while it runs, at each connect and at
  intervals, and keeps the strongest ML term it ever saw. A process is therefore *flagged* when
  **any** of its snapshots scores below the threshold, and its score is its **lowest** one. A
  measure on each process's final vector (what `aggregate_correlation` gave) misses a process
  that looked odd mid-run and ordinary at its end. The snapshots come from
  `agent ml-features snapshots`: the instants and the window are the agent's.
- **As the agent scores.** A snapshot whose vector leaves `feature_bounds` (out of distribution)
  or holds fewer than 3 events is not scored, as in the agent: no ML term. Such a process counts
  in the denominator, so a model that refuses everything cannot look good.
- **Attack processes, not their whole tree.** A scenario's tree holds helpers (`cat`, `grep`,
  the shell) that look benign. When an alert log is given, only the processes the rules named
  are *attack* processes; the rest of the tree is reported apart.

Scenarios are also assigned to **folds** by a hash of their name, so every run of a scenario
lands in the same fold. A later training holds a fold out and measures on it: scoring a model on
the scenarios it was fitted to measures the simulation's signature, not generalisation. This
module fits nothing; with the model it is given the folds only show the spread of the result.

Usage:
    python -m synthaea_ml.evaluation.t2_separation \\
        --model-dir registry/correlation-iforest-linux/0.1.0 \\
        --benign debian13=captures/benign/events.jsonl \\
        --malicious debian13=captures/mal/events.jsonl:run1.json,run2.json[:alerts.ndjson] \\
        [--folds 5] [--output report.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synthaea_ml import rust_features
from synthaea_ml.cli_logging import configure_cli_logging
from synthaea_ml.data.process_tree import ProcessKey, descendants_in, process_edges
from synthaea_ml.evaluation.onnx_model import ShippedModel, load_shipped_model
from synthaea_ml.registry.layout import METADATA_FILENAME
from synthaea_ml.units import NS_PER_SECOND

logger = logging.getLogger(__name__)

BENIGN = "benign"
ATTACK = "attack"
TREE = "tree"
"""Labels of a process: benign; named by a rule in an attack scenario; or only a member of the
scenario's tree (a helper)."""

MIN_EVENTS_FEATURE = 7
"""Index of the event count in the correlation vector."""
MIN_EVENTS_SCORED = 3.0
"""The agent does not score a vector of fewer events (`crates/ml/src/scorer/correlation.rs`)."""

TARGET_BENIGN_RATES: tuple[float, ...] = (0.001, 0.01, 0.05)
"""Fractions of benign processes allowed to be flagged, for the recall report."""

# A scenario's processes stay in its tree this long after the runner records its end.
TREE_GRACE_NS = 5 * NS_PER_SECOND


@dataclass
class Incarnation:
    """One process incarnation `(pid, generation)` and what the model said of it."""

    label: str
    source: str
    """The capture's tag (an OS and a date, for instance)."""
    scenario: str | None
    fold: int | None
    pid: int
    generation: int | None
    instants: int
    """Snapshots taken of it."""
    scored: int
    """Of those, the snapshots the model scored."""
    lowest: float | None
    """The lowest score of the scored snapshots; `None` when none was scored."""
    final: float | None
    """The score of the last snapshot, `None` when it was not scored."""


@dataclass
class RecallPoint:
    """The recall of one label at one benign flag rate."""

    benign_rate: float
    threshold: float
    """The score below which a process is flagged; chosen so that this share of the benign
    processes (all of them, unscored ones included) is flagged."""
    benign_flagged_rate: float
    """The share of benign processes actually flagged at `threshold`: below `benign_rate` when
    many benign processes tie at the cut (the rate is a ceiling, never exceeded)."""
    recall: float
    flagged: int
    total: int


@dataclass
class Report:
    """The outcome of a measure."""

    threshold: float
    shipped_flag_rate: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    scored: dict[str, int] = field(default_factory=dict)
    auc: dict[str, float | None] = field(default_factory=dict)
    recall: dict[str, list[RecallPoint]] = field(default_factory=dict)
    fold_recall: dict[str, dict[str, list[float | None]]] = field(default_factory=dict)


def fold_of(scenario: str, folds: int) -> int:
    """The fold of a scenario: a hash of its name, so every run of it lands in one fold."""
    if folds < 1:
        raise ValueError("there is at least one fold")
    digest = hashlib.sha256(scenario.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % folds


def load_bounds(model_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """The `(min, max)` of each feature the model was trained on, from its metadata.

    A vector outside them is out of distribution and the agent does not score it.

    Raises:
        ValueError: the model carries no bounds, so the measure would score vectors the agent
            refuses.
    """
    metadata = json.loads((model_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    bounds = metadata.get("feature_bounds")
    if not bounds:
        raise ValueError(f"{model_dir / METADATA_FILENAME} has no feature_bounds")
    return np.asarray(bounds["min_values"], dtype=np.float32), np.asarray(
        bounds["max_values"], dtype=np.float32
    )


def score_snapshots(
    model: ShippedModel, features: np.ndarray, low: np.ndarray, high: np.ndarray
) -> np.ndarray:
    """The score of each row, `NaN` for a row the agent would not score.

    A row is not scored when a feature leaves `[low, high]` or when it holds fewer than
    `MIN_EVENTS_SCORED` events."""
    scores = np.full(len(features), np.nan)
    if not len(features):
        return scores
    rows = np.asarray(features, dtype=np.float32)
    in_range = ~((rows < low) | (rows > high)).any(axis=1)
    enough = rows[:, MIN_EVENTS_FEATURE] >= MIN_EVENTS_SCORED
    scored = in_range & enough
    if scored.any():
        scores[scored] = model.decision_function(rows[scored])
    return scores


def incarnations_of(
    snapshots: Sequence[rust_features.SnapshotVector],
    model: ShippedModel,
    bounds: tuple[np.ndarray, np.ndarray],
) -> dict[ProcessKey, tuple[int, np.ndarray]]:
    """`(pid, generation) -> (instants, scores)`, the scores in time order, `NaN` if unscored.

    The agent's snapshots come grouped by incarnation and ascending in time; this keeps that
    order."""
    scores = score_snapshots(
        model, np.asarray([s["features"] for s in snapshots], dtype=np.float32), *bounds
    )
    grouped: dict[ProcessKey, list[float]] = {}
    for snap, score in zip(snapshots, scores, strict=True):
        grouped.setdefault((snap["pid"], snap["generation"]), []).append(float(score))
    return {key: (len(values), np.asarray(values)) for key, values in grouped.items()}


def scenarios_of(run_files: Iterable[Path]) -> list[dict[str, Any]]:
    """The scenarios of lab runner outputs (`run1.json`, ...): `name`, `pid`, `start_ns`,
    `end_ns` each."""
    scenarios: list[dict[str, Any]] = []
    for run in run_files:
        scenarios.extend(json.loads(run.read_text(encoding="utf-8"))["scenarios"])
    return scenarios


def attack_pids(alerts: Path) -> set[int]:
    """The pids the rules named in an alert log (`pid=N` in the message of each alert)."""
    pids: set[int] = set()
    for line in alerts.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = re.search(r"pid=(\d+)", json.loads(line).get("message", ""))
        if match:
            pids.add(int(match.group(1)))
    return pids


def label_malicious(
    events: Path, scenarios: Sequence[dict[str, Any]], alerts: Path | None
) -> dict[ProcessKey, tuple[str, str]]:
    """`(pid, generation) -> (label, scenario name)` for the processes of the scenarios' trees.

    A process is `ATTACK` when an alert log is given and names its pid, `TREE` otherwise. Without
    an alert log nothing can be called an attack process and every member is `TREE`."""
    edges = process_edges(events)
    named = attack_pids(alerts) if alerts else set()
    members: dict[ProcessKey, str] = {}
    for scenario in scenarios:
        tree = descendants_in(
            edges,
            scenario["pid"],
            (scenario["start_ns"], scenario["end_ns"]),
            descendant_end_ns=scenario["end_ns"] + TREE_GRACE_NS,
        )
        for key in tree:
            members.setdefault(key, scenario["name"])
    return {key: (ATTACK if key[0] in named else TREE, name) for key, name in members.items()}


def auc_lower_is_positive(positive: Sequence[float], negative: Sequence[float]) -> float | None:
    """The probability that a random positive scores lower than a random negative.

    1.0 means every positive scores below every negative; 0.5 means no separation. Ties count
    half. `None` when either side is empty."""
    if not len(positive) or not len(negative):
        return None
    pos = np.asarray(positive, dtype=np.float64)
    neg = np.sort(np.asarray(negative, dtype=np.float64))
    below = np.searchsorted(neg, pos, side="left")  # negatives strictly lower than each positive
    not_above = np.searchsorted(neg, pos, side="right")
    lower_or_equal_share = (len(neg) - not_above) + 0.5 * (not_above - below)
    return float(lower_or_equal_share.sum() / (len(pos) * len(neg)))


def threshold_for_rate(benign: Sequence[float | None], rate: float) -> float:
    """The score below which at most `rate` of the benign processes fall.

    An unscored benign process (`None`) is never flagged but is in the denominator. When fewer
    scored processes than the budget exist, every scored one may be flagged: the threshold is
    then above all of them (`+inf`)."""
    total = len(benign)
    budget = int(np.floor(rate * total))
    scored = np.sort(np.asarray([s for s in benign if s is not None], dtype=np.float64))
    if budget >= len(scored):
        return float("inf")
    # Flag strictly below the (budget+1)-th lowest score, so that `budget` are flagged (a tie at
    # the cut stays unflagged: the rate is a ceiling, never exceeded). With no budget nothing
    # benign is flagged.
    return float(scored[budget])


def flagged_share(scores: Sequence[float | None], threshold: float) -> tuple[int, int]:
    """`(flagged, total)`: a process is flagged when its lowest score is below `threshold`."""
    flagged = sum(1 for s in scores if s is not None and s < threshold)
    return flagged, len(scores)


def recall_points(
    benign: Sequence[float | None],
    positive: Sequence[float | None],
    rates: Sequence[float] = TARGET_BENIGN_RATES,
) -> list[RecallPoint]:
    """The recall on `positive` at each benign flag rate in `rates`."""
    points: list[RecallPoint] = []
    for rate in rates:
        threshold = threshold_for_rate(benign, rate)
        flagged, total = flagged_share(positive, threshold)
        benign_flagged, benign_total = flagged_share(benign, threshold)
        points.append(
            RecallPoint(
                benign_rate=rate,
                threshold=threshold,
                benign_flagged_rate=benign_flagged / benign_total if benign_total else 0.0,
                recall=flagged / total if total else float("nan"),
                flagged=flagged,
                total=total,
            )
        )
    return points


def build_report(
    rows: Sequence[Incarnation], shipped_threshold: float, folds: int | None
) -> Report:
    """The separation report of a set of measured incarnations."""
    report = Report(threshold=shipped_threshold)
    lowest = {
        label: [r.lowest for r in rows if r.label == label] for label in (BENIGN, ATTACK, TREE)
    }
    for label, scores in lowest.items():
        report.counts[label] = len(scores)
        report.scored[label] = sum(s is not None for s in scores)
        flagged, total = flagged_share(scores, shipped_threshold)
        report.shipped_flag_rate[label] = flagged / total if total else float("nan")
    benign_scored = [s for s in lowest[BENIGN] if s is not None]
    for label in (ATTACK, TREE):
        positive = [s for s in lowest[label] if s is not None]
        report.auc[label] = auc_lower_is_positive(positive, benign_scored)
        report.recall[label] = recall_points(lowest[BENIGN], lowest[label])
    if folds:
        for label in (ATTACK, TREE):
            per_fold: list[float | None] = []
            for fold in range(folds):
                held = [r.lowest for r in rows if r.label == label and r.fold == fold]
                points = recall_points(lowest[BENIGN], held, rates=(0.01,))
                per_fold.append(points[0].recall if held else None)
            report.fold_recall[label] = {"recall_at_1pct": per_fold}
    return report


def measure(
    model_dir: Path,
    benign: dict[str, Path],
    malicious: dict[str, tuple[Path, list[Path], Path | None]],
    folds: int | None = None,
    window_s: float = 60.0,
) -> tuple[list[Incarnation], Report]:
    """Scores every process of the captures at the agent's instants and reports the separation.

    `benign` maps a tag to an `events.jsonl`. `malicious` maps a tag to `(events.jsonl, runner
    outputs, alert log or None)`. Needs the agent binary (`SYNTHAEA_AGENT`)."""
    model = load_shipped_model(model_dir)
    bounds = load_bounds(model_dir)
    rows: list[Incarnation] = []

    def add(
        label: str, tag: str, scenario: str | None, key: ProcessKey, data: tuple[int, np.ndarray]
    ) -> None:
        instants, scores = data
        scored = scores[~np.isnan(scores)]
        rows.append(
            Incarnation(
                label=label,
                source=tag,
                scenario=scenario,
                fold=fold_of(scenario, folds) if folds and scenario else None,
                pid=key[0],
                generation=key[1],
                instants=instants,
                scored=int(scored.size),
                lowest=float(scored.min()) if scored.size else None,
                final=None if np.isnan(scores[-1]) else float(scores[-1]),
            )
        )

    for tag, events in benign.items():
        snapshots = rust_features.correlation_snapshots(events, window_s)
        for key, data in incarnations_of(snapshots, model, bounds).items():
            add(BENIGN, tag, None, key, data)
    for tag, (events, runs, alerts) in malicious.items():
        labels = label_malicious(events, scenarios_of(runs), alerts)
        snapshots = rust_features.correlation_snapshots(events, window_s)
        for key, data in incarnations_of(snapshots, model, bounds).items():
            if key in labels:
                label, scenario = labels[key]
                add(label, tag, scenario, key, data)
    return rows, build_report(rows, model.threshold, folds)


def format_report(report: Report) -> str:
    """The report as text for a terminal."""
    lines = [
        f"shipped threshold {report.threshold:+.3f} (a process is flagged on its lowest score)"
    ]
    for label in (BENIGN, ATTACK, TREE):
        total = report.counts[label]
        lines.append(
            f"  {label:6}: {total} processes, {report.scored[label]} scored, "
            f"{report.shipped_flag_rate[label]:.1%} flagged at the shipped threshold"
        )
    for label in (ATTACK, TREE):
        auc = report.auc[label]
        lines.append(f"{label}: AUC {'n/a' if auc is None else f'{auc:.3f}'}")
        for point in report.recall[label]:
            lines.append(
                f"  at most {point.benign_rate:.1%} of benign flagged (threshold "
                f"{point.threshold:+.3f}, {point.benign_flagged_rate:.2%} really flagged): "
                f"{point.flagged}/{point.total} = {point.recall:.1%}"
            )
        spread = report.fold_recall.get(label)
        if spread:
            cells = ["n/a" if r is None else f"{r:.1%}" for r in spread["recall_at_1pct"]]
            lines.append(f"  by fold at 1%: {', '.join(cells)}")
    return "\n".join(lines)


def _tagged(spec: str) -> tuple[str, str]:
    tag, sep, rest = spec.partition("=")
    if not sep or not tag or not rest:
        raise argparse.ArgumentTypeError(f"expected TAG=PATH, got {spec!r}")
    return tag, rest


def _malicious(spec: str) -> tuple[str, tuple[Path, list[Path], Path | None]]:
    tag, rest = _tagged(spec)
    parts = rest.split(":")
    if len(parts) not in (2, 3) or not parts[1]:
        raise argparse.ArgumentTypeError(f"expected TAG=EVENTS:RUN[,RUN][:ALERTS], got {spec!r}")
    runs = [Path(p) for p in parts[1].split(",")]
    alerts = Path(parts[2]) if len(parts) == 3 else None
    return tag, (Path(parts[0]), runs, alerts)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line `argv`."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--benign",
        nargs="+",
        type=_tagged,
        required=True,
        metavar="TAG=EVENTS",
        help="benign captures",
    )
    parser.add_argument(
        "--malicious",
        nargs="+",
        type=_malicious,
        required=True,
        metavar="TAG=EVENTS:RUN[,RUN][:ALERTS]",
        help="malicious captures, the runner outputs that say where each scenario starts and "
        "ends, and optionally the alert log that names the attack processes",
    )
    parser.add_argument("--folds", type=int, help="assign the scenarios to this many folds")
    parser.add_argument("--window", type=float, default=60.0, help="correlation window, seconds")
    parser.add_argument("--output", type=Path, help="also write the rows and the report as JSON")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the separation report for the command line `argv`; returns the exit status."""
    args = parse_args(argv)
    configure_cli_logging()
    rows, report = measure(
        args.model_dir,
        {tag: Path(path) for tag, path in args.benign},
        dict(args.malicious),
        folds=args.folds,
        window_s=args.window,
    )
    sys.stdout.write(format_report(report) + "\n")
    if args.output is not None:
        payload = {
            "model_dir": str(args.model_dir),
            "report": asdict(report),
            "incarnations": [asdict(r) for r in rows],
        }
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
