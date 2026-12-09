"""Measures what the T2 correlation score says, bin by bin (synthaea-lab/agent#465).

The agent turns the correlation model score into a log-odds term with a provisional rule,
`(-score * 20).clamp(-1.0, 3.0)` (`score_to_llr`, `crates/ml/src/scorer/correlation.rs`).
Calibrating that gain means estimating, for each score bin, the likelihood ratio
`P(bin | malicious) / P(bin | benign)`. This module computes both sides from real vectors:

- the **benign** side from a correlation baseline (`correlation_train.jsonl`), on the
  calibration part of the trainer's own seeded split, so these vectors were never fitted;
- the **malicious** side from an optional file of malicious correlation vectors (same JSON
  Lines format, `{"features": [...]}`).

Without enough malicious vectors the empirical ratio is not reported: a bin with no evidence
gets no ratio rather than an invented one. The benign fractions are still printed, and the
report states the term the provisional rule gives in each bin. Ratios use add-one-half
smoothing so that an empty bin does not give an infinite ratio.

What it does not do: change the gain, write a model record, or read raw captures (use
`synthaea-ml-aggregate-correlation` to get vectors out of one).

Usage:
    python -m synthaea_ml.evaluation.t2_score_bins \\
        --model-dir registry/correlation-iforest-linux/0.1.0 \\
        --benign datasets/baselines/<run>/correlation_train.jsonl \\
        [--malicious malicious_vectors.jsonl] [--min-malicious 30] [--output report.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from synthaea_ml.cli_logging import configure_cli_logging
from synthaea_ml.evaluation.onnx_model import load_shipped_model
from synthaea_ml.training.pipeline import split_for_calibration

# The provisional rule, mirrored from the agent so the report can show what it gives.
CURRENT_GAIN = 20.0
CURRENT_LLR_MIN = -1.0
CURRENT_LLR_MAX = 3.0

BIN_EDGES: tuple[float, ...] = (-0.10, -0.05, -0.03, -0.017, 0.0, 0.02, 0.05, 0.10)
"""Interior bin edges: the bins are `(-inf, e0)`, `[e0, e1)`, ..., `[e_last, +inf)`."""

DEFAULT_MIN_MALICIOUS = 30
SMOOTHING = 0.5


@dataclass(frozen=True)
class BinRow:
    """One score bin: the counts on both sides and the two log-odds terms."""

    low: float | None
    high: float | None
    benign: int
    benign_fraction: float
    malicious: int
    current_llr: float
    empirical_llr: float | None


def current_llr(score: float) -> float:
    """The provisional agent rule at `score`."""
    return float(np.clip(-score * CURRENT_GAIN, CURRENT_LLR_MIN, CURRENT_LLR_MAX))


def load_vectors(path: Path) -> np.ndarray:
    """The feature vectors of the JSON Lines file `path`, one row each."""
    rows = [
        json.loads(line)["features"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return np.array(rows, dtype=np.float32).reshape(len(rows), -1)


def _bounds() -> list[tuple[float | None, float | None]]:
    edges = list(BIN_EDGES)
    return [(None, edges[0]), *zip(edges, edges[1:], strict=False), (edges[-1], None)]


def _count(scores: np.ndarray, low: float | None, high: float | None) -> int:
    mask = np.ones(len(scores), dtype=bool)
    if low is not None:
        mask &= scores >= low
    if high is not None:
        mask &= scores < high
    return int(mask.sum())


def _representative(low: float | None, high: float | None) -> float:
    """The score the provisional rule is evaluated at: the middle of a bin, the finite edge
    of an open one."""
    if low is None:
        return float(high or 0.0)
    if high is None:
        return low
    return (low + high) / 2


def bin_rows(
    benign_scores: np.ndarray, malicious_scores: np.ndarray, min_malicious: int
) -> list[BinRow]:
    """The per-bin report. `empirical_llr` is `None` unless there are at least
    `min_malicious` malicious scores overall."""
    bounds = _bounds()
    k = len(bounds)
    n_benign, n_mal = len(benign_scores), len(malicious_scores)
    enough = n_mal >= min_malicious
    rows = []
    for low, high in bounds:
        b = _count(benign_scores, low, high)
        m = _count(malicious_scores, low, high)
        empirical = None
        if enough:
            p_mal = (m + SMOOTHING) / (n_mal + SMOOTHING * k)
            p_ben = (b + SMOOTHING) / (n_benign + SMOOTHING * k)
            empirical = math.log(p_mal / p_ben)
        rows.append(
            BinRow(
                low=low,
                high=high,
                benign=b,
                benign_fraction=b / n_benign,
                malicious=m,
                current_llr=current_llr(_representative(low, high)),
                empirical_llr=empirical,
            )
        )
    return rows


def format_table(rows: Sequence[BinRow], n_benign: int, n_mal: int, min_malicious: int) -> str:
    """The report as a plain-text table."""
    lines = [
        f"benign (calibration split): {n_benign}   malicious: {n_mal}",
        "empirical ratios: "
        + (
            "reported (add-one-half smoothing)"
            if n_mal >= min_malicious
            else f"NOT reported, fewer than {min_malicious} malicious vectors"
        ),
        "",
        f"{'score bin':<20}{'benign':>8}{'benign %':>10}{'malicious':>11}"
        f"{'rule LLR':>10}{'empirical':>11}",
    ]
    for r in rows:
        low = "-inf" if r.low is None else f"{r.low:+.3f}"
        high = "+inf" if r.high is None else f"{r.high:+.3f}"
        emp = "-" if r.empirical_llr is None else f"{r.empirical_llr:+.2f}"
        lines.append(
            f"[{low}, {high})".ljust(20)
            + f"{r.benign:>8}{r.benign_fraction * 100:>9.2f}%{r.malicious:>11}"
            + f"{r.current_llr:>+10.2f}{emp:>11}"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line `argv`."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--benign", type=Path, required=True, help="correlation baseline JSONL")
    parser.add_argument("--malicious", type=Path, help="malicious correlation vectors JSONL")
    parser.add_argument("--min-malicious", type=int, default=DEFAULT_MIN_MALICIOUS)
    parser.add_argument("--output", type=Path, help="also write the report as JSON")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the per-bin report for the command line `argv`; returns the exit status."""
    args = parse_args(argv)
    configure_cli_logging()
    model = load_shipped_model(args.model_dir)
    _, calibration = split_for_calibration(load_vectors(args.benign))
    benign = model.decision_function(calibration)
    if args.malicious is None:
        malicious = np.empty(0)
    else:
        malicious = model.decision_function(load_vectors(args.malicious))
    rows = bin_rows(benign, malicious, args.min_malicious)
    sys.stdout.write(format_table(rows, len(benign), len(malicious), args.min_malicious) + "\n")
    if args.output is not None:
        report = {
            "model_dir": str(args.model_dir),
            "threshold": model.threshold,
            "benign": len(benign),
            "malicious": len(malicious),
            "min_malicious": args.min_malicious,
            "bins": [asdict(r) for r in rows],
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
