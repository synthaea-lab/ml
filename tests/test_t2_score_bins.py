"""The T2 score-bin report: counts, the mirrored provisional rule, and the no-evidence rule."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from synthaea_ml.evaluation import t2_score_bins as bins


def test_every_score_falls_in_exactly_one_bin() -> None:
    scores = np.array([-0.5, -0.1, -0.05, -0.017, 0.0, 0.019, 0.02, 0.1, 0.3])
    rows = bins.bin_rows(scores, np.empty(0), min_malicious=30)
    assert sum(r.benign for r in rows) == len(scores)
    assert sum(r.benign_fraction for r in rows) == pytest.approx(1.0)


def test_bin_edges_are_inclusive_below_and_exclusive_above() -> None:
    rows = bins.bin_rows(np.array([-0.017]), np.empty(0), min_malicious=30)
    hit = [r for r in rows if r.benign]
    assert len(hit) == 1
    assert hit[0].low == -0.017


def test_no_empirical_ratio_below_the_malicious_minimum() -> None:
    rows = bins.bin_rows(np.linspace(-0.04, 0.3, 200), np.array([0.1] * 29), min_malicious=30)
    assert all(r.empirical_llr is None for r in rows)


def test_empirical_ratio_with_enough_malicious() -> None:
    benign = np.full(1000, 0.2)
    malicious = np.full(40, -0.2)
    rows = bins.bin_rows(benign, malicious, min_malicious=30)
    k = len(rows)
    first, last = rows[0], rows[-1]
    assert first.empirical_llr == pytest.approx(
        math.log(((40 + 0.5) / (40 + 0.5 * k)) / ((0 + 0.5) / (1000 + 0.5 * k)))
    )
    assert first.empirical_llr is not None
    assert last.empirical_llr is not None
    assert first.empirical_llr > 0 > last.empirical_llr


def test_current_rule_mirrors_the_agent() -> None:
    assert bins.current_llr(0.0) == 0.0
    assert bins.current_llr(-0.05) == pytest.approx(1.0)
    assert bins.current_llr(-10.0) == 3.0
    assert bins.current_llr(10.0) == -1.0


def test_load_vectors_reads_the_features_column(tmp_path: Path) -> None:
    path = tmp_path / "v.jsonl"
    path.write_text(
        json.dumps({"features": [1, 2]}) + "\n\n" + json.dumps({"features": [3, 4]}) + "\n",
        encoding="utf-8",
    )
    assert bins.load_vectors(path).tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_table_says_when_the_ratios_are_withheld() -> None:
    rows = bins.bin_rows(np.array([0.2, 0.3]), np.empty(0), min_malicious=30)
    text = bins.format_table(rows, 2, 0, 30)
    assert "NOT reported" in text
    assert "rule LLR" in text
