"""`synthaea_ml.evaluation.t2_separation`: the per-instant separation measure of the T2 model.

The statistics are tested on numbers whose answer is known by hand; the snapshots and the labels
are tested on small captures built here. The model is a stub with a score the test controls, so
no result depends on a trained forest.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from helpers import wire_connect, wire_exec, write_jsonl

from synthaea_ml import rust_features
from synthaea_ml.evaluation import t2_separation as sep

S = 1_000_000_000


class StubModel:
    """Scores a row by its connect count (feature 1): fewer connections, higher score."""

    threshold = -0.017

    def decision_function(self, x: object) -> np.ndarray:
        rows = np.asarray(x, dtype=np.float64)
        return 1.0 - rows[:, 1]


def bounds(max_value: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(8, dtype=np.float32), np.full(8, max_value, dtype=np.float32)


# --- statistics ----------------------------------------------------------------------------


def test_auc_is_one_when_every_positive_scores_lower() -> None:
    assert sep.auc_lower_is_positive([0.0, 0.1], [0.5, 0.6]) == 1.0


def test_auc_is_zero_when_every_positive_scores_higher() -> None:
    assert sep.auc_lower_is_positive([0.7], [0.5, 0.6]) == 0.0


def test_auc_counts_a_tie_as_half() -> None:
    assert sep.auc_lower_is_positive([0.5], [0.5, 0.6]) == pytest.approx(0.75)


def test_auc_is_none_without_both_sides() -> None:
    assert sep.auc_lower_is_positive([], [0.1]) is None
    assert sep.auc_lower_is_positive([0.1], []) is None


def test_threshold_flags_the_budgeted_share_of_benign() -> None:
    benign = [float(i) for i in range(100)]  # 0.0 .. 99.0
    threshold = sep.threshold_for_rate(benign, 0.05)
    assert sep.flagged_share(benign, threshold) == (5, 100)


def test_threshold_never_exceeds_the_rate_on_a_tie() -> None:
    # Three benign share the lowest score: flagging below it flags none of them.
    benign = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    threshold = sep.threshold_for_rate(benign, 0.2)  # budget of 2
    flagged, total = sep.flagged_share(benign, threshold)
    assert flagged <= 2
    assert total == 10


def test_unscored_benign_processes_count_in_the_denominator() -> None:
    # 100 benign, 90 unscored: 1% of 100 is 1, so one scored process may be flagged.
    benign: list[float | None] = [None] * 90 + [float(i) for i in range(10)]
    threshold = sep.threshold_for_rate(benign, 0.01)
    assert sep.flagged_share(benign, threshold)[0] == 1


def test_a_budget_larger_than_the_scored_benign_flags_them_all() -> None:
    benign: list[float | None] = [None] * 10 + [0.1, 0.2]
    assert sep.threshold_for_rate(benign, 0.5) == math.inf


def test_recall_points_say_how_many_attack_processes_are_flagged() -> None:
    benign: list[float | None] = [float(i) for i in range(100)]
    attack: list[float | None] = [-5.0, -4.0, 50.0, None]
    (point,) = sep.recall_points(benign, attack, rates=(0.01,))
    # at 1% one benign is flagged: the threshold is 1.0, so the two lowest attacks are flagged
    assert (point.flagged, point.total) == (2, 4)
    assert point.recall == 0.5


# --- scoring as the agent does ---------------------------------------------------------------


def test_out_of_distribution_and_tiny_vectors_are_not_scored() -> None:
    features = np.array(
        [
            [1, 2, 0, 0, 0, 0, 0, 5],  # scored
            [1, 2000, 0, 0, 0, 0, 0, 5],  # feature 1 above its bound
            [1, 2, 0, 0, 0, 0, 0, 2],  # fewer than 3 events
        ],
        dtype=np.float32,
    )
    scores = sep.score_snapshots(StubModel(), features, *bounds())  # type: ignore[arg-type]
    assert scores[0] == -1.0
    assert np.isnan(scores[1])
    assert np.isnan(scores[2])


def test_scoring_nothing_returns_nothing() -> None:
    empty = np.empty((0, 8), dtype=np.float32)
    assert sep.score_snapshots(StubModel(), empty, *bounds()).size == 0  # type: ignore[arg-type]


def test_a_model_without_bounds_is_refused(tmp_path: Path) -> None:
    (tmp_path / "model_metadata.json").write_text(json.dumps({"threshold": 0.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="feature_bounds"):
        sep.load_bounds(tmp_path)


def test_a_process_is_judged_on_its_lowest_score_not_its_last() -> None:
    snapshots: list[rust_features.SnapshotVector] = [
        {
            "pid": 1,
            "generation": 7,
            "ts_ns": i,
            "features": [0, c, 0, 0, 0, 0, 0, 9],
            "feature_names": [],
        }
        for i, c in enumerate([1, 6, 2])  # the connection count peaks in the middle
    ]
    ((key, (instants, scores)),) = sep.incarnations_of(
        snapshots,
        StubModel(),
        bounds(),  # type: ignore[arg-type]
    ).items()
    assert key == (1, 7)
    assert instants == 3
    assert scores.tolist() == [0.0, -5.0, -1.0]
    assert scores.min() == -5.0
    assert scores[-1] == -1.0


# --- folds ---------------------------------------------------------------------------------


def test_a_scenario_stays_in_one_fold() -> None:
    assert sep.fold_of("beacon", 5) == sep.fold_of("beacon", 5)


def test_folds_are_in_range_and_spread() -> None:
    names = [f"scenario-{i}" for i in range(200)]
    folds = [sep.fold_of(n, 4) for n in names]
    assert set(folds) == {0, 1, 2, 3}


def test_zero_folds_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one fold"):
        sep.fold_of("x", 0)


# --- labels --------------------------------------------------------------------------------


def _scenario_capture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A runner (pid 100) that starts a scenario: attacker 101 (beacons) and helper 102."""
    events = [
        wire_exec(100, 1 * S, ["runner"], generation=1),
        wire_exec(101, 10 * S, ["/tmp/implant"], generation=1),
        wire_exec(102, 11 * S, ["cat", "/etc/hosts"], generation=1),
        wire_exec(900, 12 * S, ["unrelated"], generation=1),
    ]
    for event in events:
        pid = event["meta"]["pid"]
        event["meta"]["ppid"] = {101: 100, 102: 100}.get(pid, 1)
        if pid in (101, 102):
            event["meta"]["parent_process_generation"] = 1
    events_path = write_jsonl(tmp_path / "events.jsonl", events)
    run = tmp_path / "run1.json"
    run.write_text(
        json.dumps(
            {"scenarios": [{"name": "beacon", "pid": 100, "start_ns": 5 * S, "end_ns": 20 * S}]}
        ),
        encoding="utf-8",
    )
    alerts = write_jsonl(
        tmp_path / "alerts.ndjson", [{"message": "pid=101 comm=implant: beaconing"}]
    )
    return events_path, run, alerts


def test_only_the_processes_a_rule_named_are_attack_processes(tmp_path: Path) -> None:
    events, run, alerts = _scenario_capture(tmp_path)
    labels = sep.label_malicious(events, sep.scenarios_of([run]), alerts)
    assert labels[(101, 1)] == (sep.ATTACK, "beacon")
    assert labels[(102, 1)] == (sep.TREE, "beacon")
    assert (900, 1) not in labels, "a process outside the scenario's tree is not malicious"


def test_without_an_alert_log_the_whole_tree_is_tree(tmp_path: Path) -> None:
    events, run, _ = _scenario_capture(tmp_path)
    labels = sep.label_malicious(events, sep.scenarios_of([run]), None)
    assert {label for label, _ in labels.values()} == {sep.TREE}


# --- report ----------------------------------------------------------------------------------


def _row(label: str, lowest: float | None, scenario: str | None = None, fold: int | None = None):
    return sep.Incarnation(
        label=label,
        source="t",
        scenario=scenario,
        fold=fold,
        pid=1,
        generation=None,
        instants=3,
        scored=0 if lowest is None else 3,
        lowest=lowest,
        final=lowest,
    )


def test_the_report_counts_flags_at_the_shipped_threshold() -> None:
    rows = [_row(sep.BENIGN, 0.3)] * 98 + [_row(sep.BENIGN, -0.5), _row(sep.BENIGN, -0.4)]
    rows += [_row(sep.ATTACK, -0.6, "a", 0), _row(sep.ATTACK, 0.4, "b", 1)]
    report = sep.build_report(rows, -0.017, folds=2)
    assert report.counts == {sep.BENIGN: 100, sep.ATTACK: 2, sep.TREE: 0}
    assert report.shipped_flag_rate[sep.BENIGN] == pytest.approx(0.02)
    assert report.shipped_flag_rate[sep.ATTACK] == pytest.approx(0.5)
    assert report.fold_recall[sep.ATTACK]["recall_at_1pct"] == [1.0, 0.0]
    assert "attack: AUC" in sep.format_report(report)


def test_the_report_of_a_model_that_scores_nothing_does_not_invent_a_rate() -> None:
    rows = [_row(sep.BENIGN, None), _row(sep.ATTACK, None, "a", 0)]
    report = sep.build_report(rows, -0.017, folds=None)
    assert report.scored[sep.BENIGN] == 0
    assert report.auc[sep.ATTACK] is None
    assert report.shipped_flag_rate[sep.ATTACK] == 0.0


# --- end to end, through the agent --------------------------------------------------------


def test_snapshots_through_the_agent_follow_a_process_while_it_runs(tmp_path: Path) -> None:
    """The agent's snapshots: a burst of connections, then silence, then one more. The final
    vector alone (what `correlation_vectors` gives) shows one connection; the snapshots show the
    peak."""
    events = [wire_exec(50, 1 * S, ["beacon"], generation=3)]
    events += [wire_connect(50, (2 + i) * S, dport=4000 + i, generation=3) for i in range(6)]
    events += [wire_connect(50, 200 * S, dport=9999, generation=3)]
    path = write_jsonl(tmp_path / "events.jsonl", events)

    snapshots = rust_features.correlation_snapshots(path, 60.0)
    assert {(s["pid"], s["generation"]) for s in snapshots} == {(50, 3)}
    assert [s["ts_ns"] for s in snapshots] == sorted(s["ts_ns"] for s in snapshots)
    connects = [s["features"][1] for s in snapshots]
    assert max(connects) == 6.0, "the peak is visible mid-run"
    assert connects[-1] == 1.0, "the last window holds only the final connection"
    final = rust_features.correlation_vectors(path, 60.0)[0]["features"]
    assert snapshots[-1]["features"] == final


def test_the_report_says_how_many_benign_were_really_flagged_on_a_tie() -> None:
    # 20 benign share the lowest score: a 5% ceiling (1 process) flags none of them.
    benign: list[float | None] = [0.0] * 20 + [float(i) for i in range(1, 81)]
    (point,) = sep.recall_points(benign, [-1.0], rates=(0.05,))
    assert point.benign_rate == 0.05
    assert point.benign_flagged_rate == 0.0
