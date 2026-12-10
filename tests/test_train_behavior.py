"""T1 behavior dataset builder and trainer (issue #617).

Synthetic wire-format captures only: they prove the pipeline (capture -> per-incarnation
records -> 17 features -> model -> record) holds together and fails closed. They say
nothing about detection quality; that needs a real capture of normal activity.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest
from helpers import wire_connect, wire_exec, write_baseline_dataset, write_jsonl
from siblings import needs, sibling

from synthaea_ml.data.behavior_dataset import load_records
from synthaea_ml.data.manifest import BEHAVIOR_CAPTURE_FILENAME
from synthaea_ml.feature_names import T1_FEATURE_NAMES
from synthaea_ml.registry.training_record import (
    default_dataset_name,
    load_training_record,
    verify_training_record,
)
from synthaea_ml.rust_features import t1_vector
from synthaea_ml.training import pipeline, train_behavior

_START = datetime(2026, 10, 2, 10, 0, 0, tzinfo=UTC)
_END = datetime(2026, 10, 2, 11, 0, 0, tzinfo=UTC)
S = 1_000_000_000
SCENARIO = sibling("scenarios", "scenarios", "linux", "beacon.yaml")


def _exec(pid: int, ts: int, argv: list[str], parent: tuple[str, str], generation=None) -> dict:
    return wire_exec(
        pid,
        ts,
        argv,
        generation=generation,
        parent_comm=parent[0],
        parent_image_path=parent[1],
    )


def _connect(pid: int, ts: int, dport: int, generation=None) -> dict:
    return wire_connect(pid, ts, dport=dport, generation=generation)


def _capture(n: int = 40) -> list[dict]:
    """`n` distinct benign-looking processes, a third of which also connect out."""
    events: list[dict] = []
    for i in range(n):
        pid = 1000 + i
        ts = (i + 1) * 100 * S
        events.append(
            _exec(
                pid,
                ts,
                [f"/usr/bin/tool{i}", "--flag", "x" * (i % 7 + 1)],
                ("bash", "/usr/bin/bash") if i % 2 else ("systemd", "/usr/lib/systemd/systemd"),
            )
        )
        if i % 3 == 0:
            events.append(_connect(pid, ts + S, 443 + i))
    return events


def _write_dataset(
    root: Path, events: list[dict], name: str = "linux__dev__abc__2026-10-02"
) -> Path:
    return write_baseline_dataset(
        root / name,
        [json.dumps(e) for e in events],
        capture_start=_START,
        capture_end=_END,
        baseline_filename=BEHAVIOR_CAPTURE_FILENAME,
    )


def _run(dataset: Path, out: Path, *extra: str) -> None:
    argv = ["--dataset", str(dataset), "--output-dir", str(out), *extra]
    assert train_behavior.main(argv) == 0


# --- the dataset builder --------------------------------------------------------------


def test_one_record_per_incarnation_and_correlation_context(tmp_path: Path) -> None:
    d = _write_dataset(tmp_path, _capture(6))
    records = load_records(d / BEHAVIOR_CAPTURE_FILENAME)
    assert len(records) == 6
    first = records[0]
    assert first["parent_comm"] == "systemd"
    assert first["argv"][0] == "/usr/bin/tool0"
    assert len(first["correlation_features"]) == 8
    assert first["correlation_features"][1] == 1.0, "tool0 connected out (i % 3 == 0)"
    assert len(t1_vector(first)) == len(T1_FEATURE_NAMES) == 17


def test_a_recycled_pid_yields_two_records_and_the_first_life_does_not_leak(
    tmp_path: Path,
) -> None:
    events = [
        _exec(7, 10 * S, ["/bin/a"], ("nginx", "/usr/sbin/nginx"), generation=1),
        _connect(7, 11 * S, 80, generation=1),
        _exec(7, 12 * S, ["/bin/b"], ("bash", "/bin/bash"), generation=2),
    ]
    d = _write_dataset(tmp_path, events)
    first, second = load_records(d / BEHAVIOR_CAPTURE_FILENAME)
    assert (first["process_generation"], second["process_generation"]) == (1, 2)
    assert first["parent_comm"] == "nginx" and second["parent_comm"] == "bash"
    assert first["correlation_features"][1] == 1.0
    assert second["correlation_features"][1] == 0.0, "the old life's connect must not leak"


def _records(tmp_path: Path, events: list[dict], window_ns: int = 60 * S) -> list[dict]:
    return load_records(write_jsonl(tmp_path / "events.jsonl", events), window_ns)


def test_a_process_with_no_exec_yields_no_record(tmp_path: Path) -> None:
    assert _records(tmp_path, [_connect(9, 1, 80)]) == []


def test_the_window_ends_at_the_last_event_of_the_incarnation(tmp_path: Path) -> None:
    events = [_exec(5, 0, ["/bin/x"], ("bash", "/bin/bash")), _connect(5, 100 * S, 80)]
    # A 60 s window ending at the last event (100 s) no longer contains the exec at 0.
    (record,) = _records(tmp_path, events, 60 * S)
    assert record["correlation_features"][0] == 0.0, "spawn_count: the exec fell out"
    assert record["correlation_features"][1] == 1.0, "connect_count"
    (record,) = _records(tmp_path, events, 200 * S)
    assert record["correlation_features"][0] == 1.0


def test_the_window_holds_the_pids_events_of_every_incarnation(tmp_path: Path) -> None:
    """The training window is cut from the pid, then read for the incarnation: a later life's
    events inside the window never count for the earlier one."""
    events = [
        _exec(7, 1 * S, ["/bin/a"], ("bash", "/bin/bash"), generation=1),
        _connect(7, 2 * S, 80, generation=1),
        _exec(7, 3 * S, ["/bin/b"], ("bash", "/bin/bash"), generation=2),
        _connect(7, 4 * S, 81, generation=2),
        _connect(7, 5 * S, 82, generation=2),
    ]
    first, second = _records(tmp_path, events)
    assert first["correlation_features"][1] == 1.0
    assert second["correlation_features"][1] == 2.0


def test_a_capture_that_does_not_exist_is_named(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="capture not found"):
        load_records(tmp_path / "nope.jsonl")


# --- the trainer ----------------------------------------------------------------------


def test_train_behavior_end_to_end(tmp_path: Path) -> None:
    d = _write_dataset(tmp_path, _capture(40))
    out = tmp_path / "model_out"
    _run(d, out)

    assert (out / "model.onnx").exists()
    metadata = json.loads((out / "model_metadata.json").read_text(encoding="utf-8"))
    assert metadata["feature_bounds"]["feature_names"] == T1_FEATURE_NAMES
    assert len(metadata["feature_bounds"]["min_values"]) == 17

    record = load_training_record(out)
    assert record.training_script == "synthaea_ml/training/train_behavior.py"
    assert record.hyperparameters == {
        "n_estimators": 100,
        "contamination": 0.05,
        "random_state": 42,
    }
    assert record.dataset_versions[0].sample_count == len(
        (d / BEHAVIOR_CAPTURE_FILENAME).read_text(encoding="utf-8").splitlines()
    )

    import onnx

    graph_input = onnx.load(str(out / "model.onnx")).graph.input[0]
    width = graph_input.type.tensor_type.shape.dim[1].dim_value
    assert width == 17, "the exported model takes the 17-feature T1 vector"


def test_train_behavior_refuses_a_capture_too_small_to_calibrate(tmp_path: Path) -> None:
    d = _write_dataset(tmp_path, _capture(5))
    with pytest.raises(ValueError, match="distinct behavior vectors"):
        _run(d, tmp_path / "out")


def test_train_behavior_refuses_a_capture_edited_after_its_manifest(tmp_path: Path) -> None:
    d = _write_dataset(tmp_path, _capture(40))
    with (d / BEHAVIOR_CAPTURE_FILENAME).open("a", encoding="utf-8") as f:
        f.write(json.dumps(_connect(1000, 99 * S, 22)) + "\n")
    with pytest.raises(ValueError, match="mismatch"):
        _run(d, tmp_path / "out")


def test_the_release_gate_re_verifies_an_events_jsonl_dataset(tmp_path: Path) -> None:
    baselines = tmp_path / "baselines"
    d = _write_dataset(baselines, _capture(40))
    # The record names a dataset by the manifest-derived name; the gate looks it up
    # under that directory name.
    d = d.rename(baselines / default_dataset_name(d))
    out = tmp_path / "out"
    _run(d, out)
    verify_training_record(out, baselines_root=baselines, scenarios_root=tmp_path)


@needs("scenarios", "scenarios", "linux", "beacon.yaml")
def test_train_behavior_runs_the_t1_robustness_tier_and_records_the_card(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Wiring only: the evaluation itself is covered in `test_robustness.py`. Whether a toy
    Isolation Forest flags a given synthetic outlier is a property of the toy corpus (the
    forest cannot rank a point outside its training range as more anomalous than the range
    edge: that is what the on-device feature-bounds guard is for), so it is not asserted."""
    from synthaea_ml.registry.training_record import MutationTestResult, RobustnessCard

    calls: list[dict] = []

    def fake_evaluation(**kwargs):
        calls.append(kwargs)
        return RobustnessCard(
            scenario_name="beacon",
            scenario_yaml_sha256="0" * 64,
            tested_at="2026-10-02T10:00:00Z",
            mutation_results=[
                MutationTestResult(
                    mutation_class="parent_path",
                    intensity="heavy",
                    original_score=-0.1,
                    mutated_score=0.1,
                    score_delta=0.2,
                    threshold=0.0,
                    escaped=True,
                    seed=1,
                )
            ],
            escape_rate=1.0,
            median_score_degradation=0.2,
            worst_case_degradation=0.2,
        )

    monkeypatch.setattr(pipeline, "run_robustness_evaluation", fake_evaluation)
    d = _write_dataset(tmp_path, _capture(40))
    malicious = tmp_path / "malicious.jsonl"
    malicious.write_text("{}\n", encoding="utf-8")
    out = tmp_path / "out"
    _run(
        d,
        out,
        "--robustness-scenarios",
        str(SCENARIO),
        "--robustness-events",
        str(malicious),
    )
    (call,) = calls
    assert call["tier"] == "T1"
    assert call["events_source"] == malicious
    assert call["model"].n_features_in_ == 17
    (card,) = load_training_record(out).robustness_cards
    assert card.scenario_name == "beacon"


def test_load_matrix_logs_its_counts_and_writes_nothing_to_stdout(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = _write_dataset(tmp_path, _capture(40))

    with caplog.at_level(logging.INFO, logger=train_behavior.__name__):
        matrix = train_behavior.load_matrix([dataset])

    assert [r.getMessage() for r in caplog.records if r.name == train_behavior.__name__] == [
        f"Behavior capture: 40 process incarnations -> {len(matrix)} distinct vectors"
    ]
    assert capsys.readouterr().out == ""
