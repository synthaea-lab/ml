"""`synthaea_ml.rust_features`: the features the training reads, computed by the agent.

The extractors are the agent's (`agent ml-features`), pinned there by golden files
(`crates/ml/tests/`). These tests pin the Python side: what each call sends, how its answer is
shaped, the persistent child process, and the static names this repo imports at load time.
They need an agent binary (`$SYNTHAEA_AGENT` or `agent` on the PATH); see `conftest.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import wire_connect, wire_exec, wire_file_open, write_jsonl

from synthaea_ml import feature_names, rust_features

FIXTURES = Path(__file__).resolve().parent / "fixtures"
S = 1_000_000_000
H1 = "a" * 64
H2 = "b" * 64


# --- names ------------------------------------------------------------------------------


def test_the_static_names_are_the_agents() -> None:
    """`feature_names` is read at import time, without an agent: it must say what the agent says."""
    info = rust_features.feature_info()
    assert info["cmdline"] == feature_names.CMDLINE_FEATURE_NAMES
    assert info["correlation"] == feature_names.CORRELATION_FEATURE_NAMES
    assert info["t1"] == feature_names.T1_FEATURE_NAMES
    assert info["lineage"] == feature_names.LINEAGE_FEATURE_NAMES
    assert info["rarity"] == feature_names.RARITY_FEATURE_NAMES
    assert feature_names.T1_FEATURE_NAMES == [
        *feature_names.CMDLINE_FEATURE_NAMES,
        *feature_names.CORRELATION_FEATURE_NAMES,
    ]


def test_the_lineage_word_lists_are_published() -> None:
    lists = rust_features.feature_info()["lineage_lists"]
    assert "bash" in lists["shell_comms"]
    assert "nginx" in lists["webserver_comms"]
    assert any(p.startswith("/tmp") for p in lists["suspicious_paths"])


# --- command line -----------------------------------------------------------------------


def test_cmdline_features_have_one_vector_per_string_in_order() -> None:
    cmdlines = ["ls\0-la\0", "", "curl\0-fsSL\0http://x/p\0"]
    got = rust_features.cmdline_features(cmdlines)
    assert len(got) == 3
    assert all(len(v) == len(feature_names.CMDLINE_FEATURE_NAMES) for v in got)
    assert got[1] == [0.0] * len(feature_names.CMDLINE_FEATURE_NAMES)
    token_count = feature_names.CMDLINE_FEATURE_NAMES.index("token_count")
    assert (got[0][token_count], got[2][token_count]) == (2.0, 3.0)


def test_cmdline_features_of_nothing_is_nothing() -> None:
    assert rust_features.cmdline_features([]) == []


def test_one_at_a_time_gives_the_batch_numbers() -> None:
    cmdlines = [f"/usr/bin/t{i}\0-{'x' * i}\0" for i in range(30)]
    batch = rust_features.cmdline_features(cmdlines)
    assert [rust_features.cmdline_vector(c) for c in cmdlines] == batch


def test_the_same_string_gives_the_same_bits_every_time() -> None:
    """The entropy used to be summed in hash order: two calls differed in the last bit, so two
    trainings on one baseline gave two different models."""
    cmdlines = [f"/usr/bin/t{i}\0-x-x\0{'y' * (i % 7)}\0QWZ_{i}" for i in range(60)]
    assert rust_features.cmdline_features(cmdlines) == rust_features.cmdline_features(cmdlines)


def test_the_persistent_child_restarts_after_it_is_closed() -> None:
    first = rust_features.cmdline_vector("persistent\0one\0")
    rust_features._CMDLINE_WORKER.close()
    rust_features._cached_cmdline.cache_clear()
    assert rust_features.cmdline_vector("persistent\0one\0") == first


def test_a_string_with_a_line_break_is_one_request() -> None:
    (batch,) = rust_features.cmdline_features(["echo\0a\nb\0"])
    assert rust_features.cmdline_vector("echo\0a\nb\0") == batch


# --- lineage ----------------------------------------------------------------------------


def test_lineage_reads_the_parent_fields() -> None:
    shell_parent = {"parent_comm": "bash", "parent_image_path": "/usr/bin/bash"}
    shell, web, none = rust_features.lineage_features(
        [shell_parent, {"parent_comm": "nginx", "parent_image_path": "/tmp/nginx"}, {"argv": ["x"]}]
    )
    names = feature_names.LINEAGE_FEATURE_NAMES
    named_shell = dict(zip(names, shell, strict=True))
    named_web = dict(zip(names, web, strict=True))
    assert named_shell["parent_comm_is_shell"] == 1.0
    assert named_shell["parent_path_is_system"] == 1.0
    assert named_web["parent_comm_is_webserver"] == 1.0
    assert named_web["parent_path_is_suspicious"] == 1.0
    assert none == [0.0] * len(names)
    assert rust_features.lineage_vector(shell_parent) == shell


# --- rarity -----------------------------------------------------------------------------


SNAP, THIN, ABSENT = 1, 2, 99


def _rarity(sha: object, snapshot: int | None, min_hosts: int = 5) -> list[float]:
    snapshots = [
        {"id": SNAP, "hosts_covered": 10, "common": [H1]},
        {"id": THIN, "hosts_covered": 2, "common": []},
    ]
    (vector,) = rust_features.rarity_features(
        [{"sha256": sha, "snapshot": snapshot, "min_hosts": min_hosts}], snapshots
    )
    return vector


def test_rarity_tells_rare_from_no_basis_to_say() -> None:
    assert _rarity(H1, SNAP) == [1.0, 1.0]  # known, common
    assert _rarity(H2, SNAP) == [1.0, 0.0]  # known, rare
    assert _rarity(None, SNAP) == [0.0, 0.0]  # no hash
    assert _rarity(H1, None) == [0.0, 0.0]  # no snapshot yet


def test_a_snapshot_over_too_few_hosts_withholds_the_evidence() -> None:
    assert _rarity(H2, THIN) == [0.0, 0.0]


def test_hashes_are_normalized_like_the_servers_counters() -> None:
    assert _rarity(H1.upper(), SNAP, 1) == [1.0, 1.0]
    assert _rarity("not-a-hash", SNAP, 1) == [0.0, 0.0]


def test_an_unknown_snapshot_is_an_error() -> None:
    with pytest.raises(rust_features.RustFeaturesError, match="no snapshot 99"):
        _rarity(H1, ABSENT)


def test_rarity_of_nothing_is_nothing() -> None:
    assert rust_features.rarity_features([], []) == []


# --- T1 ---------------------------------------------------------------------------------


def test_t1_is_the_command_line_then_the_context() -> None:
    record = {"argv": ["ls", "-la"], "correlation_features": [1, 2, 3, 4, 5, 6, 7, 8]}
    vector = rust_features.t1_vector(record)
    assert vector[:9] == rust_features.cmdline_vector("ls\0-la\0")
    assert vector[9:] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    assert rust_features.t1_vectors([record]) == [vector]


def test_t1_without_context_is_an_empty_window() -> None:
    assert rust_features.t1_vector({"argv": ["ls"]})[9:] == [0.0] * 8


def test_t1_refuses_a_context_of_the_wrong_length() -> None:
    with pytest.raises(ValueError, match="8 values"):
        rust_features.t1_vector({"argv": ["ls"], "correlation_features": [1.0]})


# --- captures ---------------------------------------------------------------------------


def test_correlation_vectors_are_per_pid_with_their_names() -> None:
    got = rust_features.correlation_vectors(FIXTURES / "capture_events.jsonl")
    assert len(got) >= 4
    assert [v["pid"] for v in got] == sorted(v["pid"] for v in got)
    assert all(v["feature_names"] == feature_names.CORRELATION_FEATURE_NAMES for v in got)


def test_min_events_drops_small_processes() -> None:
    capture = FIXTURES / "capture_events.jsonl"
    assert rust_features.correlation_vectors(capture, min_events=10_000) == []


def test_a_missing_capture_is_an_error_naming_the_file(tmp_path: Path) -> None:
    with pytest.raises(rust_features.RustFeaturesError, match="nope.jsonl"):
        rust_features.correlation_vectors(tmp_path / "nope.jsonl")


def test_an_empty_capture_has_no_vector(tmp_path: Path) -> None:
    empty = tmp_path / "events.jsonl"
    empty.write_text("", encoding="utf-8")
    assert rust_features.correlation_vectors(empty) == []
    assert rust_features.incarnation_records(empty) == []
    assert rust_features.behavior_vectors(empty) == {}


def _two_lives(tmp_path: Path) -> Path:
    return write_jsonl(
        tmp_path / "events.jsonl",
        [
            wire_exec(7, 1 * S, ["/bin/a"], generation=1, parent_comm="nginx"),
            wire_connect(7, 2 * S, generation=1),
            wire_exec(7, 3 * S, ["/bin/b", "-x"], generation=2, parent_comm="bash"),
            wire_connect(9, 4 * S),  # never exec'd
        ],
    )


def test_incarnation_records_carry_the_exec_and_its_context(tmp_path: Path) -> None:
    first, second, connect_only = rust_features.incarnation_records(_two_lives(tmp_path))
    assert (first["pid"], first["process_generation"], first["parent_comm"]) == (7, 1, "nginx")
    assert second["argv"] == ["/bin/b", "-x"]
    assert second["parent_comm"] == "bash"
    assert first["correlation_features"][1] == 1.0
    assert second["correlation_features"][1] == 0.0, "the first life's connect must not leak"
    assert first["features"] == rust_features.t1_vector(first)
    assert connect_only["pid"] == 9
    assert "features" not in connect_only
    assert "process_generation" not in connect_only


def test_require_exec_leaves_out_what_never_exec_d(tmp_path: Path) -> None:
    records = rust_features.incarnation_records(_two_lives(tmp_path), require_exec=True)
    assert [(r["pid"], r["process_generation"]) for r in records] == [(7, 1), (7, 2)]


def test_without_a_window_an_incarnation_is_all_its_events(tmp_path: Path) -> None:
    capture = write_jsonl(
        tmp_path / "events.jsonl",
        [wire_exec(5, 0, ["/bin/x"]), wire_connect(5, 500 * S)],
    )
    (windowed,) = rust_features.incarnation_records(capture, window_s=60.0)
    (whole,) = rust_features.incarnation_records(capture, window_s=None)
    assert windowed["correlation_features"][0] == 0.0, "the exec fell out of the 60 s window"
    assert whole["correlation_features"][0] == 1.0


def test_behavior_vectors_cut_one_window_per_period(tmp_path: Path) -> None:
    capture = write_jsonl(
        tmp_path / "events.jsonl",
        [
            wire_exec(3, 0, ["/tmp/dropper"], image_path="/tmp/dropper"),
            wire_file_open(3, 1 * S),
            wire_connect(3, 2 * S),
            wire_connect(3, 120 * S, dport=22),
        ],
    )
    vectors = rust_features.behavior_vectors(capture, window_s=60.0)
    assert list(vectors) == [3]
    first, second = vectors[3]
    assert len(first) == 9
    assert first[:3] == [1.0, 1.0, 1.0]  # has_exec, has_connect, has_filewrite
    assert first[5] == 1.0, "an image under /tmp is a suspicious path (the agent's definition)"
    assert second[:2] == [0.0, 1.0]


def test_the_agents_skip_count_is_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    capture = tmp_path / "events.jsonl"
    capture.write_text(json.dumps(wire_exec(1, 1, ["a"])) + "\n{torn\n", encoding="utf-8")
    with caplog.at_level("INFO", logger="synthaea_ml.rust_features"):
        rust_features.correlation_vectors(capture)
    assert any("1 lines skipped" in r.getMessage() for r in caplog.records)


# --- the binary -------------------------------------------------------------------------


def test_an_unusable_binary_is_named(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(rust_features.AGENT_ENV, str(tmp_path / "missing"))
    with pytest.raises(rust_features.AgentNotFoundError, match="missing"):
        rust_features.agent_binary()


def test_a_failing_op_reports_the_agents_error() -> None:
    with pytest.raises(rust_features.RustFeaturesError, match="exited"):
        rust_features._run(["no-such-op"])
