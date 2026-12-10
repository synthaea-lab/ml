"""The bad-line policy of each `data/` reader.

The baseline reader raises, and the capture converter warns and goes on (`iter_jsonl`). The
captures the features are computed from are read by the agent (`agent ml-features`): it skips a
line that is not an event, keeps a line with bytes that are not UTF-8 (replaced), and reports
the count on stderr, which `rust_features` logs. Changing one of these is a decision of its own,
not a side effect.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from helpers import wire_exec

from synthaea_ml.data import aggregate_correlation, behavior_dataset, capture_to_baseline
from synthaea_ml.data.baselines import load_cmdlines


def _exec(pid: int, ts_ns: int, argv: list[str]) -> str:
    return json.dumps(wire_exec(pid, ts_ns, argv))


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_baseline_reader_raises_on_an_invalid_line(tmp_path: Path) -> None:
    _write(tmp_path / "baseline.jsonl", [json.dumps({"argv": ["id"]}), "{not json"])

    with pytest.raises(ValueError, match="line 2 invalid"):
        load_cmdlines(tmp_path, "linux")


def test_capture_reader_skips_invalid_lines_and_logs_the_count(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    capture = _write(
        tmp_path / "events.jsonl",
        [_exec(1, 10, ["id"]), "{torn", "[1, 2]", "", _exec(2, 20, ["ls"])],
    )

    with caplog.at_level(logging.INFO):
        records = behavior_dataset.load_records(capture)
    assert [r["pid"] for r in records] == [1, 2]
    assert any("2 lines skipped" in r.getMessage() for r in caplog.records)


def test_capture_reader_replaces_undecodable_bytes(tmp_path: Path) -> None:
    capture = tmp_path / "events.jsonl"
    capture.write_bytes(_exec(1, 10, ["a\u00e9"]).encode().replace(b"\\u00e9", b"\xff") + b"\n")

    records = behavior_dataset.load_records(capture)
    assert [r["argv"] for r in records] == [["a\ufffd"]]


def test_capture_reader_requires_the_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="capture not found"):
        behavior_dataset.load_records(tmp_path / "events.jsonl")


def test_correlation_aggregator_skips_invalid_lines(tmp_path: Path) -> None:
    capture = _write(
        tmp_path / "events.jsonl",
        [_exec(1, 10, ["id"]), "{torn", "[1, 2]", _exec(2, 20, ["ls"])],
    )
    out = tmp_path / "correlation.jsonl"

    assert aggregate_correlation.main(["--events", str(capture), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["pid"] for r in rows] == [1, 2]


def test_correlation_aggregator_exits_when_the_capture_is_missing(tmp_path: Path) -> None:
    out = tmp_path / "correlation.jsonl"
    assert (
        aggregate_correlation.main(["--events", str(tmp_path / "no.jsonl"), "--out", str(out)]) == 1
    )
    assert not out.exists()


def test_capture_converter_warns_skips_and_dedupes(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    capture = _write(
        tmp_path / "events.jsonl",
        [
            _exec(1, 10, ["id"]),
            "{torn",
            json.dumps({"type": "connect", "meta": {"pid": 1, "timestamp_ns": 11}}),
            _exec(2, 20, ["ls", "-la"]),
            _exec(3, 30, ["id"]),
        ],
    )
    out = tmp_path / "out" / "baseline.jsonl"
    with caplog.at_level(logging.WARNING):
        assert capture_to_baseline.main([str(capture), "--out", str(out)]) == 0

    assert out.read_text(encoding="utf-8").splitlines() == [
        json.dumps({"argv": ["id"]}),
        json.dumps({"argv": ["ls", "-la"]}),
    ]
    assert [r.getMessage().split(" invalid:")[0] for r in caplog.records] == [f"{capture} line 2"]
    assert "4 records read, 3 exec events, 2 unique command lines" in capsys.readouterr().out


def test_capture_converter_exits_when_the_capture_is_missing(tmp_path: Path) -> None:
    assert capture_to_baseline.main([str(tmp_path / "absent.jsonl")]) == 1
