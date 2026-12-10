"""`synthaea_ml.rust_features` (the agent's extractors) against the Python ones it replaces.

Needs an agent binary (`$SYNTHAEA_AGENT` or `agent` on the PATH) built with `ml-features`; the
tests skip without one. They are the check that the two sides give the same numbers while both
exist: the f64 Python values and the f32 Rust ones agree to 1e-4 relative.
"""

from pathlib import Path

import pytest
from helpers import read_golden_jsonl

from synthaea_ml import rust_features
from synthaea_ml.data.aggregate_correlation import load_events, vectors_by_pid
from synthaea_ml.features.cmdline import extract_features

FIXTURES = Path(__file__).resolve().parent / "fixtures"
S = 1_000_000_000

try:
    rust_features.agent_binary()
    HAVE_AGENT = True
except rust_features.AgentNotFoundError:
    HAVE_AGENT = False

pytestmark = pytest.mark.skipif(not HAVE_AGENT, reason="no agent binary (SYNTHAEA_AGENT)")


def test_cmdline_features_match_the_python_extractor() -> None:
    rows = read_golden_jsonl(FIXTURES / "features_golden.jsonl")
    cmdlines = [r["cmdline"] for r in rows]
    got = rust_features.cmdline_features(cmdlines)
    assert len(got) == len(cmdlines) >= 20
    for cmd, vec in zip(cmdlines, got, strict=True):
        assert vec == pytest.approx(extract_features(cmd), rel=1e-4, abs=1e-6), repr(cmd)


def test_cmdline_features_of_nothing_is_nothing() -> None:
    assert rust_features.cmdline_features([]) == []


def test_correlation_vectors_match_the_python_aggregator() -> None:
    capture = FIXTURES / "capture_events.jsonl"
    want = vectors_by_pid(load_events(capture), 60 * S, 1)
    got = rust_features.correlation_vectors(capture)
    assert [v["pid"] for v in got] == [v["pid"] for v in want]
    assert len(got) >= 4
    for g, w in zip(got, want, strict=True):
        assert g["feature_names"] == w["feature_names"]
        assert g["features"] == pytest.approx(w["features"], rel=1e-4, abs=1e-6)


def test_min_events_drops_small_processes() -> None:
    capture = FIXTURES / "capture_events.jsonl"
    assert len(rust_features.correlation_vectors(capture, min_events=10_000)) == 0


def test_a_missing_capture_is_an_error_naming_the_file(tmp_path: Path) -> None:
    with pytest.raises(rust_features.RustFeaturesError, match="nope.jsonl"):
        rust_features.correlation_vectors(tmp_path / "nope.jsonl")


def test_an_unusable_binary_is_named(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(rust_features.AGENT_ENV, str(tmp_path / "missing"))
    with pytest.raises(rust_features.AgentNotFoundError, match="missing"):
        rust_features.agent_binary()
