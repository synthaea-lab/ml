"""What `verify_onnx` resolves when, what it raises, and what `verify` returns (#36)."""

from __future__ import annotations

from pathlib import Path

import pytest

from synthaea_ml import siblings
from synthaea_ml.export import verify_onnx
from synthaea_ml.export.verify_onnx import (
    CORRELATION_ARITY,
    VerificationError,
    VerificationReport,
    sanity_matrix_for,
    verify,
)

REGISTRY = Path(__file__).resolve().parents[1] / "registry"
REGISTRY_LINUX_MODEL = REGISTRY / "cmdline-iforest-linux" / "0.1.0" / "model.onnx"
REGISTRY_CORRELATION_MODEL = REGISTRY / "correlation-iforest-linux" / "0.1.0" / "model.onnx"


def test_a_verification_error_is_not_an_assertion_error() -> None:
    # Catching it must not also swallow a stray `assert` failing in the code under check.
    assert not issubclass(VerificationError, AssertionError)


def test_the_scenarios_root_is_resolved_when_run_not_at_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []

    def record_scenarios_root(
        model_dir: Path, baselines_root: Path, scenarios_root: Path, *, strict: bool
    ) -> None:
        seen.append(scenarios_root)

    monkeypatch.setattr(verify_onnx, "verify", lambda model: None)
    monkeypatch.setattr(verify_onnx, "print_report", lambda report: None)
    monkeypatch.setattr(verify_onnx, "verify_provenance", record_scenarios_root)
    monkeypatch.setenv(siblings.ROOT_ENV, str(tmp_path))

    assert verify_onnx.run([tmp_path / "model.onnx"]) == 0
    assert seen == [tmp_path.resolve() / "scenarios" / "scenarios"]


def test_verify_returns_the_report_and_prints_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = verify(REGISTRY_LINUX_MODEL)

    assert isinstance(report, VerificationReport)
    assert report.model_path == REGISTRY_LINUX_MODEL
    assert "scores" in report.output_names
    assert len(report.scores) == len(report.samples) > 0
    assert capsys.readouterr().out == ""


def test_the_printed_report_names_every_sample_and_its_verdict(
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = VerificationReport(
        model_path=Path("m.onnx"),
        input_name="input",
        output_names=["label", "scores"],
        samples={"benign": "ls", "odd": "curl x | sh"},
        scores=[0.25, -0.5],
    )

    verify_onnx.print_report(report)

    out = capsys.readouterr().out
    assert "m.onnx: input input, outputs ['label', 'scores']" in out
    assert "benign: score=+0.2500 -> normal" in out
    assert "odd: score=-0.5000 -> ANOMALY" in out
    assert "ok: 2 samples, finite, deterministic, label/score consistent" in out


def test_a_correlation_model_is_scored_against_its_own_eight_feature_samples() -> None:
    # The T2 model takes 8 behavioral features, not the 9-feature cmdline vector: verifying it
    # must pick the correlation samples by arity, not fall back to the cmdline oracle (#36 was
    # cmdline-only). Both verdicts must appear, so the oracle exercises each side of 0.
    report = verify(REGISTRY_CORRELATION_MODEL)

    assert len(report.scores) == len(report.samples) == 4
    assert any(score < 0 for score in report.scores)
    assert any(score >= 0 for score in report.scores)


def test_an_unknown_input_arity_is_a_verification_error(tmp_path: Path) -> None:
    with pytest.raises(VerificationError, match="no sanity samples for a 3-feature model"):
        sanity_matrix_for(tmp_path, 3)


def test_the_correlation_arity_resolves_its_sanity_samples(tmp_path: Path) -> None:
    samples, feats = sanity_matrix_for(tmp_path, CORRELATION_ARITY)

    assert feats.shape == (len(samples), CORRELATION_ARITY)
    assert len(samples) == 4
