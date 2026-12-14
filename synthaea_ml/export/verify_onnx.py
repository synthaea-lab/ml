"""Verifies an exported ONNX model behaves sanely under `onnxruntime` before it ships —
the validation bridge between the training entry points (scikit-learn) and the agent's
inference (`ort` in crates/ml).

The training scripts already assert ONNX-vs-scikit-learn parity at export time (they
still hold the fitted estimator). This runs on a registry model with no estimator in
hand, so it checks the properties the agent relies on regardless of how the model was
produced:

- the model exposes a ``scores`` output;
- every score is finite (no NaN/inf reaching the correlator's belief update);
- inference is deterministic (same input, same output — twice);
- when the model also emits ``label``, its sign agrees with ``scores`` (``label == -1``
  iff ``score < 0``), the contract `IsolationForest.predict` guarantees.

## Provenance (release gate)

In addition to the ONNX-runtime checks above, each registry version directory is
required to carry a `model_record.json` recording the datasets it was trained on and
the scenario replays and robustness cards that validated it (see
`synthaea_ml.registry.training_record`, rule 3 of `ml/README.md`).
When present, `verify_training_record` is called: every referenced baseline must
still exist under `ml/datasets/baselines/` and still hash to the value the record
locked, and every scenario yaml a replay or a robustness card references must still exist
under `scenarios/` in the synthaea-lab/scenarios sibling checkout and still hash to the
value the record locked.

Pre-#44 legacy entries (`cmdline-iforest-{linux,windows}/0.1.0/`) predate the
record concept and have no `model_record.json`. In interactive/dev mode they pass
with a warning. In strict mode, they fail — that is what release CI runs. Toggle
with the `SYNTHAEA_STRICT_PROVENANCE=1` environment variable so the CLI stays
compatible.

Renamed from `training.json` to `model_record.json` in the model-record design (schema v2 bump
carried the widening from dataset-only binding to dataset+replay binding).

Every model is verified and each failure reported; the exit status is non-zero when any
model failed.

Usage: python -m synthaea_ml.export.verify_onnx [model.onnx ...]
Defaults to every `model.onnx` under ml/registry/.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from synthaea_ml import siblings
from synthaea_ml.data.sanity_samples import (
    CORRELATION_SANITY_SAMPLES,
    LINUX_SANITY_SAMPLES,
    WINDOWS_SANITY_SAMPLES,
)
from synthaea_ml.feature_names import (
    CMDLINE_FEATURE_NAMES,
    CORRELATION_FEATURE_NAMES,
    CORRELATION_V2_FEATURE_NAMES,
)
from synthaea_ml.registry.codec import load_training_record
from synthaea_ml.registry.layout import MODEL_RECORD_FILENAME
from synthaea_ml.registry.provenance import verify_training_record
from synthaea_ml.rust_features import cmdline_features

REGISTRY = Path(__file__).resolve().parents[2] / "registry"
BASELINES = Path(__file__).resolve().parents[2] / "datasets" / "baselines"

_STRICT_PROVENANCE_ENV = "SYNTHAEA_STRICT_PROVENANCE"

_PLATFORM_SAMPLES: dict[str, dict[str, str]] = {
    "linux": LINUX_SANITY_SAMPLES,
    "windows": WINDOWS_SANITY_SAMPLES,
}

# A model carries its tier in its input width, so the sanity samples are chosen by arity, not
# by the registry family name. The T0 cmdline scorer takes command lines (platform-specific);
# the T2 correlation scorer takes behavioral vectors (platform-independent).
CMDLINE_ARITY = len(CMDLINE_FEATURE_NAMES)
CORRELATION_ARITY = len(CORRELATION_FEATURE_NAMES)
CORRELATION_V2_ARITY = len(CORRELATION_V2_FEATURE_NAMES)


class VerificationError(Exception):
    """A shipped model failed a property the agent depends on."""


@dataclass(frozen=True)
class VerificationReport:
    """What `verify` checked on one model: its signature and the score of each sanity sample,
    in the order of `samples`."""

    model_path: Path
    input_name: str
    output_names: list[str]
    samples: dict[str, str]
    scores: list[float]


def _platform_from_training_record(model_dir: Path) -> str | None:
    """Read the platform a model was trained on off its `model_record.json`, if any.

    `DatasetVersion.name` follows `default_dataset_name`'s
    `<platform>__<workload_label>__<host_id>__<date>` convention — the platform
    is its first component. Returns `None` when there's no model record
    (pre-#44 legacy entry) or its platform isn't one we have sanity samples for.
    """
    if not (model_dir / MODEL_RECORD_FILENAME).exists():
        return None
    record = load_training_record(model_dir)
    if not record.dataset_versions:
        return None
    platform = record.dataset_versions[0].name.split("__", 1)[0]
    return platform if platform in _PLATFORM_SAMPLES else None


def _platform_from_model_dir(model_dir: Path) -> str | None:
    """Fall back to the registry family directory name, e.g.
    `cmdline-iforest-linux/0.1.0` -> `"linux"`. Brittle (a naming convention,
    not data) but it is what every pre-#44 legacy entry has to go on."""
    family = model_dir.parent.name
    for platform in _PLATFORM_SAMPLES:
        if family.endswith(f"-{platform}"):
            return platform
    return None


def sanity_samples_for(model_dir: Path) -> dict[str, str]:
    """Pick the sanity-check command lines matching the platform `model_dir` targets.

    Prefers the model record's dataset platform (works once every registry
    entry has a `model_record.json`, see #44); falls back to the registry
    directory naming convention for legacy entries that predate it.
    Deliberately does not default to either platform's samples when both
    signals are inconclusive — silently scoring a model against the wrong
    platform's samples is exactly the bug this function exists to fix.

    Raises:
        VerificationError: If neither the model record nor the directory
            name resolves to a known platform.
    """
    platform = _platform_from_training_record(model_dir) or _platform_from_model_dir(model_dir)
    if platform is None:
        raise VerificationError(
            f"{model_dir}: cannot determine platform (no {MODEL_RECORD_FILENAME} "
            f"dataset platform, and directory name doesn't end in "
            f"-{'/-'.join(_PLATFORM_SAMPLES)})"
        )
    return _PLATFORM_SAMPLES[platform]


def sanity_matrix_for(model_dir: Path, input_arity: int) -> tuple[dict[str, str], np.ndarray]:
    """The sanity samples and their feature matrix for a model of width `input_arity`.

    A cmdline (T0) model scores the platform's sanity command lines, extracted here so the
    ONNX path sees the same vectors the trainer did. A correlation (T2) model scores the
    behavioral vectors directly, no extractor involved. The returned dict maps each sample's
    label to a human description of it, for the report.

    Raises:
        VerificationError: when no sanity samples are defined for `input_arity`, or (cmdline
            only) when the model's platform cannot be determined.
    """
    if input_arity == CORRELATION_ARITY:
        samples = {label: repr(vector) for label, vector in CORRELATION_SANITY_SAMPLES.items()}
        feats = np.array(list(CORRELATION_SANITY_SAMPLES.values()), dtype=np.float32)
        return samples, feats
    if input_arity == CORRELATION_V2_ARITY:
        pad = [0.0] * (CORRELATION_V2_ARITY - CORRELATION_ARITY)
        padded = {label: [*vector, *pad] for label, vector in CORRELATION_SANITY_SAMPLES.items()}
        samples = {label: repr(vector[:CORRELATION_ARITY]) for label, vector in padded.items()}
        feats = np.array(list(padded.values()), dtype=np.float32)
        return samples, feats
    if input_arity == CMDLINE_ARITY:
        samples = sanity_samples_for(model_dir)
        feats = np.array(cmdline_features(list(samples.values())), dtype=np.float32)
        return samples, feats
    raise VerificationError(
        f"{model_dir}: no sanity samples for a {input_arity}-feature model "
        f"(known: {CMDLINE_ARITY} cmdline, {CORRELATION_ARITY} correlation, "
        f"{CORRELATION_V2_ARITY} correlation_v2)"
    )


def _input_arity(model_path: Path, model_input: ort.NodeArg) -> int:
    """The number of features the model takes, from the last dimension of its input shape.

    skl2onnx emits a `[N, features]` input with a concrete feature count; the batch dimension
    may be symbolic, but the feature width is not.

    Raises:
        VerificationError: when the input is not 2-D or its feature width is not a fixed int.
    """
    shape = model_input.shape
    if len(shape) != 2 or not isinstance(shape[1], int):
        raise VerificationError(
            f"{model_path}: expected a 2-D input with a fixed feature width, got shape {shape}"
        )
    return shape[1]


def verify(model_path: Path) -> VerificationReport:
    """Check the properties the agent relies on (see the module docstring).

    Raises:
        VerificationError: On the first property the model breaks.
    """
    session = ort.InferenceSession(str(model_path))
    model_input = session.get_inputs()[0]
    input_name = model_input.name
    output_names = [o.name for o in session.get_outputs()]
    if "scores" not in output_names:
        raise VerificationError(f"{model_path}: no 'scores' output (got {output_names})")

    samples, feats = sanity_matrix_for(model_path.parent, _input_arity(model_path, model_input))
    run1 = dict(zip(output_names, session.run(None, {input_name: feats}), strict=True))
    run2 = dict(zip(output_names, session.run(None, {input_name: feats}), strict=True))

    scores = np.asarray(run1["scores"]).reshape(-1)
    if not np.all(np.isfinite(scores)):
        raise VerificationError(f"{model_path}: non-finite score(s): {scores}")

    if not np.array_equal(scores, np.asarray(run2["scores"]).reshape(-1)):
        raise VerificationError(f"{model_path}: inference is not deterministic")

    if "label" in run1:
        labels = np.asarray(run1["label"]).reshape(-1)
        anomalous_label = labels == -1
        anomalous_score = scores < 0
        if not np.array_equal(anomalous_label, anomalous_score):
            raise VerificationError(
                f"{model_path}: label/score sign disagree — "
                f"labels={labels.tolist()} scores={scores.round(4).tolist()}"
            )

    return VerificationReport(
        model_path=model_path,
        input_name=input_name,
        output_names=output_names,
        samples=samples,
        scores=[float(score) for score in scores],
    )


def print_report(report: VerificationReport) -> None:
    """Print what `verify` found on one model that passed."""
    print(f"{report.model_path}: input {report.input_name}, outputs {report.output_names}")
    for label, score in zip(report.samples, report.scores, strict=True):
        verdict = "ANOMALY" if score < 0 else "normal"
        print(f"  {label}: score={score:+.4f} -> {verdict}")
    print(f"  ok: {len(report.scores)} samples, finite, deterministic, label/score consistent")


def verify_provenance(
    model_dir: Path,
    baselines_root: Path,
    scenarios_root: Path,
    *,
    strict: bool,
) -> None:
    """Check the model record next to a registry model matches the baselines and
    scenario yamls on disk.

    A model_dir without `model_record.json` is a pre-#44 legacy entry: passes
    with a warning in interactive mode, fails in strict mode. When
    `model_record.json` is present, `verify_training_record` re-checks every
    referenced baseline (existence, manifest verify, sample_sha256 match) and
    every referenced scenario replay (yaml existence, yaml sha256 match,
    passed re-computation) — the release gate the model-record design mandates — and every
    robustness card's yaml (existence, yaml sha256 match).

    Raises:
        VerificationError: In strict mode when no `model_record.json` is
            found, or whenever `verify_training_record` raises.
    """
    model_record = model_dir / MODEL_RECORD_FILENAME
    if not model_record.exists():
        msg = (
            f"{model_dir}: no {MODEL_RECORD_FILENAME} — pre-#44 legacy entry, "
            f"provenance not verified"
        )
        if strict:
            raise VerificationError(msg)
        print(f"WARN {msg}", file=sys.stderr)
        return

    try:
        verify_training_record(model_dir, baselines_root, scenarios_root)
    except (FileNotFoundError, ValueError) as e:
        # The two exceptions the release gate exists to raise, funneled through
        # our own type so main()'s single except clause catches them.
        raise VerificationError(f"{model_dir}: provenance check failed — {e}") from e
    print(f"  provenance: ok ({MODEL_RECORD_FILENAME} + baselines + scenarios match)")


def _is_strict_provenance() -> bool:
    return os.environ.get(_STRICT_PROVENANCE_ENV, "").lower() in ("1", "true", "yes")


def parse_args(argv: Sequence[str] | None = None) -> list[Path]:
    """The models to verify from `argv` (the process's arguments when `None`); empty when none
    is given."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "models", type=Path, nargs="*", help="model.onnx files (default: the whole registry)"
    )
    models: list[Path] = parser.parse_args(argv).models
    return models


def run(models: Sequence[Path]) -> int:
    """Verify each of `models`, or every registry model when it is empty; returns the exit
    status, 1 when there is nothing to verify or a model failed."""
    targets = list(models) or sorted(REGISTRY.glob("*/*/model.onnx"))
    if not targets:
        print(
            f"no model.onnx found under {REGISTRY} and none given on the command line",
            file=sys.stderr,
        )
        return 1
    strict = _is_strict_provenance()
    # Scenarios live in the sibling `scenarios` repo (the model-record design: replays bind to their source
    # yaml by content hash). Resolved here, not at import, so `SYNTHAEA_ROOT` is read when the
    # command runs.
    scenarios = siblings.scenario_sidecars()
    failures = 0
    for model in targets:
        try:
            print_report(verify(model))
            verify_provenance(model.parent, BASELINES, scenarios, strict=strict)
        except VerificationError as e:
            print(f"FAIL {e}", file=sys.stderr)
            failures += 1
    if failures:
        print(f"{failures}/{len(targets)} model(s) failed verification", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Verify the models the command line `argv` names; returns the exit status."""
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
