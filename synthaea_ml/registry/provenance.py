"""Re-verify a model record against on-disk state: the release gate's insertion point.

The gate does not retrain, replay or re-run the robustness evaluation; it checks that
every dataset and scenario the record binds (through its scenario replays and its
robustness cards) still hashes to the value the record locked, and that each cached
``passed`` agrees with a re-computation of the passing criterion.
"""

from __future__ import annotations

from pathlib import Path

from synthaea_ml.data.manifest import (
    BEHAVIOR_CAPTURE_FILENAME,
    CORRELATION_DATASET_FILENAME,
    DEFAULT_BASELINE_FILENAME,
    MANIFEST_FILENAME,
    load_manifest,
    verify_manifest,
)
from synthaea_ml.hashing import sha256_file
from synthaea_ml.registry.codec import load_training_record
from synthaea_ml.registry.dataset_binding import default_dataset_name
from synthaea_ml.registry.records import (
    DatasetVersion,
    RobustnessCard,
    ScenarioReplayResult,
    compute_passed,
)
from synthaea_ml.siblings import find_sidecar


def verify_training_record(
    model_dir: Path,
    baselines_root: Path,
    scenarios_root: Path,
) -> None:
    """Re-verify every ``DatasetVersion``, every ``ScenarioReplayResult`` and
    every ``RobustnessCard`` in the model record against on-disk state.

    The release gate calls this before shipping a model. Three families of
    checks:

    * **Dataset provenance** (schema v1 semantics, unchanged): each dataset
      version's ``baseline_sha256`` and ``sample_count`` must still match the
      on-disk baseline's current manifest. Baseline moved → fail. Baseline
      mutated → fail.
    * **Scenario replay provenance** (schema v2): each replay's
      ``scenario_yaml_sha256`` must still match the scenario's sidecar (see
      ``find_sidecar``), and the recorded ``passed`` value must agree with a
      re-computation of the passing criterion (catches a mutated cache).
    * **Robustness card provenance**: each card's ``scenario_yaml_sha256`` must
      still match that sidecar, so a card computed against a stale scenario set
      fails (issue #48).

    Args:
        model_dir: The registry version directory.
        baselines_root: The parent directory holding baselines by name, e.g.
            ``ml/datasets/baselines/``. Each ``DatasetVersion.name`` is looked
            up as ``baselines_root/<name>/``.
        scenarios_root: The directory holding scenario yaml sidecars, e.g.
            ``<root>/scenarios/scenarios/``. Each replay's and each card's
            ``scenario_name`` is looked up there with ``find_sidecar``.

    Raises:
        FileNotFoundError: If the model record itself, any referenced
            baseline directory or its manifest, or any referenced scenario
            yaml, is missing.
        ValueError: If a referenced baseline's current hash or sample count
            no longer matches what the record locked, or a referenced
            scenario yaml's current hash or a cached ``passed`` no longer
            matches.
    """
    record = load_training_record(model_dir)
    for dataset_version in record.dataset_versions:
        verify_dataset_version(dataset_version, baselines_root)
    for replay in record.scenario_replays:
        verify_scenario_replay(replay, scenarios_root)
    for card in record.robustness_cards:
        verify_robustness_card(card, scenarios_root)


def verify_dataset_version(dataset_version: DatasetVersion, baselines_root: Path) -> None:
    """Re-verify one ``DatasetVersion`` against its baseline directory (see
    ``locate_baseline_dir``): its baseline must still match its manifest, and the manifest
    must still carry the hash and sample count the record locked.

    Raises:
        FileNotFoundError: If the baseline directory, its samples file or its manifest
            is missing.
        ValueError: If two directories claim the dataset's name, the baseline no longer
            matches its manifest, or the manifest's hash or sample count no longer matches
            the record.
    """
    baseline_dir = locate_baseline_dir(dataset_version.name, baselines_root)
    baseline_filename = _baseline_filename(baseline_dir)
    verify_manifest(baseline_dir, baseline_filename=baseline_filename)
    current = load_manifest(baseline_dir)
    if current.sample_sha256 != dataset_version.baseline_sha256:
        raise ValueError(
            f"dataset {dataset_version.name!r} hash mismatch: "
            f"training record locked {dataset_version.baseline_sha256}, "
            f"current baseline is {current.sample_sha256}"
        )
    if current.sample_count != dataset_version.sample_count:
        raise ValueError(
            f"dataset {dataset_version.name!r} sample_count mismatch: "
            f"training record locked {dataset_version.sample_count}, "
            f"current baseline has {current.sample_count}"
        )


def locate_baseline_dir(dataset_name: str, baselines_root: Path) -> Path:
    """The directory under ``baselines_root`` holding the dataset a record names.

    A directory claims the dataset when it is named after it or when its manifest derives
    that name (``default_dataset_name``): a record names a dataset after its manifest, and
    the committed baselines keep their capture-session directory names
    (``linux-wsl2-solkapc-2026-09-09``, #47). Exactly one directory may claim it; the
    exact name gets no precedence, so a second claimant is never silently ignored.

    Raises:
        FileNotFoundError: If no directory claims the dataset.
        ValueError: If several directories claim it, so the record does not say which one it
            was trained on, or if a sibling's manifest cannot be read (the gate fails closed
            rather than skip a directory that might be the one).
    """
    claimants = _directories_claiming(dataset_name, baselines_root)
    if not claimants:
        raise FileNotFoundError(f"dataset {dataset_name!r} not found under {baselines_root}")
    if len(claimants) > 1:
        names = ", ".join(claimant.name for claimant in claimants)
        raise ValueError(f"dataset {dataset_name!r} is ambiguous under {baselines_root}: {names}")
    return claimants[0]


def _directories_claiming(dataset_name: str, baselines_root: Path) -> list[Path]:
    if not baselines_root.is_dir():
        return []
    return [
        candidate
        for candidate in sorted(baselines_root.iterdir())
        if candidate.is_dir()
        and (candidate.name == dataset_name or _manifest_derives(candidate, dataset_name))
    ]


def _manifest_derives(candidate: Path, dataset_name: str) -> bool:
    """True when ``candidate``'s manifest derives ``dataset_name``; False without a manifest.

    Raises:
        ValueError: If the manifest exists but cannot be read, naming the directory.
    """
    if not (candidate / MANIFEST_FILENAME).is_file():
        return False
    try:
        return default_dataset_name(candidate) == dataset_name
    except (ValueError, KeyError) as error:
        raise ValueError(
            f"cannot look up dataset {dataset_name!r}: the manifest in {candidate} "
            f"is unreadable ({error!r})"
        ) from error


def _baseline_filename(baseline_dir: Path) -> str:
    """The samples file inside ``baseline_dir``. A T1 behavior dataset is a raw agent
    capture named ``events.jsonl`` (#617), a correlation-scorer dataset is
    ``correlation_train.jsonl``; every other dataset is ``baseline.jsonl``.

    Raises:
        FileNotFoundError: If neither file is present.
    """
    candidates = (
        DEFAULT_BASELINE_FILENAME,
        BEHAVIOR_CAPTURE_FILENAME,
        CORRELATION_DATASET_FILENAME,
    )
    for filename in candidates:
        if (baseline_dir / filename).exists():
            return filename
    raise FileNotFoundError(
        f"baseline missing inside {baseline_dir}: expected {DEFAULT_BASELINE_FILENAME}, "
        f"{BEHAVIOR_CAPTURE_FILENAME} or {CORRELATION_DATASET_FILENAME}"
    )


def verify_scenario_replay(
    replay: ScenarioReplayResult,
    scenarios_root: Path,
) -> None:
    """Re-verify one ``ScenarioReplayResult`` against on-disk state.

    Two checks:

    * ``scenario_yaml_sha256`` matches the current content hash of the
      scenario's sidecar under ``scenarios_root``.
    * Re-computing the passing criterion from the recorded
      ``expected_detections`` and ``observed_detections`` agrees with the
      cached ``passed`` field (a mutated cache is caught).

    The gate does *not* re-run the scenario; it verifies the record's
    self-consistency and its binding to the source yaml.

    Raises:
        FileNotFoundError: If the source yaml is missing.
        ValueError: If the yaml hash or the re-computed ``passed`` disagrees
            with the recorded value.
    """
    _verify_scenario_yaml_hash(
        replay.scenario_name, replay.scenario_yaml_sha256, scenarios_root, bound_by="replay"
    )
    recomputed = compute_passed(replay.expected_detections, replay.observed_detections)
    if recomputed != replay.passed:
        raise ValueError(
            f"scenario {replay.scenario_name!r} passed field mutated: "
            f"cached {replay.passed}, re-computed {recomputed}"
        )


def verify_robustness_card(card: RobustnessCard, scenarios_root: Path) -> None:
    """Re-verify one ``RobustnessCard``'s binding to its source yaml: its
    ``scenario_yaml_sha256`` must match the current content hash of the
    scenario's sidecar under ``scenarios_root``.

    The gate does *not* re-run the evaluation; a card measured against a scenario
    that has since changed no longer describes the shipped scenario set.

    Raises:
        FileNotFoundError: If the source yaml is missing.
        ValueError: If the yaml hash disagrees with the one the card locked.
    """
    _verify_scenario_yaml_hash(
        card.scenario_name, card.scenario_yaml_sha256, scenarios_root, bound_by="robustness card"
    )


def _verify_scenario_yaml_hash(
    scenario_name: str, locked_sha256: str, scenarios_root: Path, *, bound_by: str
) -> None:
    """Check the sidecar of ``scenario_name`` exists under ``scenarios_root`` and still
    hashes to ``locked_sha256``, the value the record entry named by ``bound_by`` locked.

    Raises:
        FileNotFoundError: If the yaml is missing.
        ValueError: If its current hash differs from ``locked_sha256``, or the name has more
            than one sidecar.
    """
    yaml_path = find_sidecar(scenarios_root, scenario_name)
    if not yaml_path.exists():
        raise FileNotFoundError(
            f"scenario yaml {yaml_path} missing — cannot verify {bound_by} for {scenario_name!r}"
        )
    current_hash = sha256_file(yaml_path)
    if current_hash != locked_sha256:
        raise ValueError(
            f"scenario {scenario_name!r} yaml hash mismatch: "
            f"{bound_by} locked {locked_sha256}, "
            f"current yaml is {current_hash}"
        )
