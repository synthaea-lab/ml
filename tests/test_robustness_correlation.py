"""T2 robustness: the correlation-vector mutators and the T2 evaluation path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from helpers import wire_connect, write_jsonl

from synthaea_ml.evaluation.mutations.base import Intensity, Mutator
from synthaea_ml.evaluation.mutations.correlation import ALL_T2_MUTATORS, ALL_T2_V2_MUTATORS
from synthaea_ml.evaluation.mutations.prng import LCG
from synthaea_ml.evaluation.robustness import run_robustness_evaluation
from synthaea_ml.feature_names import (
    CORRELATION_FEATURE_NAMES as FEATURE_NAMES,
)
from synthaea_ml.feature_names import (
    CORRELATION_V2_FEATURE_NAMES as FEATURE_NAMES_V2,
)

_SCENARIO = """name: t2_scenario
platform: linux
script: t2.sh
simulates: T2 robustness test
expected_detections:
  - technique: "T1105"
    rule: transfer
    min_count: 1
    tolerance: 0
"""

_VECTOR = [2.0, 8.0, 5.0, 4.0, 3.0, 1.0, 12.0, 20.0]


class _CountModel:
    """Anomalous in proportion to the event count."""

    def decision_function(self, rows: list[list[float]]) -> np.ndarray:
        return np.array([0.5 - 0.1 * row[-1] for row in rows])


@pytest.mark.parametrize("mutator", ALL_T2_MUTATORS, ids=lambda m: m.mutation_class_name())
def test_heavier_mutations_never_add_activity(mutator: Mutator) -> None:
    record = {"correlation_features": list(_VECTOR)}
    previous = _VECTOR
    for intensity in (Intensity.LIGHT, Intensity.MEDIUM, Intensity.HEAVY):
        vector = mutator.mutate(record, intensity, LCG(seed=1))["correlation_features"]
        assert all(now <= before for now, before in zip(vector, previous, strict=True))
        named = dict(zip(FEATURE_NAMES, vector, strict=True))
        actions = [named[n] for n in ("spawn_count", "connect_count", "filewrite_count")]
        assert named["has_full_chain"] == float(all(actions))
        assert named["unique_daddr_count"] <= named["connect_count"]
        assert named["event_count"] >= sum(actions)
        previous = vector
    assert record["correlation_features"] == _VECTOR, "the original is untouched"


def test_t2_scores_one_vector_per_process_over_the_agent_gate(tmp_path: Path) -> None:
    scenario = tmp_path / "t2.yaml"
    scenario.write_text(_SCENARIO, encoding="utf-8")
    events = [wire_connect(7, i, daddr="203.0.113.9", dport=443) for i in range(8)]
    events.append(wire_connect(8, 0, daddr="203.0.113.9", dport=443))  # one event: under the gate
    card = run_robustness_evaluation(
        model=_CountModel(),
        scenario_yaml=scenario,
        tier="T2",
        events_source=write_jsonl(tmp_path / "events.jsonl", events),
    )
    assert len(card.mutation_results) == 3 * len(ALL_T2_MUTATORS)
    assert card.escape_rate > 0


def test_t2_has_no_synthetic_fallback(tmp_path: Path) -> None:
    scenario = tmp_path / "t2.yaml"
    scenario.write_text(_SCENARIO, encoding="utf-8")
    with pytest.raises(ValueError, match="events source"):
        run_robustness_evaluation(model=_CountModel(), scenario_yaml=scenario, tier="T2")


@pytest.mark.parametrize("mutator", ALL_T2_V2_MUTATORS, ids=lambda m: m.mutation_class_name())
def test_v2_mutators_preserve_width_and_derived_invariants(mutator: Mutator) -> None:
    vec = [0.0] * len(FEATURE_NAMES_V2)
    vec[: len(_VECTOR)] = _VECTOR
    vec[FEATURE_NAMES_V2.index("external_dest_count")] = 3.0
    vec[FEATURE_NAMES_V2.index("event_rate_per_s")] = 20.0 / 12.0
    record = {"correlation_features": list(vec)}
    for intensity in (Intensity.LIGHT, Intensity.MEDIUM, Intensity.HEAVY):
        out = mutator.mutate(record, intensity, LCG(seed=7))["correlation_features"]
        assert len(out) == len(FEATURE_NAMES_V2)
        named = dict(zip(FEATURE_NAMES_V2, out, strict=True))
        assert named["external_dest_count"] <= named["unique_daddr_count"]
        assert named["event_rate_per_s"] == pytest.approx(
            named["event_count"] / max(named["span_s"], 1.0)
        )
