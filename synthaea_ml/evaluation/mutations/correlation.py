"""T2 mutators: cheap evasions of the per-process behavioral signal.

They rewrite the correlation vector of one process (`record["correlation_features"]`, in
`features.correlation.FEATURE_NAMES` order) the way an attacker could by doing less, or doing
it differently, inside the window. Each result stays a vector the extractor can produce:
`event_count` loses the events that were removed, `has_full_chain` is recomputed and the
distinct destinations never exceed the connections that remain.
"""

from collections.abc import Mapping
from typing import Any

from synthaea_ml.feature_names import CORRELATION_FEATURE_NAMES as FEATURE_NAMES

from .base import Intensity, Mutator
from .prng import LCG

_ACTIONS = ("spawn_count", "connect_count", "filewrite_count")
_UNIQUES = ("unique_daddr_count", "unique_dport_count")


def _vector(record: dict[str, Any]) -> dict[str, float]:
    features = record.get("correlation_features")
    if features is None or len(features) != len(FEATURE_NAMES):
        raise ValueError("record has no correlation vector")
    return dict(zip(FEATURE_NAMES, features, strict=True))


def _record(record: dict[str, Any], vector: Mapping[str, float]) -> dict[str, Any]:
    return {**record, "correlation_features": [float(vector[name]) for name in FEATURE_NAMES]}


def _keeping(vector: dict[str, float], percent: int) -> dict[str, float]:
    """The vector with `percent` of each action count left, rounded up: an action the process
    performs still happens at least once."""
    out = dict(vector)
    for name in _ACTIONS:
        out[name] = float(-(-int(vector[name]) * percent // 100))
        out["event_count"] -= vector[name] - out[name]
    if out["connect_count"] < vector["connect_count"]:
        for name in _UNIQUES:
            out[name] = min(out[name], out["connect_count"])
    return out


class TimeSpreadMutator(Mutator):
    """Spread the activity over time: the window sees a fraction of it over the same span,
    so counts and per-second rates fall together."""

    _PERCENT = {Intensity.LIGHT: 50, Intensity.MEDIUM: 25, Intensity.HEAVY: 12}

    def mutate(self, record: dict[str, Any], intensity: Intensity, rng: LCG) -> dict[str, Any]:
        """See `Mutator.mutate`."""
        del rng  # deterministic
        vector = _vector(record)
        percent = self._PERCENT[intensity]
        out = _keeping(vector, percent)
        # The other events (opens without write intent, flows) thin out the same way.
        other = vector["event_count"] - sum(vector[name] for name in _ACTIONS)
        out["event_count"] -= other - float(-(-int(other) * percent // 100))
        return _record(record, out)

    def mutation_class_name(self) -> str:
        """The name recorded on the card."""
        return "time_spread"


class FewerDestinationsMutator(Mutator):
    """Talk to fewer distinct addresses and ports with as many connections."""

    def mutate(self, record: dict[str, Any], intensity: Intensity, rng: LCG) -> dict[str, Any]:
        """See `Mutator.mutate`."""
        del rng  # deterministic
        vector = _vector(record)
        for name in _UNIQUES:
            count = int(vector[name])
            if count > 1:
                vector[name] = {
                    Intensity.LIGHT: count - 1,
                    Intensity.MEDIUM: (count + 1) // 2,
                    Intensity.HEAVY: 1,
                }[intensity]
        return _record(record, vector)

    def mutation_class_name(self) -> str:
        """The name recorded on the card."""
        return "fewer_destinations"


class BreakChainMutator(Mutator):
    """Break the spawn + connect + file write chain by moving the rarest of the three to
    another process. The choice (the PRNG settles ties) is the same at every intensity in
    cost, so there is nothing to scale."""

    def mutate(self, record: dict[str, Any], intensity: Intensity, rng: LCG) -> dict[str, Any]:
        """See `Mutator.mutate`."""
        del intensity
        vector = _vector(record)
        if not all(vector[name] >= 1 for name in _ACTIONS):
            return _record(record, vector)
        fewest = min(vector[name] for name in _ACTIONS)
        dropped = rng.choice([name for name in _ACTIONS if vector[name] == fewest])
        vector["event_count"] -= vector[dropped]
        vector[dropped] = 0.0
        vector["has_full_chain"] = 0.0
        if dropped == "connect_count":
            for name in _UNIQUES:
                vector[name] = 0.0
        return _record(record, vector)

    def mutation_class_name(self) -> str:
        """The name recorded on the card."""
        return "break_chain"


class LowerCountsMutator(Mutator):
    """Do less: fewer child processes, connections and file writes."""

    _PERCENT = {Intensity.LIGHT: 75, Intensity.MEDIUM: 50, Intensity.HEAVY: 25}

    def mutate(self, record: dict[str, Any], intensity: Intensity, rng: LCG) -> dict[str, Any]:
        """See `Mutator.mutate`."""
        del rng  # deterministic
        return _record(record, _keeping(_vector(record), self._PERCENT[intensity]))

    def mutation_class_name(self) -> str:
        """The name recorded on the card."""
        return "lower_counts"


ALL_T2_MUTATORS: tuple[Mutator, ...] = (
    TimeSpreadMutator(),
    FewerDestinationsMutator(),
    BreakChainMutator(),
    LowerCountsMutator(),
)
