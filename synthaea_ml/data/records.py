"""The record shapes the data and feature modules pass around, as `TypedDict`s.

They only annotate: a record is still a plain `dict` at run time, so building, reading and
serializing one is unchanged and nothing here is validated.
"""

from __future__ import annotations

from typing import TypedDict


class CorrelationVector(TypedDict):
    """One row of the correlation dataset: the feature vector of one pid's window."""

    pid: int
    features: list[float]
    feature_names: list[str]
