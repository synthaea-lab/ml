"""ONNX export of an additive tree ensemble (gradient boosting), in the layout the agent scores.

The agent reads the ensemble's trees and the constant around them back out of the graph and sums
the leaves; it runs no ONNX runtime (`crates/ml/src/forest`). This module writes the one shape it
accepts for an additive model:

- input `X`: float, `[N, n_features]`, columns in the order of `features.correlation.FEATURE_NAMES`;
- one `TreeEnsembleRegressor` (domain `ai.onnx.ml`) holding every tree, `aggregate_function=SUM`,
  `base_values=[offset]`, `post_transform=NONE`, its output named `scores`;
- nothing else: no `Gather`, no `Neg`/`Pow` (those belong to the isolation forest), no `label`.

So `scores = offset + sum over trees of leaf weight`, a decision-style score: negative is
anomalous, the same convention as `IsolationForest.decision_function`. The caller chooses the
weights and the offset (see `synthaea_ml/training/gbm_correlation.py`); this module only writes them.

Split rule: `x[feature] <= threshold` goes to the true child (`BRANCH_LEQ`), as in scikit-learn.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from onnx import TensorProto, checker, helper

# The ONNX ai.onnx.ml opset the agent's parser reads (`TreeEnsembleRegressor` at version 3).
ML_OPSET = 3
MAIN_OPSET = 17
IR_VERSION = 8


@dataclass(frozen=True)
class TreeSpec:
    """One tree in scikit-learn's array layout, with the leaf weights already scaled.

    `left`/`right` are child indices (`-1` at a leaf), `feature`/`threshold` the split, and
    `weight` the value a leaf adds to the score (ignored at inner nodes). Node 0 is the root.
    """

    left: np.ndarray
    right: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    weight: np.ndarray


def tree_spec_from_sklearn(tree: Any, weight_of_value: Callable[[Any], float]) -> TreeSpec:
    """Builds a `TreeSpec` from a fitted scikit-learn `tree_`.

    `weight_of_value` maps a leaf's raw `tree_.value` (shape `(n_nodes, n_outputs, ...)`, one
    scalar per node here) to the weight the exported leaf carries: for a gradient-boosting tree
    that is `learning_rate * value`, times whatever scale the caller applies to the score.
    """
    value = np.asarray(tree.value).reshape(tree.node_count, -1)[:, 0]
    return TreeSpec(
        left=np.asarray(tree.children_left, dtype=np.int64),
        right=np.asarray(tree.children_right, dtype=np.int64),
        feature=np.asarray(tree.feature, dtype=np.int64),
        threshold=np.asarray(tree.threshold, dtype=np.float64),
        weight=np.asarray([weight_of_value(v) for v in value], dtype=np.float64),
    )


def additive_onnx(trees: Sequence[TreeSpec], offset: float, n_features: int) -> bytes:
    """The serialized ONNX model whose `scores` output is `offset + sum of leaf weights`."""
    if not trees:
        raise ValueError("an additive ensemble needs at least one tree")
    nodes_treeids: list[int] = []
    nodes_nodeids: list[int] = []
    nodes_featureids: list[int] = []
    nodes_values: list[float] = []
    nodes_modes: list[bytes] = []
    nodes_truenodeids: list[int] = []
    nodes_falsenodeids: list[int] = []
    nodes_missing: list[int] = []
    target_treeids: list[int] = []
    target_nodeids: list[int] = []
    target_ids: list[int] = []
    target_weights: list[float] = []

    for t, tree in enumerate(trees):
        if len(tree.left) == 0:
            raise ValueError(f"tree {t}: no nodes")
        for n in range(len(tree.left)):
            nodes_treeids.append(t)
            nodes_nodeids.append(n)
            nodes_missing.append(0)
            if tree.left[n] == -1:
                nodes_featureids.append(0)
                nodes_values.append(0.0)
                nodes_modes.append(b"LEAF")
                nodes_truenodeids.append(0)
                nodes_falsenodeids.append(0)
                target_treeids.append(t)
                target_nodeids.append(n)
                target_ids.append(0)
                target_weights.append(float(tree.weight[n]))
            else:
                nodes_featureids.append(int(tree.feature[n]))
                nodes_values.append(float(np.float32(tree.threshold[n])))
                nodes_modes.append(b"BRANCH_LEQ")
                nodes_truenodeids.append(int(tree.left[n]))
                nodes_falsenodeids.append(int(tree.right[n]))

    node = helper.make_node(
        "TreeEnsembleRegressor",
        inputs=["X"],
        outputs=["scores"],
        domain="ai.onnx.ml",
        n_targets=1,
        aggregate_function="SUM",
        base_values=[float(offset)],
        post_transform="NONE",
        nodes_treeids=nodes_treeids,
        nodes_nodeids=nodes_nodeids,
        nodes_featureids=nodes_featureids,
        nodes_values=nodes_values,
        nodes_modes=nodes_modes,
        nodes_truenodeids=nodes_truenodeids,
        nodes_falsenodeids=nodes_falsenodeids,
        nodes_missing_value_tracks_true=nodes_missing,
        target_treeids=target_treeids,
        target_nodeids=target_nodeids,
        target_ids=target_ids,
        target_weights=target_weights,
    )
    graph = helper.make_graph(
        [node],
        "additive_correlation",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, n_features])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [None, 1])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", MAIN_OPSET),
            helper.make_opsetid("ai.onnx.ml", ML_OPSET),
        ],
        producer_name="synthaea_ml",
    )
    model.ir_version = IR_VERSION
    checker.check_model(model)
    return bytes(model.SerializeToString())


def reference_scores(trees: Sequence[TreeSpec], offset: float, X: np.ndarray) -> np.ndarray:
    """The score the exported graph must produce, computed in numpy (the parity reference)."""
    X = np.asarray(X, dtype=np.float32)
    out = np.full(len(X), float(offset), dtype=np.float64)
    for tree in trees:
        idx = np.zeros(len(X), dtype=np.int64)
        while True:
            inner = tree.left[idx] != -1
            if not inner.any():
                break
            go_left = X[np.arange(len(X)), tree.feature[idx]] <= tree.threshold[idx].astype(
                np.float32
            )
            nxt = np.where(go_left, tree.left[idx], tree.right[idx])
            idx = np.where(inner, nxt, idx)
        out += tree.weight[idx]
    return out
