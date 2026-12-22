"""Trains the supervised correlation model (T2, step 2): gradient boosting on the agent's 8 counters.

Why this model: the isolation forest flags 0 % of attack processes at 1 % of benign processes flagged
when the test system differs from the training system (`captures/tools/step2`). The same 8 counters
fed to a supervised model reach 24.5 % (Debian 13 -> Rocky 9) and 10.9 % (Rocky 9 -> Debian 13)
(`issues/t2-etape-2-premiere-tranche-2026-12-14.md`).

Score written to the model (decision-style, as `IsolationForest.decision_function`):

    score(x) = -K * (logit(x) - M_STAR)

so `score < 0` is anomalous, `logit(x) > M_STAR`, and `M_STAR` is the log-odds that flags 1 % of the
benign processes out of fold. `K` keeps the scale of the isolation forest's scores (the belief's
`score_to_llr` slope and cap are unchanged). The exported threshold is therefore 0.

Input: the feature table written by the step-2 extraction (`captures/tools/step2/extract.py`, a pickle
of rows with the 8 counters in `base` and the labels). This is a prototype trainer for the first
slice, not a release pipeline: the registry record it writes says so.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from synthaea_ml.calibration.calibrate_conformal import (
    calibrate_threshold_from_scores,
    compute_feature_bounds,
)
from synthaea_ml.evaluation.mutations.base import Intensity
from synthaea_ml.evaluation.mutations.correlation import (
    BenignNoisePaddingMutator,
    TimeSpreadMutator,
)
from synthaea_ml.evaluation.mutations.prng import LCG
from synthaea_ml.export import additive
from synthaea_ml.feature_names import CORRELATION_FEATURE_NAMES, CORRELATION_V2_FEATURE_NAMES
from synthaea_ml.registry.records import ConformalCalibration

EVENT_COUNT_IDX = 7
MIN_EVENT_COUNT = 3.0
K_SCALE = 0.02  # matches the isolation forest's decision scale (about +/-0.2 around the boundary)
TARGET_FPR = 0.01  # benign processes flagged out of fold
N_FOLDS = 5
LEARNING_RATE = 0.05
N_ESTIMATORS = 150
MAX_DEPTH = 4
MIN_SAMPLES_LEAF = 25
MAX_FEATURES = "sqrt"
POS_WEIGHT_SCALE = 0.10  # dampens 1:1 class up-weighting to tighten the upper benign score tail
SUBSAMPLE = 0.8
SITE_WEIGHT_POWER = 0.5
MAX_SITE_BOOST = 20.0

_V2_IDX = {name: i for i, name in enumerate(CORRELATION_V2_FEATURE_NAMES)}
_V1_IDX = {name: i for i, name in enumerate(CORRELATION_FEATURE_NAMES)}


def has_behavioral_signal(X: np.ndarray) -> np.ndarray:
    """Boolean mask of snapshots exhibiting at least one behavioral signal beyond process startup.

    Early `snapshots-v2` rows taken at `event_count = 3..6` right after `exec` + shared-library
    and NSS/PAM reads (e.g. `/etc/ld.so.cache` + `/etc/passwd`, giving `sensitive_path_count = 2`
    and `filewrite_count <= 1`) contain no behavioral attack evidence yet. Filtering those
    startup-only rows out of the attack class prevents the GBM from learning that launching an
    interpreter or reading standard system files from a shell is itself malicious.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {arr.shape}")
    width = arr.shape[1]
    if width == len(CORRELATION_V2_FEATURE_NAMES):
        mask = (
            (arr[:, _V2_IDX["connect_count"]] > 0.0)
            | (arr[:, _V2_IDX["filewrite_count"]] >= 2.0)
            | (arr[:, _V2_IDX["udp_send_count"]] > 0.0)
            | (arr[:, _V2_IDX["dns_query_count"]] > 0.0)
            | (arr[:, _V2_IDX["img_in_tmp"]] > 0.0)
            | (arr[:, _V2_IDX["paths_in_tmp_count"]] > 0.0)
            | (arr[:, _V2_IDX["hidden_file_count"]] > 0.0)
            | (arr[:, _V2_IDX["parent_is_webserver"]] > 0.0)
            | (arr[:, _V2_IDX["sensitive_path_count"]] >= 3.0)
        )
        return np.asarray(mask, dtype=bool)
    if width == len(CORRELATION_FEATURE_NAMES):
        mask = (
            (arr[:, _V1_IDX["connect_count"]] > 0.0)
            | (arr[:, _V1_IDX["filewrite_count"]] > 0.0)
            | (arr[:, _V1_IDX["has_full_chain"]] > 0.0)
        )
        return np.asarray(mask, dtype=bool)
    raise ValueError(f"unsupported correlation feature width: {width}")


def filter_startup_attack_snapshots(
    X: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Drops zero-signal startup snapshots from the attack class while keeping all benign rows."""
    arr_x = np.asarray(X, dtype=np.float64)
    arr_y = np.asarray(y)
    if len(arr_x) != len(arr_y):
        raise ValueError(f"X length ({len(arr_x)}) must match y length ({len(arr_y)})")
    keep = (arr_y == 0) | has_behavioral_signal(arr_x)
    return arr_x[keep], arr_y[keep]


def compute_benign_site_weights(
    y: np.ndarray,
    site_ids: Sequence[Hashable],
    *,
    power: float = SITE_WEIGHT_POWER,
    max_boost: float = MAX_SITE_BOOST,
) -> np.ndarray:
    """Computes per-row benign weights balanced across sites (mean 1.0 over benign rows).

    Prevents small interactive/dev-CI benign captures from being drowned out by large
    background-daemon captures. Positive rows (`y == 1`) receive placeholder weight `1.0`
    so callers can apply class weighting independently.
    """
    arr_y = np.asarray(y)
    if len(arr_y) != len(site_ids):
        raise ValueError(f"site_ids length ({len(site_ids)}) must match y length ({len(arr_y)})")
    if power < 0.0 or not math.isfinite(power):
        raise ValueError(f"power must be finite and >= 0, got {power}")
    if max_boost < 1.0 or not math.isfinite(max_boost):
        raise ValueError(f"max_boost must be finite and >= 1, got {max_boost}")

    weights = np.ones(len(arr_y), dtype=np.float64)
    ben_indices = np.flatnonzero(arr_y == 0)
    if len(ben_indices) == 0 or power == 0.0:
        return weights

    counts: dict[Hashable, int] = {}
    for idx in ben_indices:
        sid = site_ids[int(idx)]
        counts[sid] = counts.get(sid, 0) + 1
    median_count = float(np.median(list(counts.values())))
    ben_w = np.array(
        [
            min(max_boost, (median_count / counts[site_ids[int(idx)]]) ** power)
            for idx in ben_indices
        ],
        dtype=np.float64,
    )
    mean_w = float(ben_w.mean())
    if mean_w > 0.0:
        ben_w = ben_w / mean_w
    weights[ben_indices] = ben_w
    return weights


@dataclass(frozen=True)
class Dataset:
    """Labelled correlation feature matrix and fold-grouping metadata."""

    X: np.ndarray  # (n, d) float64, the agent's correlation features
    y: np.ndarray  # 1 = attack, 0 = benign; tree processes are excluded
    groups: list[str]  # scenario name for attacks, source+2-minute block for benign
    sources: list[str]


def load_dataset(pickle_path: Path) -> Dataset:
    """Rows with a scored-window vector and at least MIN_EVENT_COUNT events, labelled benign or attack."""
    with pickle_path.open("rb") as fh:
        rows = pickle.load(fh)  # noqa: S301 — local prototype extraction pickle
    X, y, groups, sources = [], [], [], []
    for r in rows:
        if r["base"] is None or r["label"] not in ("benign", "bg", "attack"):
            continue
        vec = np.asarray(r["base"], dtype=np.float64)
        if vec[EVENT_COUNT_IDX] < MIN_EVENT_COUNT:
            continue
        X.append(vec)
        is_attack = r["label"] == "attack"
        y.append(int(is_attack))
        if is_attack:
            groups.append(f"scn:{r['scenario']}")
        else:
            groups.append(f"{r['source']}:{r['first_ts'] // (120 * 10**9)}")
        sources.append(r["source"])
    return Dataset(np.vstack(X), np.asarray(y), groups, sources)


def fold_of(groups: list[str], salt: int = 0, k: int = N_FOLDS) -> np.ndarray:
    """A scenario, or a benign 2-minute block, always lands in the same fold (no leakage across runs)."""
    return np.asarray(
        [
            int.from_bytes(hashlib.sha256(f"{salt}:{g}".encode()).digest()[:8], "big") % k
            for g in groups
        ]
    )


def augment_adversarial_attacks(
    X: np.ndarray,
    y: np.ndarray,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Augments attack (`y == 1`) rows with benign-noise-padded and time-spread variants.

    Leaves benign rows (`y == 0`) untouched. Because `fit()` computes `base_ratio = n_neg / n_pos`,
    total positive class weight stays balanced against benign traffic while hardening the trees
    against `benign_noise_padding` and `time_spread` evasion.
    """
    atk_idx = np.flatnonzero(y == 1)
    if len(atk_idx) == 0:
        return X, y
    noise_mut = BenignNoisePaddingMutator()
    spread_mut = TimeSpreadMutator()
    rng = LCG(seed=seed)
    extra_rows: list[list[float]] = []
    for idx in atk_idx:
        rec = {"correlation_features": X[idx].tolist()}
        for intensity in (Intensity.LIGHT, Intensity.MEDIUM, Intensity.HEAVY):
            extra_rows.append(noise_mut.mutate(rec, intensity, rng)["correlation_features"])
        extra_rows.append(spread_mut.mutate(rec, Intensity.MEDIUM, rng)["correlation_features"])
    X_aug = np.vstack([X, np.asarray(extra_rows, dtype=np.float64)])
    y_aug = np.concatenate([y, np.ones(len(extra_rows), dtype=y.dtype)])
    return X_aug, y_aug


def fit(  # noqa: PLR0913
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    *,
    pos_weight_scale: float = POS_WEIGHT_SCALE,
    site_ids: Sequence[Hashable] | None = None,
    site_weight_power: float = SITE_WEIGHT_POWER,
    max_site_boost: float = MAX_SITE_BOOST,
) -> GradientBoostingClassifier:
    """Precision-oriented log-loss boosting with leaf, feature, and subsampling regularization."""
    base_ratio = (y == 0).sum() / max((y == 1).sum(), 1)
    pos_weight = max(1.0, base_ratio * pos_weight_scale)
    if site_ids is not None:
        ben_w = compute_benign_site_weights(
            y, site_ids, power=site_weight_power, max_boost=max_site_boost
        )
        w = np.where(y == 1, pos_weight, ben_w)
    else:
        w = np.where(y == 1, pos_weight, 1.0)
    min_leaf = min(MIN_SAMPLES_LEAF, max(1, int((y == 1).sum()) // 5))
    model = GradientBoostingClassifier(
        n_estimators=N_ESTIMATORS,
        learning_rate=LEARNING_RATE,
        max_depth=MAX_DEPTH,
        min_samples_leaf=min_leaf,
        max_features=MAX_FEATURES,
        subsample=SUBSAMPLE,
        random_state=seed,
    )
    return model.fit(X, y, sample_weight=w)


def logits(model: GradientBoostingClassifier, X: np.ndarray) -> np.ndarray:
    """The raw log-odds of the attack class (the model's own `decision_function`)."""
    return np.asarray(model.decision_function(X), dtype=np.float64)


def out_of_fold_benign_logits(
    ds: Dataset,
    *,
    balance_sites: bool = False,
) -> np.ndarray:
    """Benign log-odds from models that never saw that benign block: the honest calibration sample."""
    folds = fold_of(ds.groups)
    out = []
    for k in range(N_FOLDS):
        tr, te = folds != k, folds == k
        tr_sites = (
            [s for s, keep in zip(ds.sources, tr, strict=True) if keep] if balance_sites else None
        )
        model = fit(ds.X[tr], ds.y[tr], site_ids=tr_sites)
        benign_te = te & (ds.y == 0)
        out.append(logits(model, ds.X[benign_te]))
    return np.concatenate(out)


def m_star(oof_benign_logits: np.ndarray) -> float:
    """The log-odds above which 1 % of out-of-fold benign processes are flagged."""
    return float(np.quantile(oof_benign_logits, 1.0 - TARGET_FPR))


def export(
    model: GradientBoostingClassifier,
    m: float,
    out_dir: Path,
    n_features: int | None = None,
) -> dict[str, int | float]:
    """Writes `model.onnx` for the agent. Returns the numbers the metadata and the record carry."""
    width = int(n_features if n_features is not None else model.n_features_in_)
    lr = model.learning_rate
    trees = [
        additive.tree_spec_from_sklearn(est[0].tree_, lambda v: -K_SCALE * lr * float(v))
        for est in model.estimators_
    ]
    # Starting log-odds of the boost: raw score minus the scaled trees' sum, read at any input.
    probe = np.zeros((1, width))
    tree_sum = sum(lr * float(est[0].predict(probe)[0]) for est in model.estimators_)
    f0 = float(logits(model, probe)[0]) - tree_sum
    offset = -K_SCALE * (f0 - m)
    blob = additive.additive_onnx(trees, offset, width)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.onnx").write_bytes(blob)
    return {"n_trees": len(trees), "n_features": width, "offset": offset, "f0": f0, "m_star": m}


def write_metadata(  # noqa: PLR0913
    out_dir: Path,
    X_benign: np.ndarray,
    *,
    threshold: float = 0.0,
    bounds_policy: str = "clamp",
    llr_gain: float = 20.0,
    llr_max: float = 0.5,
    llr_min: float = -0.25,
) -> Path:
    """Writes `model_metadata.json` for a correlation GBM (v1 8-feature or v2 31-feature)."""
    width = X_benign.shape[1]
    if width == len(CORRELATION_FEATURE_NAMES):
        names = CORRELATION_FEATURE_NAMES
    elif width == len(CORRELATION_V2_FEATURE_NAMES):
        names = CORRELATION_V2_FEATURE_NAMES
    else:
        raise ValueError(f"unsupported correlation feature width: {width}")
    bounds = compute_feature_bounds(X_benign, names)
    meta = {
        "threshold": float(threshold),
        "bounds_policy": bounds_policy,
        "llr_gain": float(llr_gain),
        "llr_max": float(llr_max),
        "llr_min": float(llr_min),
        "feature_bounds": {
            "feature_names": bounds.feature_names,
            "min_values": bounds.min_values,
            "max_values": bounds.max_values,
        },
    }
    path = out_dir / "model_metadata.json"
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return path


def site_scores(onnx_bytes: bytes, X_benign: np.ndarray) -> np.ndarray:
    """The scores the agent computes for a site's benign windows, from the exported model itself."""
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    return np.asarray(
        sess.run(["scores"], {"X": np.asarray(X_benign, dtype=np.float32)})[0],
        dtype=np.float64,
    ).ravel()


def conservative_fp_budget(
    fp_budget: float,
    benign_rate_per_day: float,
    n_samples: int,
    *,
    z: float = 1.96,
) -> float:
    """Lowers `fp_budget` by a finite-sample safety margin so block-correlated site captures
    do not overshoot their target FPR out of sample."""
    if n_samples <= 0 or benign_rate_per_day <= 0:
        return fp_budget
    alpha = min(max(fp_budget / benign_rate_per_day, 1e-6), 0.5)
    # Effective independent sample size accounts for temporal correlation within captures.
    n_eff = max(50.0, n_samples / 8.0)
    margin = z * math.sqrt(alpha * (1.0 - alpha) / n_eff)
    alpha_safe = max(alpha * 0.25, alpha - margin)
    return alpha_safe * benign_rate_per_day


def aggregate_process_min_scores(
    scores: np.ndarray,
    process_ids: Sequence[Hashable],
) -> np.ndarray:
    """Reduces per-snapshot scores to one score per process: the lowest (most anomalous) score.

    Matches the agent's runtime semantics: a process incarnation is flagged if *any* scored
    snapshot falls below `threshold`, so its effective decision score is `min(scores)` over its
    snapshots.
    """
    flat = np.asarray(scores, dtype=np.float64).ravel()
    if len(flat) != len(process_ids):
        raise ValueError(
            f"scores length ({len(flat)}) must match process_ids length ({len(process_ids)})"
        )
    if len(flat) == 0:
        return np.empty(0, dtype=np.float64)
    min_by_proc: dict[Hashable, float] = {}
    for pid, score in zip(process_ids, flat, strict=True):
        val = float(score)
        prev = min_by_proc.get(pid)
        if prev is None or val < prev:
            min_by_proc[pid] = val
    return np.fromiter(min_by_proc.values(), dtype=np.float64, count=len(min_by_proc))


def site_calibration(  # noqa: PLR0913
    onnx_bytes: bytes,
    X_benign: np.ndarray,
    *,
    process_ids: Sequence[Hashable] | None = None,
    site_ids: Sequence[Hashable] | None = None,
    fp_budget: float = 5.0,
    benign_rate_per_day: float = 1000.0,
    conservative: bool = True,
) -> ConformalCalibration:
    """The site's threshold: the same budget rule as the isolation forest (`calibrate_threshold`).

    `fp_budget` 5 per endpoint per day over 1000 benign events a day is 0.5 % of the site's benign
    samples flagged. When `process_ids` is provided, snapshots are first aggregated to the minimum
    score per process incarnation so the calibrated threshold enforces the FP budget at the process
    level (matching the agent's `ML_BEHAVIOR` / belief semantics). When `site_ids` is also provided
    for a multi-site combined model, each site is calibrated independently and the strictest
    (lowest) threshold is returned so an easy site cannot dilute a harder site's FP budget. When
    `conservative=True` (default), applies a finite-sample safety margin so out-of-sample FPR stays
    at or below the target budget. The threshold is written as the metadata `threshold` of the
    site's copy of the model; the ONNX graph itself is not changed, so one model serves every site.
    """
    scores = site_scores(onnx_bytes, X_benign)
    if site_ids is not None:
        if len(site_ids) != len(scores):
            raise ValueError(
                f"site_ids length ({len(site_ids)}) must match X_benign rows ({len(scores)})"
            )
        if process_ids is not None and len(process_ids) != len(scores):
            raise ValueError(
                f"process_ids length ({len(process_ids)}) must match X_benign rows ({len(scores)})"
            )
        by_site: dict[Hashable, list[int]] = {}
        for idx, sid in enumerate(site_ids):
            by_site.setdefault(sid, []).append(idx)
        worst: ConformalCalibration | None = None
        for indices in by_site.values():
            site_sc = scores[indices]
            if process_ids is not None:
                site_pids = [process_ids[i] for i in indices]
                site_sc = aggregate_process_min_scores(site_sc, site_pids)
            eff = (
                conservative_fp_budget(fp_budget, benign_rate_per_day, len(site_sc))
                if conservative
                else fp_budget
            )
            cal = calibrate_threshold_from_scores(site_sc, eff, benign_rate_per_day)
            if worst is None or cal.threshold < worst.threshold:
                worst = cal
        if worst is None:
            raise ValueError("site_ids must not be empty")
        return worst

    if process_ids is not None:
        scores = aggregate_process_min_scores(scores, process_ids)
    effective_budget = (
        conservative_fp_budget(fp_budget, benign_rate_per_day, len(scores))
        if conservative
        else fp_budget
    )
    return calibrate_threshold_from_scores(scores, effective_budget, benign_rate_per_day)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for training and exporting the supervised correlation GBM."""
    import argparse

    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("rows", type=Path, help="pickle written by captures/tools/step2/extract.py")
    ap.add_argument(
        "out",
        type=Path,
        help="registry directory to write, e.g. registry/correlation-gbm-linux/0.1.0",
    )
    args = ap.parse_args(argv)
    ds = load_dataset(args.rows)
    print("rows", len(ds.y), "attack", int(ds.y.sum()), "benign", int((ds.y == 0).sum()))  # noqa: T201
    oof = out_of_fold_benign_logits(ds)
    m = m_star(oof)
    print("M_STAR (1% benign out of fold)", m)  # noqa: T201
    final = fit(ds.X, ds.y)
    info = export(final, m, args.out)
    print(json.dumps(info, indent=1))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
