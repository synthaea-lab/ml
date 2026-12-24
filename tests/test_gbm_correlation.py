"""The supervised correlation model: the exported score matches the fitted model, and a site's
threshold follows the same budget rule as the isolation forest's."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from synthaea_ml.calibration import calibrate_threshold
from synthaea_ml.calibration.calibrate_conformal import calibrate_threshold_from_scores
from synthaea_ml.training import gbm_correlation as g


def _data(seed: int, n: int = 600) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    y = ((X[:, 0] > 0.4) ^ (X[:, 3] < -0.3)).astype(int)
    # Label noise, so the model cannot separate the classes perfectly and benign scores vary.
    flip = rng.random(n) < 0.25
    return X, np.where(flip, 1 - y, y)


def test_from_scores_matches_the_isolation_forest_path() -> None:
    X, _ = _data(1)
    model = IsolationForest(n_estimators=50, random_state=0).fit(X)
    a = calibrate_threshold(model, X, fp_budget=5.0, benign_rate_per_day=1000.0)
    b = calibrate_threshold_from_scores(model.decision_function(X), 5.0, 1000.0)
    assert a.threshold == b.threshold
    assert a.calibration_set_size == b.calibration_set_size == len(X)


def test_export_matches_the_fitted_decision_function(tmp_path) -> None:
    X, y = _data(2)
    model = g.fit(X, y)
    m_star = 0.7
    g.export(model, m_star, tmp_path)
    blob = (tmp_path / "model.onnx").read_bytes()
    expected = -g.K_SCALE * (g.logits(model, X) - m_star)
    np.testing.assert_allclose(g.site_scores(blob, X), expected, atol=1e-5)


def test_site_threshold_flags_the_budgeted_share_of_benign(tmp_path) -> None:
    X, y = _data(3, n=2000)
    model = g.fit(X, y)
    g.export(model, 0.0, tmp_path)
    blob = (tmp_path / "model.onnx").read_bytes()
    benign = X[y == 0]
    # 10 FP per endpoint-day over 1000 events a day: 1 % of the site's benign samples.
    cal = g.site_calibration(
        blob, benign, fp_budget=10.0, benign_rate_per_day=1000.0, conservative=False
    )
    flagged = np.mean(g.site_scores(blob, benign) < cal.threshold)
    assert abs(flagged - 0.01) <= 1.5 / len(benign)
    assert cal.calibration_set_size == len(benign)

    # Conservative default strictly tightens the threshold so out-of-sample FPR stays <= budget.
    cal_safe = g.site_calibration(
        blob, benign, fp_budget=10.0, benign_rate_per_day=1000.0, conservative=True
    )
    assert cal_safe.threshold <= cal.threshold
    assert np.mean(g.site_scores(blob, benign) < cal_safe.threshold) <= 0.01


def test_v2_export_and_metadata_verify_cleanly(tmp_path) -> None:
    import json

    from synthaea_ml.export import verify_onnx
    from synthaea_ml.feature_names import CORRELATION_V2_FEATURE_NAMES

    rng = np.random.default_rng(4)
    X = rng.normal(size=(400, len(CORRELATION_V2_FEATURE_NAMES)))
    y = ((X[:, 0] > 0.3) & (X[:, 27] > 0.0)).astype(int)
    model = g.fit(X, y)
    info = g.export(model, 0.2, tmp_path)
    assert info["n_features"] == len(CORRELATION_V2_FEATURE_NAMES)
    blob = (tmp_path / "model.onnx").read_bytes()
    expected = -g.K_SCALE * (g.logits(model, X) - 0.2)
    np.testing.assert_allclose(g.site_scores(blob, X), expected, atol=1e-5)

    meta_path = g.write_metadata(tmp_path, X[y == 0], threshold=-0.01, llr_max=0.5)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["bounds_policy"] == "clamp"
    assert meta["llr_max"] == 0.5
    assert meta["feature_bounds"]["feature_names"] == CORRELATION_V2_FEATURE_NAMES

    report = verify_onnx.verify(tmp_path / "model.onnx")
    assert all(np.isfinite(report.scores))


def test_aggregate_process_min_scores_takes_lowest_score_per_process() -> None:
    scores = np.array([0.4, -0.1, 0.2, 0.5, -0.3, 0.1])
    pids = ["p1", "p1", "p2", "p3", "p2", "p1"]
    agg = g.aggregate_process_min_scores(scores, pids)
    np.testing.assert_allclose(agg, [-0.1, -0.3, 0.5])


def test_site_calibration_per_process_min_matches_agent_semantics(tmp_path) -> None:
    X, y = _data(5, n=2400)
    model = g.fit(X, y)
    g.export(model, 0.0, tmp_path)
    blob = (tmp_path / "model.onnx").read_bytes()
    benign = X[y == 0]
    # Group every 4 consecutive snapshots into one synthetic process incarnation.
    pids = [i // 4 for i in range(len(benign))]
    n_procs = len(set(pids))

    cal_snap = g.site_calibration(
        blob, benign, fp_budget=10.0, benign_rate_per_day=1000.0, conservative=False
    )
    cal_proc = g.site_calibration(
        blob,
        benign,
        process_ids=pids,
        fp_budget=10.0,
        benign_rate_per_day=1000.0,
        conservative=False,
    )
    assert cal_proc.calibration_set_size == n_procs
    # Minimum-over-snapshots is strictly <= individual snapshots, so the process-level threshold
    # is tighter (lower or equal) than the snapshot-level threshold.
    assert cal_proc.threshold <= cal_snap.threshold

    min_scores = g.aggregate_process_min_scores(g.site_scores(blob, benign), pids)
    flagged_procs = np.mean(min_scores < cal_proc.threshold)
    assert abs(flagged_procs - 0.01) <= 1.5 / n_procs


def test_site_calibration_worst_site_protects_harder_site(tmp_path) -> None:
    X, y = _data(6, n=2400)
    model = g.fit(X, y)
    g.export(model, 0.0, tmp_path)
    blob = (tmp_path / "model.onnx").read_bytes()
    benign = X[y == 0]
    scores = g.site_scores(blob, benign)
    # Split benigns into an "easy" site (upper 75% of scores) and a "hard" site (lower 25%).
    order = np.argsort(scores)
    hard_n = len(benign) // 4
    X_split = benign[order]
    site_ids = ["hard"] * hard_n + ["easy"] * (len(benign) - hard_n)
    pids = list(range(len(benign)))

    cal_pooled = g.site_calibration(
        blob,
        X_split,
        process_ids=pids,
        fp_budget=10.0,
        benign_rate_per_day=1000.0,
        conservative=False,
    )
    cal_worst = g.site_calibration(
        blob,
        X_split,
        process_ids=pids,
        site_ids=site_ids,
        fp_budget=10.0,
        benign_rate_per_day=1000.0,
        conservative=False,
    )
    assert cal_worst.threshold < cal_pooled.threshold
    hard_scores = g.site_scores(blob, X_split[:hard_n])
    assert np.mean(hard_scores < cal_worst.threshold) <= 0.01 + 1.5 / hard_n


def test_augment_adversarial_attacks_expands_only_positives() -> None:
    from synthaea_ml.feature_names import CORRELATION_V2_FEATURE_NAMES

    rng = np.random.default_rng(7)
    X = np.abs(rng.normal(size=(20, len(CORRELATION_V2_FEATURE_NAMES))))
    y = np.array([1, 1, 1] + [0] * 17)
    X_aug, y_aug = g.augment_adversarial_attacks(X, y, seed=0)
    assert len(X_aug) == len(X) + 3 * 4
    assert int((y_aug == 0).sum()) == 17
    assert int((y_aug == 1).sum()) == 3 + 12
    np.testing.assert_array_equal(X_aug[:20], X)


def test_filter_startup_attack_snapshots_drops_zero_signal_attacks_only() -> None:
    from synthaea_ml.feature_names import CORRELATION_V2_FEATURE_NAMES

    idx = {name: i for i, name in enumerate(CORRELATION_V2_FEATURE_NAMES)}
    X = np.zeros((6, len(CORRELATION_V2_FEATURE_NAMES)), dtype=np.float64)
    # Row 0: benign startup-only python3 (must be kept).
    X[0, idx["comm_is_interpreter"]] = 1.0
    X[0, idx["parent_is_shell"]] = 1.0
    X[0, idx["sensitive_path_count"]] = 1.0  # /etc/ld.so.cache at startup
    # Row 1: attack startup-only python3 with no behavioral signal (must be dropped).
    X[1] = X[0]
    # Row 2: attack with only NSS/PAM startup reads (sensitive_path_count == 2, fw <= 1) (dropped).
    X[2] = X[0]
    X[2, idx["sensitive_path_count"]] = 2.0
    X[2, idx["filewrite_count"]] = 1.0
    # Row 3: attack with connect_count > 0 (must be kept).
    X[3] = X[0]
    X[3, idx["connect_count"]] = 1.0
    # Row 4: attack with sensitive_path_count >= 3 (must be kept).
    X[4] = X[0]
    X[4, idx["sensitive_path_count"]] = 3.0
    # Row 5: attack with filewrite_count == 2 alone (must be kept).
    X[5] = X[0]
    X[5, idx["filewrite_count"]] = 2.0

    y = np.array([0, 1, 1, 1, 1, 1])
    X_f, y_f = g.filter_startup_attack_snapshots(X, y)
    assert len(X_f) == 4
    np.testing.assert_array_equal(y_f, [0, 1, 1, 1])
    assert X_f[1, idx["connect_count"]] == 1.0
    assert X_f[2, idx["sensitive_path_count"]] == 3.0
    assert X_f[3, idx["filewrite_count"]] == 2.0

    # v1 (8-feature) width is also supported.
    X_v1 = np.zeros((3, 8), dtype=np.float64)
    X_v1[1, 1] = 1.0  # connect_count
    X_v1[2, 5] = 1.0  # has_full_chain
    np.testing.assert_array_equal(g.has_behavioral_signal(X_v1), [False, True, True])


def test_compute_benign_site_weights_boosts_small_sites_and_normalizes_mean() -> None:
    y = np.array([0] * 100 + [0] * 4 + [1] * 10)
    site_ids = ["large"] * 100 + ["small_dev"] * 4 + ["atk"] * 10
    w = g.compute_benign_site_weights(y, site_ids, power=0.5, max_boost=20.0)
    # Benign mean weight stays 1.0; small site gets strictly higher weight than large site.
    assert abs(float(w[y == 0].mean()) - 1.0) < 1e-9
    assert w[100] > w[0]
    # Attack rows stay at placeholder 1.0 (class weighting is applied in fit()).
    np.testing.assert_allclose(w[y == 1], 1.0)

    # Boosting a small benign site lowers its predicted attack logits vs unweighted fit().
    rng = np.random.default_rng(8)
    X_large = rng.normal(loc=-2.0, scale=0.3, size=(300, 8))
    X_small_ben = rng.normal(loc=1.5, scale=0.2, size=(12, 8))
    X_atk = rng.normal(loc=1.6, scale=0.2, size=(40, 8))
    X_syn = np.vstack([X_large, X_small_ben, X_atk])
    y_syn = np.array([0] * 300 + [0] * 12 + [1] * 40)
    sids = ["large"] * 300 + ["small_dev"] * 12 + ["atk"] * 40

    m_unweighted = g.fit(X_syn, y_syn, seed=0)
    m_weighted = g.fit(X_syn, y_syn, seed=0, site_ids=sids, site_weight_power=1.0)
    assert float(g.logits(m_weighted, X_small_ben).mean()) < float(
        g.logits(m_unweighted, X_small_ben).mean()
    )
