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
