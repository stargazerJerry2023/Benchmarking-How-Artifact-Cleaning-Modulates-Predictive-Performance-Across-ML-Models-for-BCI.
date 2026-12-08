"""Tests for the classifiers and alignment step, using synthetic trials."""
import numpy as np

from advanced_signal_processing import (
    SpatioTemporalTangentSpace,
    euclidean_align,
    make_filterbank_spatial,
    score_subject,
)
from baseline_signal_processing import score_subject_original
from conftest import make_two_class_trials


def test_euclidean_align_makes_mean_covariance_identity(two_class_trials):
    X, _ = two_class_trials
    aligned = euclidean_align(X)
    mean_cov = np.mean([np.cov(x) for x in aligned], axis=0)
    np.testing.assert_allclose(mean_cov, np.eye(X.shape[1]), atol=1e-6)


def test_tangent_space_feature_size():
    X, y = make_two_class_trials(n_channels=5)
    Xb = np.stack([X, X], axis=1)  # two frequency bands
    ts = SpatioTemporalTangentSpace(band_idx=(0, 1), delay=0).fit(Xb, y)
    # one upper triangle of a 5x5 covariance per band: 2 * 15
    assert ts.transform(Xb).shape == (len(y), 2 * 15)

    ts_delay = SpatioTemporalTangentSpace(band_idx=(0,), delay=4).fit(Xb, y)
    # delay embedding doubles the channels: 10x10 -> 55 features
    assert ts_delay.transform(Xb).shape == (len(y), 55)


def test_filterbank_model_separates_easy_classes():
    X, y = make_two_class_trials()
    Xb = np.stack([X] * 5, axis=1)  # pipeline expects 5 bands
    train, test = slice(0, 40), slice(40, None)
    model = make_filterbank_spatial().fit(Xb[train], y[train])
    assert (model.predict(Xb[test]) == y[test]).mean() >= 0.9


def test_filterbank_model_is_near_chance_on_noise():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((80, 5, 6, 320))
    y = np.repeat([0, 1], 40)
    acc = score_subject(X, y, None, None, use_exec=False)
    assert 0.3 <= acc <= 0.7


def test_advanced_score_subject_in_range():
    X, y = make_two_class_trials()
    Xb = np.stack([X] * 5, axis=1)
    acc = score_subject(Xb, y, None, None, use_exec=False)
    assert 0.9 <= acc <= 1.0


def test_baseline_csp_lda_separates_easy_classes():
    X, y = make_two_class_trials(n_channels=3)
    assert score_subject_original(X, y) >= 0.9


def test_pooled_lda_from_stats_matches_easy_separation():
    from transfer_learning_experiment import class_stats, lda_from_stats
    rng = np.random.default_rng(0)
    F = rng.standard_normal((400, 50)); y = rng.integers(0, 2, 400); F[y == 1, :3] += 1.5
    w, b = lda_from_stats(class_stats(F, y))
    assert ((F @ w + b > 0) == y).mean() >= 0.85


def test_pooled_evaluation_has_no_leak_on_noise():
    """With pure noise, pooling other subjects must not lift accuracy above chance."""
    from transfer_learning_experiment import evaluate
    rng = np.random.default_rng(2)
    data = [(s, {"c": (rng.standard_normal((44, 30)), np.repeat([0, 1], 22))}, None)
            for s in range(20)]
    sc = evaluate(data, "c", use_exec=False, pooled=True)
    assert 40 <= sc.mean() <= 60
