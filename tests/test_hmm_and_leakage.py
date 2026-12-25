"""Tests for LeakageFreeGaussianHMM across state counts and train-only scaling."""

from __future__ import annotations

import numpy as np
import pytest

from src.hmm.model import LeakageFreeGaussianHMM


@pytest.mark.parametrize("n_states", [2, 4, 6, 8])
def test_hmm_fit_and_posterior_shapes_without_test_leakage(n_states):
    rng = np.random.default_rng(42)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(60, 53)).astype(np.float32)
    X_test = rng.normal(loc=5.0, scale=2.0, size=(20, 53)).astype(np.float32)
    train_lengths = [20, 20, 20]
    test_lengths = [10, 10]

    hmm_model = LeakageFreeGaussianHMM(n_components=n_states, n_iter=30, random_state=42, scale_features=True)
    hmm_model.fit(X_train, lengths_train=train_lengths)

    assert hmm_model.scaler is not None
    scaler_mean_before = hmm_model.scaler.mean_.copy()
    hmm_means_before = hmm_model.model.means_.copy()

    post_tr = hmm_model.predict_posteriors(X_train, lengths=train_lengths)
    post_te = hmm_model.predict_posteriors(X_test, lengths=test_lengths)

    assert post_tr.shape == (60, n_states)
    assert post_te.shape == (20, n_states)
    assert np.allclose(post_tr.sum(axis=1), 1.0, atol=1e-4)
    assert np.allclose(post_te.sum(axis=1), 1.0, atol=1e-4)

    # Evaluating test set must NEVER mutate scaler or HMM parameters
    assert np.allclose(hmm_model.scaler.mean_, scaler_mean_before)
    assert np.allclose(hmm_model.model.means_, hmm_means_before)


def test_hmm_raises_on_sequence_length_mismatch():
    X = np.zeros((10, 53), dtype=np.float32)
    hmm_model = LeakageFreeGaussianHMM(n_components=4)
    with pytest.raises(ValueError, match="Sum of sequence lengths"):
        hmm_model.fit(X, lengths_train=[4, 4])
