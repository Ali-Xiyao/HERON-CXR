"""Verify held-out patient calibration, confidence ranking, and paired resampling."""

import numpy as np

from evaluation.posterior import (
    aurc, aurc_oracle, crossfit_temperature, ece_fixed_bins, fit_temperature,
    selective_macro_f1, softmax,
)
from evaluation.resampling import Clustering, paired_patient_bootstrap


def test_out_of_fold_temperature_excludes_the_entire_patient():
    rng = np.random.default_rng(17)
    patients = np.repeat(np.arange(40) + 100, 3)
    logits = rng.normal(size=(len(patients), 5))
    truth = np.array([rng.choice(5, p=p) for p in softmax(logits)])
    scaled, temps = crossfit_temperature(logits, truth, patients, folds=5, seed=28)
    assignment = np.repeat(np.random.default_rng(28).permutation(40) % 5, 3)
    for fold, t in enumerate(temps):
        held_out = assignment == fold
        expected = fit_temperature(logits[~held_out], truth[~held_out])
        np.testing.assert_allclose(t, expected)
        np.testing.assert_allclose(scaled[held_out], logits[held_out] / expected)


def test_perfect_ranking_and_fixed_bin_calibration():
    truth = np.arange(5)
    pred = np.array([0, 1, 2, 3, 0])
    confidence = np.array([0.99, 0.9, 0.8, 0.7, 0.4])
    correct = (truth == pred).astype(float)
    assert aurc(confidence, correct) == aurc_oracle(correct)
    assert selective_macro_f1(confidence, truth, pred, coverage=0.8) == 1.0
    ece = ece_fixed_bins(confidence, correct, np.ones(5), [0, 0.5, 1.0])
    np.testing.assert_allclose(ece, (0.4 + (4 - confidence[:4].sum())) / 5)


def test_paired_bootstrap_preserves_shared_patient_draws():
    patients = np.array(["p", "q", "p", "r", "r", "r"])
    values = np.array([0.1, 0.2, 0.5, 0.7, 0.8, 0.3])
    draw = Clustering(patients).gather(np.array([0, 0, 2]))
    np.testing.assert_array_equal(draw.rows, [0, 2, 0, 2, 3, 4, 5])
    interval = paired_patient_bootstrap(
        lambda d: values[d.rows].mean() + 0.1,
        lambda d: values[d.rows].mean(),
        patients, seed=17, replicates=100,
    )
    np.testing.assert_allclose([interval.point, interval.low, interval.high], 0.1)


def test_reference_confidence_edges_merge_ties_and_cover_one():
    from evaluation.posterior import confidence_bin_edges

    edges = confidence_bin_edges(np.full(8, 0.75), bins=4)
    np.testing.assert_allclose(edges, [0, 0.75, 1.0 + 1e-9])
