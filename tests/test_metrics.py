"""Check metric definitions on synthetic arrays and against scikit-learn."""

from __future__ import annotations

import numpy as np
import pytest

from data.ontology import CLASS_INDEX, CLASSES, FINDINGS, PERMUTATION
from evaluation.metrics import (
    DIRECTIONAL,
    INTERVAL_BINS,
    THREE_CLASSES,
    balanced_accuracy,
    brier,
    classification_report,
    coder_pred,
    coder_truth,
    confusion_matrix,
    finding_equal_weight_macro_f1,
    fold_to_three,
    interval_bin,
    interval_stratified_report,
    macro_f1,
    maximum_confidence_ece,
    minimum_recall,
    new_resolved_mean_f1,
    nll,
    patient_balanced_macro_f1,
    per_class_f1,
    per_class_recall,
    per_finding_macro_f1,
    stratified_report,
    three_class_macro_f1,
    three_class_macro_f1_folded,
    three_class_subset,
)

K = len(CLASSES)


def one_hot_probs(prediction, *, confidence: float = 0.9) -> np.ndarray:
    """Probabilities whose argmax is ``prediction`` at a fixed confidence."""
    rest = (1.0 - confidence) / (K - 1)
    probs = np.full((len(prediction), K), rest)
    probs[np.arange(len(prediction)), np.asarray(prediction)] = confidence
    return probs


# --------------------------------------------------------------------------- #
# agreement with scikit-learn
# --------------------------------------------------------------------------- #
def test_macro_f1_agrees_with_sklearn_on_random_predictions():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(17)
    truth = rng.integers(0, K, size=500)
    prediction = rng.integers(0, K, size=500)

    reference = np.nanmean(
        sklearn_metrics.f1_score(
            truth, prediction, labels=range(K), average=None, zero_division=np.nan
        )
    )
    assert macro_f1(truth, prediction) == pytest.approx(reference)


def test_balanced_accuracy_agrees_with_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(23)
    truth = rng.integers(0, K, size=400)
    prediction = rng.integers(0, K, size=400)
    assert balanced_accuracy(truth, prediction) == pytest.approx(
        sklearn_metrics.balanced_accuracy_score(truth, prediction)
    )


def test_confusion_matrix_agrees_with_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(29)
    truth = rng.integers(0, K, size=300)
    prediction = rng.integers(0, K, size=300)
    assert np.array_equal(
        confusion_matrix(truth, prediction).astype(int),
        sklearn_metrics.confusion_matrix(truth, prediction, labels=range(K)),
    )


# --------------------------------------------------------------------------- #
# the F1 family
# --------------------------------------------------------------------------- #
def test_a_perfect_prediction_scores_one_everywhere():
    truth = np.array([0, 1, 2, 3, 4, 0, 3])
    assert macro_f1(truth, truth) == pytest.approx(1.0)
    assert balanced_accuracy(truth, truth) == pytest.approx(1.0)
    assert minimum_recall(truth, truth) == pytest.approx(1.0)
    assert coder_truth(truth, truth) == pytest.approx(0.0)
    assert coder_pred(truth, truth) == pytest.approx(0.0)


def test_a_class_absent_from_truth_and_prediction_is_nan_not_zero():
    # Only Stable and Improved occur.  Scoring the three missing classes 0
    # would report macro-F1 0.4 for a perfect classifier, which is the failure
    # mode this NaN convention exists to prevent -- it bites hardest in the
    # per-finding breakdown, where a rare finding genuinely lacks classes.
    truth = np.array([0, 0, 1, 1])
    f1 = per_class_f1(confusion_matrix(truth, truth))
    assert np.isnan(f1[2:]).all()
    assert f1[0] == pytest.approx(1.0) and f1[1] == pytest.approx(1.0)
    assert macro_f1(truth, truth) == pytest.approx(1.0)


def test_minimum_recall_finds_the_class_the_model_never_predicts():
    # Resolved is never predicted -- the section 9.2 deterministic tie-break
    # failure.  Macro-F1 still looks respectable, which is why 13.1 asks for
    # this number alongside it.
    truth = np.array([0, 1, 2, 3, 4, 4])
    prediction = np.array([0, 1, 2, 3, 3, 3])
    assert per_class_recall(confusion_matrix(truth, prediction))[
        CLASS_INDEX["Resolved"]
    ] == pytest.approx(0.0)
    assert minimum_recall(truth, prediction) == pytest.approx(0.0)
    assert macro_f1(truth, prediction) > 0.5


def test_new_resolved_mean_f1_ignores_the_other_three_classes():
    # Perfect on New and Resolved, wrong on everything else.
    truth = np.array([3, 3, 4, 4, 0, 1, 2])
    prediction = np.array([3, 3, 4, 4, 1, 2, 0])
    assert new_resolved_mean_f1(truth, prediction) == pytest.approx(1.0)
    assert macro_f1(truth, prediction) < 1.0


def test_patient_balanced_weighting_downweights_a_prolific_patient():
    # Patient "a" contributes three correct rows, patient "b" one wrong row.
    # Unweighted, "a" outvotes "b" three to one; balanced, they tie.
    truth = np.array([1, 1, 1, 2])
    prediction = np.array([1, 1, 1, 1])
    patients = np.array(["a", "a", "a", "b"])

    unweighted = macro_f1(truth, prediction)
    balanced = patient_balanced_macro_f1(truth, prediction, patients)
    # Improved: tp weight 1 (3 rows x 1/3), predicted weight 2 (1 + 1), actual 1
    #   -> f1 = 2*1/(2+1) = 2/3.   Worse: no true positives -> f1 = 0.
    assert balanced == pytest.approx((2.0 / 3.0 + 0.0) / 2.0)
    assert balanced < unweighted


def test_patient_balanced_rejects_a_mismatched_patient_column():
    with pytest.raises(ValueError, match="one entry per row"):
        patient_balanced_macro_f1(np.array([0, 1]), np.array([0, 1]), np.array(["a"]))


# --------------------------------------------------------------------------- #
# the three-class comparison column
# --------------------------------------------------------------------------- #
def test_the_fold_is_the_chest_imagenome_relation():
    folded = fold_to_three(np.arange(K))
    expected = [THREE_CLASSES.index(name) for name in ("Stable", "Improved", "Worse", "Worse", "Improved")]
    assert folded.tolist() == expected


def test_the_reported_column_is_the_subset_and_the_folded_one_is_the_check():
    # Two New rows predicted Improved: a reversal of direction, and the exact
    # error a three-class baseline could never make.  The reported subset
    # column drops both rows -- which is what sections 3, 11.1 and 13.1 ask
    # for, hence the mandatory table note -- while the folded column keeps them
    # (New becomes Worse, Improved stays Improved, so they disagree).  The gap
    # between the two numbers is the size of the exclusion.
    truth = np.array([3, 3, 1, 2, 0, 0])
    prediction = np.array([1, 1, 1, 2, 0, 0])

    assert three_class_macro_f1(truth, prediction) == pytest.approx(1.0)
    assert three_class_macro_f1_folded(truth, prediction) == pytest.approx(
        (1.0 + 0.5 + 0.5) / 3.0
    )
    assert three_class_macro_f1(truth, prediction) > three_class_macro_f1_folded(
        truth, prediction
    )
    assert three_class_subset(truth).tolist() == [False, False, True, True, True, True]


def test_an_out_of_subset_prediction_on_a_subset_row_is_folded_not_dropped():
    # True Improved, predicted Resolved.  Resolved folds to Improved, so this
    # counts as correct in the three-class space -- which is right: a
    # three-class comparator has no way to express the distinction, so scoring
    # HERON against it here would compare different label spaces.  What must
    # not happen is the row disappearing, which would shrink the denominator.
    truth = np.array([1, 2, 0])
    prediction = np.array([4, 3, 0])
    assert three_class_subset(truth).all()
    assert three_class_macro_f1(truth, prediction) == pytest.approx(1.0)
    assert macro_f1(truth, prediction) < 0.5


def test_the_subset_column_is_nan_when_no_row_qualifies():
    truth = np.array([3, 4, 3])
    assert np.isnan(three_class_macro_f1(truth, truth))
    assert three_class_subset(truth).sum() == 0


# --------------------------------------------------------------------------- #
# per-finding
# --------------------------------------------------------------------------- #
def test_per_finding_breakdown_is_keyed_by_the_frozen_finding_order():
    truth = np.array([0, 1, 0, 1])
    prediction = np.array([0, 1, 1, 0])
    findings = np.array([0, 0, 1, 1])

    per_finding = per_finding_macro_f1(truth, prediction, findings)
    assert list(per_finding) == list(FINDINGS)
    assert per_finding[FINDINGS[0]] == pytest.approx(1.0)
    assert per_finding[FINDINGS[1]] == pytest.approx(0.0)
    # Findings 2-5 never occur, so they are NaN and drop out of the average
    # rather than dragging it to 1/6 of the truth.
    assert all(np.isnan(per_finding[name]) for name in FINDINGS[2:])
    assert finding_equal_weight_macro_f1(truth, prediction, findings) == pytest.approx(0.5)


def test_equal_finding_weight_differs_from_pooling_when_findings_are_imbalanced():
    # Nine easy rows of finding 0, one hard row of finding 1.  Pooled macro-F1
    # is dominated by finding 0; the equal-weight average is not.
    findings = np.array([0] * 9 + [1])
    truth = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    prediction = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 0])
    pooled = macro_f1(truth, prediction)
    equal = finding_equal_weight_macro_f1(truth, prediction, findings)
    assert equal < pooled


# --------------------------------------------------------------------------- #
# probabilistic metrics
# --------------------------------------------------------------------------- #
def test_nll_and_brier_on_a_hand_computed_row():
    probs = one_hot_probs([0], confidence=0.9)
    assert nll(probs, np.array([0])) == pytest.approx(-np.log(0.9))
    # (1 - 0.9)^2 + 4 * (0.025)^2
    assert brier(probs, np.array([0])) == pytest.approx(0.01 + 4 * 0.025**2)


def test_brier_is_zero_for_a_confident_correct_prediction_and_two_for_a_confident_wrong_one():
    certain = np.zeros((1, K))
    certain[0, 0] = 1.0
    assert brier(certain, np.array([0])) == pytest.approx(0.0)
    assert brier(certain, np.array([1])) == pytest.approx(2.0)


def test_ece_is_the_gap_between_accuracy_and_confidence_in_the_occupied_bin():
    # Four rows at exactly 0.9 confidence, three of them correct.
    probs = one_hot_probs([0, 0, 0, 0], confidence=0.9)
    truth = np.array([0, 0, 0, 1])
    assert maximum_confidence_ece(probs, truth) == pytest.approx(abs(0.75 - 0.9))


def test_a_confidence_of_exactly_one_lands_in_the_last_bin_rather_than_nowhere():
    # Right-closed bins exist for this row: with left-closed bins a saturated
    # softmax would fall outside every bin and silently leave the ECE at 0.
    certain = np.zeros((2, K))
    certain[:, 0] = 1.0
    assert maximum_confidence_ece(certain, np.array([0, 1])) == pytest.approx(0.5)


def test_ece_of_a_calibrated_predictor_is_small():
    rng = np.random.default_rng(31)
    n = 20_000
    probs = rng.dirichlet(np.ones(K) * 0.4, size=n)
    # Sample the label *from* the predicted distribution, so the predictor is
    # calibrated by construction and the only residual is sampling noise.
    truth = np.array([rng.choice(K, p=row) for row in probs])
    assert maximum_confidence_ece(probs, truth) < 0.02


# --------------------------------------------------------------------------- #
# cODER (13.2)
# --------------------------------------------------------------------------- #
def test_stable_is_not_a_directional_class():
    assert CLASS_INDEX["Stable"] not in DIRECTIONAL
    assert set(DIRECTIONAL) == {
        CLASS_INDEX[name] for name in ("Improved", "Worse", "New", "Resolved")
    }
    # It is excluded because the permutation fixes it, not by hand.
    assert all(PERMUTATION[i] != i for i in DIRECTIONAL)


def test_coder_truth_and_coder_pred_condition_on_different_sets():
    # rows 0-2 directional truth; row 3 is a Stable row predicted Improved.
    truth = np.array([1, 1, 2, 0])
    prediction = np.array([2, 1, 1, 1])

    # Of the three directional-truth rows, two were predicted as the exact
    # opposite (Improved->Worse, Worse->Improved).
    assert coder_truth(truth, prediction) == pytest.approx(2.0 / 3.0)
    # Of the four directional *predictions*, the Stable row is not a reversal.
    assert coder_pred(truth, prediction) == pytest.approx(0.5)


def test_a_reversed_model_has_coder_one():
    truth = np.array([1, 2, 3, 4])
    reversed_prediction = np.asarray(PERMUTATION)[truth]
    assert coder_truth(truth, reversed_prediction) == pytest.approx(1.0)
    assert coder_pred(truth, reversed_prediction) == pytest.approx(1.0)


def test_coder_is_nan_when_there_is_nothing_to_condition_on():
    stable = np.zeros(4, dtype=np.int64)
    assert np.isnan(coder_truth(stable, stable))
    assert np.isnan(coder_pred(stable, stable))


# --------------------------------------------------------------------------- #
# the assembled report
# --------------------------------------------------------------------------- #
def test_report_carries_every_thirteen_one_number():
    rng = np.random.default_rng(37)
    n = 200
    probs = rng.dirichlet(np.ones(K), size=n)
    truth = rng.integers(0, K, size=n)
    findings = rng.integers(0, len(FINDINGS), size=n)
    patients = rng.integers(0, 20, size=n).astype(str)

    report = classification_report(probs, truth, findings=findings, patients=patients)
    for key in (
        "macro_f1",
        "balanced_accuracy",
        "minimum_recall",
        "new_resolved_mean_f1",
        "three_class_macro_f1",
        "three_class_subset_n",
        "three_class_macro_f1_folded",
        "nll",
        "brier",
        "ece_max_confidence",
        "coder_truth",
        "coder_pred",
        "per_class_f1",
        "per_class_recall",
        "confusion_matrix",
        "per_finding_macro_f1",
        "finding_equal_weight_macro_f1",
        "patient_balanced_macro_f1",
    ):
        assert key in report, key
    assert report["n"] == n
    assert np.array(report["confusion_matrix"]).sum() == n
    assert list(report["per_class_f1"]) == list(CLASSES)


def test_report_scores_a_supplied_prediction_rather_than_the_argmax():
    # Section 9.2 needs the same probabilities scored under a randomised
    # tie-break; a report that hard-coded argmax could not express that.
    probs = np.tile([0.2, 0.2, 0.2, 0.2, 0.2], (4, 1))
    truth = np.array([1, 1, 4, 4])
    argmax_report = classification_report(probs, truth)
    tie_break_report = classification_report(probs, truth, prediction=truth)

    assert argmax_report["macro_f1"] < tie_break_report["macro_f1"]
    assert tie_break_report["macro_f1"] == pytest.approx(1.0)
    # The probabilities are untouched, so the calibration numbers must not move.
    assert argmax_report["nll"] == pytest.approx(tie_break_report["nll"])
    assert argmax_report["brier"] == pytest.approx(tie_break_report["brier"])


def test_report_rejects_the_wrong_number_of_classes():
    with pytest.raises(ValueError, match=f"shape \\(n, {K}\\)"):
        classification_report(np.ones((3, 3)) / 3.0, np.zeros(3, dtype=np.int64))


# --------------------------------------------------------------------------- #
# pre-registered interval stratification
# --------------------------------------------------------------------------- #
def test_interval_bins_are_half_open_so_no_row_lands_in_two():
    days = np.array([0.0, 1.0, 1.5, 7.0, 7.5, 30.0, 30.5, 4000.0])
    assert interval_bin(days).tolist() == [
        "<=1d", "<=1d", "1-7d", "1-7d", "7-30d", "7-30d", ">30d", ">30d",
    ]
    # Every bin boundary belongs to the *lower* bin, so the counts add up.
    assert len({name for _, _, name in INTERVAL_BINS}) == 4


def test_interval_bin_refuses_a_nan_interval():
    with pytest.raises(ValueError, match="NaN or a value outside"):
        interval_bin(np.array([1.0, np.nan]))


def test_interval_stratification_partitions_the_rows_and_keeps_bin_order():
    rng = np.random.default_rng(41)
    # Drawn per bin rather than uniformly over the range: a uniform draw over
    # [0.1, 400] puts 0.2% of rows in <=1d, so the "all four bins present"
    # property would hold only by luck.
    days = np.concatenate(
        [
            rng.uniform(0.05, 1.0, size=40),
            rng.uniform(1.01, 7.0, size=120),
            rng.uniform(7.01, 30.0, size=100),
            rng.uniform(30.01, 3000.0, size=140),
        ]
    )
    n = len(days)
    probs = rng.dirichlet(np.ones(K), size=n)
    truth = rng.integers(0, K, size=n)

    reports = interval_stratified_report(probs, truth, days)
    assert list(reports) == [name for _, _, name in INTERVAL_BINS]
    assert [report["n"] for report in reports.values()] == [40, 120, 100, 140]
    assert sum(report["n"] for report in reports.values()) == n


def test_an_empty_interval_bin_is_dropped_rather_than_reported_as_all_nan():
    # A split with no same-day pairs should not get a <=1d row of NaNs that a
    # reader has to interpret; the bin simply does not appear.
    days = np.array([2.0, 3.0, 40.0])
    probs = np.full((3, K), 1.0 / K)
    truth = np.array([0, 1, 2])
    reports = interval_stratified_report(probs, truth, days)
    assert list(reports) == ["1-7d", ">30d"]


def test_a_stratum_metric_equals_the_pooled_metric_on_a_single_stratum():
    # The same rows scored two ways must agree, which is the property that
    # makes a per-stratum table trustworthy.
    rng = np.random.default_rng(43)
    probs = rng.dirichlet(np.ones(K), size=120)
    truth = rng.integers(0, K, size=120)
    strata = np.full(120, "all")
    pooled = classification_report(probs, truth)
    assert stratified_report(probs, truth, strata=strata)["all"] == pooled


def test_stratified_report_slices_the_extra_columns_too():
    # A per-stratum report that used the *whole* findings column would raise or,
    # worse, silently misalign findings against rows.
    rng = np.random.default_rng(47)
    probs = rng.dirichlet(np.ones(K), size=60)
    truth = rng.integers(0, K, size=60)
    findings = rng.integers(0, len(FINDINGS), size=60)
    strata = np.where(np.arange(60) < 25, "a", "b")

    reports = stratified_report(probs, truth, strata=strata, findings=findings)
    assert reports["a"]["n"] == 25 and reports["b"]["n"] == 35
    assert reports["a"]["per_finding_macro_f1"] == per_finding_macro_f1(
        truth[:25], probs[:25].argmax(axis=1), findings[:25]
    )


def test_stratified_report_rejects_a_mismatched_strata_column():
    with pytest.raises(ValueError, match="one entry per row"):
        stratified_report(
            np.ones((3, K)) / K, np.zeros(3, dtype=np.int64), strata=np.array(["a"])
        )
