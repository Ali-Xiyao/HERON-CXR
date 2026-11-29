"""Classification metrics, calibration scores, and finding-level stratification."""

from __future__ import annotations

import numpy as np

from data.ontology import CLASS_INDEX, CLASSES, PERMUTATION

# Classes the permutation moves.  Stable is its own image, so it cannot be
# "predicted as the opposite direction" and must stay out of cODER.
DIRECTIONAL = tuple(
    index for index, mapped in enumerate(PERMUTATION) if index != mapped
)

# The fold onto Chest ImaGenome's native three-way relation (Supplement S1.2).
THREE_CLASS_FOLD = {
    "Stable": "Stable",
    "Improved": "Improved",
    "Worse": "Worse",
    "New": "Worse",
    "Resolved": "Improved",
}
THREE_CLASSES = ("Stable", "Improved", "Worse")


def _nan_reduce(values: np.ndarray, reduce) -> float:
    """``reduce`` over the non-NaN entries, or NaN if there are none.

    numpy warns on an all-NaN slice, and an all-NaN slice is a legitimate state
    here -- a stratum with no New and no Resolved row has no endpoint F1.  A
    warning that fires in normal operation trains readers to ignore warnings.
    """
    finite = values[~np.isnan(values)]
    return float(reduce(finite)) if finite.size else float("nan")


def _as_int(values) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"expected a 1-D label array, got shape {array.shape}")
    return array.astype(np.int64)


def _as_probs(values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != len(CLASSES):
        raise ValueError(
            f"expected probabilities of shape (n, {len(CLASSES)}), got {array.shape}"
        )
    return array


# --------------------------------------------------------------------------- #
# confusion matrix and the F1 family
# --------------------------------------------------------------------------- #
def confusion_matrix(
    truth, prediction, *, n_classes: int = len(CLASSES), weights=None
) -> np.ndarray:
    """``C[i, j]`` = weight of rows with true class ``i`` predicted as ``j``."""
    truth = _as_int(truth)
    prediction = _as_int(prediction)
    if truth.shape != prediction.shape:
        raise ValueError("truth and prediction must have the same length")
    w = np.ones_like(truth, dtype=np.float64) if weights is None else np.asarray(
        weights, dtype=np.float64
    )
    matrix = np.zeros((n_classes, n_classes), dtype=np.float64)
    np.add.at(matrix, (truth, prediction), w)
    return matrix


def per_class_f1(matrix: np.ndarray) -> np.ndarray:
    """F1 per class from a confusion matrix; empty classes give NaN.

    NaN rather than 0 for a class with no true and no predicted rows: a class
    that does not occur has an undefined F1, and scoring it 0 would silently
    drag a macro average down in a per-finding breakdown where some findings
    genuinely lack a class.
    """
    true_positive = np.diag(matrix).astype(np.float64)
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = 2.0 * true_positive / (predicted + actual)
    f1[(predicted + actual) == 0] = np.nan
    return f1


def macro_f1(truth, prediction, *, n_classes: int = len(CLASSES), weights=None) -> float:
    """Unweighted mean F1 over classes that occur -- the primary endpoint."""
    f1 = per_class_f1(
        confusion_matrix(truth, prediction, n_classes=n_classes, weights=weights)
    )
    return _nan_reduce(f1, np.mean)


def per_class_recall(matrix: np.ndarray) -> np.ndarray:
    actual = matrix.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.diag(matrix) / actual
    recall[actual == 0] = np.nan
    return recall


def balanced_accuracy(truth, prediction, *, n_classes: int = len(CLASSES)) -> float:
    return _nan_reduce(
        per_class_recall(confusion_matrix(truth, prediction, n_classes=n_classes)), np.mean
    )


def minimum_recall(truth, prediction, *, n_classes: int = len(CLASSES)) -> float:
    """The class HERON is worst at.

    Reported because a five-class macro average can look healthy while one
    exchange-partner class has recall 0 -- which is exactly what a
    deterministic tie-break does under a missing prior (section 9.2).
    """
    return _nan_reduce(
        per_class_recall(confusion_matrix(truth, prediction, n_classes=n_classes)), np.min
    )


def patient_balanced_macro_f1(truth, prediction, patients) -> float:
    """Macro-F1 with every patient contributing equal total weight.

    A patient with 40 rows would otherwise count 40 times as much as a patient
    with one, and the cohort's rows-per-patient distribution is long-tailed.
    """
    patients = np.asarray(patients)
    if patients.shape != _as_int(truth).shape:
        raise ValueError("patients must be one entry per row")
    _, inverse, counts = np.unique(patients, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return macro_f1(truth, prediction, weights=weights)


# --------------------------------------------------------------------------- #
# the three-class comparison column
# --------------------------------------------------------------------------- #
def fold_to_three(labels) -> np.ndarray:
    """Five-class indices -> three-class indices, per Supplement S1.2."""
    mapping = np.array(
        [THREE_CLASSES.index(THREE_CLASS_FOLD[name]) for name in CLASSES],
        dtype=np.int64,
    )
    return mapping[_as_int(labels)]


def three_class_subset(truth) -> np.ndarray:
    """Boolean mask of rows the 13.1 three-class column covers."""
    return np.isin(_as_int(truth), [CLASS_INDEX[name] for name in THREE_CLASSES])


def three_class_macro_f1(truth, prediction) -> float:
    """The 13.1 comparison column: true label in the subset, prediction folded.

    NaN when no row qualifies, rather than 0: a split with no Improved, Stable
    or Worse rows has no three-class comparison to report, and 0 would look
    like a failed one.
    """
    truth = _as_int(truth)
    prediction = _as_int(prediction)
    keep = three_class_subset(truth)
    if not keep.any():
        return float("nan")
    return macro_f1(
        fold_to_three(truth[keep]), fold_to_three(prediction[keep]), n_classes=3
    )


def three_class_macro_f1_folded(truth, prediction) -> float:
    """Every row, folded onto the three-class space -- not the reported column.

    Kept beside the subset column because a New row predicted Improved is a
    reversal of direction that the subset column deletes along with the row.
    The gap between the two numbers is the size of what the exclusion hides.
    """
    return macro_f1(fold_to_three(truth), fold_to_three(prediction), n_classes=3)


def new_resolved_mean_f1(truth, prediction) -> float:
    """Mean F1 over the two endpoint classes -- the ones the paper is about."""
    f1 = per_class_f1(confusion_matrix(truth, prediction))
    endpoints = [CLASS_INDEX["New"], CLASS_INDEX["Resolved"]]
    return _nan_reduce(f1[endpoints], np.mean)


def per_finding_macro_f1(truth, prediction, findings) -> dict[str, float]:
    findings = np.asarray(findings)
    from data.ontology import FINDINGS

    out: dict[str, float] = {}
    for index, name in enumerate(FINDINGS):
        rows = findings == index
        out[name] = macro_f1(
            _as_int(truth)[rows], _as_int(prediction)[rows]
        ) if rows.any() else float("nan")
    return out


def finding_equal_weight_macro_f1(truth, prediction, findings) -> float:
    """Each finding contributes equally, so Pleural Effusion cannot dominate."""
    per_finding = per_finding_macro_f1(truth, prediction, findings)
    return _nan_reduce(np.array(list(per_finding.values())), np.mean)


# --------------------------------------------------------------------------- #
# probabilistic metrics
# --------------------------------------------------------------------------- #
def nll(probs, truth, *, epsilon: float = 1e-12) -> float:
    probs = _as_probs(probs)
    truth = _as_int(truth)
    return float(-np.log(np.clip(probs[np.arange(len(truth)), truth], epsilon, None)).mean())


def brier(probs, truth) -> float:
    """Multi-class Brier score, ``mean_i sum_k (p_ik - y_ik)^2``.

    Summed over classes, not halved: the convention matters only for
    comparability, so it is stated here and used everywhere.
    """
    probs = _as_probs(probs)
    truth = _as_int(truth)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(truth)), truth] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def maximum_confidence_ece(probs, truth, *, bins: int = 15) -> float:
    """ECE on the top-1 probability, equal-width bins on ``[0, 1]``."""
    probs = _as_probs(probs)
    truth = _as_int(truth)
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == truth).astype(np.float64)

    edges = np.linspace(0.0, 1.0, bins + 1)
    # Right-closed bins so a confidence of exactly 1.0 lands in the last bin
    # rather than falling outside every one of them.
    which = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
    total = 0.0
    for index in range(bins):
        rows = which == index
        if not rows.any():
            continue
        total += rows.mean() * abs(correct[rows].mean() - confidence[rows].mean())
    return float(total)


# --------------------------------------------------------------------------- #
# opposite-direction error rates (13.2)
# --------------------------------------------------------------------------- #
def _opposite(labels) -> np.ndarray:
    return np.asarray(PERMUTATION, dtype=np.int64)[_as_int(labels)]


def coder_truth(truth, prediction) -> float:
    """``P(y_hat = Pi(y) | y in D)`` -- of the true directional rows, how many
    were predicted as the exact opposite direction."""
    truth = _as_int(truth)
    rows = np.isin(truth, DIRECTIONAL)
    if not rows.any():
        return float("nan")
    return float((_as_int(prediction)[rows] == _opposite(truth[rows])).mean())


def coder_pred(truth, prediction) -> float:
    """``P(y_hat = Pi(y) | y_hat in D)`` -- of the directional predictions, how
    many are exact reversals."""
    prediction = _as_int(prediction)
    rows = np.isin(prediction, DIRECTIONAL)
    if not rows.any():
        return float("nan")
    return float((prediction[rows] == _opposite(_as_int(truth)[rows])).mean())


# --------------------------------------------------------------------------- #
# pre-registered stratification (13, interval)
# --------------------------------------------------------------------------- #
# Section 13 registers the interval bins in advance so that "the model only
# works on short intervals" is a question the evaluation answers rather than one
# a reviewer asks afterwards.  Half-open on the left, closed on the right, so a
# pair exactly 7 days apart falls in 1-7d and no row lands in two bins.
INTERVAL_BINS: tuple[tuple[float, float, str], ...] = (
    (-np.inf, 1.0, "<=1d"),
    (1.0, 7.0, "1-7d"),
    (7.0, 30.0, "7-30d"),
    (30.0, np.inf, ">30d"),
)


def interval_bin(interval_days) -> np.ndarray:
    """Days -> a label from ``INTERVAL_BINS``, one per row."""
    days = np.asarray(interval_days, dtype=np.float64)
    labels = np.array([name for _, _, name in INTERVAL_BINS])
    index = np.full(days.shape, -1, dtype=np.int64)
    for position, (low, high, _) in enumerate(INTERVAL_BINS):
        index[(days > low) & (days <= high)] = position
    if (index < 0).any():
        raise ValueError("interval_days contains NaN or a value outside every bin")
    return labels[index]


def stratified_report(probs, truth, *, strata, prediction=None, **kwargs) -> dict:
    """One report per stratum, plus the row count, keyed by stratum label.

    Generic in the stratum so interval, finding and cohort slices all go
    through the same code -- a per-stratum metric that disagreed with the
    pooled one because it was computed by a different function would be a very
    expensive bug to find late.
    """
    probs = _as_probs(probs)
    truth = _as_int(truth)
    strata = np.asarray(strata)
    if strata.shape != truth.shape:
        raise ValueError("strata must be one entry per row")
    prediction = probs.argmax(axis=1) if prediction is None else _as_int(prediction)

    out: dict[str, dict] = {}
    for name in dict.fromkeys(strata.tolist()):
        rows = strata == name
        sliced = {
            key: np.asarray(value)[rows]
            for key, value in kwargs.items()
            if value is not None
        }
        out[str(name)] = classification_report(
            probs[rows], truth[rows], prediction=prediction[rows], **sliced
        )
    return out


def interval_stratified_report(probs, truth, interval_days, **kwargs) -> dict:
    """The section 13 interval stratification, in ``INTERVAL_BINS`` order."""
    reports = stratified_report(
        probs, truth, strata=interval_bin(interval_days), **kwargs
    )
    return {name: reports[name] for _, _, name in INTERVAL_BINS if name in reports}


# --------------------------------------------------------------------------- #
# the assembled report
# --------------------------------------------------------------------------- #
def classification_report(
    probs,
    truth,
    *,
    findings=None,
    patients=None,
    prediction=None,
) -> dict:
    """Every 13.1-13.2 number from one set of predictions.

    ``prediction`` defaults to ``argmax(probs)``; it is an argument because
    section 9.2 needs the same probabilities scored under a *randomised*
    tie-break, and a metric function that hard-codes argmax cannot express
    that.
    """
    probs = _as_probs(probs)
    truth = _as_int(truth)
    prediction = probs.argmax(axis=1) if prediction is None else _as_int(prediction)

    report = {
        "n": int(len(truth)),
        "macro_f1": macro_f1(truth, prediction),
        "balanced_accuracy": balanced_accuracy(truth, prediction),
        "minimum_recall": minimum_recall(truth, prediction),
        "accuracy": float((prediction == truth).mean()),
        "new_resolved_mean_f1": new_resolved_mean_f1(truth, prediction),
        "three_class_macro_f1": three_class_macro_f1(truth, prediction),
        "three_class_subset_n": int(three_class_subset(truth).sum()),
        "three_class_macro_f1_folded": three_class_macro_f1_folded(truth, prediction),
        "nll": nll(probs, truth),
        "brier": brier(probs, truth),
        "ece_max_confidence": maximum_confidence_ece(probs, truth),
        "coder_truth": coder_truth(truth, prediction),
        "coder_pred": coder_pred(truth, prediction),
        "per_class_f1": {
            name: float(value)
            for name, value in zip(CLASSES, per_class_f1(confusion_matrix(truth, prediction)))
        },
        "per_class_recall": {
            name: float(value)
            for name, value in zip(
                CLASSES, per_class_recall(confusion_matrix(truth, prediction))
            )
        },
        "confusion_matrix": confusion_matrix(truth, prediction).astype(int).tolist(),
    }
    if findings is not None:
        report["per_finding_macro_f1"] = per_finding_macro_f1(truth, prediction, findings)
        report["finding_equal_weight_macro_f1"] = finding_equal_weight_macro_f1(
            truth, prediction, findings
        )
    if patients is not None:
        report["patient_balanced_macro_f1"] = patient_balanced_macro_f1(
            truth, prediction, patients
        )
    return report


__all__ = [
    "DIRECTIONAL",
    "INTERVAL_BINS",
    "THREE_CLASSES",
    "THREE_CLASS_FOLD",
    "balanced_accuracy",
    "brier",
    "classification_report",
    "coder_pred",
    "coder_truth",
    "confusion_matrix",
    "finding_equal_weight_macro_f1",
    "fold_to_three",
    "interval_bin",
    "interval_stratified_report",
    "macro_f1",
    "maximum_confidence_ece",
    "minimum_recall",
    "new_resolved_mean_f1",
    "nll",
    "patient_balanced_macro_f1",
    "per_class_f1",
    "per_class_recall",
    "per_finding_macro_f1",
    "stratified_report",
    "three_class_macro_f1",
    "three_class_macro_f1_folded",
    "three_class_subset",
]
