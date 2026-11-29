"""Patient-wise cross-fitted temperature scaling and selective prediction."""
import numpy as np

from .metrics import macro_f1


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def row_nll(logits: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """-log p(true) per row, computed in log space (never log(softmax))."""
    z = logits - logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=1))
    return (lse - z[np.arange(len(truth)), truth]).astype(np.float64)


def row_brier(probs: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Multiclass Brier per row: sum_k (p_k - y_k)^2, in [0, 2]."""
    b = (probs ** 2).sum(axis=1) + 1.0 - 2.0 * probs[np.arange(len(truth)), truth]
    return b.astype(np.float64)


def fit_temperature(logits: np.ndarray, truth: np.ndarray) -> float:
    """Fit the temperature by bounded golden-section search on log T."""
    lo, hi = np.log(0.05), np.log(20.0)
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    f = lambda t: float(row_nll(logits / np.exp(t), truth).mean())
    a, b = lo, hi
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(200):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = f(d)
        if b - a < 1e-10:
            break
    t = 0.5 * (a + b)
    if t < lo + 1e-3 or t > hi - 1e-3:
        raise ValueError("temperature hit its bound (T=%.4f); the logits are degenerate"
              % np.exp(t))
    return float(np.exp(t))


def crossfit_temperature(logits, truth, pid, folds=5, seed=0):
    """Per-row scaled logits under a T that never saw that row patient."""
    rng = np.random.default_rng(seed)
    patients, pid = np.unique(pid, return_inverse=True)
    npat = len(patients)
    if not 2 <= folds <= npat:
        raise ValueError("folds must be between two and the number of patients")
    assign = rng.permutation(npat) % folds
    fold_of_row = assign[pid]
    out = np.empty_like(logits, dtype=np.float64)
    ts = []
    for k in range(folds):
        te = fold_of_row == k
        tr = ~te
        if te.sum() == 0 or tr.sum() == 0:
            raise ValueError("fold %d of %d is empty" % (k, folds))
        t = fit_temperature(logits[tr], truth[tr])
        ts.append(t)
        out[te] = logits[te] / t
    return out, np.array(ts)


def confidence_bin_edges(reference_confidence, bins=15):
    """Set equal-mass bin boundaries once on a reference set of confidence scores."""
    confidence = np.sort(np.asarray(reference_confidence, dtype=np.float64))
    if confidence.ndim != 1 or confidence.size == 0 or bins < 1:
        raise ValueError("Supply a nonempty confidence vector and a positive bin count")
    indices = np.linspace(0, confidence.size - 1, bins + 1).astype(int)[1:-1]
    return np.unique(np.concatenate(([0.0], confidence[indices], [1.0 + 1e-9])))


def ece_fixed_bins(conf, correct, w, edges):
    """Expected calibration error with PRE-COMPUTED bin edges.

    The edges are equal-mass on the unweighted sample and are then held fixed,
    so the statistic is a plain weighted mean and the bootstrap can reweight it
    without re-quantising.  Equal-mass, not equal-width: with 5 classes almost
    every row sits above 0.2 confidence, and equal-width bins put the whole
    cohort in three of fifteen bins.
    """
    b = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    sw = np.bincount(b, weights=w, minlength=nb)
    sc = np.bincount(b, weights=w * conf, minlength=nb)
    sa = np.bincount(b, weights=w * correct, minlength=nb)
    ok = sw > 0
    gap = np.abs(sc[ok] / sw[ok] - sa[ok] / sw[ok])
    return float((sw[ok] * gap).sum() / sw.sum())


def aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve, averaged over the n coverages."""
    o = np.argsort(-conf, kind="stable")
    c = correct[o]
    k = np.arange(1, len(c) + 1, dtype=np.float64)
    return float((np.cumsum(1.0 - c) / k).mean())


def aurc_oracle(correct: np.ndarray) -> float:
    """AURC of the best possible ordering of the SAME rows."""
    c = np.sort(correct)[::-1]
    k = np.arange(1, len(c) + 1, dtype=np.float64)
    return float((np.cumsum(1.0 - c) / k).mean())

def selective_macro_f1(confidence, truth, prediction, coverage=0.75):
    """Retain the highest-confidence rows, including all ties at the cutoff."""
    if not 0 < coverage <= 1 or len(confidence) == 0:
        raise ValueError("Supply nonempty rows and a coverage in (0, 1]")
    k = max(1, round(coverage * len(confidence)))
    threshold = np.partition(confidence, len(confidence) - k)[len(confidence) - k]
    keep = confidence >= threshold
    return macro_f1(truth[keep], prediction[keep])
