"""Patient-clustered, paired, and crossed bootstrap estimates."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence

import numpy as np

#: Proposal 13.9 step 4: "at least 5,000 replicates".  The floor, used as the
#: default, so a report that used fewer had to say so explicitly.
REPLICATES = 5000

#: Percentile interval coverage.  13.9 says 95%; it is not a free parameter.
ALPHA = 0.05

#: Refuse an interval whose percentiles come mostly from replicates where the
#: metric was undefined.  Not a tuning knob: above this the interval is not an
#: interval for the quantity in the caption.
DEGENERATE_SHARE_MAX = 0.05


@dataclasses.dataclass(frozen=True)
class Draw:
    """One bootstrap replicate's row set.

    ``rows`` indexes into the caller's prediction arrays, with multiplicity --
    a patient drawn twice contributes its rows twice, which is the whole point
    of a cluster bootstrap.

    ``cluster`` labels which *drawn copy* each row came from, ``0 .. k-1`` for k
    draws.  Two copies of the same patient get different labels.  A statistic
    that weights by patient must use this and not the original patient column;
    see the module docstring for what happens if it does not.
    """

    rows: np.ndarray
    cluster: np.ndarray

    def __post_init__(self) -> None:
        if self.rows.shape != self.cluster.shape:
            raise ValueError("rows and cluster must be the same length")

    def __len__(self) -> int:
        return int(self.rows.size)


@dataclasses.dataclass(frozen=True)
class Interval:
    """A percentile bootstrap interval, with its own diagnostics attached.

    ``point`` is the statistic on the observed data and is what a table cell
    reports; ``mean`` is the bootstrap mean and is *not* a better estimate of
    it.  Both are kept because their difference is the bootstrap bias, and a
    large bias is the signal that a percentile interval is the wrong tool.
    """

    point: float
    mean: float
    low: float
    high: float
    variance: float
    replicates: int
    degenerate: int
    alpha: float = ALPHA

    @property
    def bias(self) -> float:
        return self.mean - self.point

    @property
    def width(self) -> float:
        return self.high - self.low

    @property
    def excludes_zero(self) -> bool:
        """Whether the interval is entirely on one side of zero.

        Only meaningful for a paired *difference*.  Stated as a property so a
        Go/No-Go read of a difference interval is one expression and not a
        hand-written comparison at each call site.
        """
        return self.low > 0.0 or self.high < 0.0

    def as_dict(self) -> dict:
        return {
            "point": self.point,
            "mean": self.mean,
            "ci_low": self.low,
            "ci_high": self.high,
            "bias": self.bias,
            "sd": math.sqrt(self.variance),
            "replicates": self.replicates,
            "degenerate_replicates": self.degenerate,
            "alpha": self.alpha,
        }


# --------------------------------------------------------------------------- #
# clusters
# --------------------------------------------------------------------------- #
class Clustering:
    """Rows grouped by patient, prepared once for many replicates.

    Holds a flattened copy of the row indices plus each patient's offset and
    length, so a replicate is one vectorised gather rather than a Python loop
    over patients.  At 5,000 replicates x a few thousand patients the loop is
    not free, and the resampler is called once per metric per table cell.
    """

    def __init__(self, patients: Sequence) -> None:
        labels = np.asarray(patients)
        if labels.ndim != 1:
            raise ValueError("patients must be one label per row")
        if labels.size == 0:
            raise ValueError("no rows to resample")
        order = np.argsort(labels, kind="stable")
        sorted_labels = labels[order]
        boundaries = np.flatnonzero(
            np.concatenate(([True], sorted_labels[1:] != sorted_labels[:-1]))
        )
        self.flat = order.astype(np.int64)
        self.starts = boundaries.astype(np.int64)
        self.counts = np.diff(np.append(boundaries, labels.size)).astype(np.int64)
        self.unique = sorted_labels[boundaries]
        self.n_rows = int(labels.size)

    @property
    def n_clusters(self) -> int:
        return int(self.starts.size)

    def draw(self, rng: np.random.Generator) -> Draw:
        """Sample ``n_clusters`` patients with replacement, keeping all rows."""
        picked = rng.integers(0, self.n_clusters, self.n_clusters)
        return self.gather(picked)

    def gather(self, picked: np.ndarray) -> Draw:
        """The row set for a given multiset of cluster indices, in draw order."""
        counts = self.counts[picked]
        total = int(counts.sum())
        if total == 0:
            raise ValueError("drew no rows")
        # Expand [start, start+count) for every pick without a Python loop:
        # repeat the starts, then subtract each run's own beginning from a
        # global arange to get 0, 1, 2, ... within each run.
        run_start = np.repeat(np.cumsum(counts) - counts, counts)
        base = np.repeat(self.starts[picked], counts)
        rows = self.flat[base + (np.arange(total) - run_start)]
        return Draw(rows=rows, cluster=np.repeat(np.arange(picked.size), counts))

    def observed(self) -> Draw:
        """Every row once, with one cluster label per patient.

        The statistic is evaluated on this rather than on ``arange(n_rows)`` so
        that the point estimate and the replicates go through exactly the same
        code path -- including the cluster column.
        """
        return self.gather(np.arange(self.n_clusters))


# --------------------------------------------------------------------------- #
# the bootstraps
# --------------------------------------------------------------------------- #
Statistic = Callable[[Draw], float]


def _interval(
    point: float, values: np.ndarray, degenerate: int, alpha: float
) -> Interval:
    finite = values[np.isfinite(values)]
    total = int(values.size + degenerate)
    if finite.size == 0:
        raise ValueError("every replicate was degenerate")
    share = 1.0 - finite.size / total
    if share > DEGENERATE_SHARE_MAX:
        raise ValueError(
            f"{share:.1%} of replicates had an undefined statistic "
            f"(limit {DEGENERATE_SHARE_MAX:.0%}); the metric is not estimable "
            "on this resample -- check for a class or region with too few rows"
        )
    low, high = np.quantile(finite, [alpha / 2.0, 1.0 - alpha / 2.0])
    return Interval(
        point=float(point),
        mean=float(finite.mean()),
        low=float(low),
        high=float(high),
        variance=float(finite.var(ddof=1)) if finite.size > 1 else 0.0,
        replicates=int(finite.size),
        degenerate=total - int(finite.size),
        alpha=alpha,
    )


def patient_bootstrap(
    statistic: Statistic,
    patients: Sequence,
    *,
    seed: int,
    replicates: int = REPLICATES,
    alpha: float = ALPHA,
) -> Interval:
    """Resample patients with replacement, keeping each patient's rows together.

    ``seed`` is required and has nothing to do with the training seeds: a
    resampling seed that defaulted would make two runs of the same report
    disagree in the last digit for no recorded reason.
    """
    if replicates < 1:
        raise ValueError("replicates must be positive")
    clustering = Clustering(patients)
    rng = np.random.default_rng(seed)
    point = float(statistic(clustering.observed()))
    values = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        values[index] = statistic(clustering.draw(rng))
    return _interval(point, values, 0, alpha)


def require_support(statistic: Statistic, labels: Sequence) -> Statistic:
    """Wrap ``statistic`` so a draw missing any observed label returns NaN.

    ``labels`` is one label per row of the *original* data -- typically the true
    class, or the finding.  The required set is the set present in the observed
    data, not a hard-coded class list: if the cohort genuinely contains no
    Resolved row, every replicate would be refused and no interval could ever be
    produced, while what the caller needs is that each replicate covers the same
    support as the point estimate.  That way the interval and the number it
    surrounds are estimates of the same quantity.

    The finer the label, the more replicates get refused: a (class, finding)
    crossing has 30 cells and a patient bootstrap will miss one of them almost
    always.  That is not a reason to skip the check -- it is the check reporting
    that a per-cell clustered CI is not available at this cohort size.
    """
    labels = np.asarray(labels)
    required = np.unique(labels)

    def guarded(draw: Draw) -> float:
        if np.unique(labels[draw.rows]).size < required.size:
            return float("nan")
        return float(statistic(draw))

    return guarded


def paired(a: Statistic, b: Statistic) -> Statistic:
    """``a - b`` on the *same* draw: the pairing in "patient-clustered paired CI".

    Two independently resampled intervals cannot be subtracted -- that throws
    away the correlation between two systems scored on the same patients, which
    is most of the precision the paired design buys.  Written as a combinator so
    the pairing is structural: there is no way to call the resampler on two
    systems and forget to share the draw.
    """

    def difference(draw: Draw) -> float:
        return float(a(draw)) - float(b(draw))

    return difference


def paired_patient_bootstrap(
    a: Statistic,
    b: Statistic,
    patients: Sequence,
    *,
    seed: int,
    replicates: int = REPLICATES,
    alpha: float = ALPHA,
) -> Interval:
    """The paired difference ``a - b`` under one patient-clustered resample."""
    return patient_bootstrap(
        paired(a, b), patients, seed=seed, replicates=replicates, alpha=alpha
    )


# --------------------------------------------------------------------------- #
# 13.9: five seeds crossed with patients
# --------------------------------------------------------------------------- #
SeedStatistic = Callable[[int, Draw], float]


def crossed_bootstrap(
    statistic: SeedStatistic,
    patients: Sequence,
    *,
    n_seeds: int,
    seed: int,
    replicates: int = REPLICATES,
    alpha: float = ALPHA,
) -> Interval:
    """Proposal 13.9's crossed hierarchical bootstrap.

    Steps 1-3, in order: resample the seeds with replacement, resample the
    patients with replacement keeping all of a patient's pair/finding rows, and
    compute the paired metric difference on the sampled seeds and patients.

    Crossed, not nested: **one** patient sample per replicate, shared by every
    drawn seed.  That is what distinguishes a crossed design from a nested one,
    and it is the right one here because seeds and patients are crossed in the
    data -- every seed is evaluated on the same Test rows.  Drawing a fresh
    patient sample inside each seed would treat patients as nested within seed,
    break the pairing across seeds, and inflate the interval.

    The replicate value is the mean over the drawn seeds, so a seed drawn twice
    counts twice.  With only five support points the seed level is coarse; 13.9
    requires the per-seed values and the variance decomposition to be reported
    beside this interval, which is what ``variance_decomposition`` is for.
    """
    if n_seeds < 1:
        raise ValueError("n_seeds must be positive")
    clustering = Clustering(patients)
    rng = np.random.default_rng(seed)
    all_seeds = np.arange(n_seeds)

    observed = clustering.observed()
    point = float(np.mean([statistic(s, observed) for s in all_seeds]))

    values = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        drawn_seeds = rng.integers(0, n_seeds, n_seeds)
        draw = clustering.draw(rng)
        values[index] = float(np.mean([statistic(s, draw) for s in drawn_seeds]))
    return _interval(point, values, 0, alpha)


def variance_decomposition(
    statistic: SeedStatistic,
    patients: Sequence,
    *,
    n_seeds: int,
    seed: int,
    replicates: int = REPLICATES,
    alpha: float = ALPHA,
) -> dict:
    """13.9's mandatory companion to the crossed interval.

    Reports the per-seed point estimates and patient-bootstrap intervals, the
    between-seed sample variance, the mean within-seed patient-bootstrap
    variance, and the crossed interval itself -- so a reader can see whether the
    crossed width is driven by training randomness or by the patient sample.

    ``between_seed`` uses ``ddof=1`` over five values.  That is a wide estimate
    and deliberately not smoothed: 13.9 says the seed resampling support is
    coarse and that the limitation must be stated, not narrowed.
    """
    per_seed = [
        patient_bootstrap(
            lambda draw, s=s: statistic(s, draw),
            patients,
            seed=seed + 1 + s,
            replicates=replicates,
            alpha=alpha,
        )
        for s in range(n_seeds)
    ]
    points = np.array([interval.point for interval in per_seed], dtype=np.float64)
    crossed = crossed_bootstrap(
        statistic,
        patients,
        n_seeds=n_seeds,
        seed=seed,
        replicates=replicates,
        alpha=alpha,
    )
    return {
        "crossed": crossed.as_dict(),
        "per_seed": [interval.as_dict() for interval in per_seed],
        "per_seed_points": points.tolist(),
        "between_seed_variance": (
            float(points.var(ddof=1)) if points.size > 1 else 0.0
        ),
        "within_seed_variance_mean": float(
            np.mean([interval.variance for interval in per_seed])
        ),
        "n_seeds": int(n_seeds),
        "n_patients": Clustering(patients).n_clusters,
        "replicates": int(replicates),
    }


__all__ = [
    "ALPHA",
    "DEGENERATE_SHARE_MAX",
    "REPLICATES",
    "Clustering",
    "Draw",
    "Interval",
    "crossed_bootstrap",
    "paired",
    "paired_patient_bootstrap",
    "patient_bootstrap",
    "require_support",
    "variance_decomposition",
]
