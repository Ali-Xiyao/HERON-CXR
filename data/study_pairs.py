"""Read cohort rows, sample modality availability, and batch complete study pairs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .ontology import CLASSES, CLASS_INDEX, FINDINGS, FINDING_INDEX

SPLITS: tuple[str, ...] = ("train", "valid", "test")
SOURCE_STATES: tuple[tuple[bool, bool, float], ...] = (
    (True, True, 0.65),
    (False, True, 0.10),
    (True, False, 0.20),
    (False, False, 0.05),
)


def source_state_table() -> tuple[np.ndarray, np.ndarray]:
    """``(states, cumulative)`` for the joint sampler."""
    states = np.array([(image, report) for image, report, _ in SOURCE_STATES], dtype=bool)
    probabilities = np.array([p for _, _, p in SOURCE_STATES], dtype=np.float64)
    if abs(probabilities.sum() - 1.0) > 1e-12:
        raise ValueError(f"source-dropout probabilities sum to {probabilities.sum()}")
    return states, np.cumsum(probabilities)


def sample_source_state(seed: int, epoch: int, index: int) -> tuple[bool, bool]:
    """Draw one joint state, reproducibly.

    Keyed by ``(seed, epoch, index)`` rather than by a mutable stream so that
    the draw does not depend on how many DataLoader workers happen to exist or
    on the order they are scheduled in.  Two runs of the same seed see the same
    availability pattern on the same rows, which is what makes a source-dropout
    ablation comparable across checkpoints.
    """
    states, cumulative = source_state_table()
    draw = np.random.default_rng([seed, epoch, index]).random()
    return tuple(bool(x) for x in states[int(np.searchsorted(cumulative, draw))])  # type: ignore[return-value]


@dataclass(frozen=True)
class CohortTable:
    """The frozen cohort in column form, one row per (pair, finding).

    Held as arrays rather than dicts because a per-row dict for 140,913 rows is
    both slower and, once it lands in a DataLoader worker, larger than the
    pixel batch it accompanies.
    """

    label: np.ndarray            # int8, index into CLASSES
    finding: np.ndarray          # int8, index into FINDINGS
    interval_days: np.ndarray    # float32
    prior_image_id: list[str]
    current_image_id: list[str]
    patient_id: list[str]
    split: list[str]
    # heron-cxr.report.v1.  int64 rather than str: the only thing this column
    # is ever used for is a binary search into the report cache, and 140,913
    # Python strings in a DataLoader worker cost more than the pixel batch.
    #
    # There is no current_study_id column, and its absence is the guard.  The
    # label is extracted from the current study's comparison language, so a
    # column that could key the cache to it would be the answer sitting one
    # typo away from the input -- and because 99,728 studies appear on both
    # sides of some pair, the wrong lookup would return a valid-looking block
    # rather than a miss.
    prior_study_id: np.ndarray = None  # type: ignore[assignment]

    def __len__(self) -> int:
        return len(self.prior_image_id)

    def rows_in(self, split: str) -> np.ndarray:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        return np.flatnonzero(np.array(self.split) == split)

    def pair_index(self) -> np.ndarray:
        """Assign a dense group index per (patient, prior study). In the paper cohort
        this key and (current study, prior study) induce the same partition."""
        if self.prior_study_id is None or np.any(self.prior_study_id == 0):
            raise ValueError("Grouping requires a known prior study for every row")
        keys = {}
        out = np.empty(len(self), dtype=np.int64)
        for i, (patient, prior) in enumerate(
            zip(self.patient_id, self.prior_study_id.tolist())
        ):
            key = (patient, int(prior))
            if key not in keys:
                keys[key] = len(keys)
            out[i] = keys[key]
        return out

    def patients_in(self, split: str) -> set[str]:
        return {self.patient_id[i] for i in self.rows_in(split)}

    def images(self) -> list[str]:
        return sorted(set(self.prior_image_id) | set(self.current_image_id))

    def class_counts(self, split: str) -> list[int]:
        """Per-class row counts for one split, in ``CLASSES`` order.

        Derived here rather than pinned as a constant: the class-balanced
        weights are a function of the frozen cohort, so a hard-coded copy would
        be a second source of truth that nothing cross-checks.
        """
        rows = self.rows_in(split)
        labels = self.label[rows]
        return [int((labels == index).sum()) for index in range(len(CLASSES))]


def read_cohort(path: str | Path) -> CohortTable:
    """Parse the Gate 0 cohort JSONL.

    Unknown label or finding strings are an error rather than a skipped row:
    the cohort is frozen, so a string this code does not recognise means the
    code and the freeze have diverged, and silently dropping the row would
    change the class balance the paper reports.
    """
    labels: list[int] = []
    findings: list[int] = []
    intervals: list[float] = []
    prior: list[str] = []
    current: list[str] = []
    patients: list[str] = []
    splits: list[str] = []
    prior_studies: list[int] = []

    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                labels.append(CLASS_INDEX[row["label"]])
                findings.append(FINDING_INDEX[row["finding"]])
            except KeyError as error:
                raise ValueError(
                    f"{path}:{number} has {error.args[0]!r}, which is not in the "
                    f"frozen ontology (classes {CLASSES}, findings {FINDINGS})"
                ) from error
            if row["split"] not in SPLITS:
                raise ValueError(f"{path}:{number} has split {row['split']!r}")
            intervals.append(float(row["interval_days"]))
            prior.append(row["prior_image_id"])
            current.append(row["current_image_id"])
            # ``get`` rather than ``[]``: the frozen Gate 0 cohort carries
            # this column, but a cohort written before it existed is a valid
            # artifact and the freeze forbids regenerating one to add a field.
            # 0 means "unknown", and the report path refuses a table of them
            # rather than training on a cache that misses every row.
            prior_studies.append(int(row.get("prior_study_id") or 0))
            patients.append(row["patient_id"])
            splits.append(row["split"])

    return CohortTable(
        label=np.array(labels, dtype=np.int8),
        finding=np.array(findings, dtype=np.int8),
        interval_days=np.array(intervals, dtype=np.float32),
        prior_image_id=prior,
        current_image_id=current,
        patient_id=patients,
        split=splits,
        prior_study_id=np.array(prior_studies, dtype=np.int64),
    )


class StudyBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Keep each study pair in one batch. Shuffling permutes complete groups.

    Batch boundaries target fixed row positions so the batch count stays
    constant across epochs. A large group can make a batch exceed its target."""

    def __init__(self, pair: np.ndarray, batch_size: int, *,
                 shuffle: bool, generator: torch.Generator | None) -> None:
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.generator = generator
        order: dict[int, list[int]] = {}
        for position, key in enumerate(pair.tolist()):
            order.setdefault(int(key), []).append(position)
        # First-position order, so the unshuffled pass walks the split in
        # cohort order exactly as the ungrouped loader does.
        self.groups = [group for _, group in sorted(order.items(),
                                                    key=lambda kv: kv[1][0])]
        rows = int(len(pair))
        # Capped at the group count so every bin can be given a group, which
        # is what lets ``_build`` promise exactly ``_n`` non-empty batches for
        # any permutation.  The cap binds only when there are fewer groups
        # than bins; train here has 47,136 groups for 6,175 bins at 16.
        self._n = min(-(-rows // self.batch_size), len(self.groups))
        self._span = rows / self._n if self._n else 0.0

    def _build(self) -> list[list[int]]:
        index = list(range(len(self.groups)))
        if self.shuffle:
            index = torch.randperm(len(self.groups),
                                   generator=self.generator).tolist()
        batches: list[list[int]] = []
        current: list[int] = []
        seen = 0
        for position, i in enumerate(index):
            current.extend(self.groups[i])
            seen += len(self.groups[i])
            after = self._n - len(batches) - 1      # bins still to open
            if after > 0 and (seen >= self._span * (len(batches) + 1)
                              or len(index) - position - 1 <= after):
                # The second clause forces a cut when the groups left would
                # not otherwise reach every remaining bin.  Without it a wide
                # tail could leave an empty bin, and an empty bin is the one
                # direction in which ``__len__`` cannot afford to be a lie.
                batches.append(current)
                current = []
        if current:
            batches.append(current)
        return batches

    def __iter__(self):
        yield from self._build()

    def __len__(self) -> int:
        return self._n
