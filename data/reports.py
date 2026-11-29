"""Extract historical report sentences and pad their embeddings for attention."""
from pathlib import Path
import re

import numpy as np
import torch

from .ontology import TEXT_WIDTH


def prior_key(row: dict) -> int | None:
    """Identify the historical report to retrieve for a comparison."""
    study = row.get("prior_study_id")
    if study in (None, "", 0):
        return None
    return int(study)
BODY_SECTIONS = ("FINDINGS", "IMPRESSION")
ADMIN_SECTIONS = frozenset({
    "FINAL REPORT",
    "EXAMINATION",
    "INDICATION",
    "TECHNIQUE",
    "COMPARISON",
    "COMPARISONS",
    "HISTORY",
    "CLINICAL HISTORY",
    "CLINICAL INFORMATION",
    "REASON FOR EXAMINATION",
    "REASON FOR EXAM",
    "STUDY",
    "NOTIFICATION",
    "RECOMMENDATION",
    "RECOMMENDATION(S)",
})
_SECTION = re.compile(r"^ ?([A-Z][A-Z /_()-]{2,40}):", re.M)
_SENTENCE = re.compile(r"(?<=[.;])\s+")
_WHITESPACE = re.compile(r"\s+")
MIN_SENTENCE_CHARS = 8
MAX_SENTENCES = 24


def report_path(root: Path, patient_id, study_id) -> Path:
    """``files/pXX/pXXXXXXXX/sXXXXXXXX.txt``, the MIMIC-CXR report layout."""
    patient = str(patient_id)
    return Path(root) / f"p{patient[:2]}" / f"p{patient}" / f"s{study_id}.txt"


def sections(text: str) -> list[tuple[str, str]]:
    """``[(HEADER, body), ...]`` in document order."""
    marks = [(m.start(), m.end(), m.group(1).strip()) for m in _SECTION.finditer(text)]
    out = []
    for index, (_, end, name) in enumerate(marks):
        stop = marks[index + 1][0] if index + 1 < len(marks) else len(text)
        out.append((name, text[end:stop]))
    return out


def extract_body(text: str) -> str:
    """FINDINGS and IMPRESSION; failing those, whatever is not administrative.

    The fallback exists because 6.9% of reports have neither header -- usually
    a short report whose entire content sits under ``FINAL REPORT`` -- and
    dropping those rows would make report availability correlate with report
    brevity, which is a property of the *examination* and would bias the
    comparison against the rows that have the least to say.
    """
    found = sections(text)
    wanted = [body for name, body in found if name in BODY_SECTIONS]
    if not wanted:
        wanted = [body for name, body in found if name not in ADMIN_SECTIONS]
    if not wanted and not found:
        wanted = [text]
    return _WHITESPACE.sub(" ", " ".join(wanted)).strip()


def split_sentences(body: str) -> list[str]:
    """Sentence split, capped, with the debris dropped."""
    parts = [part.strip() for part in _SENTENCE.split(body)]
    return [part for part in parts if len(part) >= MIN_SENTENCE_CHARS][:MAX_SENTENCES]


def read_sentences(root: Path, patient_id, study_id) -> list[str]:
    """Return the report sentences, or an empty list when the report is unavailable."""
    path = report_path(root, patient_id, study_id)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    return split_sentences(extract_body(text))


def collate_sentences(
    blocks: list[np.ndarray], *, device=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ragged per-study blocks -> a padded ``(B, S, d_text)`` batch and its mask.

    ``S`` is the longest block in *this* batch, so a batch of empty reports
    costs one column instead of twenty-four.
    """
    width = TEXT_WIDTH
    longest = max((block.shape[0] for block in blocks), default=0)
    longest = max(longest, 1)
    padded = np.zeros((len(blocks), longest, width), dtype=np.float32)
    mask = np.zeros((len(blocks), longest), dtype=bool)
    for row, block in enumerate(blocks):
        count = block.shape[0]
        if count:
            padded[row, :count] = block.astype(np.float32)
            mask[row, :count] = True
    return (
        torch.from_numpy(padded).to(device),
        torch.from_numpy(mask).to(device),
    )

def read_prior_sentences(root: Path, row: dict) -> list[str]:
    """Retrieve only the historical report associated with this comparison."""
    study_id = prior_key(row)
    return [] if study_id is None else read_sentences(root, row["patient_id"], study_id)
