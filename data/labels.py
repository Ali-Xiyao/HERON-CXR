"""Refine native comparison labels using endpoint polarity and textual evidence."""
from __future__ import annotations

import collections
import hashlib
import json
import re
from dataclasses import dataclass, field

ADMISSIBLE_PROMOTIONS = {("Worse", "New"), ("Improved", "Resolved")}
NEW_CUES = (
    r"newly\s+developed",
    r"newly\s+seen",
    r"newly\s+appeared",
    r"newly\s+occurred",
    r"interval\s+development",
    r"interval\s+appearance",
    r"new",
)
RESOLVED_CUES = (
    r"resolved",
    r"resolution",
    r"no\s+longer\s+seen",
    r"no\s+longer\s+visualized",
    r"has\s+cleared",
    r"disappeared",
)
NEGATION_PREFIX = re.compile(
    r"(?:\bno\b|\bnot\b|\bwithout\b|\bnor\b)\W+(?:\w+\W+){0,2}$", re.IGNORECASE
)


def _compile(cues: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(cues) + r")\b", re.IGNORECASE)
NEW_RE = _compile(NEW_CUES)
RESOLVED_RE = _compile(RESOLVED_CUES)


def task_key(finding: str, native: str, phrases: list[str]) -> str:
    """Content-derived key shared by label construction and the saved judge answers."""
    payload = json.dumps(
        {"finding": finding, "native": native, "phrases": sorted(set(phrases))},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def cue_fires(pattern: re.Pattern[str], phrase: str) -> bool:
    """True when the pattern matches at least once outside a negation scope."""
    for match in pattern.finditer(phrase):
        if not NEGATION_PREFIX.search(phrase[: match.start()]):
            return True
    return False


@dataclass
class ImageRecord:
    image_id: str
    patient_id: str
    study_id: str
    viewpoint: str
    study_order: int
    study_datetime: str
    # finding -> "positive" / "negative" / "conflict"; absent key == silent
    polarity: dict[str, str] = field(default_factory=dict)


def construct_label(
    finding: str,
    directions: set[str],
    prior: ImageRecord,
    current: ImageRecord,
    phrases: list[str],
    counters: collections.Counter,
    decisions: dict[str, str] | None = None,
) -> str | None:
    """Return the five-class label, or None when the observation abstains.

    ``decisions`` maps ``task_key`` to an LLM judge's answer.  When supplied it
    replaces the temporal-cue regex as the *textual* route to New/Resolved; the
    explicit endpoint-polarity route is structural Chest ImaGenome evidence and
    is kept either way.  The judge is never consulted about, and can never
    overturn, the native Improved/Worsened/No-change relation.
    """
    prior_state = prior.polarity.get(finding)
    current_state = current.polarity.get(finding)

    explicit_new = prior_state == "negative" and current_state == "positive"
    explicit_resolved = prior_state == "positive" and current_state == "negative"

    # Direction conflict is resolved before any promotion evidence is weighed,
    # so that a conflicting observation is dropped rather than promoted.
    if len(directions) != 1:
        counters["abstain_direction_conflict"] += 1
        return None
    native = next(iter(directions))

    if decisions is None:
        textual_new = any(cue_fires(NEW_RE, phrase) for phrase in phrases)
        textual_resolved = any(cue_fires(RESOLVED_RE, phrase) for phrase in phrases)
    else:
        textual_new = textual_resolved = False
        question = {"Worse": "New", "Improved": "Resolved"}.get(native)
        if question is not None:
            answer = decisions.get(task_key(finding, native, phrases))
            if answer is None:
                # Judge produced nothing usable for this task; fall back to the
                # regex route rather than silently dropping the observation.
                counters["llm_missing_fell_back_to_cue"] += 1
                textual_new = any(cue_fires(NEW_RE, p) for p in phrases)
                textual_resolved = any(cue_fires(RESOLVED_RE, p) for p in phrases)
            elif answer == "not_mentioned":
                counters["abstain_llm_not_mentioned"] += 1
                return None
            else:
                counters[f"llm_answer_{answer}"] += 1
                if answer == "yes":
                    textual_new = question == "New"
                    textual_resolved = question == "Resolved"

    is_new = explicit_new or textual_new
    is_resolved = explicit_resolved or textual_resolved

    if is_new and is_resolved:
        counters["abstain_ontology_indeterminate"] += 1
        return None

    promotion = "New" if is_new else "Resolved" if is_resolved else None
    if promotion is None:
        counters[f"label_native_{native.lower()}"] += 1
        return native
    if (native, promotion) not in ADMISSIBLE_PROMOTIONS:
        # Our evidence contradicts the published relation; keep the relation.
        counters[f"rejected_promotion_{native.lower()}_to_{promotion.lower()}"] += 1
        counters["rejected_promotion_total"] += 1
        return native

    explicit = explicit_new if promotion == "New" else explicit_resolved
    # Name the counter after the route that actually fired, so the published
    # waterfall never credits the cue regex for an LLM decision.
    textual_route = "cue" if decisions is None else "llm"
    route = "explicit" if explicit else textual_route
    counters[f"label_{promotion.lower()}_{route}"] += 1
    return promotion
