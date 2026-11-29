"""Verify the five-class rules with synthetic annotations."""

from __future__ import annotations

import collections

import pytest

from data.labels import ImageRecord, construct_label, task_key


def image(polarity: dict[str, str] | None = None) -> ImageRecord:
    return ImageRecord(
        image_id="i",
        patient_id="p",
        study_id="s",
        viewpoint="AP",
        study_order=1,
        study_datetime="2100-01-01 00:00:00 UTC",
        polarity=polarity or {},
    )


FINDING = "Pleural Effusion"


def label(directions, phrases, *, decisions=None, prior=None, current=None):
    counters: collections.Counter = collections.Counter()
    return construct_label(
        FINDING,
        set(directions),
        prior or image(),
        current or image(),
        phrases,
        counters,
        decisions,
    ), counters


# --------------------------------------------------------------------------- #
# the published relation always survives
# --------------------------------------------------------------------------- #
def test_direction_conflict_abstains_even_when_the_judge_answered():
    key = task_key(FINDING, "Worse", ["new effusion"])
    result, counters = label(
        {"Worse", "Improved"}, ["new effusion"], decisions={key: "yes"}
    )
    assert result is None
    assert counters["abstain_direction_conflict"] == 1


@pytest.mark.parametrize("answer", ["yes", "no", "not_mentioned", "unclear"])
def test_native_stable_is_never_sent_to_the_judge(answer):
    """No judge answer can turn a published "no change" into New or Resolved."""
    phrases = ["new effusion has developed"]
    decisions = {task_key(FINDING, "Stable", phrases): answer}
    result, _ = label({"Stable"}, phrases, decisions=decisions)
    assert result == "Stable"


def test_explicit_endpoint_evidence_cannot_promote_a_stable_relation():
    """The ADMISSIBLE_PROMOTIONS guard, exercised through the polarity route."""
    result, counters = label(
        {"Stable"},
        ["effusion"],
        prior=image({FINDING: "negative"}),
        current=image({FINDING: "positive"}),
    )
    assert result == "Stable"
    assert counters["rejected_promotion_stable_to_new"] == 1


# --------------------------------------------------------------------------- #
# the judge route
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("native", "answer", "expected"),
    [
        ("Worse", "yes", "New"),
        ("Worse", "no", "Worse"),
        ("Worse", "unclear", "Worse"),
        ("Improved", "yes", "Resolved"),
        ("Improved", "no", "Improved"),
        ("Improved", "unclear", "Improved"),
    ],
)
def test_judge_refines_only_inside_its_own_direction(native, answer, expected):
    phrases = ["some sentence"]
    decisions = {task_key(FINDING, native, phrases): answer}
    result, _ = label({native}, phrases, decisions=decisions)
    assert result == expected


def test_not_mentioned_drops_the_observation():
    phrases = ["unrelated sentence about a tube"]
    decisions = {task_key(FINDING, "Worse", phrases): "not_mentioned"}
    result, counters = label({"Worse"}, phrases, decisions=decisions)
    assert result is None
    assert counters["abstain_llm_not_mentioned"] == 1


def test_missing_judge_answer_falls_back_to_the_cue_regex():
    result, counters = label({"Worse"}, ["new pleural effusion"], decisions={})
    assert result == "New"
    assert counters["llm_missing_fell_back_to_cue"] == 1


def test_explicit_polarity_promotes_even_when_the_judge_says_no():
    """Endpoint polarity is Chest ImaGenome structure, not sentence reading."""
    phrases = ["effusion"]
    decisions = {task_key(FINDING, "Worse", phrases): "no"}
    result, _ = label(
        {"Worse"},
        phrases,
        decisions=decisions,
        prior=image({FINDING: "negative"}),
        current=image({FINDING: "positive"}),
    )
    assert result == "New"


# --------------------------------------------------------------------------- #
# the regex route, including the bug that motivated the guard
# --------------------------------------------------------------------------- #
def test_negated_cue_does_not_promote_when_the_negation_is_adjacent():
    result, _ = label({"Worse"}, ["no new pleural effusion"])
    assert result == "Worse"


def test_distant_negation_is_caught_by_the_promotion_guard_not_the_regex():
    """The look-back window cannot see this negation; the guard must."""
    phrase = "No new synthetic finding to suggest interval development."
    result, counters = label({"Stable"}, [phrase])
    assert result == "Stable"
    assert counters["rejected_promotion_total"] == 1


# --------------------------------------------------------------------------- #
# key agreement between the exporter and the builder
# --------------------------------------------------------------------------- #
def test_task_key_is_order_and_duplicate_invariant():
    a = task_key(FINDING, "Worse", ["b", "a", "b"])
    b = task_key(FINDING, "Worse", ["a", "b"])
    assert a == b
    assert a != task_key(FINDING, "Improved", ["a", "b"])
    assert a != task_key("Pneumonia", "Worse", ["a", "b"])
