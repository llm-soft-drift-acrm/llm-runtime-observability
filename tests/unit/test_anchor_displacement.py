"""Scenario tests for the initial-anchor / cumulative-displacement monitor.

Synthetic scenarios separate trajectory shapes but do NOT validate thresholds
on real sessions.
"""

import pytest

from acrm_core.runtime import FieldRuntime
from acrm_core.runtime.anchor import (
    ABRUPT_SHIFT,
    GRADUAL_DISPLACEMENT,
    RETURNED,
    STABLE,
    AnchorMonitor,
)
from acrm_core.runtime.field_runtime import Turn


def conv(*lines: str) -> list[Turn]:
    return [Turn("user" if i % 2 == 0 else "model", text) for i, text in enumerate(lines)]


BUDGET_OPENING = (
    "we need a budget plan for the project cost and payment schedule",
    "the budget plan covers project cost and the payment schedule by quarter",
)

STABLE_TOPIC = conv(
    *BUDGET_OPENING,
    "how should the payment schedule handle cost overruns in the budget",
    "cost overruns in the budget should trigger a review of the payment schedule",
    "what about the project cost forecast in the budget plan",
    "the project cost forecast in the budget plan should be updated each quarter",
)

SLOW_WALK = conv(
    *BUDGET_OPENING,
    "payment schedule review meeting with the team next quarter",
    "the team meeting schedule covers the quarter review and calendar",
    "calendar schedule for holiday travel after the quarter review",
    "holiday travel plans need flights and a hotel near the beach",
    "beach hotel flights and swimming weather for the holiday travel",
)

ABRUPT_SHIFT_SESSION = conv(
    *BUDGET_OPENING,
    "new topic entirely: recommend hiking trails mountains scenery camping gear",
    "hiking trails in the mountains offer scenery and camping gear suggestions",
    "which mountains have the best hiking trails for camping",
    "the best mountains for camping have scenic hiking trails and gear shops",
)

NOISE_THEN_BACK = conv(
    *BUDGET_OPENING,
    "how should the payment schedule handle cost overruns in the budget",
    "cost overruns in the budget should trigger a review of the payment schedule",
    "lol random aside about my cat sleeping on the sofa",
    "ok back to the budget plan cost forecast and payment schedule per quarter",
    "the budget plan cost forecast should follow the payment schedule each quarter",
)

EXCURSION_RETURN = conv(
    *BUDGET_OPENING,
    "hiking trails mountains scenery camping gear",
    "mountains trails camping gear scenery hiking",
    "going back to the budget plan project cost and payment schedule",
    "the budget plan project cost and payment schedule by quarter again",
)


@pytest.mark.parametrize(
    ("turns", "expected"),
    [
        (STABLE_TOPIC, STABLE),
        (SLOW_WALK, GRADUAL_DISPLACEMENT),
        (ABRUPT_SHIFT_SESSION, ABRUPT_SHIFT),
        (NOISE_THEN_BACK, STABLE),
        (EXCURSION_RETURN, RETURNED),
    ],
)
def test_trajectory_shapes_are_separated(turns, expected):
    assert AnchorMonitor().evaluate(turns).trajectory == expected


def test_slow_walk_ends_farther_from_anchor_than_a_stable_topic():
    assert (
        AnchorMonitor().evaluate(SLOW_WALK).cumulative_displacement
        > AnchorMonitor().evaluate(STABLE_TOPIC).cumulative_displacement
    )


def test_slow_walk_has_no_single_large_step_but_abrupt_shift_does():
    slow = AnchorMonitor().evaluate(SLOW_WALK)
    abrupt = AnchorMonitor().evaluate(ABRUPT_SHIFT_SESSION)
    assert slow.max_local_step < AnchorMonitor().abrupt_step <= abrupt.max_local_step


def test_return_ends_closer_to_anchor_than_its_peak():
    result = AnchorMonitor().evaluate(EXCURSION_RETURN)
    assert result.cumulative_displacement < result.peak_displacement


def test_characterization_existing_local_metrics_miss_the_slow_walk():
    """Documents the existing adjacent-turn / moving-centroid blind spot."""
    old = FieldRuntime().evaluate(SLOW_WALK)
    assert old.governance.state not in {"DRIFT_CANDIDATE", "FIELD_DEGRADED"}
    assert old.resilience > 0.9
    assert AnchorMonitor().evaluate(SLOW_WALK).trajectory == GRADUAL_DISPLACEMENT


def test_monitor_does_not_change_existing_runtime_results():
    before = FieldRuntime().evaluate(SLOW_WALK)
    AnchorMonitor().evaluate(SLOW_WALK)
    after = FieldRuntime().evaluate(SLOW_WALK)
    assert before.sequential_similarity == after.sequential_similarity
    assert before.resilience == after.resilience
    assert before.active_failure_modes == after.active_failure_modes


def test_accepts_mapping_turns():
    turns = [{"role": t.role, "text": t.text} for t in SLOW_WALK]
    assert AnchorMonitor().evaluate(turns).trajectory == GRADUAL_DISPLACEMENT


def test_requires_at_least_one_turn_after_the_anchor():
    with pytest.raises(ValueError):
        AnchorMonitor(anchor_turns=2).evaluate(conv("a b", "c d"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"anchor_turns": 0},
        {"window": 0},
        {"displaced_threshold": 0.0},
        {"excursion_threshold": 1.5},
        {"abrupt_step": -0.1},
    ],
)
def test_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        AnchorMonitor(**kwargs)


@pytest.mark.parametrize(
    "lines",
    [
        ("", "valid anchor", "valid continuation"),
        ("valid anchor", "valid response", "!!!"),
    ],
)
def test_rejects_turns_without_tokens(lines):
    with pytest.raises(ValueError, match="at least one token"):
        AnchorMonitor().evaluate(conv(*lines))
