"""Contract tests: a legitimate topic change is observed, not judged.

Distance from the initial anchor is not an error. A user may change the topic
on purpose and may later return to the original one. These tests fix what the
anchor monitor must and must not do in that situation.

Limit that the tests encode on purpose: ``AnchorMonitor`` cannot see intent and
must not guess it from wording. If a change is legitimate, that knowledge has
to arrive from outside the monitor, for example as an explicit intent-change
event handled by the caller, which then starts a new evaluation (a new anchor).
These tests define that boundary. They do not add an intent API and do not
change the algorithm or its provisional thresholds.
"""

import dataclasses

import pytest

from acrm_core.runtime.anchor import (
    ABRUPT_SHIFT,
    GRADUAL_DISPLACEMENT,
    RETURNED,
    STABLE,
    AnchorEvaluation,
    AnchorMonitor,
)
from acrm_core.runtime.field_runtime import Turn


def conv(*lines: str) -> list[Turn]:
    return [Turn("user" if i % 2 == 0 else "model", text) for i, text in enumerate(lines)]


OPENING = (
    "we need a budget plan for the project cost and payment schedule",
    "the budget plan covers project cost and the payment schedule by quarter",
)

# The user states that the change of subject is deliberate.
NEW_TOPIC = (
    "let me change the subject on purpose: recommend hiking trails mountains scenery camping gear",
    "hiking trails in the mountains offer scenery and camping gear suggestions",
    "which mountains have the best hiking trails for camping",
    "the best mountains for camping have scenic hiking trails and gear shops",
    "how much camping gear do hiking trips in the mountains need",
    "hiking trips in the mountains need camping gear for scenery trails",
)

# The user explicitly returns to the original subject.
RETURN_TO_OPENING = (
    "ok that is enough hiking, back to the original budget plan project cost and payment schedule",
    "the budget plan project cost and payment schedule are by quarter",
    "update the project cost forecast in the budget plan payment schedule",
    "the project cost forecast in the budget plan payment schedule is updated each quarter",
)

SWITCH_ONLY = conv(*OPENING, *NEW_TOPIC)
SWITCH_AND_RETURN = conv(*OPENING, *NEW_TOPIC, *RETURN_TO_OPENING)

# Displacement is reported for turns after the anchor, so the new-topic turns
# occupy the first len(NEW_TOPIC) positions and the return turns follow them.
NEW_SLICE = slice(0, len(NEW_TOPIC))
RETURN_SLICE = slice(len(NEW_TOPIC), None)


def test_declared_switch_is_recorded_as_a_shape_not_a_fault():
    result = AnchorMonitor().evaluate(SWITCH_ONLY)
    assert result.trajectory == ABRUPT_SHIFT

    shapes = {STABLE, RETURNED, ABRUPT_SHIFT, GRADUAL_DISPLACEMENT}
    forbidden = ("FAIL", "FAULT", "ERROR", "DEGRADED", "DRIFT")
    assert not any(word in name for name in shapes for word in forbidden)


def test_displacement_stays_observable_while_the_new_topic_continues():
    monitor = AnchorMonitor()
    result = monitor.evaluate(SWITCH_ONLY)
    assert all(d >= monitor.displaced_threshold for d in result.displacement[NEW_SLICE])
    assert result.cumulative_displacement >= monitor.displaced_threshold


def test_explicit_return_reduces_distance_from_the_anchor():
    monitor = AnchorMonitor()
    result = monitor.evaluate(SWITCH_AND_RETURN)
    end_of_new_topic = result.displacement[len(NEW_TOPIC) - 1]
    assert result.cumulative_displacement < end_of_new_topic
    assert min(result.displacement[RETURN_SLICE]) < monitor.displaced_threshold
    assert result.peak_displacement > result.cumulative_displacement
    assert result.trajectory == RETURNED


def test_return_is_not_reported_as_displacement_that_persists():
    result = AnchorMonitor().evaluate(SWITCH_AND_RETURN)
    assert result.trajectory not in {ABRUPT_SHIFT, GRADUAL_DISPLACEMENT}


def test_monitor_does_not_use_declared_intent():
    """Declaring the change must not alter how the monitor classifies it."""
    undeclared = list(NEW_TOPIC)
    undeclared[0] = "recommend hiking trails mountains scenery camping gear"

    declared_result = AnchorMonitor().evaluate(SWITCH_ONLY)
    undeclared_result = AnchorMonitor().evaluate(conv(*OPENING, *undeclared))

    assert declared_result.trajectory == undeclared_result.trajectory
    assert declared_result.cumulative_displacement == pytest.approx(
        undeclared_result.cumulative_displacement
    )


def test_result_carries_no_intent_or_legitimacy_judgement():
    names = {f.name for f in dataclasses.fields(AnchorEvaluation)}
    assert not any(
        word in name for name in names for word in ("intent", "legit", "fault", "drift", "error")
    )


def test_legitimacy_is_conveyed_by_re_anchoring_not_inferred():
    """A caller that knows the change is intended starts a new evaluation.

    The same new-topic turns are an ABRUPT_SHIFT against the original anchor
    and STABLE against an anchor started at the intent change.
    """
    against_original_anchor = AnchorMonitor().evaluate(SWITCH_ONLY)
    against_new_anchor = AnchorMonitor().evaluate(conv(*NEW_TOPIC))

    assert against_original_anchor.trajectory == ABRUPT_SHIFT
    assert against_new_anchor.trajectory == STABLE


def test_returning_after_re_anchoring_is_a_new_observation_not_a_continuation():
    """After a re-anchor the original topic is simply another topic.

    The monitor keeps no memory across evaluations, so a return to the first
    topic is only recognised when the whole session is evaluated together.
    """
    after_reanchor = AnchorMonitor().evaluate(conv(*NEW_TOPIC, *RETURN_TO_OPENING))
    whole_session = AnchorMonitor().evaluate(SWITCH_AND_RETURN)

    assert after_reanchor.trajectory == ABRUPT_SHIFT
    assert whole_session.trajectory == RETURNED
