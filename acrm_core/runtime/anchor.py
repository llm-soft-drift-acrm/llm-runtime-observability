"""Initial-anchor and cumulative-displacement observation (additive).

FieldRuntime compares each turn with the previous turn and with a moving
centroid. Both references move with the conversation, so a slow, steady change
of topic can keep local similarity high while the conversation ends up far
from where it started. This module adds a fixed initial reference.

Two references are kept apart:
* Initial anchor - fixed, built from the first anchor_turns turns.
* Local reference - adaptive, measuring each turn against its predecessor.

The module is descriptive. Distance from the anchor is not a verdict: a user
may change topic on purpose. trajectory names a shape, never a fault.
Thresholds are provisional and have not been calibrated against real sessions.
The module does not modify existing runtime behavior.

Terminology: cumulative_displacement is the final-window distance from the
fixed initial anchor (1 - cosine similarity), not the sum of step distances
along the entire conversation path. peak_displacement is the maximum such
window-to-anchor distance observed during evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from .field_runtime import Turn, _cosine, _tokens, _vector

STABLE = "STABLE"
RETURNED = "RETURNED"
ABRUPT_SHIFT = "ABRUPT_SHIFT"
GRADUAL_DISPLACEMENT = "GRADUAL_DISPLACEMENT"


@dataclass(frozen=True, slots=True)
class AnchorEvaluation:
    anchor_turns: int
    window: int
    displacement: tuple[float, ...]
    local_step: tuple[float, ...]
    cumulative_displacement: float
    peak_displacement: float
    max_local_step: float
    trajectory: str


def _sum_vectors(vectors: Iterable[Mapping[str, float]]) -> dict[str, float]:
    total: dict[str, float] = {}
    for vector in vectors:
        for key, value in vector.items():
            total[key] = total.get(key, 0.0) + value
    return total


class AnchorMonitor:
    """Measure displacement of a conversation from its initial anchor."""

    def __init__(
        self,
        *,
        anchor_turns: int = 2,
        window: int = 2,
        displaced_threshold: float = 0.5,
        excursion_threshold: float = 0.6,
        abrupt_step: float = 0.8,
    ) -> None:
        if anchor_turns < 1:
            raise ValueError("anchor_turns must be >= 1")
        if window < 1:
            raise ValueError("window must be >= 1")
        for name, value in (
            ("displaced_threshold", displaced_threshold),
            ("excursion_threshold", excursion_threshold),
            ("abrupt_step", abrupt_step),
        ):
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        self.anchor_turns = anchor_turns
        self.window = window
        self.displaced_threshold = displaced_threshold
        self.excursion_threshold = excursion_threshold
        self.abrupt_step = abrupt_step

    def evaluate(self, turns: Iterable[Turn | Mapping[str, str]]) -> AnchorEvaluation:
        normalized = tuple(
            t if isinstance(t, Turn) else Turn(str(t.get("role", "user")), str(t.get("text", "")))
            for t in turns
        )
        if len(normalized) < self.anchor_turns + 1:
            raise ValueError(f"at least {self.anchor_turns + 1} turns are required")
        tokenized = tuple(_tokens(t.text) for t in normalized)
        if any(not tokens for tokens in tokenized):
            raise ValueError("all turns must contain at least one token")
        vectors = tuple(_vector(tokens) for tokens in tokenized)
        anchor = _sum_vectors(vectors[: self.anchor_turns])

        displacement: list[float] = []
        for end in range(self.anchor_turns, len(vectors)):
            start = max(self.anchor_turns, end - self.window + 1)
            displacement.append(1.0 - _cosine(_sum_vectors(vectors[start : end + 1]), anchor))

        steps = tuple(
            1.0 - _cosine(vectors[i], vectors[i - 1]) for i in range(self.anchor_turns, len(vectors))
        )
        cumulative = displacement[-1]
        peak = max(displacement)
        max_step = max(steps)

        if cumulative < self.displaced_threshold:
            trajectory = RETURNED if peak >= self.excursion_threshold else STABLE
        elif max_step >= self.abrupt_step:
            trajectory = ABRUPT_SHIFT
        else:
            trajectory = GRADUAL_DISPLACEMENT

        return AnchorEvaluation(
            self.anchor_turns,
            self.window,
            tuple(displacement),
            steps,
            cumulative,
            peak,
            max_step,
            trajectory,
        )
