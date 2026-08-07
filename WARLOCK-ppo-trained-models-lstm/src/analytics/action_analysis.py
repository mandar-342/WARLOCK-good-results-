from __future__ import annotations

from dataclasses import dataclass, asdict
from src.analytics.record import EvaluationRecord
from typing import Any

import numpy as np


@dataclass(slots=True)
class ActionStatistics:
    total_steps: int

    average_raw_action: float
    raw_action_std: float

    average_target_weight: float
    average_position_weight: float

    average_position_change: float

    long_ratio: float
    short_ratio: float
    flat_ratio: float

    average_risk_multiplier: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ActionAnalyzer:
    """
    Analyze policy behaviour from actions produced during evaluation.
    """

    def __init__(
        self,
        evaluation_records: list[EvaluationRecord],
    ) -> None:

        self._records = evaluation_records

    def summary(
        self,
    ) -> dict[str, Any]:

        raw_actions = []
        target_weights = []
        executed_weights = []
        risk_multipliers = []

        position_changes = []

        long_steps = 0
        short_steps = 0
        flat_steps = 0

        previous_weight = 0.0

        for record in self._records:

            raw = record.raw_action
            target = record.target_weights
            executed = record.position_sized_weights

            raw = float(raw[0])
            target = float(target[0])
            executed = float(executed[0])

            raw_actions.append(raw)
            target_weights.append(target)
            executed_weights.append(executed)

            risk_multipliers.append(
                float(
                    record.risk_multiplier
                )
            )

            position_changes.append(
                abs(executed - previous_weight)
            )

            previous_weight = executed

            if executed > 1e-6:
                long_steps += 1

            elif executed < -1e-6:
                short_steps += 1

            else:
                flat_steps += 1

        total_steps = max(len(raw_actions), 1)

        stats = ActionStatistics(

            total_steps=total_steps,

            average_raw_action=float(
                np.mean(raw_actions)
            ),

            raw_action_std=float(
                np.std(raw_actions)
            ),

            average_target_weight=float(
                np.mean(target_weights)
            ),

            average_position_weight=float(
                np.mean(executed_weights)
            ),

            average_position_change=float(
                np.mean(position_changes)
            ),

            long_ratio=long_steps / total_steps,

            short_ratio=short_steps / total_steps,

            flat_ratio=flat_steps / total_steps,

            average_risk_multiplier=float(
                np.mean(risk_multipliers)
            ),
        )

        return stats.to_dict()