from __future__ import annotations

from dataclasses import dataclass, asdict
from src.analytics.record import EvaluationRecord
from typing import Any

import numpy as np


@dataclass(slots=True)
class RewardStatistics:
    name: str
    count: int
    mean: float
    median: float
    std: float
    minimum: float
    maximum: float
    p05: float
    p95: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RewardAnalyzer:
    """
    Analyzes reward components collected during evaluation.

    Expected input:
        evaluation_records = [
            {
                "reward_components": {
                    ...
                }
            },
            ...
        ]
    """

    COMPONENTS = [
        "reward_return",
        "sharpe_reward",
        "drawdown_penalty",
        "overtrade_penalty",
        "total_reward",
    ]

    def __init__(
        self,
        evaluation_records: list[EvaluationRecord],
    ) -> None:

        self._records = evaluation_records

    def _component_values(
        self,
        component: str,
    ) -> np.ndarray:

        values = []

        for record in self._records:

            reward = record.reward_components

            values.append(
                float(
                    reward.get(
                        component,
                        0.0,
                    )
                )
            )

        return np.asarray(values, dtype=np.float64)

    def _statistics(
        self,
        component: str,
    ) -> RewardStatistics:

        values = self._component_values(component)

        if values.size == 0:

            return RewardStatistics(
                name=component,
                count=0,
                mean=0.0,
                median=0.0,
                std=0.0,
                minimum=0.0,
                maximum=0.0,
                p05=0.0,
                p95=0.0,
            )

        return RewardStatistics(
            name=component,
            count=int(values.size),
            mean=float(np.mean(values)),
            median=float(np.median(values)),
            std=float(np.std(values)),
            minimum=float(np.min(values)),
            maximum=float(np.max(values)),
            p05=float(np.percentile(values, 5)),
            p95=float(np.percentile(values, 95)),
        )

    def component_statistics(
        self,
    ) -> dict[str, dict[str, Any]]:

        return {
            component: self._statistics(component).to_dict()
            for component in self.COMPONENTS
        }

    def contribution_breakdown(
        self,
    ) -> dict[str, float]:

        contributions: dict[str, float] = {}

        totals = {}

        for component in self.COMPONENTS:

            if component == "total_reward":
                continue

            totals[component] = np.mean(
                np.abs(
                    self._component_values(component)
                )
            )

        overall = sum(totals.values())

        if overall == 0:

            return {
                key: 0.0
                for key in totals
            }

        for key, value in totals.items():

            contributions[key] = (
                value / overall
            ) * 100.0

        return contributions

    def summary(
        self,
    ) -> dict[str, Any]:

        return {
            "statistics": self.component_statistics(),
            "contribution": self.contribution_breakdown(),
        }