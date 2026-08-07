from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class EvaluationRecord:
    step: int

    capital: float
    cash: float

    drawdown: float

    realized_pnl: float
    unrealized_pnl: float

    weights: list[float]

    raw_action: list[float]
    target_weights: list[float]
    position_sized_weights: list[float]

    reward_components: dict[str, float]

    risk_multiplier: float

    forced_exit: bool
    exit_reason: str | None