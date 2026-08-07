from __future__ import annotations

from dataclasses import dataclass, asdict
from src.analytics.record import EvaluationRecord
from typing import Any

import numpy as np


@dataclass(slots=True)
class TradeStatistics:
    total_steps: int
    total_trades: int
    stop_loss_exits: int
    take_profit_exits: int
    manual_exits: int
    average_holding_time: float
    average_position_size: float
    average_drawdown: float
    max_drawdown: float
    average_realized_pnl: float
    average_unrealized_pnl: float
    average_capital: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TradeAnalyzer:
    """
    Analyze policy behaviour during evaluation.

    Input:
        evaluation_records = [
            {
                ...
            }
        ]
    """

    def __init__(
        self,
        evaluation_records: list[EvaluationRecord],
    ) -> None:

        self._records = evaluation_records

    def summary(
        self,
    ) -> dict[str, Any]:

        total_steps = len(self._records)

        total_trades = 0

        stop_loss = 0
        take_profit = 0
        manual_exit = 0

        holding_times = []
        position_sizes = []

        drawdowns = []
        realized = []
        unrealized = []
        capitals = []

        current_holding = 0

        previous_position = 0.0

        for record in self._records:

            weights = record.weights
            

            position = (
                float(weights[0])
                if weights
                else 0.0
            )

            if abs(position) > 1e-6:

                current_holding += 1

            else:

                if current_holding > 0:
                    holding_times.append(
                        current_holding
                    )

                current_holding = 0

            if abs(position - previous_position) > 1e-6:
                total_trades += 1

            previous_position = position

            position_sizes.append(abs(position))

            drawdowns.append(
                float(record.drawdown)
            )

            realized.append(
                float(record.realized_pnl)
            )

            unrealized.append(
                float(record.unrealized_pnl)
            )

            capitals.append(
                float(record.capital)
            )

            if record.forced_exit:

                reason = record.exit_reason

                if reason == "stop_loss":
                    stop_loss += 1

                elif reason == "take_profit":
                    take_profit += 1

            elif (
                abs(position) < 1e-6
                and abs(previous_position) > 1e-6
            ):
                manual_exit += 1

        if current_holding > 0:
            holding_times.append(current_holding)

        stats = TradeStatistics(

            total_steps=total_steps,

            total_trades=total_trades,

            stop_loss_exits=stop_loss,

            take_profit_exits=take_profit,

            manual_exits=manual_exit,

            average_holding_time=(
                float(np.mean(holding_times))
                if holding_times
                else 0.0
            ),

            average_position_size=(
                float(np.mean(position_sizes))
                if position_sizes
                else 0.0
            ),

            average_drawdown=float(
                np.mean(drawdowns)
            ),

            max_drawdown=float(
                np.max(drawdowns)
            ),

            average_realized_pnl=float(
                np.mean(realized)
            ),

            average_unrealized_pnl=float(
                np.mean(unrealized)
            ),

            average_capital=float(
                np.mean(capitals)
            ),
        )

        return stats.to_dict()